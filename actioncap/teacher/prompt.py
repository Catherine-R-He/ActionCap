"""Building the teacher VLM's prompt for one episode.

The division of labour is the whole point of the project, so it is worth stating
exactly:

**The action log is authoritative about motion.** Direction, distance, rotation,
and the frame of every gripper event are measured, not inferred, and the teacher
is told never to contradict them.

**The teacher is authoritative about semantics.** Which object was grasped, where
it went, and -- the part a template cannot do -- *which part of the task each
stretch of motion corresponds to*. "Put the black objects into the drawer and
close the drawer" is two sub-tasks happening at different times; only something
that can see the frames knows where one ends and the other begins.

So the prompt hands over a per-segment scaffold: the measured kinematics of each
segment, frames sampled from it, and the task instruction. The teacher returns
one natural caption that weaves the sub-tasks into the timeline, plus a per-point
label saying which sub-task that point belongs to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..data.compose import EpisodeAnnotation, MotionPoint

_RULES = """
Rules:
1. FACTS ARE FIXED. Every numbered point must appear in your caption, in the same
   order, carrying its measured quantity. Leaving a point out is an omission;
   dropping, rounding away or re-estimating a distance, rotation or timestamp is
   an error. These come from the robot's own sensors and the video cannot
   improve on them.
2. SEMANTICS ARE YOURS. Name the objects being acted on -- this is the one thing
   the measurements cannot supply and the main reason you are being asked. Prefer
   what you can see over what the instruction says; if you cannot tell, fall back
   to the instruction's wording rather than inventing a name.
3. ADD NO ACTIONS. Object names, and the purpose a movement serves, are welcome.
   Movements, grasps or releases that the numbered points do not list are not.
   Do not speculate about whether the task succeeded.
4. One flowing paragraph, present tense, describing the robot."""

_EXAMPLE = """

Worked example. Given points:
  [0] frames 4-21 (0.27s): moves right 16 cm
  [1] frames 22-100 (1.47s): moves down 38 cm
  [2] frame 117 (7.80s): GRIPPER CLOSES, gripper closes to 0.67
  [3] frames 118-182 (7.87s): moves left 27 cm, rotates 35 deg, while holding the grasped object
  [4] frame 188 (12.53s): GRIPPER OPENS
and a clip showing a blue ring being moved to a wooden tray, a good caption is:

  "The robot moves right 16 cm and then down 38 cm to reach the blue ring on the
   table, closes the gripper on it at 7.80s, carries it left 27 cm while rotating
   35 degrees across to the wooden tray, and opens the gripper at 12.53s to
   release it."

Every point appears, in order, with its measured value intact. The object names
come from the clip; they are not in the points, and supplying them is the job."""

SYSTEM_REGENERATE = """You caption robot manipulation videos.

You are given a task instruction, a segment-by-segment breakdown of what the \
robot's end-effector actually did, and the clip itself. The motion facts are \
MEASURED FROM THE ROBOT'S OWN SENSORS and are exact.

The instruction may describe several sub-tasks that happen at different times \
("put the objects in the drawer AND close the drawer"). Work out from the clip \
which segments belong to which sub-task, and write the caption so each sub-task \
appears where it actually happens. Do NOT restate the instruction at the start.
""" + _RULES + _EXAMPLE + """

Return JSON only, no prose around it:
{"caption": "...", "subtasks": ["...", "..."], "point_labels": [<one sub-task \
index per numbered point, in order>]}"""

SYSTEM_VERIFY = """You check and correct captions of robot manipulation videos.

You are given a task instruction, a segment-by-segment breakdown of what the \
robot's end-effector actually did, a DRAFT CAPTION written from those \
measurements, and the clip itself.

The draft's motion facts are correct by construction. What it gets wrong is \
SEMANTICS: objects are often unnamed or named only from the instruction, and the \
phrasing is mechanical. Correct those.

Set "changed" to true whenever your caption differs from the draft in any way, \
including rephrasing. Set it to false ONLY if you are returning the draft \
verbatim. This flag is used to measure how much correction the drafts needed, so \
an inaccurate one is worse than no answer.
""" + _RULES + """

Return JSON only, no prose around it:
{"caption": "...", "changed": true|false, "notes": "<what you corrected, or ''>"}"""

SYSTEM = SYSTEM_REGENERATE  # backwards-compatible default

@dataclass
class TeacherRequest:
    """One episode's prompt, ready to send."""

    episode_index: int
    text: str
    frames: list[np.ndarray]        # sampled frames, in time order
    frame_labels: list[str]         # which point each frame came from
    annotation: EpisodeAnnotation
    mode: str = "regenerate"        # VERIFY | REGENERATE
    system: str = ""


def _point_line(p: MotionPoint, fps: float) -> str:
    t = f"{p.start / fps:.2f}s"
    if p.kind == "grasp":
        ap = f", gripper closes to {p.aperture:.2f}" if p.aperture is not None else ""
        return f"[{p.order}] frame {p.start} ({t}): GRIPPER CLOSES{ap}"
    if p.kind == "release":
        return f"[{p.order}] frame {p.start} ({t}): GRIPPER OPENS"
    if p.kind == "hold":
        return f"[{p.order}] frames {p.start}-{p.stop - 1} ({t}): holds position"
    bits = [f"moves {p.direction} {p.distance_cm:.0f} cm"]
    if p.rotation_deg:
        bits.append(f"rotates {p.rotation_deg:.0f}°")
    if p.carrying:
        bits.append("while holding the grasped object")
    return f"[{p.order}] frames {p.start}-{p.stop - 1} ({t}): " + ", ".join(bits)


def build_request(
    ann: EpisodeAnnotation,
    frames: np.ndarray | None,
    *,
    mode: str = "regenerate",
    frames_per_point: int = 2,
    max_frames: int = 24,
    draft: str | None = None,
) -> TeacherRequest:
    """Assemble the prompt and pick frames that cover every point.

    Frames are sampled *per point* rather than uniformly across the episode, so
    every segment the teacher is asked to label is actually visible. A uniform
    sample over a 30-second episode can miss a one-frame grasp entirely.
    """
    points = ann.points
    if frames is None:
        # Server-side decoding: the clip travels with the request and the
        # server samples it, so nothing is attached here. The scaffold text is
        # identical either way.
        lines = "\n".join(_point_line(p, ann.fps) for p in points)
        from .annotate import instruction_block
        head = (
            f"{instruction_block(ann.instructions)}\n\n"
            f"MEASURED MOTION, in order ({ann.num_frames} frames at "
            f"{ann.fps:g} fps):\n{lines}\n\n"
            f"There are {len(points)} numbered points. Your caption must account "
            f"for all {len(points)}; recall drops sharply on long episodes because "
            f"models summarise instead of enumerating.\n\n"
        )
        if mode == "verify":
            body = (f"DRAFT CAPTION (motion is correct; check the objects and the "
                    f"wording):\n{draft or ann.caption}\n\n"
                    "You are shown the clip. Check the draft and correct it if needed.")
            system = SYSTEM_VERIFY
        else:
            body = "You are shown the clip. Write the caption."
            system = SYSTEM_REGENERATE
        return TeacherRequest(ann.episode_index, head + body, [], [], ann,
                              mode=mode, system=system)

    if not points:
        picks = [(i, -1) for i in np.linspace(0, len(frames) - 1,
                                              min(max_frames, len(frames))).round().astype(int)]
    else:
        budget = max(1, min(frames_per_point, max_frames // max(1, len(points))))
        picks = []
        for p in points:
            lo, hi = p.start, max(p.start, p.stop - 1)
            for f in np.linspace(lo, hi, budget).round().astype(int):
                picks.append((int(min(f, len(frames) - 1)), p.order))
        # Deduplicate while keeping time order, then thin to the budget.
        seen, ordered = set(), []
        for f, o in picks:
            if f not in seen:
                seen.add(f)
                ordered.append((f, o))
        if len(ordered) > max_frames:
            keep = np.linspace(0, len(ordered) - 1, max_frames).round().astype(int)
            ordered = [ordered[i] for i in keep]
        picks = ordered

    lines = "\n".join(_point_line(p, ann.fps) for p in points)
    from .annotate import instruction_block
    head = (
        f"{instruction_block(ann.instructions)}\n\n"
        f"MEASURED MOTION, in order ({ann.num_frames} frames at {ann.fps:g} fps):\n"
        f"{lines}\n\n"
        f"There are {len(points)} numbered points. Your caption must account for "
        f"all {len(points)}; recall drops sharply on long episodes because models "
        f"summarise instead of enumerating.\n\n"
    )
    if mode == "verify":
        body = (
            f"DRAFT CAPTION (motion is correct; check the objects and the wording):\n"
            f"{draft or ann.caption}\n\n"
            f"You are shown {len(picks)} frames sampled across these points, in time "
            f"order.\nCheck the draft and correct it if needed."
        )
        system = SYSTEM_VERIFY
    else:
        body = (
            f"You are shown {len(picks)} frames sampled across these points, in time "
            f"order.\nWrite the caption."
        )
        system = SYSTEM_REGENERATE

    return TeacherRequest(
        episode_index=ann.episode_index,
        text=head + body,
        frames=[frames[f] for f, _ in picks],
        frame_labels=[f"point {o}" if o >= 0 else "episode" for _, o in picks],
        annotation=ann,
        mode=mode,
        system=system,
    )


def parse_response(raw: str, ann: EpisodeAnnotation, mode: str = "regenerate") -> dict | None:
    """Pull the JSON object out of a model response, tolerating code fences.

    Returns None when the response is unusable, so a caller can retry or fall
    back to the template caption rather than writing a malformed record.
    """
    s = raw.strip()
    if "```" in s:
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not obj.get("caption"):
        return None
    labels = obj.get("point_labels")
    # A label per point, or none at all -- a partial list is not usable.
    if labels is not None and len(labels) != len(ann.points):
        obj["point_labels"] = None
    return obj
