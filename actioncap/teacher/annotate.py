"""Slot-filling teacher: label each point, then assemble the caption ourselves.

Asking the model to write the whole caption from a scaffold of measured points
lets it drop points, and omission grows with episode length. Free generation
lets a model summarise and nothing structurally prevents that.

Here the model never writes the caption. It returns one label per numbered
point: what object that point acts on, and which sub-task of the instruction it
serves. We assemble the sentence from the points plus those labels.

What that buys, by construction rather than by instruction:

- **Recall is 1.0.** Every point is in the output because we put it there.
- **Precision is 1.0.** No action can be invented; the model emits no actions.
- **The measurements are exact.** They never pass through the model at all.
- **A malformed answer degrades, it does not corrupt.** A missing or unusable
  label leaves that point unnamed -- which is the template caption we already
  had -- instead of producing a fluent, wrong sentence.

The model is left doing only what the action log genuinely cannot: naming the
object in view, and deciding which stretch of motion belongs to which sub-task.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..data.compose import MotionPoint, compose

SYSTEM_ANNOTATE = """You label robot manipulation clips.

You are given a task instruction, a numbered list of what the robot's \
end-effector did (measured from its own sensors, already exact), and the clip.

You do NOT write a caption. For each numbered point you return two things:

  "target"  - the object that point acts on, as you can see it in the clip.
              For a grasp, what is picked up. For a release, WHERE it is put,
              written as a phrase that reads correctly after "put it" -- "in the
              wooden tray", "on the counter" -- not a bare noun.
              For a movement, what it is moving toward or carrying, if that is
              visible. null if you genuinely cannot tell.
  "subtask" - the index of the sub-task that point belongs to, where the
              sub-tasks are the separate things the instruction asks for. An
              instruction like "put the objects in the drawer and close the
              drawer" has two; most have one.

Rules:
- Return exactly one entry per numbered point, in order, with its index.
- Name what you SEE. Prefer a specific visible object over the instruction's
  wording; fall back to the instruction only when the view is unclear; never
  invent a name.
- Keep each target to a short noun phrase. No verbs, no measurements, no timing
  -- those are already known and are not your job.
- Sub-task indices start at 0 and must not go backwards as the points progress.

Return JSON only, no prose around it. Emit it MINIFIED -- one line, no
indentation, no spaces after ':' or ','.

The top-level value is an OBJECT carrying both keys. Never return a bare array.
{"subtasks":["<short description>",...],"points":[{"index":0,"target":"the blue ring","subtask":0},...]}"""


@dataclass
class PointLabel:
    index: int
    target: str | None = None
    subtask: int = 0


def instruction_block(instructions: list[str]) -> str:
    """Every distinct wording of the task, labelled as paraphrases.

    DROID ships three annotations per episode and they are PARAPHRASES of one
    task, not three sub-tasks. Listed as plain bullets the model reads them as a
    sequence and invents structure, so the heading says what they are. They are
    kept rather than reduced to one because they are the richest source of
    object vocabulary available, and naming objects is the whole reason a model
    is in this loop. Exact repeats are dropped, since a duplicate is how the
    same task ends up opening two consecutive sentences.
    """
    seen: set[str] = set()
    uniq = []
    for t in instructions or []:
        key = (t or "").strip().lower().rstrip(".")
        if key and key not in seen:
            seen.add(key)
            uniq.append(t.strip())
    if not uniq:
        return ""
    body = "\n".join(f"  - {t}" for t in uniq)
    return (f"TASK -- {len(uniq)} wording(s) of the SAME task. These are\n"
            f"paraphrases of one instruction, NOT separate steps. Any sub-tasks\n"
            f"are inside each wording:\n{body}")


def build_annotate_prompt(points: list[MotionPoint], instructions: list[str],
                          num_frames: int, fps: float) -> str:
    from .prompt import _point_line

    lines = "\n".join(_point_line(p, fps) for p in points)
    return (
        f"{instruction_block(instructions)}\n\n"
        f"MEASURED MOTION, in order ({num_frames} frames at {fps:g} fps):\n"
        f"{lines}\n\n"
        f"Return exactly {len(points)} entries, one per numbered point."
    )


def parse_labels(raw: str, n_points: int) -> tuple[list[PointLabel], list[str]] | None:
    """Read the label array. Returns None only if nothing usable came back.

    A short, long or partly malformed list is repaired rather than rejected:
    every point we cannot label simply stays unlabelled, which falls back to the
    template caption for that clause instead of discarding the whole episode.
    """
    s = raw.strip()
    if "```" in s:
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    s = s.strip()

    # The model sometimes drops the {"subtasks":..., "points":...} envelope and
    # returns the point array on its own -- a complete, correct answer missing
    # only its wrapper. Accept it rather than discarding the episode; it simply
    # carries no sub-task split. Dispatch on the first delimiter, because
    # find("{") on a bare array lands on the first *entry*, not the envelope,
    # and slicing to the last "}" then yields unparseable JSON.
    if s.startswith("["):
        a, b = s.find("["), s.rfind("]")
        if a < 0 or b <= a:
            return None
        try:
            arr = json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            return None
        # A list of anything else -- "[1,2,3]" -- is not a dropped envelope,
        # it is junk, and blank labels for every point would quietly pass off
        # the template caption as the teacher's work.
        if not isinstance(arr, list) or not any(
                isinstance(e, dict) and "index" in e for e in arr):
            return None
        obj: dict = {"subtasks": [], "points": arr}
    else:
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            return None
        try:
            obj = json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None

    subtasks = [str(x) for x in (obj.get("subtasks") or []) if x]
    labels = [PointLabel(i) for i in range(n_points)]
    entries = obj.get("points")
    if not isinstance(entries, list):
        return None
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            idx = int(e.get("index"))
        except (TypeError, ValueError):
            continue
        if not 0 <= idx < n_points:
            continue
        target = e.get("target")
        if isinstance(target, str):
            target = target.strip() or None
            # Guard against the model smuggling measurements back in: those are
            # already exact and a re-estimate would contradict them.
            if target and any(u in target.lower() for u in (" cm", "°", " deg", "frame ")):
                target = None
        else:
            target = None
        try:
            sub = max(0, int(e.get("subtask", 0)))
        except (TypeError, ValueError):
            sub = 0
        labels[idx] = PointLabel(idx, target, sub)

    # Sub-task indices must not go backwards through the episode; a model that
    # shuffles them is clamped rather than trusted.
    running = 0
    for lab in labels:
        running = max(running, lab.subtask)
        lab.subtask = running
    return labels, subtasks


def apply_labels(points: list[MotionPoint], labels: list[PointLabel]) -> list[MotionPoint]:
    """Attach targets to the points, marking their provenance as the teacher."""
    out: list[MotionPoint] = []
    for p, lab in zip(points, labels):
        q = MotionPoint(**p.to_dict())
        if lab.target:
            q.target = lab.target
            q.target_source = "teacher"
        out.append(q)
    return out


def _lead_for(subtask: str) -> str:
    """Turn a sub-task description into a clause that can open a sentence."""
    t = subtask.strip().rstrip(".")
    if not t:
        return ""
    return "To " + t[0].lower() + t[1:] + ", the robot "


def assemble(points: list[MotionPoint], labels: list[PointLabel], *,
             subtasks: list[str] | None = None,
             instruction: str | None = None, metric: bool = True) -> str:
    """Build the caption from the points and the model's labels.

    Composition runs through the same code the template path uses, so it
    inherits every guarantee: all points present, in order, with exact values.

    When the model split the episode into several sub-tasks, each group of
    points becomes its own sentence introduced by its sub-task -- which is the
    whole reason the labels exist. "Put the objects in the drawer AND close the
    drawer" then reads as two things happening at the times they happen, rather
    than as one instruction restated before motion that does not match it.
    """
    labelled = apply_labels(points, labels)
    subtasks = subtasks or []

    groups: list[tuple[int, list[MotionPoint]]] = []
    for p, lab in zip(labelled, labels):
        if groups and groups[-1][0] == lab.subtask:
            groups[-1][1].append(p)
        else:
            groups.append((lab.subtask, [p]))

    # One group, or no usable sub-task text: fall back to the plain narrative.
    if len(groups) < 2 or not subtasks:
        return compose(labelled, metric=metric, instruction=instruction)

    sentences: list[str] = []
    for i, (sub_idx, group) in enumerate(groups):
        body = compose(group, metric=metric, instruction=None)
        lead = _lead_for(subtasks[sub_idx]) if sub_idx < len(subtasks) else ""
        if not lead:
            sentences.append(body)
            continue
        body = body[0].lower() + body[1:]
        prefix = lead if i == 0 else "Then " + lead[0].lower() + lead[1:]
        sentences.append(prefix + body)
    return " ".join(sentences)
