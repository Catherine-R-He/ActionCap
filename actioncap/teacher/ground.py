"""Grounding labels: which object, which part of it, how it is held, and where
the motion goes.

This extends `annotate.py`, which asks for a single `target` noun phrase per
motion fact. A single phrase cannot say *which part* of an object the gripper
goes to, or *where* a carry ends, and those are exactly the parts of a
description that survive a change of camera, embodiment or scene.

Differences from `annotate.py`.

**Frames are anchored to points, not sampled uniformly.** Evenly spaced frames
leave the model to guess which frame goes with which fact. Here every point contributes the frame at its
own start, and a grasp or release contributes the frame at the instant the
fingers move, which is the one frame where what is being touched is unambiguous.
The prompt then says, in order, what each image is.

**Labels are structured rather than a single phrase.** `object` is what the fact
acts on, `part` is where on that object, `grip` is how the fingers meet it,
`relation` is how the motion stands to it, and `destination` is where a carry
ends. A composer can then write "lowers to the near rim of the plate and closes
around it" without any left or right in it.

**The scaffold states the directions that survive a camera move.** A base-frame
"right 48 cm" beside a picture of the arm going left would mislead the model,
but removing direction entirely loses too much. Up and down are shared by every upright camera, how far the movement runs
in the horizontal plane is a magnitude and not a heading, height above the
working surface is visible, and so is how close the movement stops to the next
contact. All four are stated. Only the base-frame heading is withheld.

Measurements are never asked for. Distance, rotation and timing are already
exact from the log, and a model that re-estimates them can only disagree.

**Names come from the scene catalogue where one exists.** An annotator that
invents a name per episode writes "the marker" where the catalogue says "the
yellow marker", and "the knob" where it says "the handle". A judge reading a
caption in one vocabulary while choosing between options in the other then
scores a correct caption as an omission. Passing the catalogue into the prompt
removes the disagreement at the source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..data.compose import MotionPoint
from ..data.invariant import Channels

#: Closed set, so the composer can render each one and a wrong word is caught at
#: parse time rather than surfacing as odd prose.
RELATIONS = ("toward", "onto", "into", "over", "under", "along", "away_from", "at")

SYSTEM_GROUND = """You label robot manipulation clips.

You are given a task instruction, a numbered list of what the robot's \
end-effector did (measured from its own sensors, already exact), and one image \
per numbered point taken at the moment that point begins. Grasps and releases \
are shown from the wrist camera, close up on what is being touched; everything \
else is the exterior view of the scene.

You do NOT write a caption and you do NOT estimate distances, angles or times. \
Those are measured. Your job is WHERE the motion goes, WHAT it acts on, and HOW \
the gripper meets it.

For each numbered point return:

  "object"      - the thing this point acts on or moves toward, as a short noun
                  phrase you can see. For a grasp this is WHAT IS PICKED UP, not
                  what it is picked up from: lifting a lid off a pot, the object
                  is "the lid" and the pot is not mentioned here.
                  IF A CATALOGUE OF THIS CLIP IS GIVEN, copy the name from it
                  exactly rather than inventing your own. "The marker" and "the
                  yellow marker" are the same thing described twice, and two
                  names for one object cannot be reconciled later.
                  EVERY MOVEMENT NEEDS ONE. A movement is only described once it
                  says what it is heading for, so "moves 16 cm" is not an answer
                  and neither is null. A movement that runs into a grasp is
                  heading for whatever that grasp closes on, even when the
                  object is still far away or partly out of frame. A movement
                  that backs off after a release is heading away from whatever
                  was released. Use null only when the episode genuinely shows
                  no object at all.
  "part"        - a region OF that same object, where the gripper goes or
                  touches. It must be part of "object", never a different thing.
                  If the catalogue lists parts for this object, choose from that
                  list. A pot lid has one gripping region and calling it a knob
                  in one place and a handle in another is the same disagreement
                  as above, one level down.
                  Prefer a part the object really has: "the handle", "the rim",
                  "the knob", "the spout", "the lid". MANY THINGS HAVE NO SUCH
                  PART. A rag, a cloth, a sponge, a sheet of paper, a bag of
                  flour: there is no handle to name, and answering "the top
                  surface" every time says nothing about where on it the fingers
                  closed. For those, give the region GEOMETRICALLY, as a person
                  pointing at the thing would: "the near corner", "the middle",
                  "the far edge", "the fold along one side". Look at the wrist
                  close-up and say which bit of the object is between the
                  fingers.
                  This is the most useful field, because it says where to act.
                  The wrist images are close-ups taken at the instant of
                  contact precisely so you can answer this. null only when the
                  object is too small to have parts, or the view really does not
                  show which part.
  "grip"        - GRASP AND RELEASE POINTS ONLY. How the fingers meet the
                  object, read off the wrist close-up, as a phrase that reads
                  after "the gripper closes". Say where the fingers ARE relative
                  to the object: which side of it they are on, whether they go
                  around it, inside it, under it, or pinch it, and what they
                  have hold of. Describe THIS close-up. Do not reuse a phrase
                  because it fitted a different clip, and do not fall back on
                  one wording for every grasp.
                  "Ending at the surface" is not an answer: a gripper can be at
                  the table and still miss, and what matters is whether the
                  fingers are placed to hold the object. null if the close-up
                  really does not show the fingers.
  "relation"    - how this point stands to the object, one of:
                  toward, onto, into, over, under, along, away_from, at.
                  A movement that closes on something is "toward". A grasp is
                  "at". A release is "onto" or "into" depending on where it
                  lands. A retreat is "away_from".
  "destination" - only for a carry or a release: where the object ends up, as a
                  phrase that reads after "put it" -- "on the counter", "in the
                  wooden tray". null otherwise.
  "near"        - only for a carry or a release: WHERE THAT IS, relative to
                  something else in the scene that is not being moved. "just
                  left of the black pot", "behind the blue mug", "between the
                  two plates", "at the near edge of the tray". A destination on
                  its own says which container; this says whereabouts. Pick a
                  landmark from the catalogue that stays put, never the object
                  in the gripper, and say the relation as someone looking at
                  this view would. null when nothing else is close enough to be
                  a useful landmark.
  "step"        - index into "steps", the phase this point belongs to. Phases
                  are the stages of the clip, one per grasp-to-release cycle:
                  a clip that picks one object up and puts it down has one
                  phase, a clip that does that twice has two, and a clip that
                  puts something away and then closes a drawer has two.

Write "steps" FIRST, then label the points against it.

Rules:
- "steps" always has at least one entry. Each is a short phrase for what that
  phase achieves, in your own words, not a copy of the instruction.
- "steps" is in the order the phases HAPPEN. If the clip picks something up and
  then puts it down, "pick it up" is entry 0 and "put it down" is entry 1, never
  the other way round. The caption is assembled in this order, so a reversed
  list describes the clip backwards.
- Use every entry you write. If you write two phases, some point must belong to
  each of them.
- Exactly one entry per numbered point, in order, with its index.
- Name what you SEE. Prefer a specific visible object over the instruction's
  wording, fall back to the instruction only when the view is unclear, and never
  invent a name.
- No verbs, no measurements, no timing in any field.
- Step indices start at 0 and must not go backwards as the points progress.
- "steps" is never empty. One entry is right for most clips.

Return JSON only, no prose around it. Emit it MINIFIED -- one line, no
indentation, no spaces after ':' or ','.

The top-level value is an OBJECT carrying both keys. Never return a bare array.
{"steps":["lift the plate off the rack","set it down on the counter"],\
"points":[{"index":0,"object":"the white plate","part":"the near rim",\
"grip":null,"relation":"toward","destination":null,"near":null,"step":0},...]}"""


@dataclass
class GroundLabel:
    """Grounding for one motion fact."""

    index: int
    object: str | None = None
    part: str | None = None
    grip: str | None = None
    relation: str | None = None
    destination: str | None = None
    #: Where the destination is, relative to something that stays put. RoboFine
    #: asks this often, and "in the orange box" alone never says where the box
    #: is.
    near: str | None = None
    step: int = 0


def frame_plan(points: list[MotionPoint],
               num_frames: int) -> list[tuple[int, str, str]]:
    """One (frame index, camera, caption) per point, in point order.

    A grasp or release is shown from the WRIST camera at the frame the fingers
    move. That is the only view in which what is being touched, and which part
    of it, is unambiguous, and "which part" is the field this prompt exists to
    get. A movement is shown from the exterior camera at its start, where the
    thing it is heading for is still in frame.
    """
    plan: list[tuple[int, str, str]] = []
    last = max(0, num_frames - 1)
    for p in points:
        f = min(max(int(p.start), 0), last)
        if p.kind == "grasp":
            plan.append((f, "wrist", "close up on the gripper as it closes"))
        elif p.kind == "release":
            plan.append((f, "wrist", "close up on the gripper as it opens"))
        elif p.kind == "hold":
            plan.append((f, "exterior_1", "the scene while the arm holds still"))
        else:
            plan.append((f, "exterior_1", "the scene at the start of a movement"))
    return plan


def _scaffold_line(p: MotionPoint, ch: Channels | None, fps: float) -> str:
    """One measured fact, with the base-frame heading removed but not direction.

    The scaffold in annotate.py says "moves right 48 cm". Right is measured in
    the robot's base frame, so on a camera placed on the other side of the table
    the image shows the arm going left, and handing the model a word that
    contradicts the picture is a good way to get a worse label.

    What stays is everything a viewer of any upright camera can check: how far
    it went, whether it rose or fell, how much of the travel was across rather
    than up, how high it was above the working surface at each end, and how
    close it stopped to the next contact. Rotation, contact and carrying state
    are frame-free too, so those stay as they were.
    """
    t = f"{p.start / fps:.2f}s"
    if p.kind == "grasp":
        ap = f", closing to {p.aperture:.2f}" if p.aperture is not None else ""
        return f"[{p.order}] frame {p.start} ({t}): GRIPPER CLOSES{ap}"
    if p.kind == "release":
        return f"[{p.order}] frame {p.start} ({t}): GRIPPER OPENS"
    if p.kind == "hold":
        return f"[{p.order}] frames {p.start}-{p.stop - 1} ({t}): holds position"

    bits = [f"travels {p.distance_cm:.0f} cm"]
    if ch is not None:
        if ch.rise_cm is not None and abs(ch.rise_cm) >= 1.0:
            way = "rising" if ch.rise_cm > 0 else "descending"
            bits.append(f"{way} {abs(ch.rise_cm):.0f} cm")
        if ch.horiz_cm is not None and ch.horiz_cm >= 1.0:
            bits.append(f"{ch.horiz_cm:.0f} cm of it across")
        if ch.clear_start_cm is not None and ch.clear_end_cm is not None:
            bits.append(f"from {ch.clear_start_cm:.0f} cm to "
                        f"{ch.clear_end_cm:.0f} cm above the working surface")
        if ch.range_end_cm is not None:
            bits.append(f"stopping {ch.range_end_cm:.0f} cm from the next contact")
    if p.rotation_deg:
        bits.append(f"rotates {p.rotation_deg:.0f}°")
    if p.carrying:
        bits.append("while holding the grasped object")
    return f"[{p.order}] frames {p.start}-{p.stop - 1} ({t}): " + ", ".join(bits)


def build_ground_prompt(points: list[MotionPoint],
                        channels: list[Channels] | None,
                        instructions: list[str],
                        num_frames: int, fps: float,
                        catalogue: dict | None = None) -> str:
    """The user turn, numbering points by their POSITION in `points`.

    Long episodes are subsampled before they reach here, so `p.order` is not
    contiguous and is not what the model should be answering with. `parse_ground`
    reads `index` as a position in this same list, so the two have to agree.
    Numbering by `p.order` instead would silently drop every label whose order
    ran past the truncated length, which is the tail of exactly the long
    episodes where grounding matters most.
    """
    from .annotate import instruction_block

    plan = frame_plan(points, num_frames)
    chans = list(channels or [None] * len(points))
    chans += [None] * (len(points) - len(chans))
    imgs = "\n".join(
        f"  image {i + 1} -> point {i}, {what}, at {f / max(fps, 1e-6):.1f}s"
        for i, (f, _cam, what) in enumerate(plan))
    lines = "\n".join(
        _scaffold_line(_renumber(p, i), c, fps)
        for i, (p, c) in enumerate(zip(points, chans)))
    cat = ""
    if catalogue and catalogue.get("objects"):
        parts = "\n".join(f"    {o}: {', '.join(ps)}"
                           for o, ps in (catalogue.get("parts") or {}).items() if ps)
        cat = ("CATALOGUE of this clip. Use these names exactly.\n"
               f"  objects: {', '.join(catalogue['objects'])}\n"
               f"  parts:\n{parts or '    none listed'}\n"
               f"  places: {', '.join(catalogue.get('places') or [])}\n\n")
    return (
        f"{instruction_block(instructions)}\n\n"
        f"{cat}"
        f"IMAGES, in the order given ({len(plan)} of them):\n{imgs}\n\n"
        f"MEASURED MOTION, in order ({num_frames} frames at {fps:g} fps):\n"
        f"{lines}\n\n"
        f"Return exactly {len(points)} entries, one per numbered point."
    )


def _renumber(p: MotionPoint, i: int) -> MotionPoint:
    """`p` with `order` set to its position, for display only."""
    if p.order == i:
        return p
    q = MotionPoint(**p.to_dict())
    q.order = i
    return q


def _clean(v, *, allow: tuple[str, ...] | None = None) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.strip()
    if not s or s.lower() in ("null", "none", "unclear", "n/a"):
        return None
    if allow is not None:
        s = s.lower().replace(" ", "_")
        return s if s in allow else None
    # The measurements are already exact; a re-estimate can only contradict them.
    if any(u in s.lower() for u in (" cm", "°", " deg", "frame ", " sec")):
        return None
    return s


def parse_ground(raw: str, n_points: int) -> tuple[list[GroundLabel], list[str]] | None:
    """Read the label object. Returns None only if nothing usable came back.

    `index` is read as a position in the point list that was sent, which is what
    `build_ground_prompt` numbers. Partial output is repaired rather than
    rejected, exactly as in annotate.py: a point we cannot label stays
    unlabelled and falls back to the template clause, which is better than
    discarding a whole episode over one bad entry.
    """
    s = raw.strip()
    if "```" in s:
        s = s.split("```")[1]
        s = s[4:] if s.lower().startswith("json") else s
    s = s.strip()
    if s.startswith("["):
        a, b = s.find("["), s.rfind("]")
        if a < 0 or b <= a:
            return None
        try:
            arr = json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(arr, list) or not any(
                isinstance(e, dict) and "index" in e for e in arr):
            return None
        obj: dict = {"steps": [], "points": arr}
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

    steps = [str(x) for x in (obj.get("steps") or []) if x]
    entries = obj.get("points")
    if not isinstance(entries, list):
        return None

    labels = [GroundLabel(i) for i in range(n_points)]
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            idx = int(e.get("index"))
        except (TypeError, ValueError):
            continue
        if not 0 <= idx < n_points:
            continue
        try:
            step = max(0, int(e.get("step", 0)))
        except (TypeError, ValueError):
            step = 0
        labels[idx] = GroundLabel(
            idx,
            object=_clean(e.get("object")),
            part=_clean(e.get("part")),
            grip=_clean(e.get("grip")),
            relation=_clean(e.get("relation"), allow=RELATIONS),
            destination=_clean(e.get("destination")),
            near=_clean(e.get("near")),
            step=step,
        )

    running = 0
    for lab in labels:
        running = max(running, lab.step)
        lab.step = running
    return labels, steps
