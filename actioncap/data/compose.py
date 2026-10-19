"""Composing fine motion segments into one caption, plus its scorable points.

The segmenter's output is not a set of captions -- it is the set of *clauses* of
a single caption. "down 13 cm" followed by "down 18 cm" is one motion described
twice; chained and merged it becomes "moves down 31 cm", and "right then down"
carries the path shape that a single coarse label would lose.

Every episode yields two artefacts that stay in lockstep:

- a **caption**: one sentence chaining the clauses in order;
- a **point list**: one scorable atomic fact per clause, in order.

The point list is what makes evaluation possible. A generated caption is scored
by how many ground-truth points it states, whether it invents any that are not
there, and whether it gets their order right -- all against numbers read off the
robot, so it is automatic and needs no human review. This is the same shape as
RoboFine-Bench's human-annotated atomic facts, derived from the action log
instead of from annotators.

Numbers are always kept in the point list. `metric=False` only changes the
caption's surface text, so a qualitative model can still be scored against exact
centimetres by checking its bin contains the true value.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .instruction import best_targets
from .motion import describe_window, episode_gripper_events, gripper_threshold

#: Below this a clause is noise, not a described motion.
MIN_CLAUSE_CM = 5.0
#: Below this we do not even claim a direction.
MIN_DIRECTION_CM = 3.0
#: Rotation worth mentioning at all, and the "sharply" cutoff.
MIN_MENTION_DEG = 25.0
SHARP_DEG = 60.0

# Magnitudes in the qualitative rendering are said against something in the
# picture, not as a vague amount. "A short way" is unfalsifiable: a viewer cannot
# check it and a question about it cannot be answered. The gripper is in every
# frame of every camera and the Franka's jaws open to 8 cm, so it is the one
# ruler a viewer always has. The forearm and the arm's reach carry the top two
# bins, where the workspace diagonal is a median 55 cm.
#
# Edges are the quartiles of measured movement distances. Captions written
# with the legacy wording below fall in the same bins.
_DIST_BINS = ((10.0, "about a gripper's width"),
              (20.0, "about two gripper widths"),
              (35.0, "about a forearm's length"))
#: The legacy distance wording, kept so captions that use it still parse and
#: models trained on it can still be scored.
LEGACY_DISTANCE_WORDS = {"a little": (0.0, 8.0), "a short way": (8.0, 20.0),
                         "a fair way": (20.0, 35.0), "a long way": (35.0, 1e9)}


def distance_word(cm: float) -> str:
    for edge, word in _DIST_BINS:
        if cm < edge:
            return word
    return "most of the arm's reach"


def rotation_word(deg: float) -> str:
    return "turning sharply" if deg >= SHARP_DEG else "turning"


@dataclass
class MotionPoint:
    """One atomic, independently scorable fact about the episode.

    `order` is its position in the sequence, so a caption can be scored on
    ordering as well as on content.
    """

    order: int
    kind: str  # "move" | "grasp" | "release" | "hold"
    start: int
    stop: int
    time_s: float
    direction: str | None = None
    distance_cm: float | None = None
    rotation_deg: float | None = None
    carrying: bool = False
    aperture: float | None = None      # gripper reading, grasp points only
    #: Object being acted on -- "the blue ring from the table" on a grasp,
    #: "in the wooden tray" on a release. The action log cannot supply identity;
    #: this comes from the task instruction where it parses, and is otherwise
    #: left None for the teacher VLM, which can read the object off the wrist
    #: camera at `start` where it sits centred by construction.
    target: str | None = None
    #: "instruction" | "teacher" | None -- an instruction states intent, a
    #: teacher states an observation. Downstream consumers should be able to
    #: tell them apart.
    target_source: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EpisodeAnnotation:
    """Everything the pipeline knows about one episode, ready to score against."""

    episode_index: int
    num_frames: int
    fps: float
    instructions: list[str]
    caption: str
    caption_qualitative: str
    points: list[MotionPoint] = field(default_factory=list)
    usable: bool = True
    reason: str | None = None
    #: False when the gripper column never actuates. The end-effector motion is
    #: still valid and still captioned -- only grasp/release points are missing.
    #: Filter on this, not on `usable`, when a run needs grasp supervision.
    gripper_available: bool = True

    @property
    def instruction(self) -> str | None:
        return self.instructions[0] if self.instructions else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["points"] = [p.to_dict() for p in self.points]
        return d


# --------------------------------------------------------------------------- #


@dataclass
class _Clause:
    start: int
    stop: int
    direction: str | None
    distance_m: float
    rotation_rad: float
    events: list[tuple[str, int]]   # (kind, exact frame of the crossing)
    aperture: float | None = None


def build_clauses(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    segments: list[tuple[int, int]],
    fps: float,
) -> list[_Clause]:
    """Turn raw segments into merged, de-noised clauses.

    Gripper events are detected once for the whole episode and then assigned to
    the segment containing them -- see `episode_gripper_events` for why doing it
    per segment silently loses them.
    """
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    events = episode_gripper_events(gripper, fps)

    raw: list[_Clause] = []
    for a, b in segments:
        d = describe_window(ee_pose[a:b], gripper[a:b], fps, start=a)
        mine = [(e.kind, e.frame) for e in events if a <= e.frame < b]
        ap = None
        closes = [f for k, f in mine if k == "closes"]
        if closes:
            # Sample aperture a beat AFTER the crossing, not at the segment
            # start -- the jaws are still open there and it reads 0.00.
            settle = min(len(gripper) - 1, closes[0] + 8)
            ap = float(gripper[settle])
        raw.append(_Clause(a, b, d.direction, d.distance_m, d.rotation_rad, mine, ap))

    # Fold sub-threshold motions into their predecessor; they add noise clauses
    # like "moves right 3 cm" that describe nothing.
    folded: list[_Clause] = []
    for c in raw:
        if folded and not c.events and c.distance_m * 100 < MIN_CLAUSE_CM:
            folded[-1].stop = c.stop
            continue
        folded.append(c)

    # Merge consecutive same-direction, event-free clauses: this is what turns
    # "down 13 cm, down 18 cm" into "down 31 cm".
    merged: list[_Clause] = []
    for c in folded:
        p = merged[-1] if merged else None
        if (p and not p.events and not c.events
                and c.direction is not None and p.direction == c.direction):
            p.stop = c.stop
            continue
        merged.append(_Clause(c.start, c.stop, c.direction, c.distance_m,
                              c.rotation_rad, list(c.events), c.aperture))

    # Recompute geometry over each final span rather than summing the parts.
    # Segments are half-open, so summing per-segment displacements silently
    # drops the step across every boundary -- a systematic underestimate that
    # grows with how finely the episode was cut.
    for c in merged:
        d = describe_window(ee_pose[c.start:c.stop], gripper[c.start:c.stop],
                            fps, start=c.start)
        c.direction, c.distance_m, c.rotation_rad = (
            d.direction, d.distance_m, d.rotation_rad
        )
    return merged


def apply_instruction_targets(points: list[MotionPoint],
                              instructions: list[str]) -> list[MotionPoint]:
    """Name the grasp target and release destination from the instruction.

    Only applied when the episode has exactly one grasp and one release. With
    several cycles ("remove the two t-shirts and two towels") there is no way to
    say which grasp took which item, so those are left for the teacher rather
    than guessed.
    """
    grasps = [p for p in points if p.kind == "grasp"]
    releases = [p for p in points if p.kind == "release"]
    if len(grasps) != 1 or len(releases) > 1:
        return points
    t = best_targets(instructions)
    if t.pick:
        grasps[0].target, grasps[0].target_source = t.pick, "instruction"
    if releases and t.place_phrase:
        releases[0].target, releases[0].target_source = t.place_phrase, "instruction"
    return points


def clause_points(clauses: list[_Clause], fps: float) -> list[MotionPoint]:
    """One scorable point per clause, in order."""
    pts: list[MotionPoint] = []
    carrying = False
    for c in clauses:
        for kind, frame in c.events:
            # An event is instantaneous: report the crossing frame, not the
            # enclosing segment, so timing can be scored to the frame.
            pts.append(MotionPoint(
                order=len(pts),
                kind="grasp" if kind == "closes" else "release",
                start=frame, stop=frame + 1, time_s=frame / fps,
                carrying=(kind == "closes"),
                aperture=c.aperture if kind == "closes" else None,
            ))
            carrying = kind == "closes"
        cm = c.distance_m * 100
        if c.direction and cm >= MIN_DIRECTION_CM:
            deg = float(np.rad2deg(c.rotation_rad))
            # Motion in a clause that also contains events happens after them,
            # so a carry must not report a start earlier than its own grasp.
            m_start = max(c.start, max((f for _, f in c.events), default=c.start))
            pts.append(MotionPoint(
                order=len(pts), kind="move", start=m_start, stop=c.stop,
                time_s=m_start / fps, direction=c.direction,
                distance_cm=round(cm, 1),
                rotation_deg=round(deg, 1) if deg >= MIN_MENTION_DEG else None,
                carrying=carrying,
            ))
        elif not c.events:
            pts.append(MotionPoint(order=len(pts), kind="hold", start=c.start,
                                   stop=c.stop, time_s=c.start / fps,
                                   carrying=carrying))
    return pts


#: A destination that already opens with one of these reads correctly after
#: "put it"; a bare noun phrase does not, and the teacher returns bare noun
#: phrases because that is what it is asked for.
_PREPOSITIONS = ("in", "into", "on", "onto", "at", "to", "under", "over",
                 "inside", "next", "beside", "near", "against", "behind",
                 "above", "below", "through", "around")


def _with_preposition(target: str, default: str = "in") -> str:
    first = target.strip().split(" ", 1)[0].lower().rstrip(",")
    return target if first in _PREPOSITIONS else f"{default} {target}"


def _phrase(p: MotionPoint, metric: bool) -> str:
    if p.kind == "grasp":
        return (f"closes the gripper to pick up {p.target}" if p.target
                else "closes the gripper")
    if p.kind == "release":
        return (f"opens the gripper to put it {_with_preposition(p.target)}"
                if p.target else "opens the gripper")
    if p.kind == "hold":
        return "holds"
    verb = "carries it" if p.carrying else "moves"
    amount = (f"{p.distance_cm:.0f} cm" if metric
              else distance_word(p.distance_cm or 0.0))
    s = f"{verb} {p.direction} {amount}"
    if p.rotation_deg:
        s += (f" while rotating {p.rotation_deg:.0f}°" if metric
              else f" while {rotation_word(p.rotation_deg)}")
    # A teacher may name what a plain movement is heading for; the action log
    # cannot know that, so it only ever appears when a model supplied it.
    if p.target and p.target_source == "teacher":
        s += f" toward {p.target}" if not p.carrying else f" to {p.target}"
    return s


def _lead(instruction: str | None) -> str:
    """The task, as the caption's opening sentence."""
    if not instruction or not instruction.strip():
        return ""
    t = instruction.strip().rstrip(".")
    return t[0].upper() + t[1:] + ". "


#: Eliding costs real content -- a truncated caption loses roughly half its
#: points and the evaluation scores it accordingly. At 40 the median caption is
#: unchanged (276 chars) and only 0.2% of episodes elide, against 9.9% at 10.
DEFAULT_MAX_CLAUSES = 40


def compose(points: list[MotionPoint], *, metric: bool = True,
            max_clauses: int = DEFAULT_MAX_CLAUSES,
            instruction: str | None = None) -> str:
    """Chain points into one sentence, led by the task when one is known.

    The instruction is stated for every episode, not only where the parser could
    pull a target out of it: it is present for 100% of DROID episodes, it is the
    only source of object identity in the record, and a caption that omits it
    throws away grounding that costs nothing.
    """
    parts = [_phrase(p, metric) for p in points]
    parts = [p for i, p in enumerate(parts)
             if not (p == "holds" and i and parts[i - 1] == "holds")]
    if not parts:
        return _lead(instruction) + "No significant motion."
    # Elide only when it saves more than it costs; a "[1 further moves]" stub is
    # longer than the clause it replaces.
    if len(parts) > max_clauses + 2:
        k = max_clauses // 2
        parts = parts[:k] + [f"[{len(parts) - 2 * k} further moves]"] + parts[-k:]
    s = parts[0] if len(parts) == 1 else ", then ".join(parts[:-1]) + ", and finally " + parts[-1]
    return _lead(instruction) + s[0].upper() + s[1:] + "."


def segment_span(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    start: int = 0,
    stop: int | None = None,
    min_segment: int = 6,
) -> list[tuple[int, int]]:
    """Cut points within [start, stop), returned in ABSOLUTE frame coordinates."""
    from .windows import find_cut_points

    stop = int(gripper.shape[0]) if stop is None else stop
    cuts = find_cut_points(ee_pose[start:stop], gripper[start:stop], fps)
    bounds = [start] + [start + c for c in cuts] + [stop]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= min_segment]


def annotate(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    episode_index: int,
    instructions: list[str],
    start: int = 0,
    stop: int | None = None,
) -> EpisodeAnnotation:
    """Segment and annotate a span, defaulting to the whole episode.

    Pass the FULL episode arrays even when annotating a sub-span: the gripper
    threshold is calibrated on the episode's whole range, and a span that
    happens to sit entirely inside a grasp would otherwise look flat.
    """
    segs = segment_span(ee_pose, gripper, fps, start, stop)
    return annotate_episode(ee_pose, gripper, segs, fps, episode_index, instructions)


def annotate_episode(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    segments: list[tuple[int, int]],
    fps: float,
    episode_index: int,
    instructions: list[str],
) -> EpisodeAnnotation:
    """Full ground-truth record for one episode."""
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    n = int(gripper.shape[0])

    has_gripper = gripper_threshold(gripper) is not None

    clauses = build_clauses(ee_pose, gripper, segments, fps)
    points = apply_instruction_targets(clause_points(clauses, fps), list(instructions))
    lead = next((t for t in instructions if t and t.strip()), None)

    # A dead gripper column costs the grasp events, not the episode. The
    # end-effector trajectory is intact, so the motion is still described. An
    # empty caption would discard a usable record and put a blank string into
    # the training corpus.
    return EpisodeAnnotation(
        episode_index=episode_index, num_frames=n, fps=fps,
        instructions=list(instructions),
        caption=compose(points, metric=True, instruction=lead),
        caption_qualitative=compose(points, metric=False, instruction=lead),
        points=points,
        usable=True,
        gripper_available=has_gripper,
        reason=None if has_gripper else "gripper never actuates; no grasp events",
    )
