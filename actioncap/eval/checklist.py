"""Two question tracks over one fact inventory.

The facts are the same in both tracks. What changes is who is allowed to see
what, and that is the whole point: it separates "can the captioner see this" from
"did the caption say it".

**caption track**, after MotionAtlas. The judge is shown ONLY the generated
caption and picks an option. It measures whether the caption carries the fact.
Every question admits "the caption does not mention this", so an omission is
recorded as an omission rather than scored as a wrong answer, and the three
reported numbers split accordingly: accuracy over all items, coverage as the
share the judge could find at all, and precision as accuracy on the ones it did.

**video track**, after RoboFine-Bench. The captioner itself is shown the VIDEO
and the question, no caption anywhere. It measures whether the model can see the
fact at all, which is the ceiling the caption track is working against. A model
that scores well here and badly there has a description problem; one that scores
badly here has a perception problem, and the two need different fixes.

Two rules keep the list honest.

**No constant answers.** If every coverage question answered `yes` and every
hallucination question answered `no`, those questions would be free marks.
Here the answer is a value drawn from a closed set with distractors from
the same aspect, so answering by habit scores at chance. `audit` reports the
majority-answer share per aspect and is meant to be run before anything else.

**No blind answers.** MotionAtlas removes questions answerable from common sense
without the video. Our version of that failure is the task instruction: "put the
ring in the tray" already tells you the object and the destination, so a question
about either is not measuring perception. `blind_leak` catches it.

Every answer key is either measured from the action log (`verifier="log"`, exact)
or read from the annotator's grounding labels (`verifier="vision"`, only as good
as the annotator). They are tagged apart because they are not equally
trustworthy, and a headline number that mixes them is not interpretable.
"""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass

from ..data.compose import MotionPoint
from ..data.invariant import RISE_MIN_CM, Channels

#: The judge may always say it could not find the fact. This is not a wrong
#: answer, it is an omission, and the two are reported separately.
NOT_IN_CAPTION = "the caption does not say"
#: The video-track equivalent. A model that cannot see it should say so rather
#: than guess, or the score measures guessing.
NOT_IN_VIDEO = "cannot tell from the video"
#: The answer to a negative control, which asks about something that never
#: happened. Without these a caption that asserts everything scores well.
DID_NOT_HAPPEN = "this does not happen in the clip"

AXES = ("straight up", "straight down", "across, level with the surface",
        "up and across", "down and across")
#: Numeric, because "a few centimetres" and "about a hand's width" are the same
#: phrase to a reader and the difference between them decided the answer. Edges
#: are the quartiles of 38,907 real movements, so the four bins carry 23%, 32%,
#: 29% and 16% of the data and none of them is a throwaway.
# Asked in the same units the caption speaks. Demanding centimetres from a
# caption that states "about a gripper's width" measures the rendering, not the
# model, because the question is unanswerable in principle.
DIST_BUCKETS = (("about a gripper's width, under 10 cm", 0.0, 10.0),
                ("about two gripper widths, 10 to 20 cm", 10.0, 20.0),
                ("about a forearm's length, 20 to 35 cm", 20.0, 35.0),
                ("most of the arm's reach, over 35 cm", 35.0, 1e9))
#: Height above the working surface at the end of a movement.
HEIGHT_BUCKETS = (("down on the surface", 0.0, 3.0), ("just above it, under 10 cm", 3.0, 10.0),
                  ("10 to 25 cm above it", 10.0, 25.0), ("well clear, over 25 cm", 25.0, 1e9))

#: A localisation answer is an interval in seconds, not an option. Scored by
#: overlap, because asking a model to hit a frame boundary measures our
#: segmentation rather than its understanding.
INTERVAL = "__interval__"
IOU_HIT = 0.5
#: A target shorter than this cannot be localised to IoU 0.5 by anything, so
#: asking for it measures luck. Grasps that follow a release with no approach in
#: between are that short, and they are dropped rather than scored.
MIN_LOCALISABLE_S = 0.5
NEVER_HAPPENS = "it does not happen in the clip"


def interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Temporal IoU of two [start, stop] second ranges."""
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = max(a[1], a[0]) - min(a[0], b[0]) if False else (
        max(a[1], b[1]) - min(a[0], b[0]))
    return inter / union if union > 0 else 0.0


def score_interval(pred, truth: list[tuple[float, float]]) -> float:
    """Fraction of true intervals a prediction covers at IoU >= 0.5.

    A list answer is scored the same way as a single one, so "list every grasp
    attempt" and "when is the first grasp" share a scale and can sit in one
    table.
    """
    if not truth:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    if pred and not isinstance(pred[0], (list, tuple)):
        pred = [pred]
    used, hits = set(), 0
    for t in truth:
        for j, q in enumerate(pred):
            if j in used or len(q) < 2:
                continue
            if interval_iou((float(q[0]), float(q[1])), t) >= IOU_HIT:
                used.add(j)
                hits += 1
                break
    return hits / len(truth)


@dataclass
class Item:
    qid: str
    track: str          # caption | video
    aspect: str
    verifier: str       # log | vision
    text: str
    options: list[str]
    answer: str
    episode_index: int
    point_order: int | None = None
    negative: bool = False
    #: Localisation answers are time ranges in seconds, scored by overlap
    #: rather than by exact match. `answer` is INTERVAL when this is set.
    intervals: list | None = None

    def to_dict(self) -> dict:
        return asdict(self)



_STOP = {"the", "a", "an", "of", "with", "and"}


def _restates(part: str | None, obj: str | None) -> bool:
    """Whether the part is just the object again, in either direction."""
    pw, ow = _content(part or ""), _content(obj or "")
    return bool(pw) and (pw <= ow or ow <= pw)


def _content(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (name or "").lower()) if w not in _STOP}


def _head(name: str) -> str:
    """The last content word, which is the noun the phrase is about."""
    ws = [w for w in re.findall(r"[a-z]+", (name or "").lower()) if w not in _STOP]
    return ws[-1] if ws else ""


@dataclass
class Scene:
    """What is visible in one episode, used for distractors.

    Distractors sampled from a global pool of values that occurred in OTHER
    episodes can offer "in the middle of the sofa" for a tabletop clip. A wrong
    option has to be wrong about this clip while being the
    kind of thing that could be right about it, and only something that has
    looked at these frames can supply that.

    `untouched` is the useful half of the inventory: objects that are visible
    and never manipulated. An option naming one of those is a hallucination
    probe, because a model that answers from the scene rather than from the
    motion will reach for them.
    """

    objects: list[str]
    parts: dict[str, list[str]]
    places: list[str]
    untouched: list[str]

    @classmethod
    def from_dict(cls, d: dict | None) -> "Scene":
        d = d or {}
        return cls(objects=list(d.get("objects") or []),
                   parts=dict(d.get("parts") or {}),
                   places=list(d.get("places") or []),
                   untouched=list(d.get("untouched") or []))

    def resolve(self, name: str | None) -> str | None:
        """The inventory's wording for a thing the annotator named differently.

        The annotator says "the green cloth" and the catalogue says "the light
        green cloth". Left alone the same object appears once as the answer and
        once as a distractor, so two options are correct and the question
        measures nothing. Answers are re-spoken in the catalogue's vocabulary so
        every option in a question comes from one naming scheme.
        """
        if not name:
            return name
        want = _content(name)
        if not want:
            return name
        best, score = None, 0.0
        for o in self.objects:
            have = _content(o)
            if not have:
                continue
            share = len(want & have) / len(want | have)
            # The head noun has to match, or "the green cloth" resolves to "the
            # green box" on the strength of the colour alone.
            if _head(name) == _head(o) and share > score:
                best, score = o, share
        return best or name

    def resolve_place(self, place: str | None) -> str | None:
        """The catalogue's wording for a destination the annotator phrased its
        own way.

        The annotator says "in the orange box" and the catalogue says "in the
        cardboard box". They are the same box, so left alone one appears as the
        answer and the other as a distractor and both are correct. Matching on
        the head noun and taking the closest is not perfect, but a single
        possibly-imprecise answer is worth more than two correct options.
        """
        if not place or not self.places:
            return place
        h = _head(place)
        if not h:
            return place
        want = _content(place)
        best, score = None, -1.0
        for q in self.places:
            if _head(q) != h:
                continue
            have = _content(q)
            share = len(want & have) / max(len(want | have), 1)
            if share > score:
                best, score = q, share
        return best or place

    def same(self, a: str | None, b: str | None) -> bool:
        return bool(a) and bool(b) and (self.resolve(a) or a).lower() == (
            self.resolve(b) or b).lower()

    def others(self, than: str | None, k: int = 8) -> list[str]:
        return [o for o in self.objects + self.untouched if not self.same(o, than)]

    def parts_of(self, obj: str | None, exclude: str | None = None) -> list[str]:
        """Parts of THIS object, so the question is which part rather than which
        thing. Falls back to parts of anything else in the scene."""
        got = list(self.parts.get(obj or "", []))
        if not got:
            got = [p for ps in self.parts.values() for p in ps]
        ex = (exclude or "").lower()
        return [p for p in got if p.lower() != ex]


@dataclass
class Event:
    """One thing a viewer would name, with the facts attached to it.

    Questions anchor here rather than to a bare time range. "Does the gripper
    turn?" is unanswerable without saying when, and "during the second movement"
    only makes sense to someone segmenting the clip the way we do.
    """

    kind: str                      # reach | grasp | transport | release | retreat | hold
    idx: list[int]
    span: tuple[float, float]
    name: str
    obj: str | None = None
    distance_cm: float | None = None
    rotation_deg: float | None = None
    axis: str | None = None
    rise_cm: float | None = None
    dragging: bool | None = None
    clear_end_cm: float | None = None


def _axis_phrase(ch: Channels) -> str | None:
    if not ch.axis:
        return None
    if ch.axis == "vertical":
        return "straight up or down"
    if ch.axis == "horizontal":
        return "across, level with the surface"
    return "both up and across" if (ch.rise_cm or 0) > 0 else "both down and across"


def _bucket(cm: float) -> str:
    for name, lo, hi in DIST_BUCKETS:
        if lo <= cm < hi:
            return name
    return DIST_BUCKETS[-1][0]


def _ordinal(n: int) -> str:
    return ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
            "eighth", "ninth", "tenth")[n] if n < 10 else f"{n + 1}th"


def _anchor(points: list[MotionPoint], i: int) -> str:
    """Name a point by a landmark a viewer can find, not by its index.

    "The second movement" is only answerable by someone counting the same way we
    do. "The movement that ends when the gripper first closes" is a thing you can
    see happen, so the question is about the clip rather than about our
    segmentation.
    """
    p = points[i]
    grasps = [j for j, q in enumerate(points) if q.kind == "grasp"]
    releases = [j for j, q in enumerate(points) if q.kind == "release"]
    if p.kind == "move":
        nxt = [j for j in grasps if j > i]
        if nxt and nxt[0] == i + 1:
            k = grasps.index(nxt[0])
            return f"the movement just before the gripper closes for the {_ordinal(k)} time"
        prv = [j for j in releases if j < i]
        if prv and prv[-1] == i - 1:
            k = releases.index(prv[-1])
            return f"the movement just after the gripper opens for the {_ordinal(k)} time"
        if p.carrying:
            return "the movement while the gripper is holding something"
    if p.kind == "grasp":
        return f"the {_ordinal(grasps.index(i))} time the gripper closes"
    if p.kind == "release":
        return f"the {_ordinal(releases.index(i))} time the gripper opens"
    return f"the {_ordinal(i)} thing the arm does"


def _opts(answer: str, pool: list[str], rng: random.Random, track: str,
          n: int = 4) -> list[str]:
    """Answer plus same-aspect distractors, shuffled, with the escape last.

    Distractors come from the same aspect and, for the vision fields, from what
    other episodes actually contained. An invented distractor is usually easy;
    a real value from a neighbouring clip is not.
    """
    seen = {answer.lower()}
    picks = [answer]
    for cand in rng.sample(pool, k=min(len(pool), 40)):
        if cand and cand.lower() not in seen:
            seen.add(cand.lower())
            picks.append(cand)
        if len(picks) >= n:
            break
    rng.shuffle(picks)
    picks.append(NOT_IN_CAPTION if track == "caption" else NOT_IN_VIDEO)
    return picks


def blind_leak(answer: str, instructions: list[str], track: str) -> bool:
    """Whether the answer is recoverable without looking at the evidence.

    "Put the blue ring in the wooden tray" already names the object and the
    destination. This bites the CAPTION track specifically, because a caption
    opens by restating the task, so a judge reading it can recover the object
    without the caption having described anything. The video track shows no
    instruction, so the same fact is a fair question there and is kept.

    The decision is made on the answer and the instruction alone, so it does
    not depend on which distractors were sampled and the same fact is treated
    the same way in both tracks.
    """
    if track != "caption":
        return False
    text = " ".join(instructions or []).lower()
    if not text:
        return False
    core = re.sub(r"^(the|a|an)\s+", "", (answer or "").strip().lower())
    core = core.split(" of ")[-1]
    return bool(core) and len(core) > 2 and core in text


def audit(items: list[Item]) -> dict:
    """Majority-answer share per aspect. A share of 1.000 means the aspect is
    answerable by habit."""
    import collections
    by = collections.defaultdict(collections.Counter)
    for it in items:
        # A localisation item's answer is a sentinel; what varies is the
        # interval. Counting the sentinel reports every one of them as constant,
        # which is an artefact of the audit rather than a fault in the list.
        key = (tuple(map(tuple, it.intervals)) if it.answer == INTERVAL
               and it.intervals else it.answer)
        by[(it.track, it.aspect)][key] += 1
    out = {}
    for key, c in sorted(by.items()):
        top, n = c.most_common(1)[0]
        out[key] = {"n": sum(c.values()),
                    "majority": "<interval>" if isinstance(top, tuple) else top,
                    "share": round(n / sum(c.values()), 3),
                    "distinct_answers": len(c)}
    return out


def _secs(p: MotionPoint, fps: float) -> tuple[float, float]:
    return (round(p.start / fps, 2), round(max(p.stop, p.start + 1) / fps, 2))


def _attempt_span(points: list[MotionPoint], gi: int, fps: float) -> tuple[float, float]:
    """The grasp ATTEMPT, not the instant the fingers meet.

    Our segmentation makes a grasp a single frame, so keying "when does it grasp"
    on that gives a 0.07 s target that nothing can hit at IoU 0.5. What a viewer
    would call the attempt is the approach plus the closure, so the span runs
    from the start of the movement that leads into the grasp.
    """
    start = points[gi].start
    for q in reversed(points[:gi]):
        if q.kind == "move":
            start = q.start
            break
        if q.kind in ("grasp", "release"):
            break
    stop = points[gi].stop
    for q in points[gi + 1:]:
        stop = max(stop, q.start)
        break
    return (round(start / fps, 2), round(max(stop, start + 1) / fps, 2))


def _phase_word(p: MotionPoint, ch: Channels) -> str:
    if p.kind == "grasp":
        return "closing the gripper on something"
    if p.kind == "release":
        return "letting go of what it held"
    if p.kind == "hold":
        return "holding still"
    if p.carrying:
        return ("dragging something along the surface" if ch.dragging
                else "carrying something")
    return "reaching toward something" if ch.closing else "moving away, empty"


def events(points: list[MotionPoint], channels: list[Channels],
           labels: list | None, fps: float) -> list[Event]:
    """Decompose the point list into events a viewer would name.

    A reach is the run of empty-gripper movement leading into a grasp, a
    transport is the run of carrying movement after it, and a retreat is what
    follows a release. Naming them after the object they act on is what makes a
    question answerable without our segmentation in front of you.
    """
    labels = labels or [None] * len(points)
    out: list[Event] = []
    i = 0
    while i < len(points):
        p = points[i]
        lab = labels[i] if i < len(labels) else None
        obj = getattr(lab, "object", None)
        if p.kind in ("grasp", "release"):
            a, b = _secs(p, fps)
            kind = "grasp" if p.kind == "grasp" else "release"
            name = (f"the moment the gripper closes on {obj}" if kind == "grasp" and obj
                    else f"the moment the gripper opens over {obj}" if obj
                    else f"the moment the gripper {'closes' if kind == 'grasp' else 'opens'}")
            out.append(Event(kind, [i], (a, b), name, obj))
            i += 1
            continue
        if p.kind == "hold":
            a, b = _secs(p, fps)
            out.append(Event("hold", [i], (a, b), f"the pause from {a:g}s to {b:g}s"))
            i += 1
            continue
        j = i
        carrying = bool(p.carrying)
        while (j < len(points) and points[j].kind == "move"
               and bool(points[j].carrying) == carrying):
            j += 1
        idx = list(range(i, j))
        a = _secs(points[i], fps)[0]
        b = _secs(points[j - 1], fps)[1]
        dist = sum(points[k].distance_cm or 0 for k in idx) or None
        rot = max((points[k].rotation_deg or 0 for k in idx), default=0) or None
        ch = channels[idx[-1]]
        # Name the run after whatever the annotator saw it heading for.
        seen = next((getattr(labels[k], "object", None) for k in idx
                     if k < len(labels) and getattr(labels[k], "object", None)), None)
        nxt = points[j] if j < len(points) else None
        if carrying:
            kind = "transport"
            # What is being carried is what was just grasped. The carry's own
            # label often names where it is going instead, which turns "carrying
            # the cloth to the box" into "carrying the box".
            held = next((getattr(labels[k], "object", None)
                         for k in range(i - 1, -1, -1)
                         if points[k].kind == "grasp" and k < len(labels)
                         and getattr(labels[k], "object", None)), None)
            seen = held or seen
            name = f"carrying {seen}" if seen else "the stretch where it carries something"
        elif nxt is not None and nxt.kind == "grasp":
            kind = "reach"
            gobj = (getattr(labels[j], "object", None) if j < len(labels) else None) or seen
            name = f"the reach toward {gobj}" if gobj else "the reach before it grips"
        else:
            kind = "retreat"
            name = "the move away afterwards"
        rise = sum(channels[k].rise_cm or 0 for k in idx) or None
        out.append(Event(kind, idx, (a, b), name, seen, dist, rot,
                         ch.axis, rise, ch.dragging, ch.clear_end_cm))
        i = j
    return out


def generate(points: list[MotionPoint], channels: list[Channels],
             labels: list | None, instructions: list[str],
             episode_index: int, scene: Scene,
             *, tracks: tuple[str, ...] = ("caption", "video"),
             fps: float = 15.0, seed: int = 0,
             rewrites: dict | None = None) -> list[Item]:
    """Every fact this episode supports, as questions, in both tracks.

    `rewrites` maps (point_order, "part"|"grip") to a rewritten option set from
    rewrite_options.py. Those two aspects take their correct answer from the
    annotator and their wrong answers from the scene catalogue, so untouched they
    arrive in two different voices and the odd one out is the right one. Where a
    rewrite exists it replaces the whole option set. Where one does not, the
    original phrasing is kept, because a tell is a smaller problem than a key
    that no longer says what was measured.
    """
    rewrites = rewrites or {}
    rng = random.Random(seed * 1000003 + episode_index)
    labels = labels or [None] * len(points)
    evs = events(points, channels, labels, fps)
    out: list[Item] = []
    n = 0

    def add(track, aspect, verifier, text, answer, pool, order=None, negative=False,
            intervals=None):
        nonlocal n
        it = Item(qid=f"ep{episode_index}_{aspect}_{n}", track=track, aspect=aspect,
                  verifier=verifier, text=text,
                  options=[] if intervals else _opts(answer, list(pool), rng, track),
                  answer=answer, episode_index=episode_index,
                  point_order=order, negative=negative, intervals=intervals)
        n += 1
        if intervals is None and len({o.lower() for o in it.options}) < 3:
            return
        if blind_leak(answer, instructions, track):
            return
        out.append(it)

    grasps = [i for i, p in enumerate(points) if p.kind == "grasp"]
    phases = [e for e in evs if e.kind in ("reach", "transport", "retreat")]

    for track in tracks:
        # --- one magnitude, rotation, axis and height question PER EVENT ------
        for e in phases:
            if e.distance_cm:
                b = _bucket(e.distance_cm)
                add(track, "magnitude", "log",
                    f"How far does the gripper travel during {e.name}?", b,
                    [x[0] for x in DIST_BUCKETS if x[0] != b], e.idx[0])
            if e.axis:
                ax = _axis_phrase_from(e)
                add(track, "axis", "log",
                    f"Which way does the gripper move during {e.name}?", ax,
                    [a for a in AXES if a != ax], e.idx[0])
            a_rot = ("no, it holds the same orientation" if not e.rotation_deg
                     else "yes, sharply" if e.rotation_deg >= 60 else "yes, a little")
            add(track, "rotation", "log",
                f"Does the gripper turn during {e.name}?", a_rot,
                [x for x in ("no, it holds the same orientation", "yes, a little",
                             "yes, sharply") if x != a_rot], e.idx[0])
            if e.clear_end_cm is not None:
                h = _height(e.clear_end_cm)
                add(track, "height_at_event", "log",
                    f"When {e.name} ends, how high is the gripper above the "
                    f"working surface?", h,
                    [x[0] for x in HEIGHT_BUCKETS if x[0] != h], e.idx[0])
            if e.kind == "transport" and e.dragging is not None:
                a_d = ("it is dragged along the surface" if e.dragging
                       else "it is lifted clear of the surface")
                add(track, "drag_or_lift", "log",
                    f"During {e.name}, is the object dragged along the working "
                    f"surface or carried clear of it?", a_d,
                    ["it is dragged along the surface" if not e.dragging
                     else "it is lifted clear of the surface",
                     "it is set down and pushed"], e.idx[0])
            # Where the movement ends, said against something in the scene
            # rather than as "short of what it then grips", which names nothing.
            if e.kind == "reach" and e.obj:
                r_obj = scene.resolve(e.obj) or e.obj
                add(track, "endpoint_reference", "vision",
                    f"When {e.name} ends, where is the gripper?",
                    f"right at {r_obj}",
                    [f"right at {o}" for o in scene.others(r_obj)]
                    + [p for p in scene.places], e.idx[0])
            if e.kind == "transport" and e.obj:
                dest = next((getattr(labels[k], "destination", None)
                             for k in range(e.idx[-1], len(points))
                             if k < len(labels)
                             and getattr(labels[k], "destination", None)), None)
                dest = scene.resolve_place(dest)
                if dest:
                    add(track, "endpoint_reference", "vision",
                        f"When {e.name} ends, where has the gripper brought it?",
                        dest, [x for x in scene.places if x.lower() != dest.lower()]
                        + [f"right at {o}" for o in scene.others(e.obj)], e.idx[0])
            # Which object, with distractors drawn from THIS scene.
            if e.obj and e.kind in ("reach", "transport"):
                e_obj = scene.resolve(e.obj) or e.obj
                verb = "moving toward" if e.kind == "reach" else "carrying"
                add(track, "event_object", "vision",
                    f"Which object is the gripper {verb} during {e.name.split(' toward ')[0]}"
                    f", between {e.span[0]:g}s and {e.span[1]:g}s?",
                    e_obj, scene.others(e_obj), e.idx[0])

        # --- the same option set asked at several different times -------------
        for e in evs[:6]:
            lo, hi = e.span
            a_ph = _phase_word(points[e.idx[0]], channels[e.idx[0]])
            add(track, "interval_action", "log",
                f"What is the robot mainly doing between {lo:g}s and {hi:g}s?",
                a_ph, [_phase_word(points[k], channels[k])
                       for k in range(len(points)) if k not in e.idx], e.idx[0])
            if e.kind in ("grasp", "release"):
                a_g = "it closes" if e.kind == "grasp" else "it opens"
                add(track, "interval_gripper", "log",
                    f"What happens to the gripper between {lo:g}s and {hi:g}s?", a_g,
                    ["it stays open the whole time", "it stays closed the whole time",
                     "it opens" if e.kind == "grasp" else "it closes"], e.idx[0])
            else:
                held = bool(points[e.idx[0]].carrying)
                add(track, "interval_gripper", "log",
                    f"What happens to the gripper between {lo:g}s and {hi:g}s?",
                    "it stays closed the whole time" if held
                    else "it stays open the whole time",
                    ["it closes", "it opens",
                     "it stays open the whole time" if held
                     else "it stays closed the whole time"], e.idx[0])
        return_out = None
        out_len = len(out)

        # --- localisation ------------------------------------------------------
        gtimes = [t for t in (_attempt_span(points, g, fps) for g in grasps)
                  if t[1] - t[0] >= MIN_LOCALISABLE_S]
        if gtimes:
            add(track, "localise_first_grasp", "log",
                "When does the robot first try to grasp something? Count the "
                "approach and the closing of the gripper as one attempt. Answer "
                "with a time range in seconds, as [start, end].",
                INTERVAL, [], grasps[0], intervals=[gtimes[0]])
        # Only worth asking when there is more than one, or it is the question
        # above with more punctuation.
        if len(gtimes) >= 2:
            add(track, "localise_all_grasps", "log",
                "The robot grasps more than once. List every grasp attempt as a "
                "time range, in the order they happen, as [[start, end], ...]. "
                "Each attempt runs from the approach to the gripper closing.",
                INTERVAL, [], intervals=gtimes)
        carries = [e.span for e in evs if e.kind == "transport"
                   if e.span[1] - e.span[0] >= MIN_LOCALISABLE_S]
        if carries:
            q = ("When is the robot moving an object it is holding? Answer with "
                 "time ranges in seconds")
            q += (", one per carry, in the order they happen, as "
                  "[[start, end], ...]." if len(carries) > 1 else ", as [start, end].")
            add(track, "localise_transport", "log", q, INTERVAL, [], intervals=carries)

        # --- order, comparison, count, hallucination --------------------------
        moves = [e for e in phases if e.distance_cm]
        if len(moves) >= 2 and grasps:
            longest = max(moves, key=lambda e: e.distance_cm)
            g = grasps[0]
            a_o = "before it" if longest.idx[0] < g else "after it"
            add(track, "order_pair", "log",
                "Does the single longest stretch of movement happen before or "
                "after the gripper first closes?", a_o,
                ["after it" if a_o == "before it" else "before it",
                 "they happen at the same time"], longest.idx[0])

            def stretch(e):
                return f"{e.name}, {e.span[0]:g}s to {e.span[1]:g}s"

            # Mismatched pairs, so a model cannot answer from duration alone: the
            # same event named with another event's time, and the reverse.
            wrong = [stretch(e) for e in moves if e is not longest]
            for other in moves:
                if other is longest:
                    continue
                wrong.append(f"{longest.name}, {other.span[0]:g}s to {other.span[1]:g}s")
                wrong.append(f"{other.name}, {longest.span[0]:g}s to {longest.span[1]:g}s")
            add(track, "magnitude_compare", "log",
                "Which stretch of the clip covers the most distance?",
                stretch(longest), wrong, longest.idx[0])

        add(track, "density_count", "log",
            "How many separate times does the gripper close on something?",
            str(len(grasps)),
            [str(x) for x in range(0, 6) if x != len(grasps)])

        releases = [i for i, q in enumerate(points) if q.kind == "release"]
        regrasp = bool(releases and any(g > releases[0] for g in grasps))
        add(track, "hallucination", "log",
            "After the gripper first opens, does it close on something again?",
            "yes, it grips again" if regrasp else DID_NOT_HAPPEN,
            [DID_NOT_HAPPEN if regrasp else "yes, it grips again",
             "the gripper never opens in the first place"],
            negative=not regrasp)

        # --- annotator-verified, distractors from this scene -------------------
        for i, p in enumerate(points):
            lab = labels[i] if i < len(labels) else None
            if lab is None:
                continue
            obj = getattr(lab, "object", None)
            part = getattr(lab, "part", None)
            grip = getattr(lab, "grip", None)
            dest = getattr(lab, "destination", None)
            at = _anchor(points, i)
            if p.kind == "grasp" and obj:
                obj = scene.resolve(obj) or obj
                add(track, "grasp_object", "vision",
                    f"What does the gripper close on at {at}?", obj,
                    scene.others(obj), i)
                # A "part" that just restates the object is not a part, and
                # "which part of the orange packet?" answered "the orange packet"
                # is not a question. rewrite_options.py refuses these, and this
                # check covers episodes that have no rewrite.
                if part and _restates(part, obj):
                    part = None
                if part:
                    rw = rewrites.get((i, "part"))
                    add(track, "grasp_part", "vision",
                        f"Which part of {obj} does the gripper take hold of?",
                        rw["answer"] if rw else part,
                        rw["distractors"] if rw else scene.parts_of(obj, part), i)
                if grip:
                    rw = rewrites.get((i, "grip"))
                    add(track, "grasp_grip", "vision",
                        f"How do the fingers meet {obj} at {at}?",
                        rw["answer"] if rw else grip,
                        rw["distractors"] if rw else pools_grip(scene, obj), i)
            if p.kind == "release" and dest:
                dest = scene.resolve_place(dest)
                who = scene.resolve(obj) or obj or "the object it was holding"
                add(track, "destination", "vision",
                    f"Where does {who} end up?", dest,
                    [x for x in scene.places if x.lower() != dest.lower()], i)
    return out


def pools_grip(scene: Scene, obj: str | None) -> list[str]:
    """Grip distractors phrased against things in this scene.

    A grip option has to read as a sentence about this clip. "Released from above
    onto the clear ring" in a clip with no ring is not a hard distractor, it is
    a giveaway.
    """
    out = []
    for o in ([obj] if obj else []) + scene.others(obj, k=4):
        for part in scene.parts_of(o)[:2]:
            out.append(f"around {part} of {o}")
            out.append(f"pinching {part} of {o} from above")
    return out


def _axis_phrase_from(e: Event) -> str:
    if e.axis == "vertical":
        return "straight up" if (e.rise_cm or 0) > 0 else "straight down"
    if e.axis == "horizontal":
        return "across, level with the surface"
    return "up and across" if (e.rise_cm or 0) > 0 else "down and across"


def _height(cm: float) -> str:
    for name, lo, hi in HEIGHT_BUCKETS:
        if lo <= cm < hi:
            return name
    return HEIGHT_BUCKETS[-1][0]


def build_pools(records: list[dict], k: int = 400, seed: int = 0) -> dict[str, list[str]]:
    """Kept for the older generator. Cross-episode pools are NOT used for
    distractors, because they can offer "in the middle of the sofa" as an
    option for a clip shot on a tabletop."""
    rng = random.Random(seed)
    pools: dict[str, list[str]] = {"object": [], "part": [], "grip": [], "destination": []}
    for r in records:
        for lab in (r.get("labels") or []):
            for key in pools:
                v = lab.get(key)
                if v:
                    pools[key].append(v)
    return {k2: rng.sample(v, min(len(v), k)) if v else [] for k2, v in pools.items()}
