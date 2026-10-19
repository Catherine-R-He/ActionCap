"""Training questions from the action log, in the format the benchmarks ask.

A captioning model is otherwise trained only to describe, then measured on
multiple choice, a format it has never seen. This builds question-answering
supervision out of the action log. Motion fields come from proprioception, and
the object and part fields come from the grounded labels.

Four design choices.

**RoboFine's taxonomy, not ours.** Questions carry `trajectory_and_orientation`,
`contact_and_approach`, `target_object`, `final_configuration`,
`initial_configuration` and `action_sequence`, so training uses the vocabulary
the external benchmark uses instead of our internal aspect names.

**No escape option.** RoboFine's VQA offers four substantive choices and no
"cannot tell". A model trained with an escape hatch learns to abstain where the
benchmark rewards committing, so there is none here.

**Balanced answers.** Some slots, such as `drag_or_lift`, are heavily skewed toward
one answer, and training on a distribution like that teaches the majority rather
than the motion.
Generating our own questions is the one setting where the answer distribution can
be flattened, and `balance()` does it.

**Deliberately different wording from the evaluation templates.** If training
questions are phrased like the held-out ones the video track stops measuring
anything. These anchor the way RoboFine does, on a named event, and share no
template string with `eval/checklist.py`.
"""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass, field

from ..eval.checklist import (DIST_BUCKETS, HEIGHT_BUCKETS, Event,
                              _axis_phrase_from, _bucket, _height, _ordinal,
                              events)

#: RoboFine's ten dimensions; these are the six the action log can support.
CAPABILITIES = (
    "trajectory_and_orientation",
    "contact_and_approach",
    "target_object",
    "final_configuration",
    "initial_configuration",
    "object_interaction",
    "failure_and_recovery",
    "action_sequence",
)

#: RoboFine's other two, and why they are absent rather than forgotten.
#: `active_actor` asks which arm acts and `body_motion` asks how the body moves.
#: DROID is ONE arm on a FIXED base, so both have a single answer on every
#: episode in the corpus. Generating them would teach a constant and inflate the
#: capability count for nothing.
UNSUPPORTED = ("active_actor", "body_motion")

N_OPTIONS = 4

#: Slots the proprioception settles exactly. Everything else is filled from the
#: grounded labels, which are a hypothesis about the picture rather than a
#: measurement. A large share of a balanced set falls outside this, so the
#: split matters.
LOG_SLOTS = frozenset({"direction", "extent", "rotation", "height", "carry",
                       "next", "count",
                       # These four come from the proprioception or from the
                       # destination preposition, not from an unverified
                       # object label.
                       "start_height", "home", "after_first_grasp", "attempts"})


@dataclass
class TrainQ:
    """One multiple-choice question with its answer, ready to render."""

    capability: str
    text: str
    options: list[str]
    answer: str
    episode_index: int = -1
    #: What the answer turns on, for the balancer. Two questions with the same
    #: slot compete for the same quota, so "which way did it move" does not get
    #: flattened against "which part was gripped".
    slot: str = ""
    span: tuple[float, float] | None = None
    meta: dict = field(default_factory=dict)


def _when(e: Event, ordinal: int | None = None) -> str:
    """Anchor a question on a named event, the way RoboFine's questions do."""
    obj = e.obj
    if e.kind == "grasp":
        return f"when the gripper closes on {obj}" if obj else "when the gripper closes"
    if e.kind == "release":
        return f"when the gripper opens over {obj}" if obj else "when the gripper opens"
    if e.kind == "reach":
        return f"as the arm reaches toward {obj}" if obj else "as the arm reaches out"
    if e.kind == "transport":
        return f"while the arm carries {obj}" if obj else "while the arm carries the object"
    if e.kind == "retreat":
        return f"after the gripper lets go of {obj}" if obj else "after the gripper lets go"
    n = _ordinal(ordinal or 1)
    return f"during the {n} pause"


def _noun(e: Event) -> str:
    """A noun phrase, so "immediately after ..." composes. `_when` returns a
    clause starting with "as" or "while", which does not."""
    obj = e.obj
    return {
        "reach": f"the arm reaches toward {obj}" if obj else "the arm reaches out",
        "grasp": f"the gripper closes on {obj}" if obj else "the gripper closes",
        "transport": f"the arm carries {obj}" if obj else "the arm carries the object",
        "release": f"the gripper opens over {obj}" if obj else "the gripper opens",
        "retreat": "the arm draws back",
        "hold": "the arm pauses",
    }[e.kind]


def _scene_first(near: list[str], wide: list[str], rng: random.Random):
    """Two pools, near ones preferred, and NEITHER is copied.

    Deduplicating and shuffling the wide pool on every call would dominate the
    cost of building a large corpus.
    """
    return (near, wide)


def _choose(answer: str, pool, rng: random.Random) -> list[str] | None:
    """Four options, the answer among them, no escape. None if the pool is thin.

    `pool` is either a list or a (near, wide) pair; near values are tried first
    so a distractor that could plausibly belong to this clip is preferred.

    An option that contains another, or is contained by it, is a second spelling
    of the same answer rather than a distractor, and the longer one is then
    identifiable without watching anything, so it is checked on every draw.
    """
    def _clash(x: str, y: str) -> bool:
        u, v = x.lower().rstrip("."), y.lower().rstrip(".")
        return u == v or u.startswith(v) or v.startswith(u)

    near, wide = pool if isinstance(pool, tuple) else ([], pool)
    if len(near) + len(wide) < N_OPTIONS:
        return None
    picked: list[str] = []
    seen: set[str] = set()
    # Nothing here is O(pool): candidates are drawn by index and tested one at a
    # time, so a 19k pool costs the same as a 4-element one.
    for src in (near, wide):
        if not src:
            continue
        for _ in range(8 * N_OPTIONS):
            if len(picked) == N_OPTIONS - 1:
                break
            o = src[rng.randrange(len(src))]
            if not o or o in seen or _clash(o, answer):
                continue
            if any(_clash(o, p) for p in picked):
                continue
            seen.add(o)
            picked.append(o)
        if len(picked) == N_OPTIONS - 1:
            break
    if len(picked) < N_OPTIONS - 1:
        return None
    opts = [answer] + picked
    rng.shuffle(opts)
    return opts


_AXES = ["straight up", "straight down", "up and across", "down and across",
         "across, level with the surface"]
_GRIPS = ["from above", "from the side", "from the end", "around the middle"]


def collect_pools(all_labels) -> dict[str, list[str]]:
    """Distractor pools per field, gathered across the corpus.

    **The answer and its distractors must be in one voice.** If the right option
    is phrased differently from the wrong ones, a model can pick it blind.
    Drawing "the towel" and "the t-shirt" as distractors for "on the table"
    reproduces exactly that: the answer is the only prepositional phrase and the
    question is about grammar, not about the clip.

    So every field draws from its OWN field. Grips compete with grips,
    destinations with destinations.

    Pools are also kept CONDITIONED ON THE OBJECT, under keys like
    "part|the blue ring". A part drawn from anywhere is usually rejectable
    without watching anything, because "the handle of the kettle" is not a part
    of a ring. Parts that have actually been seen on this object are the hard
    distractors, and they are the ones that make the question about the clip.
    """
    pools: dict[str, set[str]] = collections.defaultdict(set)
    for labs in all_labels:
        for lab in labs or []:
            if lab is None:
                continue
            obj = getattr(lab, "object", None)
            for f in ("object", "part", "grip", "destination", "near"):
                v = getattr(lab, f, None)
                if not v:
                    continue
                pools[f].add(v)
                if obj and f != "object":
                    pools[f"{f}|{obj}"].add(v)
    return {k: sorted(v) for k, v in pools.items()}


def generate(points, channels, labels, fps: float, rng: random.Random, *,
             episode_index: int = -1, scene_objects: list[str] | None = None,
             pools: dict[str, list[str]] | None = None,
             max_per_capability: int = 4) -> list[TrainQ]:
    """Every question this episode's log and labels can answer.

    Nothing here consults a model. Direction, distance, rotation, height and
    order come from the proprioception; object, part, grip and destination come
    from the grounded labels, which is the same source the captions are rendered
    from, so a question can never contradict the caption it trains beside.
    """
    labels = labels or [None] * len(points)
    evs = events(points, channels, labels, fps)
    if not evs:
        return []
    out: list[TrainQ] = []
    pools = pools or {}
    objs = [e.obj for e in evs if e.obj]
    # This episode's own objects first, then the corpus, so a distractor is a
    # thing that could plausibly be here before it is a thing from anywhere.
    pool_obj = list(dict.fromkeys((scene_objects or []) + objs + pools.get("object", [])))

    per_cap: collections.Counter = collections.Counter()

    def add(cap, slot, text, answer, pool, span):
        if per_cap[cap] >= max_per_capability:
            return
        opts = _choose(answer, pool, rng)
        if opts:
            per_cap[cap] += 1
            out.append(TrainQ(cap, text, opts, answer, episode_index, slot, span))

    moves = [e for e in evs if e.kind in ("reach", "transport", "retreat")]
    for e in moves:
        when = _when(e)
        if e.axis:
            add("trajectory_and_orientation", "direction",
                f"Which way does the gripper travel {when}?",
                _axis_phrase_from(e), _AXES, e.span)
        if e.distance_cm:
            add("trajectory_and_orientation", "extent",
                f"How far does the gripper travel {when}?",
                _bucket(e.distance_cm), _DIST_NAMES, e.span)
        # Rotation is a yes/no in the log, so it is asked as a three-way with a
        # magnitude, never as a bare yes/no: a two-option question is a coin and
        # teaches the prior rather than the observation.
        rot = ("no, it holds the same orientation" if not e.rotation_deg
               else "yes, sharply" if e.rotation_deg >= 60 else "yes, a little")
        add("trajectory_and_orientation", "rotation",
            f"Does the gripper turn {when}?", rot,
            ["no, it holds the same orientation", "yes, a little", "yes, sharply",
             "it rotates a full turn"], e.span)
        if e.clear_end_cm is not None:
            add("trajectory_and_orientation", "height",
                f"How high above the working surface does the gripper end up {when}?",
                _height(e.clear_end_cm), _HEIGHT_NAMES, e.span)
        if e.kind == "transport" and e.dragging is not None:
            add("trajectory_and_orientation", "carry",
                f"How does the arm move {e.obj or 'the object'} across the scene?",
                "it drags it along the surface" if e.dragging
                else "it lifts it clear of the surface",
                ["it drags it along the surface", "it lifts it clear of the surface",
                 "it slides it with the back of the gripper",
                 "it pushes it without gripping"], e.span)

    for i, e in enumerate(evs):
        lab = labels[e.idx[0]] if e.idx and e.idx[0] < len(labels) else None
        if e.kind == "grasp":
            if e.obj:
                # Objects from THIS episode first. Distractors sampled from
                # other episodes can offer "in the middle of the sofa" to a
                # tabletop clip, which is rejectable without watching anything.
                add("target_object", "object",
                    "Which object does the robot pick up?", e.obj,
                    _scene_first(objs, pools.get("object", []), rng), e.span)
            part = getattr(lab, "part", None)
            if part and e.obj and part != e.obj:
                add("contact_and_approach", "part",
                    f"Which part of {e.obj} does the gripper take hold of?",
                    part, _scene_first(pools.get(f"part|{e.obj}", []),
                                       pools.get("part", []), rng), e.span)
            grip = getattr(lab, "grip", None)
            if grip:
                add("contact_and_approach", "grip",
                    f"How does the gripper hold {e.obj or 'the object'}?",
                    grip, _scene_first(pools.get(f"grip|{e.obj}", []),
                                       pools.get("grip", []), rng), e.span)
        if e.kind == "release":
            dest = getattr(lab, "destination", None)
            if dest:
                add("final_configuration", "destination",
                    f"Where does {e.obj or 'the object'} end up?", dest,
                    _scene_first(pools.get(f"destination|{e.obj}", []),
                                 pools.get("destination", []), rng), e.span)
            near = getattr(lab, "near", None)
            if near:
                add("final_configuration", "relation",
                    f"Once released, what is {e.obj or 'the object'} next to?",
                    near, _scene_first(pools.get(f"near|{e.obj}", []),
                                       pools.get("near", []), rng), e.span)

    # Order. Asked against a named later event rather than "the second movement",
    # so the answer does not depend on our segmentation.
    grasps = [e for e in evs if e.kind == "grasp"]
    if len(evs) >= 3:
        for i in range(len(evs) - 1):
            a, b = evs[i], evs[i + 1]
            if a.kind == b.kind:
                continue
            add("action_sequence", "next",
                f"What happens immediately after {_noun(a)}?",
                _EVENT_PHRASE.get(b.kind, b.kind),
                list(_EVENT_PHRASE.values()), b.span)
            break
    if len(grasps) >= 1:
        # Neighbours of the true count, not a fixed 0-5 window. With a window
        # any answer above it is the only large number on the list and is
        # identifiable by magnitude alone.
        k = len(grasps)
        add("action_sequence", "count",
            "How many separate times does the gripper close on something?",
            str(k), [str(v) for v in range(max(0, k - 3), k + 4)], None)
    # --- initial_configuration -----------------------------------------------
    # Not from `relation`, which holds a preposition, "at", "toward", "onto",
    # and would make the question about our schema. From the geometry instead:
    # how high the thing sat before it was touched, and where the gripper began.
    if grasps:
        first = grasps[0]
        k = first.idx[0]
        before = channels[k - 1] if k > 0 and k - 1 < len(channels) else None
        if before is not None and before.clear_end_cm is not None:
            add("initial_configuration", "start_height",
                f"Before the robot picks up {first.obj or 'the object'}, how high "
                f"above the working surface is it?",
                _height(before.clear_end_cm), _HEIGHT_NAMES, first.span)
    if channels and channels[0].clear_start_cm is not None:
        add("initial_configuration", "home",
            "Where is the gripper when the clip begins?",
            _height(channels[0].clear_start_cm), _HEIGHT_NAMES,
            evs[0].span if evs else None)

    # --- object_interaction ---------------------------------------------------
    # Containment against support. The destination string carries it: "in the
    # wooden tray" is not "on the table", and the distinction is the one
    # RoboFine's object_interaction asks about.
    for e in evs:
        if e.kind != "release":
            continue
        lab = labels[e.idx[0]] if e.idx and e.idx[0] < len(labels) else None
        dest = getattr(lab, "destination", None)
        if not dest:
            continue
        head = dest.split()[0].lower()
        if head in ("in", "inside", "into"):
            ans = "it goes inside something"
        elif head in ("on", "onto", "over", "upright"):
            ans = "it is set down on top of something"
        else:
            continue
        add("object_interaction", "containment",
            f"When the robot lets go of {e.obj or 'the object'}, what happens to it?",
            ans, ["it goes inside something", "it is set down on top of something",
                  "it is handed to another gripper", "it is dropped from a height"],
            e.span)

    # --- failure_and_recovery -------------------------------------------------
    # Two signals, both from the log. A grasp that opens again without carrying
    # anything is a failed grab. The same object gripped more than once is a
    # retry.
    if grasps:
        first = grasps[0]
        after = [x for x in evs if x.idx and x.idx[0] > first.idx[0]]
        nxt = after[0].kind if after else None
        ans = {"transport": "it carries the object away",
               "release": "it opens again without moving the object",
               "retreat": "it draws back empty",
               "reach": "it moves off towards something else"}.get(nxt)
        if ans:
            add("failure_and_recovery", "after_first_grasp",
                f"Right after the gripper first closes on "
                f"{first.obj or 'the object'}, what does the arm do?",
                ans, ["it carries the object away",
                      "it opens again without moving the object",
                      "it draws back empty",
                      "it moves off towards something else"], first.span)
        named = [x.obj for x in grasps if x.obj]
        if first.obj and named:
            k = sum(1 for o in named if o == first.obj)
            add("failure_and_recovery", "attempts",
                f"How many separate times does the gripper close on "
                f"{first.obj}?", str(k),
                [str(v) for v in range(max(1, k - 2), k + 3)], None)
    return out


_EVENT_PHRASE = {
    "reach": "the arm reaches toward an object",
    "grasp": "the gripper closes on an object",
    "transport": "the arm carries the object somewhere else",
    "release": "the gripper opens and lets go",
    "retreat": "the arm draws back and away",
    "hold": "the arm holds still",
}
# Distractors come from the SAME table the answer does. Hand-copied names can
# put "most of the arm's reach" beside "most of the arm's reach, over 35 cm" in
# one question, two spellings of one answer where the right one is the longer.
_DIST_NAMES = [b[0] for b in DIST_BUCKETS]
_HEIGHT_NAMES = [b[0] for b in HEIGHT_BUCKETS]


def balance(qs: list[TrainQ], rng: random.Random, *,
            max_share: float = 0.40, min_answers: int = 2) -> list[TrainQ]:
    """Cap how often any one answer can be right, per capability and slot.

    A model trained on a skewed distribution learns the majority and scores
    well without looking at anything.

    It CAPS rather than equalises. Equalising to the rarest answer would shrink
    a slot like `action_sequence/next` to almost nothing, because one of its
    answers is naturally rare. Capping to
    a share keeps the common answers common enough to be worth training on while
    making frequency useless as a guess.

    A slot with fewer than `min_answers` distinct answers is dropped outright. A
    single-answer slot teaches one constant, which is the failure this exists to
    prevent, not a mild version of it.
    """
    by: dict[tuple[str, str, str], list[TrainQ]] = collections.defaultdict(list)
    for q in qs:
        by[(q.capability, q.slot, q.answer)].append(q)
    groups: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for (cap, slot, ans) in by:
        groups[(cap, slot)].append(ans)

    out: list[TrainQ] = []
    for key, answers in groups.items():
        if len(answers) < min_answers:
            continue
        counts = [len(by[(key[0], key[1], a)]) for a in answers]
        # A slot with k answers cannot have a majority below 1/k, so asking for
        # 0.40 from a two-answer slot asks for the impossible and the scan below
        # returns 0, silently deleting the whole slot, as would happen to the
        # binary `object_interaction/containment`. Uniform is the most balance
        # a slot can give.
        share = max(max_share, 1.0 / len(answers))
        # Largest per-answer cap whose resulting majority share is within
        # budget. Monotone in t, so a scan is enough and is easier to read than
        # a bisection.
        best = 0
        for t in range(1, max(counts) + 1):
            kept = [min(c, t) for c in counts]
            if max(kept) / sum(kept) <= share + 1e-9:
                best = t
            else:
                break
        if best == 0:
            continue
        for a in answers:
            bucket = by[(key[0], key[1], a)]
            rng.shuffle(bucket)
            out.extend(bucket[:best])
    rng.shuffle(out)
    return out


def distribution(qs: list[TrainQ]) -> dict:
    """What the audit prints: how beatable this set is by habit alone."""
    per = collections.defaultdict(collections.Counter)
    for q in qs:
        per[(q.capability, q.slot)][q.answer] += 1
    rows = {}
    for key, c in per.items():
        n = sum(c.values())
        rows["/".join(key)] = {"n": n, "answers": len(c),
                               "majority": max(c.values()) / n}
    return rows
