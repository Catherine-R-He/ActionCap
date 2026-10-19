"""Captions that are wrong in exactly one stated fact.

Contrastive training needs a negative caption that is *nearly* right. A caption
from another episode is rejected on the scene alone and teaches nothing about
motion, because telling two different kitchens apart needs appearance, not
motion.

So the negative is built from THIS episode's own point list, with one field
edited and everything else left alone. Flip an axis, move a magnitude across a
bin edge, turn a drag into a lift, swap a grasp for a release. The composer then
writes a caption that differs from the true one in one clause.

No model is involved. The point list holds the truth, so a corruption is an edit
to a dataclass and a re-compose, and the record of WHICH fact was changed comes
out with it, which makes a failure attributable rather than just counted.

    from actioncap.teacher.corrupt import corruptions
    for c in corruptions(points, channels, labels, steps, rng, k=3):
        c.kind      # "axis" | "rise" | "magnitude" | ...
        c.point     # which point was edited
        c.caption   # the near-miss

Nothing here mutates its arguments.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

from ..data.compose import MIN_MENTION_DEG, SHARP_DEG, MotionPoint
from ..data.invariant import NEAR_CM, SURFACE_CM, Channels
from .ground import GroundLabel
from .render import compose_grounded

#: The magnitude words, as the composer bins them. A corruption has to cross an
#: edge to change the sentence, so these are the edges it aims at.
_DIST_EDGES = (10.0, 20.0, 35.0)


@dataclass
class Corruption:
    """One near-miss caption and the single fact that makes it wrong."""

    kind: str
    point: int
    caption: str
    #: What the true caption says here, and what this one says instead. Kept for
    #: the audit: a corruption whose two sides read the same is not a negative.
    was: str
    now: str


def _bin(cm: float) -> int:
    return sum(cm >= e for e in _DIST_EDGES)


def _across_edge(cm: float, rng: random.Random) -> float | None:
    """A distance in a neighbouring bin, as far from the edge as the original."""
    b = _bin(cm)
    choices = [x for x in (b - 1, b + 1) if 0 <= x <= len(_DIST_EDGES)]
    if not choices:
        return None
    target = rng.choice(choices)
    lo = _DIST_EDGES[target - 1] if target else 1.0
    hi = _DIST_EDGES[target] if target < len(_DIST_EDGES) else lo * 2.0
    return round(rng.uniform(lo + 0.5, hi - 0.5), 1)


def _movers(points: list[MotionPoint], channels: list[Channels]) -> list[int]:
    return [i for i, p in enumerate(points)
            if p.kind == "move" and i < len(channels)]


# --- the edits ---------------------------------------------------------------
# Each takes the index of a point and returns (was, now) after editing the copy
# in place, or None when this point cannot carry this corruption. Returning None
# rather than forcing an edit is what keeps every negative a real near-miss:
# flipping `dragging` on a movement that never says "drags" changes no words.

def _e_axis(p, ch, lab, rng):
    if ch.axis not in ("vertical", "horizontal", "diagonal"):
        return None
    other = {"vertical": "horizontal", "horizontal": "vertical",
             "diagonal": "vertical"}[ch.axis]
    was, ch.axis = ch.axis, other
    return was, other


def _e_rise(p, ch, lab, rng):
    if ch.axis not in ("vertical", "diagonal") or not ch.rise_cm:
        return None
    was = "up" if ch.rise_cm > 0 else "down"
    ch.rise_cm = -ch.rise_cm
    return was, ("down" if was == "up" else "up")


def _e_magnitude(p, ch, lab, rng):
    if p.distance_cm is None:
        return None
    new = _across_edge(p.distance_cm, rng)
    if new is None or _bin(new) == _bin(p.distance_cm):
        return None
    was, p.distance_cm = f"{p.distance_cm:.0f} cm", new
    return was, f"{new:.0f} cm"


def _e_rotation(p, ch, lab, rng):
    """Held becomes turned, turned becomes held, sharp becomes gentle."""
    if p.rotation_deg is None:
        p.rotation_deg = round(rng.uniform(MIN_MENTION_DEG + 5, SHARP_DEG - 5), 1)
        return "held", "turning"
    if p.rotation_deg >= SHARP_DEG:
        p.rotation_deg = round(rng.uniform(MIN_MENTION_DEG + 5, SHARP_DEG - 5), 1)
        return "turning sharply", "turning"
    p.rotation_deg = None
    return "turning", "held"


def _e_drag(p, ch, lab, rng):
    """Only where the composer would actually say one or the other."""
    if not p.carrying or ch.axis is None:
        return None
    was, ch.dragging = bool(ch.dragging), not bool(ch.dragging)
    if ch.dragging:
        # The composer reads clear_max for nothing here, but clear_end drives
        # the end phrase, so keep the two consistent with the claim.
        ch.clear_end_cm = min(ch.clear_end_cm or 0.0, SURFACE_CM - 1.0)
    else:
        ch.clear_end_cm = max(ch.clear_end_cm or 0.0, SURFACE_CM + 6.0)
    return ("dragged" if was else "carried clear"), ("carried clear" if was else "dragged")


def _e_endpoint(p, ch, lab, rng):
    """Stops at the object, or stops short of it."""
    if ch.range_end_cm is None:
        return None
    if ch.range_end_cm <= NEAR_CM:
        was, ch.range_end_cm = "at it", round(rng.uniform(NEAR_CM + 4, NEAR_CM + 20), 1)
        return was, "away from it"
    was, ch.range_end_cm = "away from it", round(rng.uniform(0.2, 1.2), 1)
    return was, "right at it"


def _e_height(p, ch, lab, rng):
    if ch.clear_end_cm is None or ch.dragging:
        return None
    if ch.clear_end_cm < SURFACE_CM:
        was, ch.clear_end_cm = "at the surface", round(rng.uniform(12.0, 30.0), 1)
        return was, "clear of the surface"
    was, ch.clear_end_cm = "clear of the surface", round(rng.uniform(0.0, 1.0), 1)
    return was, "down on the surface"


def _e_contact(p, ch, lab, rng):
    """A grasp becomes a release, or a release becomes a grasp."""
    if p.kind not in ("grasp", "release"):
        return None
    was = p.kind
    p.kind = "release" if was == "grasp" else "grasp"
    return was, p.kind


def _e_object(p, ch, lab, rng, others=()):
    """The right motion, aimed at the wrong thing in the same scene.

    The substitute comes from this episode's own labels, so it is an object that
    is really there. A name from another episode would be rejected on the scene.
    """
    if lab is None or not lab.object or not others:
        return None
    pool = [o for o in others if o != lab.object]
    if not pool:
        return None
    was, lab.object = lab.object, rng.choice(pool)
    lab.part = None          # a part of the old object does not belong to the new one
    return was, lab.object


#: Stable order, because the kind travels to the loss as an INDEX. Appending is
#: safe, reordering silently relabels every corpus already built.
KINDS = ("axis", "rise", "magnitude", "rotation", "drag_or_lift",
         "endpoint", "height", "contact", "object")

_EDITS = (
    ("axis", _e_axis), ("rise", _e_rise), ("magnitude", _e_magnitude),
    ("rotation", _e_rotation), ("drag_or_lift", _e_drag),
    ("endpoint", _e_endpoint), ("height", _e_height),
    ("contact", _e_contact), ("object", _e_object),
)


def corruptions(points: list[MotionPoint], channels: list[Channels],
                labels: list[GroundLabel] | None, steps: list[str] | None,
                rng: random.Random, *, k: int = 3, metric: bool = False,
                instruction: str | None = None,
                truth: str | None = None) -> list[Corruption]:
    """Up to `k` near-miss captions, each wrong in one fact and no more.

    A candidate is dropped when it composes to the true caption, which happens
    whenever the edited field was not being stated. That check is the difference
    between a negative and a duplicate of the positive, and it is cheap.
    """
    if truth is None:
        truth = compose_grounded(points, channels, labels, steps,
                                 metric=metric, instruction=instruction)
    objects = sorted({lab.object for lab in (labels or []) if lab and lab.object})

    cands: list[tuple[str, int]] = []
    for name, _fn in _EDITS:
        if name in ("contact", "object"):
            idx = [i for i, p in enumerate(points)
                   if p.kind in ("grasp", "release")]
        else:
            idx = _movers(points, channels)
        cands += [(name, i) for i in idx]
    if not cands:
        return []
    rng.shuffle(cands)

    out: list[Corruption] = []
    seen: set[str] = {truth}
    for name, i in cands:
        if len(out) >= k:
            break
        fn = dict(_EDITS)[name]
        pts = copy.deepcopy(points)
        chs = copy.deepcopy(channels)
        labs = copy.deepcopy(labels) if labels else None
        lab = labs[i] if labs and i < len(labs) else None
        kw = {"others": objects} if name == "object" else {}
        got = fn(pts[i], chs[i] if i < len(chs) else Channels(), lab, rng, **kw)
        if got is None:
            continue
        cap = compose_grounded(pts, chs, labs, steps,
                               metric=metric, instruction=instruction)
        # An edit that changed no words is not a negative, it is the positive.
        if cap in seen:
            continue
        seen.add(cap)
        out.append(Corruption(kind=name, point=i, caption=cap,
                              was=str(got[0]), now=str(got[1])))
    return out
