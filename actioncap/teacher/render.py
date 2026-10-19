"""Compose a caption from grounding labels and view-independent channels.

Two renderings from the same content, differing only in whether magnitudes are
stated as numbers:

``metric``       "lowers 26 cm straight down onto the near rim of the plate,
                 stopping 3 cm from it, then closes the gripper on it with one
                 finger inside the rim and one outside"
``qualitative``  "lowers a fair way straight down onto the near rim of the
                 plate, stopping just short of it, then closes the gripper on
                 it with one finger inside the rim and one outside"

Neither carries left, right, forward or backward, and neither is silent about
direction. Three things stand in for the base-frame heading, and all three can
be checked against any upright camera:

- **up and down**, which gravity fixes for every viewer;
- **how much of the travel was across** rather than up, so a reach is told apart
  from a lift and a carry that was dragged along the table is told apart from
  one that was lifted clear;
- **what the movement was heading for and how close it stopped**, said in terms
  of the object, the part of it the gripper reaches, and the working surface.

A magnitude alone is not a direction. "A short way" says nothing on its own,
which is why every clause here fixes its axis and its goal before the magnitude
is rendered, and why the metric and qualitative forms differ in exactly one
token.

Composition is deterministic. Every fact in the point list appears exactly once,
in order, so recall and ordering remain 1.0 by construction rather than by
asking a model nicely.
"""

from __future__ import annotations

from ..data.compose import MotionPoint, distance_word, rotation_word
from ..data.invariant import SURFACE_CM, Channels
from .ground import GroundLabel

#: A destination the annotator already phrased with a preposition needs none
#: added; "to on the counter" is the failure this avoids.
PREPOSITIONS = ("on ", "in ", "into ", "onto ", "at ", "under ", "over ",
                "against ", "beside ", "near ", "inside ", "to ", "through ")


def _place(dest: str) -> str:
    d = dest.strip()
    return d if d.lower().startswith(PREPOSITIONS) else f"to {d}"


def _strip_prep(phrase: str) -> str:
    """The bare noun phrase, with any leading preposition removed."""
    d = (phrase or "").strip()
    low = d.lower()
    for pre in ("away from ", "onto ", "into ", "on ", "in ", "at ", "to ", "near "):
        if low.startswith(pre):
            return d[len(pre):]
    return d


def _toward(dest: str) -> str:
    """A carry goes "to the counter" even when the annotator wrote "on the counter"."""
    d = _strip_prep(dest)
    return f"to {d}" if d else ""


#: Grip phrases come back in two shapes. "around the handle" and "pinching the
#: near edge" attach to the clause directly, while "the fingers pinch the outer
#: rim" is a clause of its own and needs a conjunction or it is a comma splice.
_GRIP_PHRASE_HEADS = ("with ", "around ", "on ", "under ", "over ", "inside ",
                      "against ", "at ", "in ", "from ", "across ", "behind ")


def _grip(lab: GroundLabel | None) -> str:
    """The grip label, joined to the clause in a way that reads."""
    if lab is None or not lab.grip:
        return ""
    g = lab.grip.strip().rstrip(".")
    low = g.lower()
    if low.startswith(_GRIP_PHRASE_HEADS) or low.split(" ")[0].endswith("ing"):
        return f", {g}"
    return f", and {g}"


def _core(phrase: str) -> str:
    """The bare noun of a phrase, for comparing two names for one thing."""
    t = (phrase or "").strip().lower().rstrip(".")
    for pre in ("onto ", "into ", "on ", "in ", "at ", "to ", "the "):
        while t.startswith(pre):
            t = t[len(pre):]
    return t.split(" of ")[-1].strip()


def _same_thing(a: str | None, b: str | None) -> bool:
    """Whether two phrases name the same object.

    "The glass lid" and "the rim of the glass lid" are the same thing, and a
    carry must never be sent to the object it is already holding. That reads as
    "carries the lid to the lid".
    """
    if not a or not b:
        return False
    x, y = _core(a), _core(b)
    return bool(x) and bool(y) and (x == y or x in y or y in x)


def _thing(lab: GroundLabel | None, *, fallback: str = "it") -> str:
    """"the near rim of the plate", or "the plate", or "it".

    A part that restates the object is dropped rather than composed, or the
    caption reads "the hook of the wall hook" and "the black object on the table
    of the black object on the table". The annotator returns the object again
    when it cannot see a distinct region. The checklist and the option rewriter
    refuse these too.
    """
    if lab is None or not lab.object:
        return fallback
    if lab.part and not _same_thing(lab.part, lab.object):
        return f"{lab.part} of {lab.object}"
    return lab.object


class Mentions:
    """Collapses an immediately repeated noun phrase to "it".

    Four clauses in a row naming "the near edge of the blue ring" buries the
    part of the sentence that changes. Collapsing only happens while nothing is held: once the arm is
    carrying, "it" already means the held object, and a second referent would
    be genuinely ambiguous.
    """

    def __init__(self) -> None:
        self.last: str | None = None
        self.last_near: str | None = None

    def near(self, lab) -> str:
        """", next to the orange ring", but only the first time it is true.

        The carry names the destination and so does the release, and both carry
        the relation, so it lands twice in one sentence: "carries it to the
        wooden tray, next to the orange ring, ... setting it in the wooden tray,
        next to the orange ring". It is said once.
        """
        rel = getattr(lab, "near", None) if lab else None
        if not rel or rel == self.last_near:
            return ""
        self.last_near = rel
        return f", {rel}"

    def say(self, phrase: str, *, allow: bool = True) -> str:
        if not phrase:
            return phrase
        if allow and phrase == self.last:
            return "it"
        self.last = phrase
        return phrase


def _dist(cm: float | None, metric: bool) -> str:
    """The one token that differs between the two renderings."""
    if cm is None:
        return ""
    return f"{cm:.0f} cm" if metric else distance_word(cm)


def _rot(deg: float | None, metric: bool) -> str:
    """The rotation clause, INCLUDING when there is no rotation.

    A caption that only ever states turns leaves every "no, it holds the same
    orientation" question unanswerable, since a judge should not infer silence
    as denial. So holding orientation is stated explicitly.
    """
    # `rotation_deg` is None when the turn fell below MIN_MENTION_DEG, which is
    # the log SAYING the gripper held its orientation, not the log being silent.
    # It is None on about half of movements, so reading it as "nothing to
    # report" would leave the caption unable to express the commonest case.
    if deg is None:
        return "holding the same orientation"
    return f"turning {deg:.0f}°" if metric else rotation_word(deg)


def _axis_phrase(ch: Channels) -> str:
    """How the travel was split between up and across.

    This is the direction that replaces "right 48 cm". It is not a heading, so
    it cannot contradict a camera placed anywhere, and it is not silent either.
    """
    up = (ch.rise_cm or 0) > 0
    if ch.axis == "vertical":
        return "straight up" if up else "straight down"
    if ch.axis == "horizontal":
        return "horizontally"
    if ch.axis == "diagonal":
        return "up and across" if up else "down and across"
    return ""


def _end_phrase(p: MotionPoint, ch: Channels, lab: GroundLabel | None,
                metric: bool, m: Mentions, next_name: str | None = None,
                has_goal: bool = False) -> str:
    """Where the movement stops, which is where the next thing happens.

    A movement that ends within a few centimetres of the next contact is the
    approach, and saying where it stopped is the whole point of describing it.
    Height above the working surface is the fallback, stated as a measurement
    rather than as "at the surface": a gripper can be down at the table and
    still be nowhere near the object.

    A carry that runs to the end of the episode has no release to aim at, so
    nothing names its destination. Height is what is left, and it is a real
    whereabouts, so those carries end on the measurement rather than on nothing.
    """
    if ch.near_contact and not p.carrying:
        # The movement may not have been labelled, but the grasp it runs into
        # was, and that is the thing it stopped at. "Stopping right at the next
        # contact" names nothing and is worse than saying nothing.
        what = (_thing(lab, fallback="") if lab and lab.object else "") or next_name
        if not what:
            return ""
        what = m.say(what)
        if ch.range_end_cm is not None and ch.range_end_cm < 1.5:
            return f"stopping right at {what}"
        if metric and ch.range_end_cm is not None:
            return f"stopping {ch.range_end_cm:.0f} cm from {what}"
        return f"stopping just short of {what}"
    if ch.clear_end_cm is None:
        return ""
    at_surface = ch.clear_end_cm < SURFACE_CM
    # Rounded to the centimetre this is "ending 0 cm above", which reads as a
    # missing number rather than as a measurement.
    down = ch.clear_end_cm < 1.0
    if ch.dragging:
        return ""
    if p.carrying and not has_goal:
        if down:
            return "ending down on the working surface"
        if metric:
            return f"ending {ch.clear_end_cm:.0f} cm above the working surface"
        return ("ending just above the working surface" if at_surface
                else "ending clear of the working surface")
    if at_surface and not p.carrying:
        if down:
            return "ending down on the working surface"
        if metric:
            return f"ending {ch.clear_end_cm:.0f} cm above the working surface"
        return "ending just above the working surface"
    return ""


def _move_head(p: MotionPoint, ch: Channels, lab: GroundLabel | None,
               metric: bool, m: Mentions,
               goal_name: str | None = None,
               from_name: str | None = None,
               held_name: str | None = None) -> tuple[str, str]:
    """The verb, magnitude and axis, plus the goal phrase that follows them.

    Every movement names something. A magnitude and an axis still do not say
    where the arm went, so "reaches 16 cm horizontally" is not a description.
    Where the annotator left the object empty, the contact the movement runs
    into supplies the name, and a retreat takes the name of the contact it is
    backing away from. Those come from the log's own contact sequence, so a
    movement can only be left bare when the episode has no contact at all.
    """
    d = _dist(p.distance_cm, metric)
    axis = _axis_phrase(ch)
    rising = (ch.rise_cm or 0) > 0
    own = _thing(lab, fallback="") if lab and lab.object else ""

    if p.carrying:
        dest = (lab.destination if lab and lab.destination else None) or goal_name
        # The release at the end of a carry is often labelled with the object in
        # the gripper rather than with a destination, and taking that as the
        # goal produces "carries the lid to the lid".
        if _same_thing(dest, held_name):
            dest = None
        goal = f" {_toward(m.say(dest))}" if dest else ""
        # A carry that never rises clear of the table was dragged across it, and
        # a caption that says "carries" for both is hiding the difference the
        # instruction actually turns on.
        goal = goal + m.near(lab)
        if ch.dragging:
            return f"drags it {d} across the working surface".rstrip(), goal
        if ch.axis == "vertical":
            verb = "lifts it" if rising else "lowers it"
            return f"{verb} {d} {axis}".rstrip(), goal
        return f"carries it {d} {axis}".rstrip(), goal

    # A retreat is going away from the thing it just finished with, which is the
    # only honest way to say where it is headed.
    if ch.closing is False:
        # The landmark may arrive already carrying a preposition, since a
        # destination reads after "put it": "on the table". Left alone that
        # renders "draws back away from on the table".
        away = _strip_prep(own or from_name or "")
        goal = f" away from {m.say(away)}" if away else ""
        return f"draws back {d} {axis}".rstrip(), goal

    what = own or goal_name
    goal = f" toward {m.say(what)}" if what else ""
    if ch.axis == "vertical":
        verb = "raises the gripper" if rising else "lowers the gripper"
        return f"{verb} {d} {axis}".rstrip(), goal
    if ch.closing:
        return f"reaches {d} {axis}".rstrip(), goal
    return f"moves {d} {axis}".rstrip(), goal


def clause(p: MotionPoint, ch: Channels, lab: GroundLabel | None, metric: bool,
           m: Mentions | None = None, next_name: str | None = None,
           goal_name: str | None = None, from_name: str | None = None,
           held_name: str | None = None) -> str:
    m = m if m is not None else Mentions()
    if p.kind == "hold":
        return "holds still"
    if p.kind == "grasp":
        # Where the fingers are is the difference between a grasp and a miss,
        # and it is the one thing the wrist close-up is there to answer.
        return f"closes the gripper on {m.say(_thing(lab))}{_grip(lab)}"
    if p.kind == "release":
        where = lab.destination if lab and lab.destination else None
        grip = _grip(lab)
        # Where that is, relative to something that stays put. "In the orange
        # box" says which container and nothing about whereabouts, which is what
        # many RoboFine questions ask for.
        return (f"opens the gripper{grip}, setting it {_place(where)}{m.near(lab)}"
                if where else f"opens the gripper{grip}")

    head, goal = _move_head(p, ch, lab, metric, m, goal_name, from_name,
                            held_name)
    out = head + goal
    tail = [t for t in (_rot(p.rotation_deg, metric),
                        _end_phrase(p, ch, lab, metric, m, next_name,
                                    bool(goal))) if t]
    if tail:
        out += ", " + ", ".join(
            ("while " + t if t.startswith(("turning", "holding the same")) else t)
            for t in tail)
    return out


def compose_grounded(points: list[MotionPoint], channels: list[Channels],
                     labels: list[GroundLabel] | None, steps: list[str] | None,
                     *, metric: bool = True, instruction: str | None = None) -> str:
    """One caption. Points are grouped into sentences by their step index."""
    labels = labels or [GroundLabel(i) for i in range(len(points))]
    steps = steps or []
    groups: list[tuple[int, list[int]]] = []
    for i, lab in enumerate(labels[: len(points)]):
        if groups and groups[-1][0] == lab.step:
            groups[-1][1].append(i)
        else:
            groups.append((lab.step, [i]))

    def norm(t):
        return " ".join((t or "").lower().rstrip(".").split())

    # A single step that just restates the task adds nothing after the task has
    # already been stated, so it is dropped rather than echoed.
    drop_lead = (len(groups) == 1 and instruction
                 and steps and norm(steps[groups[0][0]]) == norm(instruction))

    def _at(i: int) -> GroundLabel | None:
        return labels[i] if i < len(labels) else None

    # Three lookups over the log's own contact sequence, so a movement whose
    # label came back empty can still say where it was going.
    #   contact_name  what the approach stops at, for the end phrase
    #   goal_name     where the movement is headed, preferring a release's
    #                 destination over the bare object it lands on
    #   from_name     what a retreat is backing away from
    contact_name: list[str | None] = [None] * len(points)
    goal_name: list[str | None] = [None] * len(points)
    from_name: list[str | None] = [None] * len(points)
    seen = goal = None
    for i in range(len(points) - 1, -1, -1):
        if points[i].kind in ("grasp", "release"):
            lab = _at(i)
            named = (_thing(lab, fallback="") if lab and lab.object else "") or None
            seen = named
            goal = ((lab.destination if lab and lab.destination else None)
                    or named or goal)
        contact_name[i], goal_name[i] = seen, goal
    held_name: list[str | None] = [None] * len(points)
    held = None
    for i, pt in enumerate(points):
        if pt.kind == "grasp":
            lab = _at(i)
            held = (_thing(lab, fallback="") if lab and lab.object else "") or None
        held_name[i] = held
        if pt.kind == "release":
            held = None
    prev = None
    for i, pt in enumerate(points):
        from_name[i] = prev
        if pt.kind in ("grasp", "release"):
            lab = _at(i)
            prev = ((lab.destination if lab and lab.destination else None)
                    or (_thing(lab, fallback="") if lab and lab.object else "")
                    or prev)

    # A closing note about what did NOT happen. The corpus states only what
    # occurred, and a reader who only ever sees events asserted learns that the
    # answer to "did X happen" is yes.
    def _absences() -> str:
        n_grasp = sum(1 for q in points if q.kind == "grasp")
        releases = [i for i, q in enumerate(points) if q.kind == "release"]
        grasps = [i for i, q in enumerate(points) if q.kind == "grasp"]
        notes = []
        if releases and not any(g > releases[0] for g in grasps):
            notes.append("the gripper does not close on anything again")
        if n_grasp == 1:
            notes.append("nothing else is picked up")
        if n_grasp and not releases:
            notes.append("it is never set down")
        return notes[0] if notes else ""

    sentences = []
    for si, idxs in groups:
        m = Mentions()
        body = ", then ".join(
            clause(points[i], channels[i], labels[i], metric, m, contact_name[i],
                   goal_name[i], from_name[i], held_name[i])
            for i in idxs)
        lead = steps[si].strip().rstrip(".") if si < len(steps) and steps[si] else ""
        if lead and not drop_lead:
            sentences.append(f"To {lead[0].lower()}{lead[1:]}, the arm {body}.")
        else:
            sentences.append(body[0].upper() + body[1:] + ".")
    out = " ".join(sentences)
    note = _absences()
    if note:
        out += f" After that, {note}."
    if instruction and instruction.strip():
        out = instruction.strip().rstrip(".") + ". " + out
    return out
