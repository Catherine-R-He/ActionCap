"""Recovering the grasp target and place destination from the task instruction.

DROID's own annotation usually names both objects the caption needs:

    "Pick up the blue ring from the table and put it in the wooden tray"
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^         ^^^^^^^^^^^^^^^^^^^^
              what the gripper closes on           where it opens again

So a grasp clause can say *what* it grasped without any model in the loop. This
is deliberately conservative: it fills targets only when the episode has exactly
one grasp/release cycle, because an instruction like "remove the two t-shirts and
two towels" gives no way to say which grasp took which item. Everything it
declines to fill is left as None for the teacher VLM, which can read the object
off the wrist camera at the grasp frame.

Parsing intent is not the same as observing an outcome: the instruction says what
the operator was asked to do, not what happened. Targets carry `source` so a
downstream consumer can tell a parsed intent from a teacher's observation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PICK_VERBS = r"(?:pick\s+up|pick|grab|take|lift|remove|get|retrieve|collect)"
PLACE_VERBS = r"(?:put|place|drop|set|move|return|toss|throw)"
PREPS = r"(?:into|inside|onto|on\s+top\s+of|in|on|to|under|next\s+to|beside|near|over)"

# "pick up X (and) put/place it PREP Y"
_PICK_PLACE = re.compile(
    rf"\b{PICK_VERBS}\s+(?P<pick>.+?)\s*(?:,|\band\b)\s*{PLACE_VERBS}\s+"
    rf"(?:it|them|these|those)?\s*(?P<prep>{PREPS})\s+(?P<place>.+?)\s*$",
    re.IGNORECASE,
)
# "put/place X PREP Y" -- X is both what gets grasped and what gets placed
_PLACE_ONLY = re.compile(
    rf"^\s*{PLACE_VERBS}\s+(?P<pick>.+?)\s+(?P<prep>{PREPS})\s+(?P<place>.+?)\s*$",
    re.IGNORECASE,
)
# "pick up X" with no destination
_PICK_ONLY = re.compile(rf"^\s*{PICK_VERBS}\s+(?P<pick>.+?)\s*$", re.IGNORECASE)

_TRAILING = re.compile(r"\s*(?:\.|,)?\s*$")
# A second task or a manner clause, not part of the object name. Anything from
# "and <verb>" onward belongs to the next action, not this one's target.
_SECOND_VERB = (r"hang|use|close|open|turn|press|push|pull|fold|pour|wipe|brush|"
                r"stack|throw|drop|shut|place|put|move|set|return|bring|slide|"
                r"rotate|flip|lift|hold")
_CUT_AFTER = re.compile(
    rf"\s+(?:one\s+at\s+a\s+time|and\s+then\b|then\b|so\s+that\b|"
    rf"and\s+(?:{_SECOND_VERB})\b|using\b|with\s+the\b|"
    rf"in\s+order\s+to\b|to\s+(?:{_SECOND_VERB})\b)",
    re.IGNORECASE,
)
# Direction adverbs trailing an object name ("the pan forward") describe the
# motion, which the caption already states from the log.
_TRAILING_DIR = re.compile(
    r"\s+(?:forward|backward|backwards|left|right|up|down|over|away|aside|"
    r"closer|further|around|back|out|in)\s*$",
    re.IGNORECASE,
)


def _clean(s: str | None) -> str | None:
    if not s:
        return None
    s = _CUT_AFTER.split(s)[0]
    s = _TRAILING.sub("", s.strip())
    for _ in range(3):                      # "the pan forward over" -> "the pan"
        new = _TRAILING_DIR.sub("", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\s+", " ", s).strip()
    if not s or len(s) > 90:
        return None
    # A bare pronoun names nothing.
    if s.lower() in {"it", "them", "this", "that", "these", "those", "the", "a", "an"}:
        return None
    return s


@dataclass(frozen=True)
class InstructionTargets:
    """What the instruction says is picked up and where it goes."""

    pick: str | None = None       # "the blue ring from the table"
    place: str | None = None      # "the wooden tray"
    preposition: str | None = None  # "in"
    source: str = "instruction"

    @property
    def place_phrase(self) -> str | None:
        """Destination with its preposition: "in the wooden tray"."""
        if not self.place:
            return None
        return f"{self.preposition} {self.place}" if self.preposition else self.place

    def __bool__(self) -> bool:
        return bool(self.pick or self.place)


def parse_instruction(text: str | None) -> InstructionTargets:
    """Best-effort extraction of (pick, place) from one instruction."""
    if not text or not text.strip():
        return InstructionTargets(source="none")
    t = _TRAILING.sub("", text.strip())

    for pattern in (_PICK_PLACE, _PLACE_ONLY):
        m = pattern.search(t)
        if m:
            pick = _clean(m.group("pick"))
            place = _clean(m.group("place"))
            if pick or place:
                return InstructionTargets(pick, place,
                                          m.group("prep").lower() if place else None)

    m = _PICK_ONLY.search(t)
    if m:
        pick = _clean(m.group("pick"))
        if pick:
            return InstructionTargets(pick, None, None)

    return InstructionTargets(source="none")


def best_targets(instructions: list[str]) -> InstructionTargets:
    """Merge the three annotations, taking the most specific value per slot.

    DROID ships three annotations per episode and they vary in detail. Choosing
    one whole parse loses information: "put the ring on the tray" fills both
    slots but calls it "the ring", while "pick up the blue ring" names the
    colour. Slots are therefore filled independently, preferring the more
    specific phrase -- more words, up to a point, past which it is a run-on
    rather than a better name.
    """
    picks: list[str] = []
    places: list[tuple[str, str | None]] = []
    for text in instructions or []:
        cand = parse_instruction(text)
        if cand.pick:
            picks.append(cand.pick)
        if cand.place:
            places.append((cand.place, cand.preposition))

    def most_specific(options: list[str]) -> str | None:
        if not options:
            return None
        # Word count is a decent specificity proxy ("the blue ring" beats "the
        # ring"), but only up to ~8 words; beyond that it is a swallowed clause.
        return max(options, key=lambda s: (min(len(s.split()), 8), -len(s)))

    pick = most_specific(picks)
    place = most_specific([p for p, _ in places])
    prep = next((pr for pl, pr in places if pl == place), None)
    if not pick and not place:
        return InstructionTargets(source="none")
    return InstructionTargets(pick, place, prep)
