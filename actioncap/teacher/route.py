"""Deciding what the teacher is asked to do for each episode.

Not every episode needs the same job. The template already produces a correct,
well-aligned caption when the instruction describes one action, or a pick
followed by its matching place -- 93.9% of DROID. There the teacher's job is to
*check* it against the frames and fix what is wrong, chiefly object names.

The remaining 6.1% describe genuinely sequential sub-tasks ("put the objects in
the drawer AND close the drawer") that happen at different times. The template
cannot know where one ends and the next begins, so those are written from
scratch.

Splitting the work this way matters for cost as much as quality: verification is
a cheaper, more constrained request than free generation, and it applies to the
large majority.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

VERB = (r"(?:put|place|pick|grab|take|lift|remove|move|open|close|shut|turn|press|"
        r"push|pull|fold|pour|wipe|brush|stack|throw|drop|hang|set|return|slide|"
        r"rotate|flip|hold|get|bring)")
_SPLIT = re.compile(
    rf"\b(?:and\s+then|then|and|,|after\s+that|next)\s+(?={VERB}\b)", re.IGNORECASE)
# A place-half refers back to the thing just picked up, so it is the second half
# of one pick-and-place, not a new task.
_PLACE_HALF = re.compile(
    r"^(?:put|place|drop|set|return|hang|toss|throw)\b", re.IGNORECASE)

VERIFY = "verify"
REGENERATE = "regenerate"


@dataclass(frozen=True)
class Route:
    mode: str                 # VERIFY | REGENERATE
    subtasks: list[str]
    reason: str


def split_subtasks(instruction: str | None) -> list[str]:
    """Split an instruction into its sub-actions, conservatively."""
    if not instruction or not instruction.strip():
        return []
    parts = [p.strip(" ,.") for p in _SPLIT.split(instruction.strip())]
    return [p for p in parts if p]


def route(instruction: str | None) -> Route:
    """Choose the teacher task for one episode."""
    parts = split_subtasks(instruction)
    if len(parts) <= 1:
        return Route(VERIFY, parts, "single action")
    if all(_PLACE_HALF.match(p) for p in parts[1:]):
        return Route(VERIFY, parts, "pick and place pair")
    return Route(REGENERATE, parts, "sequential sub-tasks")
