"""Motion channels that survive a change of camera.

Base-frame direction words are measured in the robot's coordinate frame, so
the same "right 48 cm" is a leftward sweep on a camera placed across the table
and a push away from the viewer on the wrist. A caption built on them cannot be
checked against the picture, and training on several views teaches the model
one word for contradictory images.

Dropping direction outright loses information. "Reaches 16 cm toward the blue
ring" does not say how it got there, and "carries it 30 cm to the tray" does not
say whether the object was lifted clear or dragged across the table. Every
channel here is a direction that a viewer can check against any upright
camera:

``rise_cm``          signed vertical travel. Gravity is shared by every upright
                     camera, so up and down are the one pair of directions that
                     does carry across views.
``horiz_cm``         travel in the horizontal plane, which with ``rise_cm``
``axis``             splits a movement into a lift, a reach across, or both.
                     ``axis`` says which of the three it is.
``clear_start_cm``   height above the lowest point the end-effector reached in
``clear_end_cm``     this episode, which stands in for the working surface.
``clear_min_cm``     the same over the whole movement, so a carry that stays
``clear_max_cm``     down is a drag and one that rises is a lift.
``dragging``         a carry that never leaves the surface.
``range_start_cm``   distance to the next contact, the frame where the gripper
``range_end_cm``     next opens or closes. That contact is a visible event, so
                     approaching it and retreating from it are visible too, and
                     ``range_end_cm`` is how close the movement stops to it.
``closing``          whether that range shrank, i.e. this is an approach.
``straightness``     net displacement over path length, 1.0 for a straight move.

Nothing here is a new measurement of the robot. It is the same log read in a way
that does not assume where the camera is.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .compose import MotionPoint

#: Below this a vertical component is not worth mentioning.
RISE_MIN_CM = 4.0
#: Below this the end-effector is effectively at the working surface.
SURFACE_CM = 4.0
#: A range has to shrink by this much before it counts as an approach.
APPROACH_MIN_CM = 2.0
#: A movement is a straight lift or a flat reach when this share of it lies on
#: one axis. Below it the motion is genuinely diagonal and is said to be both.
AXIS_FRAC = 0.80
#: A movement that stops this close to the next contact stopped *at* it, which
#: is the moment worth naming.
NEAR_CM = 6.0


@dataclass
class Channels:
    """View-independent channels for one motion fact."""

    rise_cm: float | None = None
    horiz_cm: float | None = None
    axis: str | None = None            # "vertical" | "horizontal" | "diagonal"
    clear_start_cm: float | None = None
    clear_end_cm: float | None = None
    clear_min_cm: float | None = None
    clear_max_cm: float | None = None
    dragging: bool | None = None
    range_start_cm: float | None = None
    range_end_cm: float | None = None
    closing: bool | None = None
    straightness: float | None = None

    @property
    def near_contact(self) -> bool:
        """The movement stops close enough to the next contact to say so."""
        return self.range_end_cm is not None and self.range_end_cm <= NEAR_CM

    def to_dict(self) -> dict:
        return asdict(self)


def derive(ee_pose, points: list[MotionPoint]) -> list[Channels]:
    """One Channels per point, in point order."""
    xyz = np.asarray(ee_pose, dtype=float)[:, :3]
    if not len(xyz) or not points:
        return [Channels() for _ in points]
    last = len(xyz) - 1
    floor = float(xyz[:, 2].min())
    contacts = [p.start for p in points if p.kind in ("grasp", "release")]

    out: list[Channels] = []
    for p in points:
        c = Channels()
        if p.kind != "move":
            out.append(c)
            continue
        i, j = min(max(p.start, 0), last), min(max(p.stop, 0), last)
        a, b = xyz[i], xyz[j]
        c.rise_cm = round(float(b[2] - a[2]) * 100, 1)
        c.horiz_cm = round(float(np.linalg.norm(b[:2] - a[:2])) * 100, 1)
        c.clear_start_cm = round(float(a[2] - floor) * 100, 1)
        c.clear_end_cm = round(float(b[2] - floor) * 100, 1)

        # The axis split is on the larger of the two components, so a 30 cm
        # reach with a 2 cm sag is a reach and not a diagonal.
        v, h = abs(c.rise_cm), c.horiz_cm
        total = v + h
        if total < 1e-6:
            c.axis = None
        elif v / total >= AXIS_FRAC:
            c.axis = "vertical"
        elif h / total >= AXIS_FRAC:
            c.axis = "horizontal"
        else:
            c.axis = "diagonal"

        # Clearance over the whole movement, not just its ends. A carry that
        # dips to the table in the middle was dragged even if both ends are up.
        seg = xyz[i:max(j, i + 1) + 1]
        if len(seg):
            c.clear_min_cm = round(float(seg[:, 2].min() - floor) * 100, 1)
            c.clear_max_cm = round(float(seg[:, 2].max() - floor) * 100, 1)
            if p.carrying:
                c.dragging = bool(c.clear_max_cm < SURFACE_CM)

        path = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
        net = float(np.linalg.norm(b - a))
        c.straightness = round(min(net / path, 1.0), 3) if path > 1e-6 else 1.0

        nxt = [f for f in contacts if f >= p.start]
        if nxt:
            land = xyz[min(min(nxt), last)]
            c.range_start_cm = round(float(np.linalg.norm(a - land)) * 100, 1)
            c.range_end_cm = round(float(np.linalg.norm(b - land)) * 100, 1)
            c.closing = bool(c.range_end_cm < c.range_start_cm - APPROACH_MIN_CM)
        out.append(c)
    return out
