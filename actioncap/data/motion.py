"""Action logs -> structured motion descriptors.

This is the supervision signal. Everything here is deterministic template logic
over proprioception: no model, no hallucination. A descriptor is the ground truth
for a window, and serves three roles:

1. text fed to the teacher VLM so it can only err on *nouns*, never on motion;
2. a direct training target when captions are not available (`descriptor` mode);
3. the parse target at eval time -- generated captions are read back into this
   structure and scored against held-out logs.

**Units and frame.** Poses come from ``observation.state.cartesian_position``:
metres and radians in the *robot base frame*. Velocity is finite-differenced from
those poses, never taken from ``action.cartesian_velocity`` -- that column is a
normalised command clipped to [-1, 1].

**Frame-of-reference caveat.** Base-frame axes are named with the Franka
convention (+x away from the base, +y to the robot's left, +z up), which is
viewpoint-independent and therefore learnable from any camera. Image-relative
directions ("moves left in view") would need camera extrinsics, which are all
zeros in MolmoAct2-DROID, so no image-relative language is emitted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# Franka base frame, as used by DROID.
AXIS_NAMES: tuple[tuple[str, str], ...] = (
    ("forward", "backward"),  # +x / -x
    ("left", "right"),        # +y / -y
    ("up", "down"),           # +z / -z
)

# A window whose net displacement is under this is "in place", not a translation.
MIN_TRANSLATION_M = 0.02
# Rotation below this is noise, not a deliberate reorientation.
MIN_ROTATION_RAD = np.deg2rad(10.0)
# Gripper is 0 (open) .. 1 (closed); an event is a crossing of this level.
GRIPPER_CLOSED = 0.5
# Hysteresis so jitter around the threshold does not emit a burst of events.
GRIPPER_HYSTERESIS = 0.15


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """(..., 3) roll-pitch-yaw -> (..., 3, 3) rotation matrices (extrinsic XYZ)."""
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = (np.cos(r), np.sin(r), np.cos(p),
                              np.sin(p), np.cos(y), np.sin(y))
    m = np.empty(rpy.shape[:-1] + (3, 3), dtype=np.float64)
    m[..., 0, 0] = cy * cp
    m[..., 0, 1] = cy * sp * sr - sy * cr
    m[..., 0, 2] = cy * sp * cr + sy * sr
    m[..., 1, 0] = sy * cp
    m[..., 1, 1] = sy * sp * sr + cy * cr
    m[..., 1, 2] = sy * sp * cr - cy * sr
    m[..., 2, 0] = -sp
    m[..., 2, 1] = cp * sr
    m[..., 2, 2] = cp * cr
    return m


def geodesic_angle(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Smallest rotation angle (radians) taking r_a to r_b."""
    rel = np.swapaxes(r_a, -1, -2) @ r_b
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


@dataclass
class GripperEvent:
    """A gripper open/close, located in the window's own frame numbering."""

    kind: str  # "closes" | "opens"
    frame: int  # window-local
    time_s: float  # window-local seconds


@dataclass
class MotionDescriptor:
    """Deterministic summary of what the end-effector did over one window."""

    start: int  # episode-local frame of window start
    stop: int
    fps: float

    translation: np.ndarray  # (3,) net displacement, metres, base frame
    distance_m: float  # |translation|
    path_length_m: float  # arc length actually travelled
    dominant_axis: int | None  # 0=x 1=y 2=z, None if below threshold
    direction: str | None  # "forward" | "up" | ... , None if in place

    rotation_rad: float  # geodesic angle between first and last orientation
    rotation_axis: np.ndarray | None  # (3,) unit axis in base frame

    gripper_start: float
    gripper_stop: float
    gripper_events: list[GripperEvent] = field(default_factory=list)

    peak_speed_ms: float = 0.0
    mean_speed_ms: float = 0.0

    @property
    def num_frames(self) -> int:
        return self.stop - self.start

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.fps

    @property
    def is_static(self) -> bool:
        return (
            self.distance_m < MIN_TRANSLATION_M
            and self.rotation_rad < MIN_ROTATION_RAD
            and not self.gripper_events
        )

    # ------------------------------------------------------------- rendering

    def to_text(self, *, precise: bool = True) -> str:
        """Render as the structured descriptor string given to the teacher VLM."""
        parts: list[str] = []

        if self.direction is not None:
            if precise:
                axis = "xyz"[self.dominant_axis]
                signed = self.translation[self.dominant_axis]
                parts.append(
                    f"gripper translates {self.direction} "
                    f"({'+' if signed >= 0 else '-'}{axis} {abs(signed) * 100:.0f} cm), "
                    f"net displacement {self.distance_m * 100:.0f} cm"
                )
            else:
                parts.append(f"gripper moves {self.direction} {self._coarse_distance()}")
        elif not self.gripper_events:
            parts.append("gripper holds position")

        if self.rotation_rad >= MIN_ROTATION_RAD:
            parts.append(f"rotates {np.rad2deg(self.rotation_rad):.0f}°")

        for ev in self.gripper_events:
            if precise:
                parts.append(f"gripper {ev.kind} at frame {ev.frame} ({ev.time_s:.2f}s)")
            else:
                parts.append(f"gripper {ev.kind}")

        if precise and self.path_length_m > self.distance_m * 1.5 and self.path_length_m > 0.05:
            parts.append(f"path length {self.path_length_m * 100:.0f} cm (non-straight)")

        if not parts:
            parts.append("no significant motion")

        head = f"[frames {self.start}-{self.stop - 1}, {self.duration_s:.2f}s]"
        return f"{head} " + "; ".join(parts)

    def _coarse_distance(self) -> str:
        cm = self.distance_m * 100
        if cm < 5:
            return "slightly"
        if cm < 15:
            return "a short distance"
        if cm < 35:
            return "a moderate distance"
        return "a long distance"

    # -------------------------------------------------------------- targets

    def to_targets(self) -> np.ndarray:
        """Continuous vector for the auxiliary kinematics head.

        Layout (9,), all roughly unit-scaled so a plain MSE is balanced:
            0:3  net translation in metres, scaled x5 (so 20 cm -> 1.0)
            3:6  unit direction of travel (zeros when static)
            6    rotation angle in radians, scaled by 1/pi
            7    gripper aperture at window start
            8    gripper aperture at window end
        """
        out = np.zeros(9, dtype=np.float32)
        out[0:3] = self.translation * 5.0
        if self.distance_m > 1e-6:
            out[3:6] = self.translation / self.distance_m
        out[6] = self.rotation_rad / np.pi
        out[7] = self.gripper_start
        out[8] = self.gripper_stop
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["translation"] = self.translation.tolist()
        d["rotation_axis"] = (
            None if self.rotation_axis is None else self.rotation_axis.tolist()
        )
        d["gripper_events"] = [asdict(e) for e in self.gripper_events]
        return d


# --------------------------------------------------------------------------- #


#: Fraction of an episode's own gripper range that counts as "closed".
GRIPPER_RELATIVE = 0.45
#: An episode whose gripper never spans this much was never meaningfully
#: actuated -- 6.5% of DROID, where the column is flat and no grasp is
#: recoverable. Those episodes are excluded rather than silently captioned
#: without their grasp.
GRIPPER_MIN_SPAN = 0.12


def gripper_threshold(gripper: np.ndarray) -> float | None:
    """Per-episode close threshold, or None if the gripper never actuates.

    A fixed 0.5 cutoff loses real grasps: aperture encodes object width, so a
    thin object may only ever reach 0.35. Scaling to the episode's own range
    raises the share of DROID episodes with a detected grasp from 81% to 93.5%.
    Always derive this from the WHOLE episode, never from a window.
    """
    g = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if g.size < 2:
        return None
    span = float(g.max() - g.min())
    if span < GRIPPER_MIN_SPAN:
        return None
    return float(g.min()) + GRIPPER_RELATIVE * span


def find_gripper_events(
    gripper: np.ndarray,
    fps: float,
    *,
    offset: int = 0,
    threshold: float | None = None,
    span: float | None = None,
) -> list[GripperEvent]:
    """Threshold crossings with hysteresis, so jitter does not spam events.

    `threshold` and `span` should come from the full episode via
    `gripper_threshold`. Passing neither falls back to the fixed global cutoff,
    which is correct only when `gripper` really is a whole episode.
    """
    events: list[GripperEvent] = []
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if gripper.size < 2:
        return events

    if threshold is None:
        threshold = GRIPPER_CLOSED
        span = span if span is not None else 1.0
    if span is None:
        span = 1.0
    hys = GRIPPER_HYSTERESIS * span
    hi, lo = threshold + hys / 2, threshold - hys / 2

    state = "closed" if gripper[0] >= threshold else "open"
    for i in range(1, gripper.size):
        v = gripper[i]
        if state == "open" and v >= hi:
            state = "closed"
            events.append(GripperEvent("closes", i + offset, (i + offset) / fps))
        elif state == "closed" and v <= lo:
            state = "open"
            events.append(GripperEvent("opens", i + offset, (i + offset) / fps))
    return events


def episode_gripper_events(gripper: np.ndarray, fps: float) -> list[GripperEvent]:
    """Events for a whole episode, using its adaptive threshold.

    Detect ONCE per episode and assign events to segments by frame. Re-running
    detection per segment loses every event that lands on a segment boundary --
    and cut points are placed at gripper crossings, so that is most of them.
    """
    g = np.asarray(gripper, dtype=np.float64).reshape(-1)
    thr = gripper_threshold(g)
    if thr is None:
        return []
    return find_gripper_events(g, fps, threshold=thr, span=float(g.max() - g.min()))


def describe_window(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    *,
    start: int = 0,
    event_frames_are_window_local: bool = True,
) -> MotionDescriptor:
    """Build a descriptor for one window.

    Args:
        ee_pose: (T, 6) x,y,z,roll,pitch,yaw -- metres/radians, robot base frame.
            Must come from ``observation.state.cartesian_position``.
        gripper: (T,) aperture, 0 open .. 1 closed.
        fps: frames per second of the source episode.
        start: episode-local index of the first frame, recorded for provenance.
        event_frames_are_window_local: if True (default) gripper event frames are
            numbered from 0 at the window start -- which is what a captioner
            looking only at this clip can possibly know. Set False to number them
            episode-locally.
    """
    ee_pose = np.asarray(ee_pose, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if ee_pose.ndim != 2 or ee_pose.shape[1] != 6:
        raise ValueError(f"ee_pose must be (T, 6), got {ee_pose.shape}")
    if gripper.shape[0] != ee_pose.shape[0]:
        raise ValueError(
            f"gripper/pose length mismatch: {gripper.shape[0]} vs {ee_pose.shape[0]}"
        )

    n = ee_pose.shape[0]
    stop = start + n
    if n == 0:
        raise ValueError("empty window")

    xyz = ee_pose[:, :3]
    translation = xyz[-1] - xyz[0]
    distance = float(np.linalg.norm(translation))
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) if n > 1 else np.zeros(0)
    path_length = float(steps.sum())

    dominant_axis: int | None = None
    direction: str | None = None
    if distance >= MIN_TRANSLATION_M:
        dominant_axis = int(np.argmax(np.abs(translation)))
        pos, neg = AXIS_NAMES[dominant_axis]
        direction = pos if translation[dominant_axis] >= 0 else neg

    mats = rpy_to_matrix(ee_pose[:, 3:])
    rotation = geodesic_angle(mats[0], mats[-1])
    axis: np.ndarray | None = None
    if rotation >= MIN_ROTATION_RAD:
        rel = mats[0].T @ mats[-1]
        vec = np.array([rel[2, 1] - rel[1, 2],
                        rel[0, 2] - rel[2, 0],
                        rel[1, 0] - rel[0, 1]])
        norm = np.linalg.norm(vec)
        # Near pi the skew-symmetric part vanishes; leave the axis unreported
        # rather than emitting a numerically meaningless direction.
        if norm > 1e-8:
            axis = vec / norm

    speeds = steps * fps if steps.size else np.zeros(1)
    offset = 0 if event_frames_are_window_local else start

    return MotionDescriptor(
        start=start,
        stop=stop,
        fps=fps,
        translation=translation.astype(np.float64),
        distance_m=distance,
        path_length_m=path_length,
        dominant_axis=dominant_axis,
        direction=direction,
        rotation_rad=rotation,
        rotation_axis=axis,
        gripper_start=float(gripper[0]),
        gripper_stop=float(gripper[-1]),
        gripper_events=find_gripper_events(gripper, fps, offset=offset),
        peak_speed_ms=float(speeds.max()),
        mean_speed_ms=float(speeds.mean()),
    )
