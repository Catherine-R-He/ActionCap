"""Per-dataset field mappings.

The DROID LeRobot conversions do NOT share a schema. Video keys are renamed,
the state vector is packed differently, and some columns exist but are never
populated. Each conversion therefore needs an explicit spec rather than
duck-typing at load time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FieldRef:
    """A canonical quantity, located in a parquet column (optionally a slice of it)."""

    column: str
    start: int | None = None
    stop: int | None = None

    def slice_of(self, arr):
        if self.start is None and self.stop is None:
            return arr
        return arr[..., self.start : self.stop]


@dataclass(frozen=True)
class DatasetSpec:
    """How to read one LeRobot conversion.

    Attributes:
        cameras: canonical camera name -> LeRobot video key.
        ee_pose: 6-DoF end-effector pose (x, y, z, roll, pitch, yaw) in ROBOT BASE
            frame, metres and radians.
        gripper: scalar gripper aperture, normalised 0 (open) .. 1 (closed).
        extrinsics: canonical camera name -> column holding a 6-DoF camera pose.
            Present in the schema does not mean populated -- see `has_extrinsics`.
        instruction_columns: per-frame natural-language instruction columns, if any.
        trust_cartesian_velocity: whether ``action.cartesian_velocity`` carries
            physical m/s. False for every DROID conversion checked so far: the
            column is a normalised command clipped to [-1, 1], off from the
            finite difference of the metric pose by an inconsistent per-axis
            factor of 2-5x. Derive velocity from ``ee_pose`` instead.
    """

    name: str
    cameras: dict[str, str]
    ee_pose: FieldRef
    gripper: FieldRef
    fps: float
    extrinsics: dict[str, str] = field(default_factory=dict)
    instruction_columns: tuple[str, ...] = ()
    success_column: str | None = None
    trust_cartesian_velocity: bool = False
    #: Name of a derivation in DERIVATIONS, for datasets whose pose and grip
    #: cannot be read by slicing a column. EgoDex stores each joint as a 4x4
    #: transform and has no gripper at all, so both have to be computed. Held as
    #: a string rather than a callable so the spec stays picklable for the
    #: multiprocessing pool in dump_annotations.
    derive: str | None = None
    #: Extra columns a derivation reads. state_columns must know about them or
    #: the loader will not fetch them and the derivation fails at runtime.
    derive_columns: tuple[str, ...] = ()
    #: True when larger gripper values mean MORE OPEN. DROID reports a normalised
    #: closure (0 open, 1 closed); UMI reports finger width in metres, so its
    #: sign is reversed. Left unflipped, every grasp reads as a release and every
    #: caption is confidently backwards.
    gripper_is_width: bool = False
    # True when meta/episodes `episode_index` restarts at 0 inside every data
    # file (and `dataset_from/to_index` count episodes, not frames), as in
    # cadene/droid_1.0.1_v30. The loader then numbers episodes globally in
    # sorted (data chunk, data file) order and derives frame ranges from the
    # cumulative `length` column.
    episode_index_file_local: bool = False

    @property
    def state_columns(self) -> list[str]:
        cols = {self.ee_pose.column, self.gripper.column}
        cols.update(self.derive_columns)
        cols.update(self.extrinsics.values())
        cols.update(self.instruction_columns)
        if self.success_column:
            cols.add(self.success_column)
        return sorted(cols)


# The primary training set: MolmoAct2's filtered DROID (74,604 successful episodes,
# 17.76M frames, 15 fps). Rich decomposed action columns, 3 NL instructions.
# camera_extrinsics.* columns exist but are IDENTICALLY ZERO.
MOLMOACT2_DROID = DatasetSpec(
    name="molmoact2_droid",
    cameras={
        "exterior_1": "observation.images.exterior_1_left",
        "exterior_2": "observation.images.exterior_2_left",
        "wrist": "observation.images.wrist_left",
    },
    ee_pose=FieldRef("observation.state.cartesian_position"),
    gripper=FieldRef("observation.state.gripper_position"),
    fps=15.0,
    extrinsics={
        "exterior_1": "camera_extrinsics.exterior_1_left",
        "exterior_2": "camera_extrinsics.exterior_2_left",
        "wrist": "camera_extrinsics.wrist_left",
    },
    instruction_columns=(
        "language_instruction",
        "language_instruction_2",
        "language_instruction_3",
    ),
    success_column="is_episode_successful",
)

# cadene/droid_1.0.1 -- same schema, unfiltered (95,600 episodes), and the only
# conversion found with POPULATED camera_extrinsics. We pull its parquets without
# videos purely as an extrinsics/provenance source to join onto MolmoAct2.
DROID_1_0_1 = DatasetSpec(
    name="droid_1.0.1",
    cameras={
        "exterior_1": "observation.images.exterior_1_left",
        "exterior_2": "observation.images.exterior_2_left",
        "wrist": "observation.images.wrist_left",
    },
    ee_pose=FieldRef("observation.state.cartesian_position"),
    gripper=FieldRef("observation.state.gripper_position"),
    fps=15.0,
    extrinsics={
        "exterior_1": "camera_extrinsics.exterior_1_left",
        "exterior_2": "camera_extrinsics.exterior_2_left",
        "wrist": "camera_extrinsics.wrist_left",
    },
    instruction_columns=(
        "language_instruction",
        "language_instruction_2",
        "language_instruction_3",
    ),
    success_column="is_episode_successful",
)

# cadene/droid_1.0.1_v30 -- 95,584 episodes, v3.0 packed layout, unfiltered, with
# videos. Meta quirk: `episode_index` is file-local, so
# `episode_index_file_local` is set. See the flag's comment.
DROID_1_0_1_V30 = DatasetSpec(
    name="droid_1.0.1_v30",
    episode_index_file_local=True,
    cameras={
        "exterior_1": "observation.images.exterior_1_left",
        "exterior_2": "observation.images.exterior_2_left",
        "wrist": "observation.images.wrist_left",
    },
    ee_pose=FieldRef("observation.state.cartesian_position"),
    gripper=FieldRef("observation.state.gripper_position"),
    fps=15.0,
    extrinsics={
        "exterior_1": "camera_extrinsics.exterior_1_left",
        "exterior_2": "camera_extrinsics.exterior_2_left",
        "wrist": "camera_extrinsics.wrist_left",
    },
    instruction_columns=(
        "language_instruction",
        "language_instruction_2",
        "language_instruction_3",
    ),
    success_column="is_episode_successful",
)

# lerobot/droid_100 -- 100-episode smoke-test sample. Different video key names and
# a flat 7-vector state; no decomposed action columns, no extrinsics.
DROID_100 = DatasetSpec(
    name="droid_100",
    cameras={
        "exterior_1": "observation.images.exterior_image_1_left",
        "exterior_2": "observation.images.exterior_image_2_left",
        "wrist": "observation.images.wrist_image_left",
    },
    ee_pose=FieldRef("observation.state", 0, 6),
    gripper=FieldRef("observation.state", 6, 7),
    fps=15.0,
)

# UMI: handheld gripper, egocentric GoPro, 6-DoF pose recovered by SLAM. The
# state vector is [x, y, z, rx, ry, rz, gripper_width_m] -- the same quantities
# DROID logs, from a human hand rather than an arm, which is what makes it a
# held-out test set in the target domain rather than merely another dataset.
UMI_CUP = DatasetSpec(
    name="umi_cup_wild",
    cameras={"exterior_1": "observation.image"},
    ee_pose=FieldRef("observation.state", 0, 6),
    gripper=FieldRef("observation.state", 6, 7),
    fps=10.0,
    gripper_is_width=True,
)

# FastUMI (arXiv:2510.08022): the same handheld-gripper idea as UMI, recorded on
# a different rig and, crucially, across many tasks rather than one. Ships as one
# LeRobot v2.1 dataset per task under single_arm/<task>/, so the spec is passed
# explicitly rather than resolved from the directory name.
#
# The state vector is [x, y, z, roll, pitch, yaw, gripper], the same layout
# umi_cup_wild uses, with pose expressed relative to the first frame of the
# episode. Gripper is an aperture, larger when more open, so the same width
# inversion applies.
FASTUMI = DatasetSpec(
    name="fastumi",
    cameras={"exterior_1": "observation.images.camera_rgb_image"},
    ee_pose=FieldRef("observation.state", 0, 6),
    gripper=FieldRef("observation.state", 6, 7),
    fps=20.0,
    gripper_is_width=True,
)

SPECS: dict[str, DatasetSpec] = {
    s.name: s for s in (MOLMOACT2_DROID, DROID_1_0_1, DROID_1_0_1_V30,
                        DROID_100, UMI_CUP, FASTUMI)
}

# Resolve a spec from a dataset root directory name.
_DIR_TO_SPEC = {
    "molmoact2_droid": "molmoact2_droid",
    "droid_1.0.1_meta": "droid_1.0.1",
    "droid_1.0.1_v30": "droid_1.0.1_v30",
    "droid_100": "droid_100",
    "umi_cup_wild": "umi_cup_wild",
}


def spec_for_root(root) -> DatasetSpec:
    """Best-effort spec lookup from a dataset directory name."""
    from pathlib import Path

    key = _DIR_TO_SPEC.get(Path(root).name)
    if key is None:
        raise KeyError(
            f"No DatasetSpec registered for {root!r}. "
            f"Known roots: {sorted(_DIR_TO_SPEC)}. Pass spec= explicitly."
        )
    return SPECS[key]


# --------------------------------------------------------------------------- #
# Derived state, for datasets that do not store pose and grip as plain columns.

def _translation(mat: "np.ndarray") -> "np.ndarray":
    """Translation column of a batch of 4x4 transforms, shape (T, 3)."""
    m = mat.reshape(mat.shape[0], 4, 4)
    return m[:, :3, 3]


def _rpy_from_matrix(mat: "np.ndarray") -> "np.ndarray":
    """Roll, pitch, yaw from the rotation block, matching motion.rpy_to_matrix."""
    import numpy as np

    m = mat.reshape(mat.shape[0], 4, 4)[:, :3, :3]
    sy = -np.clip(m[:, 2, 0], -1.0, 1.0)
    pitch = np.arcsin(sy)
    roll = np.arctan2(m[:, 2, 1], m[:, 2, 2])
    yaw = np.arctan2(m[:, 1, 0], m[:, 0, 0])
    return np.stack([roll, pitch, yaw], axis=1)


#: Thumb-to-index distances bracketing a pinch, in metres. Measured on EgoDex,
#: where the distance sits around 3.5 to 4.5 cm with the hand relaxed and falls
#: to about 2 cm when the fingers close on something.
PINCH_OPEN_M = 0.048
PINCH_CLOSED_M = 0.026
#: Frames of smoothing. A hand at 30 fps jitters constantly and every wobble
#: would otherwise become a grasp.
PINCH_SMOOTH = 7


def derive_egodex(cols: dict, lo: int, hi: int):
    """End-effector pose and a pinch aperture for EgoDex.

    The wrist transform gives the pose. There is no gripper on a human hand, so
    the thumb-to-index distance stands in for one.

    Two things differ from a real gripper and both matter. The hand jitters, so
    the distance is smoothed first. And a hand has no fixed open position the
    way a gripper does, so the closure is computed against ABSOLUTE anchors
    rather than against the episode's own range. Normalising per episode turns a
    3.5 cm resting baseline into a mid-scale value and every small wobble then
    crosses the threshold, which produced captions that opened and closed the
    hand half a dozen times in three seconds.
    """
    import numpy as np

    def arr(name):
        a = np.asarray(cols[name][lo:hi], dtype=np.float32)
        return a.reshape(a.shape[0], -1)

    hand = arr("observation.state.rightHand")
    pose = np.concatenate([_translation(hand), _rpy_from_matrix(hand)], axis=1)
    pinch = np.linalg.norm(
        _translation(arr("observation.state.rightThumbTip"))
        - _translation(arr("observation.state.rightIndexFingerTip")), axis=1)

    if pinch.size >= PINCH_SMOOTH:
        k = np.ones(PINCH_SMOOTH) / PINCH_SMOOTH
        pad = PINCH_SMOOTH // 2
        padded = np.pad(pinch, pad, mode="edge")
        pinch = np.convolve(padded, k, mode="valid")[: pinch.size]

    closure = (PINCH_OPEN_M - pinch) / (PINCH_OPEN_M - PINCH_CLOSED_M)
    return pose.astype(np.float32), np.clip(closure, 0.0, 1.0).astype(np.float32)


DERIVATIONS = {"egodex": derive_egodex}

#: EgoDex: egocentric video from a head-mounted camera, human hands, many tasks.
#: Pose comes from the wrist transform and the gripper from a pinch distance,
#: so the same derivation and the same evaluation apply to human demonstrations
#: with no robot anywhere in the recording.
EGODEX = DatasetSpec(
    name="egodex",
    cameras={"exterior_1": "observation.images.camera"},
    ee_pose=FieldRef("observation.state.rightHand"),
    gripper=FieldRef("observation.state.rightThumbTip"),
    fps=30.0,
    derive="egodex",
    derive_columns=("observation.state.rightHand",
                    "observation.state.rightThumbTip",
                    "observation.state.rightIndexFingerTip"),
)

SPECS[EGODEX.name] = EGODEX
_DIR_TO_SPEC["egodex"] = "egodex"
