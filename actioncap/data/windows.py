"""Choosing which temporal windows to caption.

Two families, and the mixture matters:

**Primitive-aligned** windows are cut at action-log discontinuities -- gripper
events and pauses in end-effector speed -- so each covers one coherent motion.
These give clean, well-formed captions.

**Random** windows are sampled with arbitrary bounds, including ones that bisect
a motion or straddle two. These are what actually teach the "caption any cut on
demand" ability. Training only on primitive-aligned windows would produce a model
that silently fails on the capability the project is built around, so the default
plan mixes both.

Sampling only needs the action log, not pixels, so a plan for the whole dataset
can be built cheaply up front (`decode_video=False`) and the expensive video
decode done only for the windows actually chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import GRIPPER_CLOSED, GRIPPER_HYSTERESIS


@dataclass(frozen=True)
class WindowPlan:
    """One window to caption."""

    episode_index: int
    start: int
    stop: int
    kind: str  # "primitive" | "random"

    @property
    def length(self) -> int:
        return self.stop - self.start


def _speed(ee_pose: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame end-effector speed in m/s, from metric pose (not action columns)."""
    xyz = np.asarray(ee_pose, dtype=np.float64)[:, :3]
    if xyz.shape[0] < 2:
        return np.zeros(xyz.shape[0])
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * fps
    return np.concatenate([step[:1], step])


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or x.size < k:
        return x
    kernel = np.ones(k) / k
    return np.convolve(x, kernel, mode="same")


def find_cut_points(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    *,
    pause_quantile: float = 0.25,
    min_gap: int = 8,
    smooth_frames: int = 5,
) -> list[int]:
    """Frame indices where a new motion primitive plausibly begins.

    Cuts at gripper threshold crossings (which are unambiguous) and at local
    minima of smoothed end-effector speed that fall in the slowest
    `pause_quantile` of the episode (the robot slowing to a near-stop between
    reaches). Cuts closer together than `min_gap` frames are merged.
    """
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    n = gripper.shape[0]
    if n < 2:
        return []

    cuts: set[int] = set()

    hi, lo = GRIPPER_CLOSED + GRIPPER_HYSTERESIS / 2, GRIPPER_CLOSED - GRIPPER_HYSTERESIS / 2
    state = "closed" if gripper[0] >= GRIPPER_CLOSED else "open"
    for i in range(1, n):
        if state == "open" and gripper[i] >= hi:
            state = "closed"
            cuts.add(i)
        elif state == "closed" and gripper[i] <= lo:
            state = "open"
            cuts.add(i)

    v = _smooth(_speed(ee_pose, fps), smooth_frames)
    if v.size >= 3:
        thresh = float(np.quantile(v, pause_quantile))
        interior = np.arange(1, v.size - 1)
        is_min = (v[interior] <= v[interior - 1]) & (v[interior] <= v[interior + 1])
        cuts.update(int(i) for i in interior[is_min & (v[interior] <= thresh)])

    ordered = sorted(cuts)
    merged: list[int] = []
    for c in ordered:
        if not merged or c - merged[-1] >= min_gap:
            merged.append(c)
    return merged


def primitive_windows(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    episode_index: int,
    *,
    min_len: int = 12,
    max_len: int = 150,
    **cut_kwargs,
) -> list[WindowPlan]:
    """Consecutive spans between cut points, filtered to a usable length."""
    n = int(np.asarray(gripper).reshape(-1).shape[0])
    bounds = [0, *find_cut_points(ee_pose, gripper, fps, **cut_kwargs), n]
    out: list[WindowPlan] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_len:
            continue
        # Long spans are chopped rather than dropped; a 40 s reach is still data.
        while b - a > max_len:
            out.append(WindowPlan(episode_index, a, a + max_len, "primitive"))
            a += max_len
        if b - a >= min_len:
            out.append(WindowPlan(episode_index, a, b, "primitive"))
    return out


def random_windows(
    episode_length: int,
    episode_index: int,
    count: int,
    rng: np.random.Generator,
    *,
    min_len: int = 12,
    max_len: int = 150,
) -> list[WindowPlan]:
    """Uniformly-placed windows with uniformly-sampled length.

    Deliberately unaligned to anything: these are the windows that bisect
    motions, and they are the point.
    """
    if episode_length < min_len:
        return []
    hi = min(max_len, episode_length)
    out: list[WindowPlan] = []
    for _ in range(count):
        length = int(rng.integers(min_len, hi + 1))
        start = int(rng.integers(0, episode_length - length + 1))
        out.append(WindowPlan(episode_index, start, start + length, "random"))
    return out


def plan_episode(
    ee_pose: np.ndarray,
    gripper: np.ndarray,
    fps: float,
    episode_index: int,
    rng: np.random.Generator,
    *,
    random_ratio: float = 0.5,
    min_len: int = 12,
    max_len: int = 150,
    max_windows: int | None = None,
) -> list[WindowPlan]:
    """Primitive-aligned windows plus a proportional number of random ones.

    `random_ratio` is the fraction of the returned plan that is random: 0.5 means
    roughly one random window per primitive window.
    """
    prim = primitive_windows(
        ee_pose, gripper, fps, episode_index, min_len=min_len, max_len=max_len
    )
    n_rand = (
        int(round(len(prim) * random_ratio / max(1e-9, 1.0 - random_ratio)))
        if random_ratio < 1.0
        else max(1, len(prim))
    )
    length = int(np.asarray(gripper).reshape(-1).shape[0])
    rand = random_windows(
        length, episode_index, n_rand, rng, min_len=min_len, max_len=max_len
    )
    plan = prim + rand
    if max_windows is not None and len(plan) > max_windows:
        idx = rng.choice(len(plan), size=max_windows, replace=False)
        plan = [plan[i] for i in sorted(idx)]
    return plan
