"""Reader for LeRobot-format robot datasets, built for arbitrary-window access.

Two structural facts drive this design, both verified against the files rather
than assumed:

1. **Episodes are packed, not per-file.** A single ``data/chunk-*/file-*.parquet``
   holds hundreds of episodes (1,454 in MolmoAct2-DROID's first file) and a single
   ``videos/<key>/chunk-*/file-*.mp4`` concatenates the matching episodes into one
   ~36-minute stream. An episode is a *row range* plus a *timestamp range*, both
   recorded in ``meta/episodes/``. Nothing can be located by filename alone.

2. **Windows must be addressed by frame index, not by float time.** Comparing
   decoded PTS against ``to_timestamp`` directly over-reads by one frame at
   episode boundaries (the final frame lands exactly on the bound). All slicing
   here converts to integer frame indices first.

Video is AV1; PyAV seeks it fine (~0.6 s to reach the end of a 36-minute file,
600-900 frames/s decode), so random-window reads do not need a pre-extraction pass.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .specs import DatasetSpec, spec_for_root


@dataclass
class EpisodeIndex:
    """Where one episode's rows and video segments live."""

    episode_index: int
    length: int
    tasks: list[str]
    data_file: str
    #: Row range WITHIN `data_file`. LeRobot's `dataset_from_index` is a global
    #: offset across every shard, so it must be rebased per file before it can
    #: index a single file's columns.
    row_start: int
    row_stop: int
    # canonical camera -> (mp4 path, first frame of this episode within that mp4)
    video: dict[str, tuple[str, int]]

    def __len__(self) -> int:
        return self.length


@dataclass
class Window:
    """A decoded temporal window: pixels plus synchronised proprioception."""

    episode_index: int
    start: int
    stop: int
    fps: float
    frames: dict[str, np.ndarray]  # camera -> (T, H, W, 3) uint8
    ee_pose: np.ndarray  # (T, 6) x,y,z,roll,pitch,yaw -- metres/radians, base frame
    gripper: np.ndarray  # (T,) 0 open .. 1 closed
    instructions: list[str]
    extrinsics: dict[str, np.ndarray]  # camera -> (T, 6); empty if unpopulated

    @property
    def num_frames(self) -> int:
        return self.stop - self.start

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.fps


class LeRobotDataset:
    """Random-access reader over a LeRobot v2.1/v3.0 dataset directory."""

    def __init__(self, root: str | os.PathLike, spec: DatasetSpec | None = None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset root does not exist: {self.root}")
        self.spec = spec if spec is not None else spec_for_root(self.root)
        self.fps = self.spec.fps
        self._table_cache: dict[str, dict] = {}

    # ---------------------------------------------------------------- index

    @cached_property
    def episodes(self) -> list[EpisodeIndex]:
        meta_files = sorted(
            glob.glob(str(self.root / "meta" / "episodes" / "**" / "*.parquet"),
                      recursive=True)
        )
        if not meta_files:
            legacy = self.root / "meta" / "episodes.jsonl"
            if legacy.is_file():
                return self._episodes_v21(legacy)
            raise FileNotFoundError(
                f"no meta/episodes/**.parquet or meta/episodes.jsonl under "
                f"{self.root}; the dataset download may be incomplete"
            )

        out: list[EpisodeIndex] = []
        vid_keys = self.spec.cameras
        # For conversions whose meta `episode_index` is file-local (and whose
        # `dataset_from/to_index` count episodes, not frames), episodes are
        # numbered globally in sorted (data chunk, data file) order and frame
        # ranges come from the cumulative `length` column. All other specs use
        # the meta's own indices verbatim.
        file_local = self.spec.episode_index_file_local
        next_global = 0
        file_row_base: dict[tuple[int, int], int] = {}
        for mf in meta_files:
            tbl = pq.read_table(mf)
            want = ["episode_index", "length", "tasks",
                    "data/chunk_index", "data/file_index",
                    "dataset_from_index", "dataset_to_index"]
            for key in vid_keys.values():
                want += [f"videos/{key}/chunk_index", f"videos/{key}/file_index",
                         f"videos/{key}/from_timestamp"]
            present = [c for c in want if c in tbl.column_names]
            d = tbl.select(present).to_pydict()

            for i in range(tbl.num_rows):
                video: dict[str, tuple[str, int]] = {}
                for cam, key in vid_keys.items():
                    ck = f"videos/{key}/chunk_index"
                    if ck not in d:
                        continue
                    path = self.root / "videos" / key / \
                        f"chunk-{d[ck][i]:03d}" / f"file-{d[f'videos/{key}/file_index'][i]:03d}.mp4"
                    base = int(round(d[f"videos/{key}/from_timestamp"][i] * self.fps))
                    video[cam] = (str(path), base)

                data_key = (int(d["data/chunk_index"][i]),
                            int(d["data/file_index"][i]))
                length = int(d["length"][i])
                if file_local:
                    row_start = file_row_base.get(data_key, 0)
                    row_stop = row_start + length
                    file_row_base[data_key] = row_stop
                    ep_id = next_global
                    next_global += 1
                else:
                    row_start = int(d["dataset_from_index"][i])
                    row_stop = int(d["dataset_to_index"][i])
                    ep_id = int(d["episode_index"][i])

                out.append(EpisodeIndex(
                    episode_index=ep_id,
                    length=length,
                    tasks=list(d["tasks"][i]) if d.get("tasks") else [],
                    data_file=str(
                        self.root / "data"
                        / f"chunk-{data_key[0]:03d}"
                        / f"file-{data_key[1]:03d}.parquet"
                    ),
                    row_start=row_start,
                    row_stop=row_stop,
                    video=video,
                ))
        out.sort(key=lambda e: e.episode_index)

        # `dataset_from_index` counts rows across the WHOLE dataset, but reads
        # only ever load one shard, so the offsets have to be rebased against
        # each file's own first row. Left global, every shard after the first
        # indexes past the end of its columns.
        base: dict[str, int] = {}
        for e in out:
            b = base.get(e.data_file)
            base[e.data_file] = e.row_start if b is None else min(b, e.row_start)
        for e in out:
            off = base[e.data_file]
            e.row_start -= off
            e.row_stop -= off
        return out

    def _episodes_v21(self, meta: Path) -> list[EpisodeIndex]:
        """Episode index for the older one-file-per-episode layout.

        v2.1 keeps each episode in its own parquet and its own mp4, so the row
        range is the whole file and the video offset is zero. That makes it the
        easy case: everything the packed v3.0 layout needs `meta/episodes/` for
        is implied by the filename. Only the episode length has to be read, and
        `meta/episodes.jsonl` carries it.
        """
        out: list[EpisodeIndex] = []
        with meta.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                ep = int(r["episode_index"])
                chunk = ep // self._chunks_size
                tasks = r.get("tasks") or []
                if isinstance(tasks, str):
                    tasks = [tasks]
                video = {
                    cam: (str(self.root / "videos" / f"chunk-{chunk:03d}" / key
                              / f"episode_{ep:06d}.mp4"), 0)
                    for cam, key in self.spec.cameras.items()
                }
                length = int(r["length"])
                out.append(EpisodeIndex(
                    episode_index=ep,
                    length=length,
                    tasks=list(tasks),
                    data_file=str(self.root / "data" / f"chunk-{chunk:03d}"
                                  / f"episode_{ep:06d}.parquet"),
                    row_start=0,
                    row_stop=length,
                    video=video,
                ))
        out.sort(key=lambda e: e.episode_index)
        return out

    @cached_property
    def _chunks_size(self) -> int:
        """Episodes per chunk directory, from meta/info.json (default 1000)."""
        info = self.root / "meta" / "info.json"
        if info.is_file():
            try:
                return int(json.loads(info.read_text()).get("chunks_size", 1000))
            except (ValueError, TypeError):
                pass
        return 1000

    @cached_property
    def _by_id(self) -> dict[int, EpisodeIndex]:
        return {e.episode_index: e for e in self.episodes}

    def __len__(self) -> int:
        return len(self.episodes)

    def episode(self, episode_index: int) -> EpisodeIndex:
        try:
            return self._by_id[episode_index]
        except KeyError:
            raise KeyError(f"episode {episode_index} not in {self.spec.name}") from None

    # ------------------------------------------------------------- proprio

    def _columns(self, data_file: str, columns: list[str]) -> dict:
        """Read and cache columns of one packed parquet file."""
        cache_key = data_file
        cached = self._table_cache.get(cache_key)
        if cached is None or not set(columns) <= cached.keys():
            need = set(columns) | set(cached or {})
            # NB: ParquetFile.schema is the *parquet* schema, whose .names are
            # leaf paths ('element' for every list column). Arrow field names
            # are the ones that match our specs.
            available = set(pq.ParquetFile(data_file).schema_arrow.names)
            missing = need - available
            need = sorted(need & available)
            if not need:
                raise KeyError(
                    f"none of {sorted(missing)} exist in {data_file}; "
                    "the DatasetSpec does not match this dataset"
                )
            cached = pq.read_table(data_file, columns=need).to_pydict()
            # Keep only one file resident; these are ~360k rows each.
            self._table_cache = {cache_key: cached}
        return cached

    def read_state(self, episode_index: int, start: int = 0, stop: int | None = None):
        """Proprioception for a window. Returns (ee_pose, gripper, extras)."""
        ep = self.episode(episode_index)
        start, stop = self._clamp(ep, start, stop)
        cols = self._columns(ep.data_file, self.spec.state_columns)

        lo, hi = ep.row_start + start, ep.row_start + stop
        sp = self.spec

        if sp.derive:
            from .specs import DERIVATIONS
            pose, grip = DERIVATIONS[sp.derive](cols, lo, hi)
        else:
            pose = sp.ee_pose.slice_of(
                np.asarray(cols[sp.ee_pose.column][lo:hi], dtype=np.float32)
            )
            grip = np.asarray(cols[sp.gripper.column][lo:hi], dtype=np.float32)
            if grip.ndim > 1:
                grip = sp.gripper.slice_of(grip)
            grip = grip.reshape(-1)
        if sp.gripper_is_width and grip.size:
            # Convert an aperture to the closure convention the descriptors
            # assume, where zero is open and one is closed, using the episode's
            # own extremes since the absolute range is hardware specific.
            lo_w, hi_w = float(grip.min()), float(grip.max())
            grip = ((hi_w - grip) / (hi_w - lo_w)) if hi_w > lo_w else np.zeros_like(grip)

        extras: dict = {}
        for cam, col in sp.extrinsics.items():
            if col in cols:
                extras.setdefault("extrinsics", {})[cam] = np.asarray(
                    cols[col][lo:hi], dtype=np.float32
                )
        instr = []
        for col in sp.instruction_columns:
            if col in cols and cols[col][lo]:
                instr.append(cols[col][lo])
        extras["instructions"] = instr or list(ep.tasks)
        return pose, grip, extras

    def gripper_span_by_episode(self) -> dict[int, float]:
        """Per-episode gripper range, reading each shard's column once.

        Calling read_state() per episode costs a python-level slice per
        episode and re-walks every shard, which adds minutes of startup on
        each DDP rank. One column read per shard, sliced with numpy, takes
        seconds.
        """
        by_file: dict[str, list[EpisodeIndex]] = {}
        for e in self.episodes:
            by_file.setdefault(e.data_file, []).append(e)

        col = self.spec.gripper.column
        out: dict[int, float] = {}
        for path, eps in by_file.items():
            if not os.path.exists(path):
                continue
            arr = np.asarray(
                pq.read_table(path, columns=[col]).to_pydict()[col], dtype=np.float32)
            if arr.ndim > 1:
                arr = self.spec.gripper.slice_of(arr).reshape(-1)
            for e in eps:
                seg = arr[e.row_start:e.row_stop]
                # Span is sign-agnostic, so a width column needs no flip here --
                # but it must be normalised the same way to be comparable.
                if not seg.size:
                    out[e.episode_index] = 0.0
                    continue
                span = float(seg.max() - seg.min())
                out[e.episode_index] = 1.0 if (self.spec.gripper_is_width and span > 0) else span
        return out

    @cached_property
    def has_extrinsics(self) -> bool:
        """True only if extrinsics are actually populated, not merely declared.

        MolmoAct2-DROID declares camera_extrinsics.* and fills every row with
        zeros, so schema presence is not a usable signal.
        """
        if not self.spec.extrinsics or not self.episodes:
            return False
        _, _, extras = self.read_state(self.episodes[0].episode_index, 0,
                                       min(16, self.episodes[0].length))
        ext = extras.get("extrinsics") or {}
        return any(np.abs(v).max() > 0 for v in ext.values())

    # --------------------------------------------------------------- video

    @staticmethod
    def _decode(path: str, first: int, last: int, fps: float,
                wanted: set[int] | None = None, threads: int = 0) -> np.ndarray:
        """Decode absolute frames [first, last) from a packed mp4.

        `wanted` restricts which absolute indices are converted to arrays. The
        codec still walks the GOP, but to_ndarray (the YUV->RGB conversion) is
        the dominant cost, so converting 12 frames instead of a 900-frame
        episode keeps the data loader from starving the GPUs.
        """
        import av

        container = av.open(path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if threads:
            stream.thread_count = threads
        try:
            container.seek(int((first / fps) / stream.time_base),
                           stream=stream, backward=True, any_frame=False)
            out: list[np.ndarray] = []
            for frame in container.decode(stream):
                idx = int(round(float(frame.pts * stream.time_base) * fps))
                if idx < first:
                    continue
                if idx >= last:
                    break
                if wanted is not None and idx not in wanted:
                    continue
                out.append(frame.to_ndarray(format="rgb24"))
                if wanted is not None and len(out) == len(wanted):
                    break
        finally:
            container.close()
        if not out:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8)
        return np.stack(out)

    def _clamp(self, ep: EpisodeIndex, start: int, stop: int | None) -> tuple[int, int]:
        stop = ep.length if stop is None else stop
        start, stop = int(start), int(stop)
        if start < 0:
            start += ep.length
        if stop < 0:
            stop += ep.length
        start = max(0, min(start, ep.length))
        stop = max(start, min(stop, ep.length))
        return start, stop

    def read_window(
        self,
        episode_index: int,
        start: int = 0,
        stop: int | None = None,
        cameras: list[str] | tuple[str, ...] = ("exterior_1",),
        decode_video: bool = True,
        frame_indices=None,
    ) -> Window:
        """Read an arbitrary frame window [start, stop) of one episode.

        Frame indices are episode-local. Out-of-range values are clamped, and
        negative indices count from the end.
        """
        ep = self.episode(episode_index)
        start, stop = self._clamp(ep, start, stop)
        pose, grip, extras = self.read_state(episode_index, start, stop)

        # Training keeps a handful of frames per episode; decoding the whole
        # episode to discard 98% of it starves the GPUs.
        picks = None
        if frame_indices is not None:
            picks = np.asarray(frame_indices, dtype=int)
            picks = picks[(picks >= 0) & (picks < (stop - start))]
            pose, grip = pose[picks], grip[picks]

        frames: dict[str, np.ndarray] = {}
        if decode_video:
            for cam in cameras:
                if cam not in ep.video:
                    raise KeyError(
                        f"camera {cam!r} unavailable in {self.spec.name}; "
                        f"have {sorted(ep.video)}"
                    )
                path, base = ep.video[cam]
                wanted = (None if picks is None
                          else {int(base + start + i) for i in picks})
                frames[cam] = self._decode(path, base + start, base + stop,
                                           self.fps, wanted=wanted,
                                           threads=getattr(self, "video_decode_threads", 0))

        return Window(
            episode_index=episode_index,
            start=start,
            stop=stop,
            fps=self.fps,
            frames=frames,
            ee_pose=pose,
            gripper=grip,
            instructions=extras.get("instructions", []),
            extrinsics=extras.get("extrinsics", {}),
        )
