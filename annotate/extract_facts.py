#!/usr/bin/env python
"""Write stage 1-2 annotations to JSONL, one record per episode.

    # a browsable sample
    python annotate/extract_facts.py --limit 200 \
        --out data/derived/captions/sample.jsonl

    # the whole dataset (~70k records, a couple of minutes on 16 workers)
    python annotate/extract_facts.py \
        --out data/derived/captions/all.jsonl

Each line is a full EpisodeAnnotation: both caption renderings, the ordered
scorable points, the instructions, and the usable flag. Unusable episodes are
written too with `usable: false` unless --skip-unusable is passed, so the
dropped set stays auditable.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from actioncap.data.compose import annotate

INSTR_COLS = ("language_instruction", "language_instruction_2", "language_instruction_3")


def _file_records(args) -> list[str]:
    path, fps, limit, spec, ep_tasks = args
    have = set(pq.ParquetFile(path).schema_arrow.names)
    cols = {"episode_index", spec.ee_pose.column, spec.gripper.column}
    cols.update(INSTR_COLS)
    d = pq.read_table(path, columns=[c for c in sorted(cols) if c in have]).to_pydict()
    ei = np.array(d["episode_index"])
    pose = spec.ee_pose.slice_of(
        np.array(d[spec.ee_pose.column], dtype=np.float32))
    grip = np.array(d[spec.gripper.column], dtype=np.float32)
    if grip.ndim > 1:
        grip = spec.gripper.slice_of(grip)
    grip = grip.reshape(-1)
    if spec.gripper_is_width:
        # Width -> closure, per episode, so 0 is open and 1 is closed as the
        # descriptors assume. See specs.gripper_is_width.
        out_g = np.zeros_like(grip)
        for u in np.unique(ei):
            m = ei == u
            seg = grip[m]
            lo, hi = float(seg.min()), float(seg.max())
            out_g[m] = (hi - seg) / (hi - lo) if hi > lo else 0.0
        grip = out_g
    uq = np.unique(ei)
    starts = np.searchsorted(ei, uq, side="left").tolist() + [len(ei)]

    tasks: dict[int, str] = {}
    out: list[str] = []
    for k, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        if limit is not None and len(out) >= limit:
            break
        if b - a < 12:
            continue
        instr = [d[c][a] for c in INSTR_COLS if c in d and d[c][a]]
        if not instr:
            # Not every conversion carries per-frame instruction columns. UMI
            # keeps the task in meta/episodes instead. Without this fallback
            # its captions lose their task line and every grounding target.
            instr = [t for t in ep_tasks.get(int(uq[k]), []) if t and t.strip()]
        ann = annotate(pose[a:b], grip[a:b], fps, int(uq[k]), instr)
        out.append(json.dumps(ann.to_dict(), ensure_ascii=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="episodes per shard, for a quick sample")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fps", type=float, default=None,
                    help="default: the dataset spec's fps")
    ap.add_argument("--skip-unusable", action="store_true")
    a = ap.parse_args()

    from actioncap.data.specs import spec_for_root
    spec = spec_for_root(a.root)
    files = sorted(glob.glob(f"{a.root}/data/*/*.parquet")) or \
        sorted(glob.glob(f"{a.root}/data/**/*.parquet", recursive=True))
    if not files:
        print(f"no parquet shards under {a.root}", file=sys.stderr)
        return 1
    if a.fps is None:
        a.fps = spec.fps
    if a.limit:
        # A sample should span scenes and tasks, not just the first shard.
        per = max(1, a.limit // min(len(files), 20))
        files, limit = files[:20], per
    else:
        limit = None

    with Pool(a.workers) as pool:
        from actioncap.data import LeRobotDataset
        try:
            ep_tasks = {e.episode_index: e.tasks
                        for e in LeRobotDataset(a.root, spec=spec).episodes}
        except Exception:
            ep_tasks = {}
        chunks = pool.map(_file_records,
                          [(f, a.fps, limit, spec, ep_tasks) for f in files])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = usable = points = 0
    with out.open("w") as fh:
        for chunk in chunks:
            for line in chunk:
                rec = json.loads(line)
                if a.skip_unusable and not rec["usable"]:
                    continue
                fh.write(line + "\n")
                n += 1
                usable += bool(rec["usable"])
                points += len(rec["points"])

    print(f"wrote {n:,} records to {out}")
    print(f"  usable        : {usable:,}   unusable: {n - usable:,}")
    print(f"  scorable points: {points:,}")
    print(f"  size          : {out.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
