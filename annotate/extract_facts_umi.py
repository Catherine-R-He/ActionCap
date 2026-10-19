#!/usr/bin/env python
"""Annotate the FastUMI sample, which ships as one LeRobot dataset per task.

    python annotate/extract_facts_umi.py --out data/derived/captions/fastumi_all.jsonl \
        --split-out data/derived/splits/fastumi_val_episodes.txt --target 1000

FastUMI is the transfer benchmark. It has twelve tasks, sampled evenly, so a
mismatched episode is a different activity. A single-task set would put the
chance floor close to the ceiling.

Episode ids collide across tasks, so they are offset by subset ordinal, and every record carries the task it came from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from actioncap.data import LeRobotDataset
from actioncap.data.compose import annotate
from actioncap.data.specs import SPECS

STRIDE = 10_000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("FASTUMI_ROOT", "data/fastumi/single_arm"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-out", help="write the balanced episode ids here")
    ap.add_argument("--target", type=int, default=1000,
                    help="size of the balanced split, spread evenly over tasks")
    a = ap.parse_args()

    subsets = sorted(p.parent.parent for p in Path(a.root).glob("*/meta/info.json"))
    if not subsets:
        print(f"no task subsets under {a.root}", file=sys.stderr)
        return 1
    print(f"{len(subsets)} tasks")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[int]] = defaultdict(list)
    n = usable = pts = 0
    with open(a.out, "w") as fh:
        for k, sub in enumerate(subsets):
            ds = LeRobotDataset(str(sub), spec=SPECS["fastumi"])
            got = 0
            for e in ds.episodes:
                # Only a sample of each task was downloaded, and one task's
                # video upload is incomplete upstream, so require BOTH the
                # parquet and every camera's mp4. Annotating an episode whose
                # video is missing would put a row in the benchmark that no
                # captioner can ever answer.
                if not Path(e.data_file).is_file():
                    continue
                if not all(Path(v[0]).is_file() for v in e.video.values()):
                    continue
                gid = k * STRIDE + e.episode_index
                try:
                    pose, grip, extras = ds.read_state(e.episode_index)
                    ann = annotate(pose, grip, ds.fps, gid,
                                   extras.get("instructions") or e.tasks)
                except Exception as exc:
                    print(f"  skip {sub.name}/{e.episode_index}: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
                    continue
                rec = ann.to_dict()
                rec["task"] = sub.name
                rec["local_episode_index"] = e.episode_index
                rec["subset_root"] = str(sub)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                got += 1
                pts += len(ann.points)
                if ann.usable:
                    usable += 1
                    by_task[sub.name].append(gid)
            print(f"  {sub.name:38s} {got:>4} annotated", flush=True)

    print(f"\nwrote {n:,} records from {len(subsets)} tasks to {a.out}")
    print(f"  usable {usable:,}   scorable points {pts:,}")

    if a.split_out:
        # Round-robin across tasks so the split stays balanced even when a task
        # yields fewer usable episodes than its share.
        per = [sorted(v) for _, v in sorted(by_task.items())]
        picked: list[int] = []
        i = 0
        while len(picked) < a.target and any(len(v) > i for v in per):
            for v in per:
                if len(v) > i and len(picked) < a.target:
                    picked.append(v[i])
            i += 1
        Path(a.split_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.split_out, "w") as fh:
            for e in sorted(picked):
                fh.write(f"{e}\n")
        counts = {t: sum(1 for e in picked if e // STRIDE == k)
                  for k, t in enumerate(sorted(by_task))}
        print(f"\nsplit of {len(picked)} -> {a.split_out}")
        print("  per task: " + ", ".join(f"{t.split('_')[0]}={c}"
                                         for t, c in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
