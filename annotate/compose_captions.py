#!/usr/bin/env python
"""Compose captions from grounding labels, in both renderings.

    # look at a handful
    python annotate/compose_captions.py --ground g12.jsonl --show --limit 12

    # write a corpus
    python annotate/compose_captions.py --ground data/derived/ground/all.jsonl \
        --out data/derived/captions/grounded.jsonl

`run_ground.py` returns labels, not captions. This turns them into prose, and it
is the only place the two renderings are produced, so a metric caption and its
qualitative twin always carry the same content and differ only in whether the
magnitudes are numbers.

Two alignments matter and both are easy to get wrong.

Labels come back indexed by POSITION in the point list that was sent, and long
episodes have a truncated list, so `point_orders` maps them back onto the full
one. Points that were never sent stay unlabelled, which falls back to the
template clause rather than dropping the fact.

Channels are derived over the FULL point list. Range to the next contact is
defined against the real contact sequence, so deriving it from the truncated
list would move it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

from actioncap.data import LeRobotDataset
from actioncap.data.compose import MotionPoint
from actioncap.data.invariant import Channels, derive
from actioncap.data.specs import SPECS
from actioncap.teacher.ground import GroundLabel
from actioncap.teacher.render import compose_grounded


def _open(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def load_jsonl(path: str) -> dict[int, dict]:
    out = {}
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[int(r["episode_index"])] = r
    return out


def align(rec: dict, n_points: int) -> tuple[list[GroundLabel], list[str]]:
    """Labels indexed by point ORDER, over the whole point list."""
    labels = [GroundLabel(i) for i in range(n_points)]
    orders = rec.get("point_orders") or list(range(n_points))
    for pos, lab in enumerate(rec.get("labels") or []):
        if pos >= len(orders):
            break
        o = int(orders[pos])
        if 0 <= o < n_points:
            labels[o] = GroundLabel(
                o,
                object=lab.get("object"), part=lab.get("part"),
                grip=lab.get("grip"), relation=lab.get("relation"),
                destination=lab.get("destination"), near=lab.get("near"),
                step=int(lab.get("step", 0)),
            )
    # A point that was never sent sits between two that were, so it inherits the
    # phase it is surrounded by rather than falling back to phase 0 and cutting
    # the sentence in half.
    running = 0
    for lab in labels:
        running = max(running, lab.step)
        lab.step = running
    return labels, [str(s) for s in (rec.get("steps") or []) if s]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ground", required=True, help="annotate/label.py output")
    ap.add_argument("--annotations",
                    default=os.path.join(os.environ.get("ACTIONCAP_DATA", "data"),
                                         "derived/captions/all.jsonl"))
    ap.add_argument("--dataset-root", default=os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid"))
    ap.add_argument("--spec", default="molmoact2_droid", choices=sorted(SPECS))
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    ground = load_jsonl(a.ground)
    ds = LeRobotDataset(a.dataset_root, spec=SPECS[a.spec])

    rows, n_ok = [], 0
    with _open(a.annotations) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ep = int(r["episode_index"])
            g = ground.get(ep)
            if not g or not g.get("parse_ok") or not r.get("points"):
                continue

            pts = [MotionPoint(**p) for p in r["points"]]
            try:
                pose, _grip, _extras = ds.read_state(ep, 0, r["num_frames"])
                chans = derive(pose, pts)
            except Exception as exc:
                print(f"  skip ep{ep}: no pose ({type(exc).__name__}: {exc})",
                      file=sys.stderr)
                continue
            labels, steps = align(g, len(pts))
            instr = (r.get("instructions") or [None])[0]

            row = {
                "episode_index": ep,
                "instruction": instr,
                "caption": compose_grounded(pts, chans, labels, steps,
                                            metric=True, instruction=instr),
                "caption_qualitative": compose_grounded(pts, chans, labels, steps,
                                                        metric=False, instruction=instr),
                "steps": steps,
                "num_points": len(pts),
            }
            rows.append(row)
            n_ok += 1
            if a.show:
                print(f"\n=== ep {ep}  ({len(pts)} points)  {instr}")
                print(f"  steps: {steps}")
                print(f"  METRIC: {row['caption']}")
                print(f"  QUAL  : {row['caption_qualitative']}")
            if a.limit and n_ok >= a.limit:
                break

    if a.out:
        outp = Path(a.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"\n{len(rows):,} captions -> {a.out}")
    else:
        print(f"\n{len(rows):,} captions composed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
