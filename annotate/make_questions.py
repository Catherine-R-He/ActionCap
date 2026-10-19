#!/usr/bin/env python
"""Build the training question set from the action log.

    python annotate/make_questions.py \
        --ground data/derived/ground/ground.jsonl \
        --log-only --out data/derived/trainqa/questions.jsonl.gz --audit

Distractors are drawn from the corpus-wide pool of each FIELD, so a destination
competes with destinations and a grip with grips. Drawing them per episode puts
"on the table" against "the towel" and "the t-shirt", where the answer is the
only prepositional phrase and the question tests grammar.

The held-out episodes are excluded by index, the same ones the checklist uses,
so nothing here can leak into the evaluation split.

Read `--audit` before training on the output. It prints the majority-answer
share per slot, which says whether the set is beatable by habit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from actioncap.data import LeRobotDataset
from actioncap.data.compose import MotionPoint
from actioncap.data.invariant import derive
from actioncap.data.specs import SPECS
from actioncap.data.trainqa import (LOG_SLOTS, balance, collect_pools,
                                          distribution, generate)
from compose_captions import align, load_jsonl


def _open(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ground", required=True)
    ap.add_argument("--annotations",
default=os.path.join(os.environ.get("ACTIONCAP_DATA", "data"),
                                         "derived/captions/all.jsonl"))
    ap.add_argument("--dataset-root", default=os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid"))
    ap.add_argument("--spec", default="molmoact2_droid", choices=sorted(SPECS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-episodes", type=int, default=1076,
                    help="held out by index, matching the training split, so no "
                         "evaluation episode can appear here")
    ap.add_argument("--per-capability", type=int, default=4)
    ap.add_argument("--max-share", type=float, default=0.40,
                    help="no answer may be right more often than this within a slot")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-only", action="store_true",
                    help="keep only the slots the proprioception verifies exactly: "
                         "direction, extent, rotation, height, carry, next, count. "
                         "The rest come from the annotator labels, which are a "
                         "model's reading of the video and not verified")
    ap.add_argument("--natural-log", action="store_true",
                    help="leave the log-verified slots at their true answer rates "
                         "and cap only the label slots. Capping a log slot distorts "
                         "its prior, for example making a single grasp look rare, "
                         "and a model trained on it can learn to override its own "
                         "caption")
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()

    ground = load_jsonl(a.ground)
    ds = LeRobotDataset(a.dataset_root, spec=SPECS[a.spec])
    ids = [e.episode_index for e in ds.episodes]
    n_val = min(a.val_episodes, len(ids) // 5)
    held_out = set(ids[-n_val:]) if n_val else set()
    print(f"{len(held_out):,} episodes held out and excluded")

    rows = []
    with _open(a.annotations) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ep = int(r["episode_index"])
            if ep in held_out:
                continue
            g = ground.get(ep)
            if not g or not g.get("parse_ok") or not r.get("points"):
                continue
            pts = [MotionPoint(**p) for p in r["points"]]
            try:
                pose, _grip, _extras = ds.read_state(ep, 0, r["num_frames"])
                chans = derive(pose, pts)
            except Exception as exc:
                print(f"  skip ep{ep}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            labels, _steps = align(g, len(pts))
            rows.append((ep, pts, chans, labels))
            if a.limit and len(rows) >= a.limit:
                break
    print(f"{len(rows):,} training episodes with a parsed log")

    pools = collect_pools([lab for _ep, _p, _c, lab in rows])
    print("distractor pools: " + ", ".join(
        f"{k} {len(pools[k]):,}" for k in sorted(pools) if "|" not in k)
        + f"  (+{sum(1 for k in pools if chr(124) in k):,} object-conditioned)")

    rng = random.Random(a.seed)
    qs = []
    for ep, pts, chans, labels in rows:
        qs.extend(generate(pts, chans, labels, ds.fps, rng, episode_index=ep,
                           pools=pools, max_per_capability=a.per_capability))
    print(f"{len(qs):,} questions before balancing")

    if a.log_only:
        before = len(qs)
        qs = [q for q in qs if q.slot in LOG_SLOTS]
        print(f"log-only: {len(qs):,} of {before:,} kept "
              f"({len(qs) / max(before, 1):.0%})")
    if a.natural_log:
        natural = [q for q in qs if q.slot in LOG_SLOTS]
        capped = balance([q for q in qs if q.slot not in LOG_SLOTS],
                         random.Random(a.seed + 1), max_share=a.max_share)
        kept = natural + capped
        print(f"natural rates: {len(natural):,} log questions uncapped, "
              f"{len(capped):,} label questions capped")
    else:
        kept = balance(qs, random.Random(a.seed + 1), max_share=a.max_share)
    print(f"{len(kept):,} after, {len(kept) / max(len(qs), 1):.0%} kept, "
          f"{len(kept) / max(len(rows), 1):.1f} per episode")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if a.out.endswith(".gz") else open
    with opener(a.out, "wt") as w:
        for i, q in enumerate(kept):
            w.write(json.dumps({
                "qid": f"trainqa_{q.episode_index}_{i}",
                "episode_index": q.episode_index,
                "capability": q.capability, "slot": q.slot,
                "text": q.text, "options": q.options, "answer": q.answer,
                "span": list(q.span) if q.span else None,
            }, ensure_ascii=False) + "\n")
    print(f"-> {a.out}")

    if a.audit:
        d = distribution(kept)
        print(f"\n{'capability/slot':44s} {'n':>7s} {'answers':>8s} {'majority':>9s}")
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["majority"]):
            print(f"{k:44s} {v['n']:7,d} {v['answers']:8d} {v['majority']:9.3f}")
        print("\nFor comparison, the shipped DROID checklist has drag_or_lift at "
              "0.931 and order_pair at 0.855 on FastUMI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
