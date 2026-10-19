#!/usr/bin/env python
"""Print the six track scores for one evaluated run, and save them as summary.json.

    python eval/summarize.py data/derived/eval/<tag>

Accuracies are in percent. Each comes with its row count and the number of
unparsed answers, so a short or broken file is visible rather than hidden in a
mean. RoboFine VQA is scored over its distinct question ids.
"""

from __future__ import annotations

import json
import os
import sys

TRACKS = [
    ("teleop caption", "teleop_caption_track.jsonl"),
    ("teleop video", "teleop_video_track.jsonl"),
    ("umi caption", "umi_caption_track.jsonl"),
    ("umi video", "umi_video_track.jsonl"),
    ("robofine vqa", "robofine_vqa.jsonl"),
]


def accuracy(path, dedupe=False):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if dedupe:
        rows = list({r["question_id"]: r for r in rows}.values())
    if not rows:
        return None
    return {"accuracy": round(100 * sum(bool(r["correct"]) for r in rows) / len(rows), 1),
            "rows": len(rows),
            "unparsed": sum(r.get("chosen") is None for r in rows)}


def robofine_caption(out):
    f = os.path.join(out, "robofine_caption_judge", "dataset_summary.json")
    if not os.path.exists(f):
        return None
    s = json.load(open(f))
    return {"caption_score": round(100 * s["mean_caption_score"], 1),
            "scored": s.get("num_scored_samples"), "errors": s.get("num_errors")}


def main():
    out = sys.argv[1]
    res = {name: accuracy(os.path.join(out, f), dedupe=name == "robofine vqa")
           for name, f in TRACKS}
    res["robofine caption"] = robofine_caption(out)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for name, r in res.items():
        if r is None:
            print(f"{name:18s} missing")
        else:
            score = r.get("accuracy", r.get("caption_score"))
            n = r.get("rows", r.get("scored"))
            print(f"{name:18s} {score:5.1f}   n={n}")


if __name__ == "__main__":
    main()
