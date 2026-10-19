#!/usr/bin/env python
"""Download the public datasets ActionCap uses, at the revisions in the paper.

    python data/download.py droid fastumi robofine

  droid     MolmoAct2-DROID, 74,604 episodes, about 241 GB, to $DROID_ROOT
  fastumi   the 12 FastUMI tasks of the UMI split, about 12 GB, to $FASTUMI_ROOT,
            each file checked against data/fastumi_files.sha256
  robofine  RoboFine-Bench questions and facts, and its official caption scorer
            (FineVLA), to $ACTIONCAP_DATA/robofine. Videos are fetched on first use.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path(os.environ.get("ACTIONCAP_DATA", "data"))
DROID = Path(os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid"))
# The checksum list is relative to the parent of the single_arm directory.
FASTUMI = Path(os.environ.get("FASTUMI_ROOT", "data/fastumi/single_arm")).parent

DROID_HF = ("allenai/MolmoAct2-DROID-Dataset", "e44d3138c64cfeb1c24fbbce087b475fb1233728")
FASTUMI_HF = ("IPEC-COMMUNITY/FastUMI_100k_lerobot", "4cf7cca8fdc15d6f71ee0055553ce8a5e78aa9a0")
ROBOFINE_HF = "xlangai/RoboFine-bench"
FINEVLA = ("https://github.com/xlang-ai/FineVLA.git", "8d02bf9")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def droid():
    from huggingface_hub import snapshot_download
    snapshot_download(DROID_HF[0], repo_type="dataset", revision=DROID_HF[1],
                      local_dir=str(DROID), max_workers=16)
    print(f"  {DROID}")


def fastumi():
    from huggingface_hub import hf_hub_download
    rows = [l.split(None, 1) for l in open(HERE / "fastumi_files.sha256")]
    rows = [(h, p.strip()) for h, p in rows]

    def one(row):
        h, p = row
        out = FASTUMI / p
        if out.exists() and sha256(out) == h:
            return None
        hf_hub_download(FASTUMI_HF[0], p, repo_type="dataset", revision=FASTUMI_HF[1],
                        local_dir=str(FASTUMI))
        return None if sha256(out) == h else p

    with ThreadPoolExecutor(16) as ex:
        bad = [p for p in ex.map(one, rows) if p]
    print(f"  {len(rows) - len(bad)} of {len(rows)} FastUMI files verified under {FASTUMI}")
    if bad:
        print("  MISMATCH:\n    " + "\n    ".join(bad[:20]))
        sys.exit(1)


def robofine():
    from huggingface_hub import snapshot_download
    dst = D / "robofine"
    snapshot_download(ROBOFINE_HF, repo_type="dataset", local_dir=str(dst),
                      allow_patterns=["*.json", "*.jsonl"])
    scorer = dst / "FineVLA"
    if not scorer.exists():
        subprocess.run(["git", "clone", FINEVLA[0], str(scorer)], check=True)
    subprocess.run(["git", "-C", str(scorer), "checkout", "-q", FINEVLA[1]], check=True)
    print(f"  {dst}, scorer at {FINEVLA[1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=["droid", "fastumi", "robofine"])
    for s in ap.parse_args().what:
        print(f"== {s}", flush=True)
        globals()[s]()


if __name__ == "__main__":
    main()
