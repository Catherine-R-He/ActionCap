#!/usr/bin/env python
"""LLM annotator: grounding labels from event-anchored frames.

    # iterate on the prompt over a handful of episodes
    python annotate/label.py --limit 40 --out ground40.jsonl --show

    # the full corpus, sharded across GPUs
    python annotate/label.py --out data/derived/ground/shard-00.jsonl \
        --rank 0 --world 8 --gpus 0

The model sees ONE FRAME PER MOTION FACT, taken at the instant that fact
begins, and is asked where the motion goes rather than for a caption. See
actioncap/teacher/ground.py for why.

Resumable: an existing --out is read first and its episodes are skipped, so a
run that dies partway costs only the episodes it had not reached.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from actioncap.data import LeRobotDataset
from actioncap.data.compose import MotionPoint
from actioncap.data.invariant import Channels, derive
from actioncap.data.specs import SPECS
from actioncap.teacher.ground import (
    SYSTEM_GROUND,
    build_ground_prompt,
    frame_plan,
    parse_ground,
)


def load_annotations(path: str, limit: int | None, rank: int, world: int) -> list[dict]:
    """The records this shard owns.

    Sharding is on `episode_index`, not on position in the file. Episode index
    is stable, so a shard owns the same episodes however the file is filtered,
    no episode lands in two shards, and one shard can be re-run on its own.
    """
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("points"):
                continue
            if world > 1 and int(r["episode_index"]) % world != rank:
                continue
            out.append(r)
            if limit and len(out) >= limit:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--annotations",
        default=os.path.join(os.environ.get("ACTIONCAP_DATA", "data"),
                             "derived/captions/all.jsonl"),
    )
    ap.add_argument("--dataset-root", default=os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid"))
    ap.add_argument("--spec", default="molmoact2_droid", choices=sorted(SPECS))
    ap.add_argument("--camera", default="exterior_1")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 for a reproducible corpus run. Use >0 for a "
                         "verification run, since at 0 a rerun of the same model "
                         "on the same frames returns the same labels")
    ap.add_argument("--sampling-seed", type=int, default=7)
    ap.add_argument(
        "--wrist-camera",
        default="wrist",
        help="second view for the contact frames, where the dataset "
        "has one. The wrist view is what makes 'the near rim' "
        "answerable; set to '' to disable",
    )
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--max-images",
        type=int,
        default=12,
        help="cap on frames per prompt; long episodes are subsampled "
        "across points, keeping every contact frame",
    )
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Output budget, defaults to 900 locally or 4096 over HTTP",
    )
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument(
        "--chunk",
        type=int,
        default=200,
        help="episodes decoded and generated per batch. The whole "
        "shard cannot be held in memory: 12 frames per episode "
        "at 448 px is about 7 MB, so a 9,000-episode shard "
        "would need 60 GB before the first token. Also the "
        "resume granularity, since each chunk is appended as "
        "it finishes",
    )
    ap.add_argument("--scenes",
                    help="scene_inventory.py output. When given, the annotator is "
                         "shown each clip's catalogue and told to copy names from "
                         "it, so the captions and the question keys end up in one "
                         "vocabulary instead of disagreeing about the same object")
    ap.add_argument("--show", action="store_true", help="print each result")
    ap.add_argument(
        "--dump-frames",
        help="write the exact images sent to the model here, for inspection",
    )
    ap.add_argument(
        "--base-url", action="append", help="HTTP backend; repeat for replicas"
    )
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument(
        "--decode-workers",
        type=int,
        default=4,
        help="HTTP preparation workers; 0 prepares serially",
    )
    ap.add_argument(
        "--decode-threads",
        type=int,
        default=2,
        help="Codec threads per preparation worker",
    )
    ap.add_argument(
        "--prefetch",
        type=int,
        default=32,
        help="Maximum prepared requests queued ahead",
    )
    ap.add_argument(
        "--auto-full",
        action="store_true",
        help="Gate full run on 40 stratified examples",
    )
    ap.add_argument(
        "--accept-code-update",
        action="store_true",
        help="Archive prior HTTP run sources and accept a reviewed code-only update",
    )
    a = ap.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 4096 if a.base_url else 900
    if a.base_url:
        if a.show or a.dump_frames:
            ap.error("--show and --dump-frames are supported by the local backend only")
        from actioncap.teacher.ground_http import run

        return run(a, load_annotations)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    recs = load_annotations(a.annotations, a.limit, a.rank, a.world)
    scenes: dict[int, dict] = {}
    if a.scenes:
        with open(a.scenes) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("ok"):
                    scenes[int(r["episode_index"])] = r
        print(f"{len(scenes):,} scene catalogues loaded", flush=True)
    done: set[int] = set()
    outp = Path(a.out)
    if outp.exists():
        with outp.open() as fh:
            for line in fh:
                try:
                    done.add(int(json.loads(line)["episode_index"]))
                except Exception:
                    pass
    recs = [r for r in recs if int(r["episode_index"]) not in done]
    print(
        f"{len(recs):,} episodes to label"
        + (f" ({len(done):,} already done)" if done else ""),
        flush=True,
    )
    if not recs:
        return 0

    from PIL import Image
    from vllm import LLM, SamplingParams

    ds = LeRobotDataset(a.dataset_root, spec=SPECS[a.spec])
    cams = [a.camera] + (
        [a.wrist_camera]
        if a.wrist_camera and a.wrist_camera in SPECS[a.spec].cameras
        else []
    )

    def shrink(f):
        h, w = f.shape[0], f.shape[1]
        if max(h, w) <= a.max_side:
            return Image.fromarray(f)
        s = a.max_side / max(h, w)
        return Image.fromarray(f).resize(
            (max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR
        )

    llm = LLM(model=a.model, dtype="auto", max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, trust_remote_code=True,
              limit_mm_per_prompt={"image": a.max_images}, disable_log_stats=True)
    tok = llm.get_tokenizer()

    def build_one(r):
        """One prompt for one episode, or None if it cannot be built."""
        all_pts = [MotionPoint(**p) for p in r["points"]]
        plan = frame_plan(all_pts, r["num_frames"])
        # Channels are derived over the WHOLE point list, before any of it is
        # dropped. Range to the next contact is defined against the real contact
        # sequence, so deriving it from a truncated list would move it.
        try:
            pose, _grip, _extras = ds.read_state(
                int(r["episode_index"]), 0, r["num_frames"]
            )
            all_ch = derive(pose, all_pts)
        except Exception as exc:
            print(
                f"  ep{r['episode_index']}: no pose, scaffold loses the "
                f"invariant channels ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            all_ch = [Channels() for _ in all_pts]
        # Contact frames carry the answer to "which part", so they are the last
        # to be dropped when an episode has more points than the image budget.
        order = sorted(
            range(len(all_pts)),
            key=lambda i: (all_pts[i].kind not in ("grasp", "release"), i),
        )
        keep_idx = sorted(order[: a.max_images])
        pts = [all_pts[i] for i in keep_idx]
        chans = [all_ch[i] for i in keep_idx]
        picks = [plan[i][0] for i in keep_idx]
        want = [plan[i][1] for i in keep_idx]
        # Points share start frames. A grasp at frame f and the movement that
        # begins at f are the same instant, so the decoder returns one image
        # per DISTINCT frame. Index by frame value, not by position, or every
        # episode with a shared boundary silently loses its tail.
        uniq = sorted(set(picks))
        at = {f: j for j, f in enumerate(uniq)}
        try:
            w = ds.read_window(
                int(r["episode_index"]),
                0,
                r["num_frames"],
                cameras=cams,
                frame_indices=np.array(uniq),
            )
        except Exception as exc:
            print(
                f"  skip ep{r['episode_index']}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return None
        imgs = []
        for f, cam in zip(picks, want):
            src = w.frames.get(a.wrist_camera if cam == "wrist" else a.camera)
            if src is None or at[f] >= len(src):
                src = w.frames.get(a.camera)
            if src is None or at[f] >= len(src):
                imgs = []
                break
            imgs.append(shrink(src[at[f]]))
        if not imgs:
            print(f"  skip ep{r['episode_index']}: no frames decoded", file=sys.stderr)
            return None
        text = build_ground_prompt(
            pts, chans, r["instructions"], r["num_frames"], r["fps"]
        )
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]
        if a.dump_frames:
            fd = Path(a.dump_frames) / f"ep{int(r['episode_index'])}"
            fd.mkdir(parents=True, exist_ok=True)
            for k, (im, pt, cam) in enumerate(zip(imgs, pts, want)):
                im.save(fd / f"{k:02d}_p{pt.order}_{pt.kind}_{cam}.jpg", quality=80)
            (fd / "prompt.txt").write_text(text)
        prompt = {
            "prompt": tok.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_GROUND},
                    {"role": "user", "content": content},
                ],
                tokenize=False,
                add_generation_prompt=True,
            ),
            "multi_modal_data": {"image": imgs},
        }
        return prompt, (r, pts)

    params = SamplingParams(temperature=a.temperature, max_tokens=a.max_tokens,
                            seed=a.sampling_seed if a.temperature > 0 else None)
    outp.parent.mkdir(parents=True, exist_ok=True)

    def flush(batch) -> tuple[int, int]:
        """Generate one chunk and append it. Appending as we go is what makes a
        killed run cost one chunk rather than the whole shard."""
        if not batch:
            return 0, 0
        outs = llm.generate([b[0] for b in batch], params)
        ok = 0
        with outp.open("a") as fh:
            for (_p, (r, pts)), o in zip(batch, outs):
                raw = o.outputs[0].text.strip()
                parsed = parse_ground(raw, len(pts))
                rec = {
                    "episode_index": int(r["episode_index"]),
                    "point_orders": [p.order for p in pts],
                    "parse_ok": parsed is not None,
                }
                if parsed:
                    labels, steps = parsed
                    ok += 1
                    rec["steps"] = steps
                    rec["labels"] = [vars(x) for x in labels]
                else:
                    rec["raw"] = raw[:600]
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if a.show:
                    print(
                        f"\n=== ep {r['episode_index']}  "
                        f"{(r.get('instructions') or [''])[0]}"
                    )
                    if parsed:
                        print("  steps:", steps)
                        for p, l in zip(pts, labels):
                            print(
                                f"  [{p.order}] {p.kind:8s} obj={l.object!r} "
                                f"part={l.part!r} grip={l.grip!r} "
                                f"rel={l.relation!r} dest={l.destination!r} "
                                f"step={l.step}"
                            )
                    else:
                        print("  PARSE FAILED:", raw[:200])
            fh.flush()
            os.fsync(fh.fileno())
        return len(batch), ok

    t0 = time.time()
    n_out = n_ok = 0
    batch: list = []
    for i, r in enumerate(recs):
        built = build_one(r)
        if built is not None:
            batch.append(built)
        if len(batch) >= a.chunk or i == len(recs) - 1:
            wrote, ok = flush(batch)
            batch = []
            n_out += wrote
            n_ok += ok
            el = max(time.time() - t0, 1e-6)
            rate = (i + 1) / el
            left = (len(recs) - i - 1) / max(rate, 1e-6)
            print(
                f"  {i + 1:,}/{len(recs):,} seen, {n_out:,} written, "
                f"{n_ok:,} parsed ({n_ok / max(n_out, 1):.1%}), "
                f"{rate:.2f} ep/s, ~{left / 3600:.1f} h left",
                flush=True,
            )

    print(f"\n{n_ok}/{n_out} parsed in {time.time() - t0:.0f}s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
