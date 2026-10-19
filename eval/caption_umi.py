#!/usr/bin/env python
"""Caption the UMI test episodes, which ship as one LeRobot dataset per task.

    python eval/caption_umi.py --mode finetuned --run data/runs/<name> --lora-scale 0.75 \
        --limit 1000 --num-frames 8 --out caption_umi.jsonl --gpus 0

FastUMI has 12 tasks, so a naive loop would load the model once per task. This
reads the merged episode file, samples episodes spread across tasks, opens each
task only to pull frames, and runs one model over everything.

Three modes.

  plain      an off-the-shelf model, prompted exactly as the fine-tuned one is
  annotate   a model that also reads the measured motion facts and labels them
  finetuned  our LoRA captioner, video only, through transformers rather than
             vLLM because the adapter has to be merged in
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from actioncap.data import LeRobotDataset
from actioncap.data.compose import EpisodeAnnotation, MotionPoint
from actioncap.data.specs import SPECS
from actioncap.train.dataset import sample_frame_indices

PLAIN_PROMPT = (
    "Describe the robot's motion in this clip: direction and distance of travel, "
    "any rotation, and exactly when the gripper opens or closes. Be specific and "
    "quantitative. Report directions in the robot's own frame (forward/backward, "
    "left/right, up/down). Write one flowing paragraph."
)


def pick(records: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Sample episodes spread evenly across tasks rather than by index."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)
    rng = random.Random(seed)
    for v in by_task.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n and any(len(v) > i for v in by_task.values()):
        for t in sorted(by_task):
            if len(by_task[t]) > i and len(out) < n:
                out.append(by_task[t][i])
        i += 1
    return out


def load_frames(rec: dict, num_frames: int, camera: str,
                max_side: int = 320, spec: str = "fastumi") -> np.ndarray | None:
    # A relative subset_root is a task name under FASTUMI_ROOT.
    root = os.path.join(os.environ.get("FASTUMI_ROOT", "data/fastumi/single_arm"), rec["subset_root"])
    ds = LeRobotDataset(root, spec=SPECS[spec])
    ep = rec["local_episode_index"]
    length = ds.episode(ep).length
    picks = sample_frame_indices(length, num_frames)
    w = ds.read_window(ep, 0, length, cameras=[camera], frame_indices=picks)
    f = w.frames.get(camera)
    if f is None or not f.shape[0]:
        return None
    # FastUMI records at 720x1280. Several frames at that
    # size is tens of thousands of vision tokens, past any reasonable context,
    # and it would also hand this dataset several times the pixels DROID gets,
    # which makes the cross-dataset comparison meaningless. Downscale to the
    # same scale as the others.
    h, w_ = f.shape[1], f.shape[2]
    if max(h, w_) > max_side:
        from PIL import Image
        scale = max_side / max(h, w_)
        size = (max(1, int(w_ * scale)), max(1, int(h * scale)))
        f = np.stack([np.asarray(Image.fromarray(x).resize(size, Image.BILINEAR))
                      for x in f])
    return f


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations",
                    default="data/test/umi_episodes.jsonl.gz")
    ap.add_argument("--spec", default="fastumi", choices=sorted(SPECS),
                    help="which DatasetSpec the per-task subsets use")
    ap.add_argument("--mode", choices=["plain", "annotate", "finetuned"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--run", help="training output dir, required for finetuned")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--num-frames", type=int, default=12)
    ap.add_argument("--camera", default="exterior_1")
    ap.add_argument("--max-side", type=int, default=320,
                    help="downscale frames so FastUMI is not given several times the "
                         "pixels DROID gets")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="scale the fine-tuned update before merging (WiSE-FT)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    opener = gzip.open if a.annotations.endswith(".gz") else open
    records = [json.loads(l) for l in opener(a.annotations, "rt")]
    records = [r for r in records if r.get("points")]
    chosen = pick(records, a.limit)
    print(f"{len(chosen)} episodes across {len({r['task'] for r in chosen})} tasks")

    frames, keep = [], []
    for r in chosen:
        try:
            f = load_frames(r, a.num_frames, a.camera, a.max_side, a.spec)
        except Exception as exc:
            print(f"  skip ep{r['episode_index']}: {type(exc).__name__}", flush=True)
            continue
        if f is None:
            continue
        frames.append(f)
        keep.append(r)
    print(f"decoded {len(keep)} clips")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if a.mode == "finetuned":
        import torch
        from peft import PeftModel

        from actioncap.train.collate import QwenVLCollator, build_messages
        from actioncap.train.config import TrainConfig
        from actioncap.train.dataset import Example
        from actioncap.train.modeling import load_processor, resolve_model_class

        cfg = TrainConfig.from_json(Path(a.run) / "train_config.json")
        proc = load_processor(cfg)
        # Left-pad, exactly as eval/caption_droid.py does. Clips of different
        # durations tokenise to different lengths, and a right-padded row
        # generates from behind the pad and comes back as digit soup.
        tok = getattr(proc, "tokenizer", proc)
        tok.padding_side = "left"
        if hasattr(proc, "padding_side"):
            proc.padding_side = "left"
        # A full fine-tune saves the whole model, so the run dir is the
        # checkpoint; only a LoRA run needs the base loaded and merged.
        full_ft = not cfg.lora.enabled
        model = resolve_model_class().from_pretrained(
            a.run if full_ft else cfg.model_id, dtype=torch.bfloat16,
            attn_implementation=cfg.attn_implementation)
        if not full_ft:
            from actioncap.train.modeling import merge_adapter
            model = merge_adapter(model, a.run, a.lora_scale)
        model.to("cuda").eval()
        from actioncap.train.modeling import stop_at_turn_end
        stop_at_turn_end(model, proc)
        col = QwenVLCollator(processor=proc)
        with open(a.out, "w") as fh, torch.inference_mode():
            for i in range(0, len(keep), a.batch):
                batch = keep[i:i + a.batch]
                fb = frames[i:i + a.batch]
                exs = [Example(frames=f, target="", episode_index=r["episode_index"],
                               start=0, stop=r["num_frames"], kind="episode",
                               source="descriptor", aux_targets=None,
                               instructions=r["instructions"], source_fps=r["fps"])
                       for r, f in zip(batch, fb)]
                texts = [proc.apply_chat_template(
                    build_messages(e, include_target=False), tokenize=False,
                    add_generation_prompt=True, enable_thinking=False) for e in exs]
                enc = proc(text=texts, videos=[list(e.frames) for e in exs],
                           video_metadata=[col._metadata(e) for e in exs],
                           return_tensors="pt", padding=True,
                           do_sample_frames=False, cap_pixels_per_frame=True).to("cuda")
                gen = model.generate(**enc, max_new_tokens=a.max_tokens,
                                     do_sample=False,
                                     pad_token_id=proc.tokenizer.pad_token_id)
                for r, ids, inp in zip(batch, gen, enc["input_ids"]):
                    txt = proc.tokenizer.decode(ids[inp.shape[0]:],
                                                skip_special_tokens=True).strip()
                    fh.write(json.dumps({"episode_index": r["episode_index"],
                                         "task": r["task"], "caption": txt}) + "\n")
                fh.flush()
                print(f"  {min(i+a.batch,len(keep))}/{len(keep)}", flush=True)
        print(f"done in {time.time()-t0:.0f}s -> {a.out}")
        return 0

    from PIL import Image
    from vllm import LLM, SamplingParams

    from actioncap.teacher.annotate import (SYSTEM_ANNOTATE, assemble,
                                                  build_annotate_prompt, parse_labels)

    llm = LLM(model=a.model, dtype="auto", max_model_len=16384,
              gpu_memory_utilization=a.gpu_mem, trust_remote_code=True,
              limit_mm_per_prompt={"image": a.num_frames}, disable_log_stats=True)
    tok = llm.get_tokenizer()

    prompts = []
    for r, f in zip(keep, frames):
        imgs = [Image.fromarray(x) for x in f]
        content = [{"type": "image"} for _ in imgs]
        if a.mode == "annotate":
            pts = [MotionPoint(**p) for p in r["points"]]
            text = build_annotate_prompt(pts, r["instructions"], r["num_frames"], r["fps"])
            msgs = [{"role": "system", "content": SYSTEM_ANNOTATE}]
        else:
            text = PLAIN_PROMPT
            msgs = []
        content.append({"type": "text", "text": text})
        msgs.append({"role": "user", "content": content})
        prompts.append({"prompt": tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
            "multi_modal_data": {"image": imgs}})

    outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                max_tokens=a.max_tokens))
    ok = 0
    with open(a.out, "w") as fh:
        for r, o in zip(keep, outs):
            raw = o.outputs[0].text.strip()
            if a.mode == "annotate":
                pts = [MotionPoint(**p) for p in r["points"]]
                parsed = parse_labels(raw, len(pts))
                cap = None
                if parsed:
                    labels, subs = parsed
                    lead = (r["instructions"] or [None])[0]
                    cap = assemble(pts, labels, subtasks=subs, instruction=lead)
                    ok += 1
                fh.write(json.dumps({"episode_index": r["episode_index"],
                                     "task": r["task"], "teacher_caption": cap,
                                     "parse_ok": cap is not None}) + "\n")
            else:
                ok += 1
                fh.write(json.dumps({"episode_index": r["episode_index"],
                                     "task": r["task"], "caption": raw}) + "\n")
    print(f"done in {time.time()-t0:.0f}s, {ok}/{len(keep)} usable -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
