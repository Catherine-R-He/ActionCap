#!/usr/bin/env python
"""Generate captions for held-out episodes with a fine-tuned checkpoint.

    python eval/caption_droid.py --run data/runs/<name> \
        --split val --out data/runs/<name>/preds.jsonl

Data settings are read from the run's own train_config.json, so predictions are
produced from exactly the frames, camera and window the model was trained on.
Otherwise a train/test mismatch would be measured as a model result.

Writes JSONL of {"episode_index", "caption", "reference"} for the caption-track judge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from actioncap.train.collate import QwenVLCollator, build_messages
from actioncap.train.config import TrainConfig
from actioncap.train.dataset import CaptionWindowDataset
from actioncap.train.modeling import load_processor


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training output dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--base-model", help="override the base model id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dataset-root",
                    help="override the training root, e.g. to evaluate the "
                         "captioner on UMI rather than on DROID")
    ap.add_argument("--val-episodes", type=int)
    ap.add_argument("--no-require-gripper", action="store_true")
    ap.add_argument("--cameras", nargs="+",
                    help="which views to predict on. A run trained on three "
                         "views would otherwise emit three captions per episode, "
                         "and the table wants one. Defaults to the run's own list")
    ap.add_argument("--supervision", choices=["caption", "descriptor", "mixed"],
                    help="override where the `reference` field comes from. Use "
                         "descriptor when predicting on a dataset the training "
                         "captions do not cover, e.g. UMI, whose episode indices "
                         "collide with DROID's and would otherwise pair a UMI "
                         "clip with a DROID caption")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="scale the fine-tuned update before merging: 1 is the "
                         "fine-tuned model, 0 the base, between is a weight "
                         "interpolation of the two (WiSE-FT)")
    ap.add_argument("--no-adapter", action="store_true",
                    help="score the base model, as an untuned baseline")
    a = ap.parse_args()

    run = Path(a.run)
    cfg = TrainConfig.from_json(run / "train_config.json")
    if a.base_model:
        cfg.model_id = a.base_model
    if a.dataset_root:
        cfg.data.dataset_root = a.dataset_root
    if a.val_episodes:
        cfg.data.val_episodes = a.val_episodes
    if a.no_require_gripper:
        cfg.data.require_gripper = False
    if a.cameras:
        cfg.data.cameras = tuple(a.cameras)
    if a.supervision:
        cfg.data.supervision = a.supervision
        if a.supervision == "descriptor":
            cfg.data.captions_path = None
    full_ft = not cfg.lora.enabled and not a.no_adapter
    if a.no_adapter:
        weights = f"{cfg.model_id} (none - baseline)"
    elif full_ft:
        weights = f"{run} (full fine-tune)"
    else:
        weights = f"{run} (LoRA adapter)"
    print(f"base model : {cfg.model_id}")
    print(f"weights    : {weights}")
    print(f"caption mode: {cfg.data.caption_mode}  frames: {cfg.data.num_frames}")

    processor = load_processor(cfg)
    # Left-pad for batched generation. Qwen3-VL writes real timestamps into the
    # video token block, so clips of different durations tokenise to different
    # lengths and a batch really is padded. Right-padded rows then generate from
    # a position that follows the pad, and the short ones in a batch come back as
    # digit soup.
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
    if hasattr(processor, "padding_side"):
        processor.padding_side = "left"

    ds = CaptionWindowDataset(cfg.data, split=a.split, with_aux_targets=False)
    n = len(ds) if a.limit is None else min(a.limit, len(ds))
    print(f"{a.split} episodes: {n:,}")

    from actioncap.train.modeling import resolve_model_class

    cls = resolve_model_class()
    # A full fine-tune writes the whole model into the run dir, so the run dir
    # IS the checkpoint. A LoRA run writes only an adapter, so the base model
    # has to be loaded first and the adapter merged onto it. Loading a full
    # fine-tune as if it were an adapter fails on the missing adapter_config,
    # and loading it as a bare base silently scores the untuned model.
    model = cls.from_pretrained(str(run) if full_ft else cfg.model_id,
                                dtype=torch.bfloat16,
                                attn_implementation=cfg.attn_implementation)
    if not a.no_adapter and not full_ft:
        from peft import PeftModel
        from actioncap.train.modeling import merge_adapter
        model = merge_adapter(model, run, a.lora_scale)
    model.to(a.device).eval()
    from actioncap.train.modeling import stop_at_turn_end
    stop_at_turn_end(model, processor)

    collator = QwenVLCollator(processor=processor)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w") as fh, torch.inference_mode():
        for start in range(0, n, a.batch):
            batch = [ds[i] for i in range(start, min(start + a.batch, n))]
            texts = [processor.apply_chat_template(
                build_messages(ex, include_target=False),
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for ex in batch]
            enc = processor(
                text=texts, videos=[list(ex.frames) for ex in batch],
                video_metadata=[collator._metadata(ex) for ex in batch],
                return_tensors="pt", padding=True,
                do_sample_frames=False, cap_pixels_per_frame=True,
            ).to(a.device)
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=processor.tokenizer.pad_token_id)
            for ex, ids, inp in zip(batch, gen, enc["input_ids"]):
                text = processor.tokenizer.decode(ids[inp.shape[0]:],
                                                  skip_special_tokens=True).strip()
                fh.write(json.dumps({
                    "episode_index": ex.episode_index,
                    "camera": ex.camera,
                    "caption": text,
                    "reference": ex.target,
                }, ensure_ascii=False) + "\n")
            fh.flush()
            done = min(start + a.batch, n)
            el = time.time() - t0
            print(f"  {done}/{n}  {done/max(el,1e-9):.2f} ep/s", flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
