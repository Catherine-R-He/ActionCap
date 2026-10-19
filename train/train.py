#!/usr/bin/env python
"""Fine-tune Qwen3-VL on DROID motion windows.

    # exercise the data path only, with no model and no GPU (works without HF)
    python train/train.py --smoke --episode-limit 20

    # LoRA on action-log captions alone: no teacher captions needed
    python train/train.py --supervision descriptor --episode-limit 2000

    # the qualitative rendering instead of centimetres/degrees
    python train/train.py --supervision descriptor --caption-mode qualitative

    # distillation from teacher captions, plus the kinematics head
    python train/train.py \
        --captions data/derived/grounded/captions.jsonl \
        --supervision mixed --aux-weight 0.5

    # full fine-tune instead of LoRA
    python train/train.py --no-lora --lr 1e-5 --captions ...
"""

from __future__ import annotations

import argparse
import json
import sys

from actioncap.train.config import DataConfig, LoraConfig, TrainConfig


def build_config(a: argparse.Namespace) -> TrainConfig:
    if a.config:
        cfg = TrainConfig.from_json(a.config)
    else:
        cfg = TrainConfig(data=DataConfig(supervision="descriptor"), lora=LoraConfig())

    if a.model:
        cfg.model_id = a.model
    if a.output:
        cfg.output_dir = a.output
    if a.captions:
        cfg.data.captions_path = a.captions
    if a.window_plan:
        cfg.data.window_plan_path = a.window_plan
    if a.dataset_root:
        cfg.data.dataset_root = a.dataset_root
    if a.supervision:
        cfg.data.supervision = a.supervision
    if a.caption_mode:
        cfg.data.caption_mode = a.caption_mode
    if a.episode_limit is not None:
        cfg.data.episode_limit = a.episode_limit
    if a.num_frames is not None:
        cfg.data.num_frames = a.num_frames
    if a.cameras:
        cfg.data.cameras = tuple(a.cameras)
    if a.val_episodes is not None:
        cfg.data.val_episodes = a.val_episodes
    if a.lr is not None:
        cfg.learning_rate = cfg.full_finetune_learning_rate = a.lr
    if a.epochs is not None:
        cfg.num_train_epochs = a.epochs
    if a.max_steps is not None:
        cfg.max_steps = a.max_steps
    if a.batch_size is not None:
        cfg.per_device_batch_size = a.batch_size
    if a.grad_accum is not None:
        cfg.gradient_accumulation_steps = a.grad_accum
    if a.aux_weight is not None:
        cfg.aux_kinematics_weight = a.aux_weight
    if a.view_weight is not None:
        cfg.view_consistency_weight = a.view_weight
    if a.view_temperature is not None:
        cfg.view_consistency_temperature = a.view_temperature
    if a.view_gather:
        cfg.view_consistency_gather = True
    if a.seed is not None:
        cfg.seed = a.seed
        cfg.data.seed = a.seed
    if a.view_sampling:
        cfg.data.view_sampling = a.view_sampling
    if a.train_qa:
        cfg.data.train_qa_path = a.train_qa
    if a.qa_ratio is not None:
        cfg.data.qa_ratio = a.qa_ratio
    if a.qa_per_example is not None:
        cfg.data.qa_per_example = a.qa_per_example
    if a.think_ratio is not None:
        cfg.data.think_ratio = a.think_ratio
    if a.train_traces:
        cfg.data.train_traces_path = a.train_traces
    if a.trace_ratio is not None:
        cfg.data.trace_ratio = a.trace_ratio
    if a.episodes:
        cfg.data.episodes_path = a.episodes
    if a.camera_weights:
        w = {}
        for pair in a.camera_weights.split(","):
            k, _, v = pair.partition("=")
            w[k.strip()] = float(v)
        cfg.camera_weights = w
    if a.view_kl_weight is not None:
        cfg.view_kl_weight = a.view_kl_weight
    if a.view_temporal_negatives is not None:
        cfg.view_temporal_negatives = a.view_temporal_negatives
    if a.pair_weight is not None:
        cfg.pair_contrastive_weight = a.pair_weight
    if a.pair_temperature is not None:
        cfg.pair_contrastive_temperature = a.pair_temperature
    if a.neg_weight is not None:
        cfg.negative_caption_weight = a.neg_weight
    if a.neg_margin is not None:
        cfg.negative_caption_margin = a.neg_margin
    if a.negatives:
        cfg.data.negatives_path = a.negatives
    if a.negatives_per_batch is not None:
        cfg.negatives_per_batch = a.negatives_per_batch
    if a.neg_kind_weights:
        from actioncap.teacher.corrupt import KINDS
        w = {}
        for pair in a.neg_kind_weights.split(","):
            k, _, v = pair.partition("=")
            k = k.strip()
            if k not in KINDS:
                raise SystemExit(
                    f"--neg-kind-weights: {k!r} is not a corrupted fact. "
                    f"Known: {', '.join(KINDS)}")
            w[k] = float(v)
        cfg.negative_kind_weights = w
    if a.no_lora:
        cfg.lora.enabled = False
    if a.lora_r is not None:
        cfg.lora.r, cfg.lora.alpha = a.lora_r, 2 * a.lora_r
    if a.lora_targets is not None:
        cfg.lora.target_modules = a.lora_targets
    if a.train_vision_tower:
        cfg.lora.train_vision_tower = True
    if a.dataloader_workers is not None:
        cfg.dataloader_num_workers = a.dataloader_workers
    if a.use_draft_fallback:
        cfg.data.use_draft_fallback = True
    if a.fsdp:
        cfg.fsdp = a.fsdp
    if a.optim:
        cfg.optim = a.optim
    if a.save_steps:
        cfg.save_steps = a.save_steps
    if a.eval_steps:
        cfg.eval_steps = a.eval_steps

    # Re-run validation after the overrides.
    DataConfig.__post_init__(cfg.data)
    return cfg


def smoke(cfg: TrainConfig, n: int) -> int:
    """Build the dataset and print examples. No model, no GPU, no HF imports."""
    from actioncap.train.dataset import CaptionWindowDataset

    ds = CaptionWindowDataset(
        cfg.data, split="train", with_aux_targets=cfg.aux_kinematics_weight > 0
    )
    print(f"windows: {len(ds):,}"
          + (f"   (skipped {ds.skipped_flat:,} flat-gripper episodes)"
             if getattr(ds, "skipped_flat", 0) else ""))
    kinds: dict[str, int] = {}
    for p in ds.plans:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    print(f"by kind: {kinds}")
    lengths = [p.length for p in ds.plans]
    print(f"window length: min={min(lengths)} median={sorted(lengths)[len(lengths)//2]} "
          f"max={max(lengths)}")

    for i in range(min(n, len(ds))):
        ex = ds[i]
        print(f"\n--- example {i} | ep{ex.episode_index} [{ex.start},{ex.stop}) "
              f"{ex.kind} | supervision={ex.source} ---")
        print(f"  frames: {ex.frames.shape}")
        print(f"  mode  : {ex.caption_mode}")
        print(f"  target: {ex.target}")
        if ex.aux_targets is not None:
            print(f"  aux   : {ex.aux_targets.round(3).tolist()}")
        if ex.instructions:
            print(f"  task  : {ex.instructions[0]}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON TrainConfig; CLI flags override it")
    p.add_argument("--model", help="e.g. Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--output")
    p.add_argument("--dataset-root")
    p.add_argument("--captions", help="JSONL of teacher captions")
    p.add_argument("--window-plan", help="JSONL of precomputed windows")
    p.add_argument("--supervision", choices=["caption", "descriptor", "mixed"])
    p.add_argument("--caption-mode", choices=["metric", "qualitative"],
                   help="metric: '27 cm, 35 deg'.  qualitative: 'a fair way, turning'")
    p.add_argument("--episode-limit", type=int)
    p.add_argument("--num-frames", type=int)
    p.add_argument("--cameras", nargs="+",
                   help="one training example per camera per window, so three "
                        "views of an episode are three examples of one caption")
    p.add_argument("--val-episodes", type=int,
                   help="size of the held-out tail, capped at a fifth of what "
                        "is available")
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--view-weight", type=float,
                   help="Weight on an EXTRA LOSS TERM, the cross-view "
                        "contrastive: views of one window are pulled together and "
                        "other windows in the batch pushed apart. Not to be "
                        "confused with --camera-weights, which adds no term and "
                        "instead changes how much each view counts inside the "
                        "caption loss. Needs --batch-size to be a multiple of the "
                        "number of cameras")
    p.add_argument("--view-temperature", type=float)
    p.add_argument("--seed", type=int,
                   help="sets BOTH the trainer seed and the data seed, so a "
                        "replicate differs in initialisation, batch order and "
                        "window sampling. Setting only one makes a weaker "
                        "replicate than it looks")
    p.add_argument("--view-sampling", choices=("all", "random"),
                   help="all: every window through every camera. random: one "
                        "camera per episode, a third of the decodes")
    p.add_argument("--train-qa",
                   help="question corpus from annotate/make_questions.py. Questions "
                        "replace a fraction of caption targets on the SAME clip, "
                        "so asking costs no extra frames")
    p.add_argument("--qa-ratio", type=float,
                   help="share of items asked rather than described")
    p.add_argument("--qa-per-example", type=int,
                   help="questions per asked item, default 4, which matches how "
                        "the benchmarks ask")
    p.add_argument("--episodes",
                   help="train only on these episodes: indices one per line, or "
                        "JSONL rows with episode_index such as a trace set")
    p.add_argument("--train-traces",
                   help="teacher reasoning traces from make_traces.py export")
    p.add_argument("--trace-ratio", type=float,
                   help="share of items trained on a teacher trace, "
                        "<think>reasoning</think><answer>letters</answer>, taken "
                        "from the caption share. Whole-episode windows on "
                        "exterior_1 only")
    p.add_argument("--think-ratio", type=float,
                   help="share of items in the describe-then-answer format, "
                        "<think>caption</think><answer>letters</answer>, taken "
                        "from the caption share. Needs --train-qa and --captions")
    p.add_argument("--camera-weights",
                   help="How much each view counts INSIDE the existing caption "
                        "loss, as name=weight,name=weight. This is not a new term "
                        "and costs nothing; --view-weight and --view-kl-weight are "
                        "the term weights. Normalised to mean 1, so the loss scale "
                        "and the effective learning rate do not move. Every camera "
                        "being trained on must be named")
    p.add_argument("--view-kl-weight", type=float,
                   help="cross-view consistency as next-token agreement: the views must predict "
                        "the same token at every supervised position. Needs no "
                        "negatives and no --view-gather, one whole group on the "
                        "device is enough")
    p.add_argument("--view-temporal-negatives", type=int,
                   help="append this many time-shuffled copies of the clip per "
                        "device batch, as same-scene negatives for --view-weight. "
                        "Negatives from other episodes alone can be rejected on "
                        "appearance")
    p.add_argument("--pair-weight", type=float,
                   help="Weight on the clip-caption contrastive term, which "
                        "makes a caption costly to fit a clip it does not "
                        "describe. Needs the same grouped batches as --view-weight")
    p.add_argument("--pair-temperature", type=float)
    p.add_argument("--neg-weight", type=float,
                   help="Weight on the margin by which the true caption must "
                        "beat a caption wrong in exactly one stated fact. Needs "
                        "--negatives")
    p.add_argument("--neg-margin", type=float,
                   help="per-token log-probability margin, default 0.05")
    p.add_argument("--negatives",
                   help="near-miss caption corpus, optional, not used by the paper recipe")
    p.add_argument("--neg-kind-weights",
                   help="per-corrupted-fact weights for --neg-weight as "
                        "name=weight,name=weight. `ahead.<fact>` in the training "
                        "log shows which facts are hard")
    p.add_argument("--negatives-per-batch", type=int,
                   help="near-miss rows appended per DEVICE batch. Each is another "
                        "full video through the encoder, so it is the memory knob")
    p.add_argument("--view-gather", action="store_true",
                   help="draw the cross-view negatives from every rank. Use it "
                        "when the device batch holds one window's views and so "
                        "has no negative of its own, which is the case at 16 "
                        "frames where only a batch of 3 fits")
    p.add_argument("--aux-weight", type=float,
                   help="weight on the action-log kinematics regression loss")
    p.add_argument("--no-lora", action="store_true", help="full fine-tune instead")
    p.add_argument("--lora-r", type=int)
    p.add_argument("--lora-targets", nargs="+",
                   help="module names, or language_linears for every linear layer "
                        "in the language model. Qwen3.5 needs language_linears to "
                        "match the Qwen3-VL recipe, since 24 of its 32 layers use "
                        "linear attention with differently named projections")
    p.add_argument("--train-vision-tower", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="build data and print examples; no model is loaded")
    p.add_argument("--smoke-n", type=int, default=4)
    p.add_argument("--dataloader-workers", type=int)
    p.add_argument("--fsdp", help="e.g. 'full_shard auto_wrap'. Note that FSDP2 "
                                  "has no sharding strategy for one of Qwen3-VL's "
                                  "vision ops, so full fine-tuning uses adafactor "
                                  "under DDP instead")
    p.add_argument("--optim", help="adafactor keeps almost no optimizer state, "
                                   "which is what lets a full 4B fine-tune fit "
                                   "on a 48 GB card under DDP")
    p.add_argument("--save-steps", type=int)
    p.add_argument("--eval-steps", type=int,
                   help="a full pass over the held-out split costs a few minutes, "
                        "so this wants to be large when the split is large")
    p.add_argument("--use-draft-fallback", action="store_true",
                   help="fall back to the template caption when the teacher's "
                        "response could not be parsed")
    p.add_argument("--print-config", action="store_true")
    a = p.parse_args()

    cfg = build_config(a)
    if a.print_config:
        from dataclasses import asdict
        print(json.dumps(asdict(cfg), indent=2, default=list))
        return 0
    if a.smoke:
        return smoke(cfg, a.smoke_n)

    from actioncap.train.trainer import train
    train(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
