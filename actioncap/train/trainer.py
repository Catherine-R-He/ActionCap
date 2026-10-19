"""Training entry point. HF Trainer with a custom collator and loss logging."""

from __future__ import annotations

import logging
import math
import os
import random
from pathlib import Path

import torch
from torch.utils.data import Sampler

from .collate import QwenVLCollator, verify_label_masking
from .config import TrainConfig
from .dataset import CaptionWindowDataset
from .modeling import load_model, load_processor, trainable_parameter_summary

log = logging.getLogger(__name__)


class GroupedViewSampler(Sampler):
    """Keeps every camera's view of one window inside the same batch.

    The cross-view term needs at least two views of one window in a batch to have
    any positive pair at all. Under ordinary shuffling that almost never happens,
    and the loss is silently zero for the whole run: no error, no warning, just a
    term that does nothing.

    So groups are shuffled and their members stay adjacent. Batches then hold
    whole groups whenever the per-device batch size is a multiple of the number
    of cameras, which the trainer enforces rather than assumes.

    **This sampler deliberately does NOT shard across ranks.** Accelerate already
    shards the prepared dataloader by handing each process every Nth BATCH, and
    because whole groups sit inside whole batches that sharding preserves the
    grouping. Sharding here as well would compound the two, and each rank would
    see only a fraction of its data. The symptom is silent, since the run still
    reports the full epoch count on completion.
    """

    def __init__(self, groups: list[int], seed: int = 0, shuffle: bool = True):
        by: dict[int, list[int]] = {}
        for i, g in enumerate(groups):
            by.setdefault(g, []).append(i)
        self.groups = list(by.values())
        self.seed, self.shuffle, self.epoch = seed, shuffle, 0
        self.num_samples = sum(len(g) for g in self.groups)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        order = list(range(len(self.groups)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        return iter([i for g in order for i in self.groups[g]])

    def __len__(self) -> int:
        return self.num_samples


def _make_trainer_class():
    """Build the Trainer subclass lazily so importing this module needs no HF."""
    from transformers import Trainer

    class MotionTrainer(Trainer):
        """Adds separate lm/aux loss logging; the combined loss lives in the model."""

        view_groups: list[int] | None = None

        def _get_train_sampler(self, *a, **kw):
            if not self.view_groups:
                return super()._get_train_sampler(*a, **kw)
            return GroupedViewSampler(self.view_groups, seed=self.args.seed)

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            outputs = model(**inputs)
            loss = outputs.loss
            # Read the breakdown off the MODULE. Attributes set on the output are
            # dropped when accelerate rebuilds it under mixed precision.
            inner = model
            for attr in ("module", "_orig_mod"):
                inner = getattr(inner, attr, inner)
            parts = dict(getattr(inner, "last_loss_parts", {}) or {})
            if parts:
                self._last_parts = parts
                # Logged straight from here rather than only through log(), so
                # the auxiliary terms are visible even if the Trainer.log hook
                # does not receive them.
                self._seen = getattr(self, "_seen", 0) + 1
                every = max(1, int(getattr(self.args, "logging_steps", 10)))
                if self._seen % every == 0:
                    log.info("step ~%d | %s", self._seen,
                             "  ".join(f"{k}={v:.4f}" for k, v in parts.items()))
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            parts = getattr(self, "_last_parts", None)
            if parts and "loss" in logs:
                logs.update(parts)
            return super().log(logs, *args, **kwargs)

        def _save(self, output_dir=None, state_dict=None):
            """Delegate to MotionCaptioner.save_pretrained.

            MotionCaptioner is a plain nn.Module, so Trainer would otherwise fall
            back to dumping a raw state_dict, which fails on Qwen3-VL because
            lm_head and embed_tokens are tied and safetensors refuses shared
            storage. Going through the wrapped model saves LoRA adapters (or the
            full model) correctly and writes the kinematics head alongside.
            """
            output_dir = output_dir or self.args.output_dir
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(output_dir)
            tok = getattr(self, "processing_class", None) or getattr(
                self, "tokenizer", None
            )
            if tok is not None:
                tok.save_pretrained(output_dir)
            torch.save(self.args, Path(output_dir) / "training_args.bin")

    return MotionTrainer


def _training_arguments(cfg: TrainConfig, has_val: bool):
    """Build TrainingArguments, tolerating API drift across transformers versions.

    transformers 5.x dropped `warmup_ratio` in favour of `warmup_steps`, and
    renamed `evaluation_strategy` to `eval_strategy` before that. Rather than
    pinning a version, ask the dataclass what it accepts and adapt.
    """
    import dataclasses

    from transformers import TrainingArguments

    accepted = {f.name for f in dataclasses.fields(TrainingArguments)}

    kw = {
        "output_dir": cfg.output_dir,
        "per_device_train_batch_size": cfg.per_device_batch_size,
        "per_device_eval_batch_size": cfg.per_device_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": (cfg.learning_rate if cfg.lora.enabled
                          else cfg.full_finetune_learning_rate),
        "weight_decay": cfg.weight_decay,
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "bf16": cfg.bf16,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "dataloader_num_workers": cfg.dataloader_num_workers,
        "seed": cfg.seed,
        "report_to": [],
        "optim": cfg.optim,
        "ddp_find_unused_parameters": cfg.ddp_find_unused_parameters,
        "gradient_checkpointing_kwargs": {
            "use_reentrant": cfg.gradient_checkpointing_use_reentrant},
        # Our collator consumes Examples, not columns Trainer can introspect.
        "remove_unused_columns": False,
    }

    if "warmup_ratio" in accepted:
        kw["warmup_ratio"] = cfg.warmup_ratio
    elif "warmup_steps" in accepted:
        total = cfg.max_steps if cfg.max_steps and cfg.max_steps > 0 else 1000
        kw["warmup_steps"] = max(0, int(round(total * cfg.warmup_ratio)))

    if cfg.fsdp:
        kw["fsdp"] = cfg.fsdp
        kw["fsdp_config"] = {
            "transformer_layer_cls_to_wrap": [cfg.fsdp_transformer_layer_cls],
            "use_orig_params": True,
        }
        # FSDP shards parameters, so the unused-parameter search DDP needs is
        # both unnecessary and unsupported.
        kw.pop("ddp_find_unused_parameters", None)

    strategy_key = "eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy"
    if strategy_key in accepted:
        kw[strategy_key] = "steps" if has_val else "no"
    if has_val:
        kw["eval_steps"] = cfg.eval_steps

    dropped = sorted(set(kw) - accepted)
    if dropped:
        log.warning("TrainingArguments does not accept %s; dropping", dropped)
    return TrainingArguments(**{k: v for k, v in kw.items() if k in accepted})


def build_datasets(cfg: TrainConfig):
    with_aux = cfg.aux_kinematics_weight > 0
    train = CaptionWindowDataset(cfg.data, split="train", with_aux_targets=with_aux)
    val = None
    if cfg.data.val_episodes > 0:
        try:
            val = CaptionWindowDataset(
                cfg.data, split="val", with_aux_targets=with_aux,
                dataset=train.ds,  # reuse the episode index; it is expensive to build
            )
        except ValueError as exc:
            log.warning("no validation split: %s", exc)
    return train, val


def train(cfg: TrainConfig):
    import os

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s %(levelname)s [rank {rank}] %(name)s: %(message)s")
    if rank == 0:
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        cfg.to_json(Path(cfg.output_dir) / "train_config.json")
        log.info("world size %d", world)

    processor = load_processor(cfg)
    if rank == 0 and not verify_label_masking(processor):
        raise RuntimeError(
            "label masking check failed: the answer suffix does not tokenise "
            "consistently with this chat template. Fix collate.QwenVLCollator "
            "before training -- otherwise the run silently supervises the wrong "
            "tokens."
        )
    if rank == 0:
        log.info("label masking verified")

    train_ds, val_ds = build_datasets(cfg)
    log.info("train windows: %d | val windows: %s",
             len(train_ds), len(val_ds) if val_ds else "none")

    model = load_model(cfg)
    log.info("%s", trainable_parameter_summary(model))

    collator = QwenVLCollator(
        processor=processor,
        with_aux_targets=cfg.aux_kinematics_weight > 0,
        with_view_groups=(cfg.view_consistency_weight > 0
                          or cfg.pair_contrastive_weight > 0),
        neg_per_batch=(cfg.negatives_per_batch
                       if cfg.negative_caption_weight > 0 else 0),
        view_neg_per_batch=(cfg.view_temporal_negatives
                            if cfg.view_consistency_weight > 0 else 0),
        view_neg_seed=cfg.seed,
        camera_weights=cfg.camera_weights or None,
    )

    args = _training_arguments(cfg, val_ds is not None)

    trainer_cls = _make_trainer_class()
    if cfg.negative_caption_weight > 0:
        if not cfg.data.negatives_path:
            raise ValueError(
                "negative_caption_weight is set but no negatives corpus was "
                "given. Pass "
                "--negatives; without it every row would carry no near-miss and "
                "the term would be silently zero for the whole run."
            )
        if not len(train_ds.negatives or {}):
            raise ValueError(
                f"the negatives corpus at {cfg.data.negatives_path} covers no "
                f"episode in this split"
            )
        log.info("near-miss captions for %d episodes",
                 len(train_ds.negatives))
    if cfg.camera_weights:
        unknown = set(cfg.camera_weights) - set(cfg.data.cameras)
        if unknown:
            raise ValueError(
                f"camera_weights names {sorted(unknown)}, which is not among the "
                f"cameras being trained on, {list(cfg.data.cameras)}. A weight on "
                f"a camera that never appears is silently ignored and the balance "
                f"is not what it says."
            )
        missing = set(cfg.data.cameras) - set(cfg.camera_weights)
        if missing:
            raise ValueError(
                f"camera_weights leaves {sorted(missing)} unset. Give every "
                f"camera a weight rather than relying on a default of 1, which "
                f"would be a different balance from the one written down."
            )
        log.info("camera weights (normalised to mean 1): %s",
                 {k: round(v / (sum(cfg.camera_weights.values())
                                / len(cfg.camera_weights)), 3)
                  for k, v in cfg.camera_weights.items()})
    wants_groups = (cfg.view_consistency_weight > 0
                    or cfg.pair_contrastive_weight > 0
                    or cfg.view_kl_weight > 0)
    wants_negatives_in_batch = (cfg.view_consistency_weight > 0
                                or cfg.pair_contrastive_weight > 0)
    if wants_groups:
        n_cam = max(1, len(cfg.data.cameras))
        if cfg.per_device_batch_size % n_cam:
            raise ValueError(
                f"a contrastive term is on but per_device_batch_size="
                f"{cfg.per_device_batch_size} is not a multiple of the "
                f"{n_cam} cameras. A batch would then hold partial groups, most "
                f"batches would carry no positive pair, and the consistency term "
                f"would be silently zero for the whole run."
            )
        # The next-token agreement term needs no negatives, so one whole group
        # on the device is enough and the 2 x n_cam rule below does not apply to
        # it. The contrastive terms do need negatives and it does.
        if cfg.view_kl_weight > 0 and not (cfg.pair_contrastive_weight > 0
                                           or cfg.view_consistency_weight > 0
                                           or cfg.view_temporal_negatives > 0):
            raise ValueError(
                "view_kl_weight is set with nothing to stop the degenerate "
                "solution. A model that IGNORES the video makes its three views "
                "agree perfectly, so the term reaches zero by exactly the prior "
                "collapse it is meant to cure, and cross-entropy does not "
                "prevent it because a caption is largely predictable from the "
                "language prior. Pair it with --pair-weight, or "
                "--view-temporal-negatives, or --view-weight."
            )
        if cfg.view_kl_weight > 0 and cfg.per_device_batch_size < n_cam:
            raise ValueError(
                f"view_kl_weight is set but per_device_batch_size="
                f"{cfg.per_device_batch_size} cannot hold one window's "
                f"{n_cam} views, so no group ever has two views to compare and "
                f"the term is silently zero for the whole run."
            )
        world = int(os.environ.get("WORLD_SIZE", "1"))
        effective = cfg.per_device_batch_size * (world if
                                                 cfg.view_consistency_gather else 1)
        if wants_negatives_in_batch and effective < 2 * n_cam:
            raise ValueError(
                f"a contrastive term is on but the batch it sees, "
                f"{effective}, holds only one window's views with "
                f"{n_cam} cameras. Every other example in the batch is then a "
                f"POSITIVE and there are no negatives at all, so the term's "
                f"optimum is to make every representation identical, which is "
                f"exactly the collapse it exists to prevent. Measured: the loss "
                f"sat at its floor of ln(2) within ten steps. Use at least "
                f"{2 * n_cam}, or pass --view-gather so the negatives come from "
                f"every rank."
            )
        trainer_cls.view_groups = [train_ds.items[i][0]
                                   for i in range(len(train_ds))]

    trainer = trainer_cls(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)
    log.info("saved to %s", cfg.output_dir)
    return trainer
