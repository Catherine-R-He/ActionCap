"""Configuration for captioner fine-tuning."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class DataConfig:
    """Where windows come from and how they are turned into training examples."""

    dataset_root: str = os.environ.get("DROID_ROOT", "data/droid/molmoact2_droid")
    #: Teacher captions: a JSONL file, or a directory of `shard-NN.jsonl` as
    #: written in shards. Records may be keyed per episode
    #: (no span) or per window (start/stop). Required for caption supervision.
    captions_path: str | None = None
    #: Near-miss captions, optional. Lives on the
    #: DATA config because it is read by the dataset, not by the loss.
    negatives_path: str | None = None
    #: Training questions from annotate/make_questions.py. Mixed in by replacing a
    #: fraction of caption targets, so the video decode is shared.
    train_qa_path: str | None = None
    #: Share of items asked rather than described.
    qa_ratio: float = 0.0
    #: Questions per asked item. Several at once matches how the benchmarks ask
    #: and gets more supervision out of one decode.
    qa_per_example: int = 4
    #: Share of items asked in the describe-then-answer format, <think> caption
    #: </think><answer> letters </answer>. Taken from the caption share.
    think_ratio: float = 0.0
    #: Teacher reasoning traces from make_traces.py export, and the share of
    #: items that train on them, taken from the caption share.
    train_traces_path: str | None = None
    trace_ratio: float = 0.0
    #: Cameras a trace may be trained on. Traces describe positions in the view
    #: they were written from, exterior_1.
    trace_cameras: tuple = ("exterior_1",)
    #: Train only on these episodes: a file of episode indices, or JSONL rows
    #: with an episode_index, such as a trace set. Validation is unaffected.
    episodes_path: str | None = None
    #: "all" replicates every window across the cameras; "random" gives each
    #: window one camera, assigned by a hash of its index. See dataset.py for why
    #: the assignment is fixed rather than drawn fresh.
    view_sampling: str = "all"
    #: Use the template draft when the teacher's response could not be parsed.
    #: Off by default: silently training on the template while believing you are
    #: distilling a teacher would make the ablation between them meaningless.
    use_draft_fallback: bool = False
    #: Precomputed window plan (JSONL of WindowPlan fields). If absent, windows
    #: are planned on the fly from the action logs.
    window_plan_path: str | None = None

    #: "metric"       "carries it left 27 cm while rotating 35 deg"
    #: "qualitative"  "carries it left a fair way while turning"
    #: Both render from the same scorable points; only the surface text differs,
    #: so a qualitative model is still scored against exact centimetres.
    caption_mode: str = "metric"

    #: "caption"     teacher captions only, the distillation setting
    #: "descriptor"  action-log template text only, no teacher needed
    #: "mixed"       sample between the two per example, see descriptor_ratio
    supervision: str = "mixed"
    descriptor_ratio: float = 0.3

    cameras: tuple[str, ...] = ("exterior_1",)
    #: Frames actually fed to the VLM, sampled uniformly across the window.
    num_frames: int = 12
    max_pixels: int = 180 * 320
    #: Windows shorter than this are skipped.
    min_window_frames: int = 12
    max_window_frames: int = 150
    #: Fraction of training windows placed at random rather than at segment
    #: boundaries. Kept as an ablation: arbitrary-cut captioning is no longer
    #: the target, and randomly placed windows do not compose into a narrative.
    random_window_ratio: float = 0.0
    max_windows_per_episode: int | None = 8

    #: Exclude episodes whose gripper column never actuates (6.5% of DROID).
    #: Their motion is valid and captioned, but the caption cannot mention a
    #: grasp. For a task like "put the objects in the drawer" that teaches
    #: the model to omit grasps it should be reporting. Off only for a run that
    #: deliberately wants the extra motion data.
    require_gripper: bool = True

    episode_limit: int | None = None
    val_episodes: int = 200
    #: Kept so older train_config.json files still load. Setting it raises
    #: NotImplementedError, since split manifests are not part of this release.
    split_manifest_path: str | None = None
    seed: int = 0

    def __post_init__(self):
        if self.supervision not in ("caption", "descriptor", "mixed"):
            raise ValueError(f"unknown supervision mode {self.supervision!r}")
        if self.caption_mode not in ("metric", "qualitative"):
            raise ValueError(
                f"unknown caption_mode {self.caption_mode!r}; "
                "expected 'metric' or 'qualitative'"
            )
        if self.supervision in ("caption", "mixed") and not self.captions_path:
            raise ValueError(
                f"supervision={self.supervision!r} needs captions_path; "
                "use supervision='descriptor' to train from action logs alone"
            )


@dataclass
class LoraConfig:
    enabled: bool = True
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    #: Attention and MLP projections of the language tower. The vision tower is
    #: left frozen by default. At 180x320 there is little to gain from tuning
    #: it, and it costs memory that is better spent on sequence length.
    target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    #: Extra modules trained in full (not LoRA). The auxiliary head goes here
    #: automatically when it is enabled.
    modules_to_save: tuple[str, ...] = ()
    train_vision_tower: bool = False
    train_merger: bool = False


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    output_dir: str = os.path.join(os.environ.get("ACTIONCAP_DATA", "data"),
                                   "runs", "qwen3vl-4b-lora")

    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)

    #: Weight on the auxiliary kinematics regression loss. 0 disables the head
    #: entirely, so the run is pure language modelling. When > 0 the model is
    #: additionally supervised with continuous action-log targets
    #: (MotionDescriptor.to_targets), which is the most direct use of the logs:
    #: no template text in the middle, the numbers straight from the robot.
    aux_kinematics_weight: float = 0.0
    #: Weight on the cross-view contrastive term. Views of one window are pulled
    #: together and other windows in the batch are pushed away. The negatives are
    #: not optional: agreement alone is satisfied by a model that ignores the
    #: video, since a constant agrees with itself.
    view_consistency_weight: float = 0.0
    view_consistency_temperature: float = 0.07
    #: Take the cross-view negatives from every rank, not just this one. Needed
    #: whenever a device batch holds a single window's views, which is what a
    #: 16-frame batch of 3 is with 3 cameras. Off by default so earlier
    #: configurations stay reproducible.
    view_consistency_gather: bool = False
    #: Per-camera weight on the caption loss, keyed by camera name and
    #: normalised to mean 1 so the loss scale is unchanged. DROID's two exterior
    #: cameras are two third-person views of one scene and largely agree, so at
    #: equal weight they outvote the gripper camera two to one on every window.
    camera_weights: dict = field(default_factory=dict)
    #: Cross-view consistency as next-token agreement. The views must predict
    #: the SAME token. Needs no negatives and no gather: a device batch holding one whole group is enough. Cross-entropy is
    #: the regulariser that stops all three agreeing on a constant.
    view_kl_weight: float = 0.0
    #: For the contrastive form. Time-shuffled copies of the clip, appended as
    #: same-scene negatives. Negatives from other episodes alone can be told
    #: apart by recognising the scene, and a shuffled clip cannot.
    view_temporal_negatives: int = 0
    #: Contrastive between the pooled clip and the pooled caption, so a caption
    #: is costly to fit a clip it does not describe. Shares the sampler and the
    #: grouping with the cross-view term but has its own pair of projectors.
    pair_contrastive_weight: float = 0.0
    pair_contrastive_temperature: float = 0.07
    #: Near-miss caption loss. Margin by which the true caption must beat a
    #: caption that is wrong in one stated fact, per token of the supervised
    #: span.
    negative_caption_weight: float = 0.0
    negative_caption_margin: float = 0.05
    #: How many near-miss rows to append per DEVICE batch. Each one is another
    #: full video through the encoder, so this is the memory knob.
    negatives_per_batch: int = 1
    #: Per-corrupted-fact weights for the near-miss loss, keyed by the names in
    #: `actioncap.teacher.corrupt.KINDS`. Empty means equal weights.
    #: `ahead.<fact>` in the training log shows which facts are hard.
    negative_kind_weights: dict = field(default_factory=dict)

    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    #: Full fine-tuning needs a far smaller LR than LoRA; used when lora.enabled
    #: is False.
    full_finetune_learning_rate: float = 1e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    num_train_epochs: float = 1.0
    max_steps: int = -1
    lr_scheduler_type: str = "cosine"

    bf16: bool = True
    gradient_checkpointing: bool = True
    attn_implementation: str = "sdpa"  # "flash_attention_2" if installed

    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    dataloader_num_workers: int = 8
    seed: int = 0

    #: LoRA freezes most of the model, so DDP would otherwise spend every step
    #: searching for gradients that are never produced. Set True only if a run
    #: actually errors about unused parameters.
    ddp_find_unused_parameters: bool = False
    #: Reentrant checkpointing conflicts with DDP when parts of the graph are
    #: frozen; the non-reentrant implementation is the one that works with LoRA.
    gradient_checkpointing_use_reentrant: bool = False

    #: Sharding strategy for full fine-tuning. DDP keeps a full copy of
    #: weights, gradients and Adam state on every rank, roughly 14 bytes per
    #: parameter, so a 4B model needs ~56 GB and does not fit on a 48 GB card.
    #: "full_shard auto_wrap" splits all three across ranks.
    fsdp: str = ""
    fsdp_transformer_layer_cls: str = "Qwen3VLTextDecoderLayer"
    optim: str = "adamw_torch"

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=list))

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        raw = json.loads(Path(path).read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "TrainConfig":
        raw = dict(raw)
        sub = {"data": DataConfig, "lora": LoraConfig}
        kwargs = {}
        for f in fields(cls):
            if f.name not in raw:
                continue
            if f.name in sub:
                inner = sub[f.name]
                allowed = {g.name for g in fields(inner)}
                kwargs[f.name] = inner(
                    **{k: v for k, v in raw[f.name].items() if k in allowed}
                )
            else:
                kwargs[f.name] = raw[f.name]
        return cls(**kwargs)
