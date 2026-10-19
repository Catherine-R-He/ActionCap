"""Batching Examples into Qwen3-VL processor inputs.

Three things here are easy to get silently wrong.

**Label masking** locates the assistant header token sequence
(``<|im_start|>assistant\n``) and supervises everything after it. The obvious
alternative, keeping the last ``len(tokenize(target))`` positions, is off by a
token or two, because the first token of the answer merges with the preceding
newline during tokenisation. That drops the opening character of every target
("[frames 53-100..." trains as "frames 53-100...") with no error and no visible
symptom. `verify_label_masking` asserts an exact round-trip.

**Frame sampling** must be disabled on the processor. Qwen3-VL's video processor
defaults to ``do_sample_frames=True`` at ``fps=2``, and with no video metadata it
assumes 24 fps, so a carefully chosen 12-frame window silently arrives at the
model as 4 frames. We sample frames ourselves in `dataset.sample_frame_indices`,
where the true 15 fps and the window bounds are known, and pass
``do_sample_frames=False`` so the processor uses exactly what it is given.

**Video metadata must be supplied.** Qwen3-VL writes a real timestamp into the
prompt for every frame. Without metadata it assumes 24 fps over the frames it is
handed, so 8 frames spanning a true 8 seconds are labelled ``<0.0 seconds>`` ..
``<0.3 seconds>``, a 20x error, while the target caption says the gripper
closed at 7.80s. The model would be learning to map a 0.3-second clip onto
eight-second timings. We pass the clip's real duration so the stamps are right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .dataset import (QA_SYSTEM_PROMPT, QA_USER_PREFIX, SYSTEM_PROMPT,
                      THINK_SYSTEM_PROMPT, USER_PROMPT, Example)

IGNORE_INDEX = -100

#: Qwen chat template header that opens the assistant turn. Everything after the
#: last occurrence of this is the answer.
ASSISTANT_HEADER = "<|im_start|>assistant\n"
EOT = "<|im_end|>\n"
#: Qwen3.5's template thinks by default. With thinking off it still writes an
#: empty think block, before the answer in training and as the end of the
#: generation prompt at inference, so the block belongs to the prompt and the
#: supervised span starts after it. Qwen3-VL's template never writes it.
EMPTY_THINK = "<think>\n\n</think>\n\n"


def chat_template(processor, messages, **kw) -> str:
    """apply_chat_template with thinking off, for every model we train.

    Qwen3-VL's template ignores the flag, so its prompts are unchanged.
    """
    return processor.apply_chat_template(messages, tokenize=False,
                                         enable_thinking=False, **kw)


LETTERS = "ABCDEFGH"


def render_questions(questions: list) -> tuple[str, str]:
    """The question block and the answer block, in the benchmarks' own layout.

    Options are shuffled by the dataset, not here, so a rerun of the collator
    cannot change what the answer letter refers to.
    """
    lines = [QA_USER_PREFIX]
    answer = []
    for n, q in enumerate(questions, 1):
        opts = q["options"]
        lines.append(f"\n{n}. {q['text']}")
        for j, o in enumerate(opts):
            lines.append(f"   {LETTERS[j]}. {o}")
        answer.append(f"{n}. {LETTERS[opts.index(q['answer'])]}")
    lines.append(f"\nGive {len(questions)} answers, one per line, letter only.")
    return "\n".join(lines), "\n".join(answer)


def build_messages(example: Example, *, include_target: bool) -> list[dict]:
    """Chat messages for one example, with or without the assistant turn."""
    if example.questions:
        ask, _ans = render_questions(example.questions)
        msgs: list[dict] = [
            {"role": "system",
             "content": [{"type": "text",
                          "text": THINK_SYSTEM_PROMPT if example.source == "think"
                          else QA_SYSTEM_PROMPT}]},
            {"role": "user",
             "content": [{"type": "video"}, {"type": "text", "text": ask}]},
        ]
        if include_target:
            msgs.append({"role": "assistant",
                         "content": [{"type": "text", "text": example.target}]})
        return msgs
    msgs: list[dict] = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]
    if include_target:
        msgs.append(
            {"role": "assistant", "content": [{"type": "text", "text": example.target}]}
        )
    return msgs


@dataclass
class QwenVLCollator:
    """Collate Examples into a batch of model inputs.

    Args:
        processor: a Qwen3-VL ``AutoProcessor``.
        max_length: truncate sequences longer than this (from the left, so the
            answer survives).
        with_aux_targets: stack `Example.aux_targets` into the batch for the
            auxiliary kinematics head.
    """

    processor: Any
    max_length: int = 4096
    with_aux_targets: bool = False
    #: Pass the window id of each example through, so the model can tell which
    #: rows in a batch are the same motion seen from different cameras.
    with_view_groups: bool = False
    #: How many near-miss captions to append per device batch. Zero
    #: disables the term entirely and the batch is unchanged.
    neg_per_batch: int = 0
    #: How many time-shuffled clips to append per device batch, as SAME-SCENE
    #: negatives for the cross-view term. Zero disables them.
    view_neg_per_batch: int = 0
    #: Per-camera weight on the caption loss, by camera name. Empty means every
    #: view counts the same.
    camera_weights: dict | None = None
    #: Seed for the frame permutation. Fixed so a rerun shuffles the same way,
    #: and so two ranks do not happen to draw the same order every step.
    view_neg_seed: int = 0
    #: Match the qwen-vl-utils reference per-frame pixel cap. Becomes the
    #: transformers default in v5.22.
    cap_pixels_per_frame: bool = True

    def __post_init__(self):
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self._rng = np.random.default_rng(self.view_neg_seed)
        # Normalised to mean 1 over the cameras in use, so changing the balance
        # between views does not also change the size of the loss and with it
        # the effective learning rate.
        self._cam_w = None
        if self.camera_weights:
            vals = list(self.camera_weights.values())
            mean = sum(vals) / len(vals)
            self._cam_w = {k: v / mean for k, v in self.camera_weights.items()}
        probe = chat_template(self.processor,
                              [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
                              add_generation_prompt=True)
        header = ASSISTANT_HEADER + (EMPTY_THINK if probe.endswith(EMPTY_THINK) else "")
        self.assistant_ids = self.tokenizer(
            header, add_special_tokens=False
        )["input_ids"]
        if not self.assistant_ids:
            raise ValueError("could not tokenise the assistant header")

    def _answer_start(self, row: torch.Tensor) -> int | None:
        """Index just past the last assistant header in `row`, or None."""
        marker = torch.tensor(self.assistant_ids, device=row.device, dtype=row.dtype)
        n = marker.numel()
        if row.numel() < n:
            return None
        windows = row.unfold(0, n, 1)
        hits = (windows == marker).all(dim=1).nonzero()
        if not hits.numel():
            return None
        return int(hits[-1].item()) + n

    @staticmethod
    def _metadata(ex: Example):
        """Real timing of the sampled clip, for the prompt's frame timestamps."""
        from transformers.video_utils import VideoMetadata

        n = int(ex.frames.shape[0])
        span = max(1, int(ex.stop) - int(ex.start))
        duration = span / max(ex.source_fps, 1e-6)
        h, w = int(ex.frames.shape[1]), int(ex.frames.shape[2])
        return VideoMetadata(
            total_num_frames=n,
            fps=n / duration if duration > 0 else ex.source_fps,
            width=w, height=h, duration=duration,
            video_backend="actioncap",
            frames_indices=list(range(n)),
        )

    def _with_negatives(self, batch: Sequence[Example]):
        """Append rows that pair this clip with a caption wrong in one fact.

        A negative is an EXTRA ROW carrying the same frames, not a second
        forward pass. One pass then produces both log-probabilities and the
        ranking term reads them off, which costs one more sequence of video
        tokens instead of a whole extra encode of the batch.

        `neg_per_batch` caps how many rows are added, because at 16 frames a
        device batch of 3 is already near the card and every negative is another
        full video. It is a cost knob and nothing else: fewer negatives per step
        is a smaller term, not a different one.
        """
        import dataclasses
        rows = list(batch)
        neg_of = [-1] * len(rows)
        neg_kind = [-1] * len(rows)
        have = [i for i, ex in enumerate(batch) if ex.negative]
        for i in have[: max(self.neg_per_batch, 0)]:
            rows.append(dataclasses.replace(batch[i], target=batch[i].negative,
                                            negative=None))
            neg_of.append(i)
            neg_kind.append(batch[i].negative_kind)
        return rows, neg_of, neg_kind

    def _with_view_negatives(self, batch: Sequence[Example], rng):
        """Append the same clip with its frames out of order.

        The cross-view term's positives are cameras of one episode and its
        negatives are other episodes, so both sides differ in scene and the
        objective can be satisfied by recognising which scene this is.

        A time-shuffled copy of the clip is the same scene, the same camera and
        the same objects, with no coherent motion. It cannot be pushed away by
        appearance, so the only way to reject it is to encode temporal structure,
        which is what the cross-view term is meant to teach.

        The shuffled row gets a group id nothing else shares, so it is a pure
        negative for every anchor and never an anchor itself. That needs no
        change to the loss at all.
        """
        import dataclasses
        rows, extra = list(batch), []
        floor = min((ex.group for ex in batch), default=0)
        seen: set[int] = set()
        for ex in batch:
            if len(extra) >= self.view_neg_per_batch or ex.group in seen:
                continue
            seen.add(ex.group)
            order = rng.permutation(len(ex.frames))
            # A permutation that happens to be the identity is not a negative.
            if len(order) > 1 and (order == np.arange(len(order))).all():
                order = order[::-1]
            extra.append(dataclasses.replace(
                ex, frames=ex.frames[order], negative=None, negative_kind=-1,
                group=floor - 1 - len(extra)))
        at = list(range(len(rows), len(rows) + len(extra)))
        return rows + extra, at

    def __call__(self, batch: Sequence[Example]) -> dict[str, torch.Tensor]:
        neg_of: list[int] | None = None
        neg_kind: list[int] | None = None
        view_neg_at: list[int] = []
        if self.view_neg_per_batch > 0:
            batch, view_neg_at = self._with_view_negatives(batch, self._rng)
        if self.neg_per_batch > 0:
            batch, neg_of, neg_kind = self._with_negatives(batch)
        texts, videos, metadata = [], [], []
        for ex in batch:
            texts.append(
                chat_template(self.processor, build_messages(ex, include_target=True),
                              add_generation_prompt=False)
            )
            # list of (H, W, 3) uint8 frames, one video per example
            videos.append(list(ex.frames))
            metadata.append(self._metadata(ex))

        enc = self.processor(
            text=texts,
            videos=videos,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            # Frames are already sampled by the dataset; do not resample.
            do_sample_frames=False,
            cap_pixels_per_frame=self.cap_pixels_per_frame,
            video_metadata=metadata,
        )

        input_ids = enc["input_ids"]
        attn = enc.get("attention_mask")
        labels = torch.full_like(input_ids, IGNORE_INDEX)

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        for i in range(len(batch)):
            row = input_ids[i]
            # Ignore right padding when bounding the answer.
            if attn is not None:
                end = int(attn[i].sum().item())
            elif pad_id is not None:
                nonpad = (row != pad_id).nonzero()
                end = int(nonpad[-1].item()) + 1 if nonpad.numel() else row.numel()
            else:
                end = row.numel()

            begin = self._answer_start(row[:end])
            if begin is None or begin >= end:
                # Truncation ate the answer. Leaving the row fully masked is
                # correct, since it contributes no loss rather than a wrong one.
                continue
            labels[i, begin:end] = row[begin:end]
            if pad_id is not None:
                labels[i][row == pad_id] = IGNORE_INDEX

        enc["labels"] = labels
        if self.with_aux_targets:
            aux = [ex.aux_targets for ex in batch]
            if any(a is None for a in aux):
                raise ValueError(
                    "with_aux_targets=True but an Example carries none; "
                    "construct CaptionWindowDataset with with_aux_targets=True"
                )
            enc["aux_targets"] = torch.from_numpy(np.stack(aux).astype(np.float32))
        if self.with_view_groups:
            enc["view_groups"] = torch.tensor([ex.group for ex in batch],
                                              dtype=torch.long)
        if neg_of is not None:
            enc["neg_of"] = torch.tensor(neg_of, dtype=torch.long)
            enc["neg_kind"] = torch.tensor(neg_kind, dtype=torch.long)
        if self._cam_w is not None:
            enc["row_weight"] = torch.tensor(
                [self._cam_w.get(ex.camera, 1.0) for ex in batch],
                dtype=torch.float32)
        if view_neg_at:
            # A shuffled clip must not be trained to produce the caption of the
            # ordered one. Mask exactly those rows by index. The near-miss rows
            # sit after them and their labels are what the ranking term scores,
            # so a slice from here to the end would silently disable that term.
            enc["labels"][torch.tensor(view_neg_at, dtype=torch.long)] = IGNORE_INDEX
            enc["view_neg"] = torch.zeros(len(batch), dtype=torch.bool)
            enc["view_neg"][torch.tensor(view_neg_at, dtype=torch.long)] = True
        return dict(enc)


def verify_label_masking(
    processor,
    target: str = "[frames 53-100, 3.20s] gripper closes at frame 47 (3.13s)",
) -> bool:
    """Assert the supervised span decodes back to exactly the target text.

    Run after any change of model, tokeniser, or chat template. A failure here
    trains on the wrong tokens with no error and no visible symptom, so the
    trainer refuses to start when this returns False.
    """
    tok = getattr(processor, "tokenizer", processor)
    ex = Example(
        frames=np.zeros((1, 8, 8, 3), np.uint8), target=target, episode_index=0,
        start=0, stop=1, kind="random", source="descriptor",
        aux_targets=None, instructions=[],
    )
    text = chat_template(processor, build_messages(ex, include_target=True),
                         add_generation_prompt=False)
    ids = torch.tensor(tok(text, add_special_tokens=False)["input_ids"])
    col = QwenVLCollator(processor=processor)
    begin = col._answer_start(ids)
    if begin is None:
        return False
    decoded = tok.decode(ids[begin:])
    # The template appends the end-of-turn marker after the answer.
    for suffix in (EOT, EOT.strip(), ""):
        if decoded == target + suffix:
            return True
    return False
