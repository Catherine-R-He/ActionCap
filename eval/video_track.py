#!/usr/bin/env python
"""The video track: answer the checklist from the clip, with no caption.

    python eval/video_track.py --run data/runs/<name> \
        --checklist data/bench/teleop.jsonl.gz --cameras exterior_1 \
        --out data/derived/judge/<tag>.jsonl --device cuda:0
    # ... and the same command with --no-adapter for the off-the-shelf baseline

This is the second of the two modes. The caption track asks whether the written
description carries the fact; this asks whether the model can see the fact at
all. A model strong here and weak there has a description problem; weak here is
a perception problem, and one score cannot tell those apart.

The captioner answers its own benchmark, so this is the same weights, the same
frames and the same processor as `predict.py`. Only the prompt changes: a
question and its options instead of "describe the motion". Neither model has had
any question-answering training, which is the point. It measures what the
caption fine-tune did to the model's reading of a clip, not its ability to
follow a quiz format.

Interval questions are skipped. A multiple-choice letter is a fair thing to ask
of a model with no QA training; a free-form list of time ranges is not, and
scoring one badly would say more about the format than about the model.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import os
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from actioncap.train.collate import QwenVLCollator
from actioncap.train.config import TrainConfig
from actioncap.train.dataset import CaptionWindowDataset
from actioncap.train.dataset import SYSTEM_PROMPT as CAPTION_SYSTEM
from actioncap.train.dataset import USER_PROMPT as CAPTION_USER
from actioncap.train.dataset import THINK_SYSTEM_PROMPT as THINK_SYSTEM
from actioncap.train.modeling import load_processor, resolve_model_class

class _Clip:
    """What QwenVLCollator._metadata needs, for a per-task record.

    It reads source_fps, start and stop to work out the clip's real duration,
    which is what puts true timestamps in the video token block. Without them
    the model is told an 8 s clip is 0.3 s.
    """

    __slots__ = ("frames", "source_fps", "start", "stop")

    def __init__(self, frames, source_fps, n_source):
        self.frames = frames
        self.source_fps = source_fps
        self.start, self.stop = 0, n_source


SYSTEM = ("You answer multiple-choice questions about a robot manipulation "
          "video. Watch the video and pick the option it supports. Answer with "
          "the option letter only, one per line, numbered to match the "
          "questions.")
_LETTERS = "ABCDEFGH"


def build_question_text(items: list[dict]) -> str:
    out = ["Answer these questions about the video."]
    for n, it in enumerate(items, 1):
        out.append(f"\n{n}. {it['text']}")
        for k, opt in enumerate(it["_shuffled"]):
            out.append(f"   {_LETTERS[k]}. {opt}")
    out.append(f"\nGive {len(items)} answers, one per line, letter only.")
    return "\n".join(out)


def build_messages(items: list[dict], caption: str | None,
                   mode: str) -> list[dict]:
    """The prompt for one chunk, plain or with the model's own caption first."""
    ask = build_question_text(items)
    if caption is None:
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "video"},
                                         {"type": "text", "text": ask}]},
        ]
    if mode == "turns":
        return [
            {"role": "system", "content": [{"type": "text", "text": CAPTION_SYSTEM}]},
            {"role": "user", "content": [{"type": "video"},
                                         {"type": "text", "text": CAPTION_USER}]},
            {"role": "assistant", "content": [{"type": "text", "text": caption}]},
            {"role": "user", "content": [{"type": "text", "text": ask}]},
        ]
    lead = ("Your own description of this clip:\n" + caption +
            ("\n\nUse it to answer.\n\n" if mode == "text"
             else "\n\nUse it, and the video, to answer.\n\n"))
    content = ([] if mode == "text" else [{"type": "video"}]) + [
        {"type": "text", "text": lead + ask}]
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]


def parse_answers(raw: str, n: int) -> list[str | None]:
    got: list[str | None] = [None] * n
    for m in re.finditer(r"^\s*(\d+)\s*[.):]?\s*([A-H])\b", raw or "", re.M):
        i = int(m.group(1)) - 1
        if 0 <= i < n:
            got[i] = m.group(2)
    if not any(got):
        for i, ch in enumerate(re.findall(r"\b([A-H])\b", raw or "")[:n]):
            got[i] = ch
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checklist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--val-episodes", type=int, default=1076)
    ap.add_argument("--cameras", nargs="+", default=["exterior_1"])
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--annotations",
                    help="per-task split, as FastUMI ships. Each record "
                         "carries its own subset_root and local_episode_index, so "
                         "there is no single LeRobot split to build a "
                         "CaptionWindowDataset from and frames are read per record")
    ap.add_argument("--spec", default=None,
                    help="DatasetSpec for --annotations, e.g. fastumi")
    ap.add_argument("--per-prompt", type=int, default=8)
    ap.add_argument("--limit-episodes", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="scale the fine-tuned update before merging: 1 is the "
                         "fine-tuned model, 0 the base, between is a weight "
                         "interpolation of the two (WiSE-FT)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self-captions",
                    help="predict.py output for this run. Puts the model's own "
                         "caption of the clip in front of the questions, to test "
                         "whether answering from its description beats answering "
                         "cold. Option shuffles match a plain run with the same "
                         "seed, so the two are paired item for item")
    ap.add_argument("--self-caption-mode", default="turns",
                    choices=["turns", "inline", "text"],
                    help="turns: the caption is the model's own first turn, asked "
                         "with the training caption prompt, then the questions. "
                         "inline: one QA turn with the caption quoted before the "
                         "questions. text: inline without the video")
    ap.add_argument("--think", action="store_true",
                    help="the describe-then-answer format from --think-ratio "
                         "training: the model writes <think>caption</think> and "
                         "then <answer>letters</answer>, and only the answer "
                         "block is parsed")
    ap.add_argument("--shard", default="0/1",
                    help="K/N: answer only every N-th episode from K. Option "
                         "shuffles are still drawn for every episode, so the "
                         "shards together pair item for item with an unsharded "
                         "run of the same seed")
    a = ap.parse_args()
    if a.think:
        a.max_new_tokens = max(a.max_new_tokens, 1024)
    shard_k, shard_n = (int(x) for x in a.shard.split("/"))
    selfcap: dict[int, str] = {}
    if a.self_captions:
        with open(a.self_captions) as fh:
            for line in fh:
                r = json.loads(line)
                selfcap.setdefault(int(r["episode_index"]), r["caption"])

    items = []
    # The shipped checklists are gzipped; 36 MB of JSONL is not a
    # thing to keep in git uncompressed.
    opener = gzip.open if a.checklist.endswith(".gz") else open
    with opener(a.checklist, "rt") as fh:
        for line in fh:
            it = json.loads(line)
            if it["track"] == "video" and it.get("options"):
                items.append(it)
    by_ep: dict[int, list[dict]] = collections.defaultdict(list)
    for it in items:
        by_ep[it["episode_index"]].append(it)

    run = Path(a.run)
    cfg = TrainConfig.from_json(run / "train_config.json")
    cfg.data.val_episodes = a.val_episodes
    cfg.data.cameras = tuple(a.cameras)
    full_ft = not cfg.lora.enabled and not a.no_adapter
    print(f"base model : {cfg.model_id}")
    print(f"weights    : {'none (baseline)' if a.no_adapter else run}")

    processor = load_processor(cfg)
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"          # batched generation needs left padding
    if hasattr(processor, "padding_side"):
        processor.padding_side = "left"

    per_task = bool(a.annotations)
    ds = None if per_task else CaptionWindowDataset(cfg.data, split=a.split,
                                                    with_aux_targets=False)
    cls = resolve_model_class()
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

    # A per-task split has no single LeRobot root, so frames are read from each
    # record's own subset. The DROID path keeps using the window dataset:
    # ds.items is one (plan index, camera) pair per example and ds.plans holds
    # the windows, so this takes the first example of each episode with questions.
    records: dict[int, dict] = {}
    seen: dict[int, int] = {}
    if per_task:
        from actioncap.data import LeRobotDataset
        from actioncap.data.specs import SPECS

        spec = SPECS[a.spec or cfg.data.spec if hasattr(cfg.data, "spec") else "fastumi"]
        _cache: dict[str, LeRobotDataset] = {}
        with (gzip.open if a.annotations.endswith(".gz") else open)(a.annotations, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if int(r["episode_index"]) in by_ep:
                    records[int(r["episode_index"])] = r
        seen = {e: e for e in records}

        def frames_for(ep):
            r = records[ep]
            # A relative subset_root is a task name under FASTUMI_ROOT.
            root = os.path.join(os.environ.get("FASTUMI_ROOT", "data/fastumi/single_arm"), r["subset_root"])
            if root not in _cache:
                _cache[root] = LeRobotDataset(root, spec=spec)
            d = _cache[root]
            n = int(r["num_frames"])
            picks = np.linspace(0, n - 1, cfg.data.num_frames).astype(int)
            w = d.read_window(int(r["local_episode_index"]), 0, n,
                              cameras=[list(spec.cameras)[0]],
                              frame_indices=picks)
            fr = w.frames[list(spec.cameras)[0]]
            return _Clip(fr, float(r["fps"]), n)
    else:
        for i, (plan_idx, _cam) in enumerate(ds.items):
            ep = int(ds.plans[plan_idx].episode_index)
            if ep in by_ep and ep not in seen:
                seen[ep] = i

        def frames_for(ep):
            return ds[seen[ep]]
    eps = sorted(seen)
    if a.limit_episodes:
        eps = eps[: a.limit_episodes]
    print(f"{sum(len(by_ep[e]) for e in eps):,} video-track questions over "
          f"{len(eps):,} episodes", flush=True)
    if not eps:
        print("no overlap between the checklist and the split", file=sys.stderr)
        return 1

    rng = random.Random(a.seed)
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(collections.Counter)
    t0 = time.time()
    with outp.open("w") as fh, torch.inference_mode():
        for n_ep, ep in enumerate(eps):
            mine = n_ep % shard_n == shard_k
            if not mine or (a.self_captions and ep not in selfcap):
                if mine:
                    print(f"  skip ep{ep}: no caption", file=sys.stderr)
                for it in by_ep[ep]:
                    rng.shuffle(list(it["options"]))
                continue
            try:
                ex = frames_for(ep)
            except Exception as exc:
                print(f"  skip ep{ep}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            qs = by_ep[ep]
            for i in range(0, len(qs), a.per_prompt):
                chunk = qs[i: i + a.per_prompt]
                for it in chunk:
                    opts = list(it["options"])
                    rng.shuffle(opts)
                    it["_shuffled"] = opts
                msgs = build_messages(chunk, selfcap.get(ep) if a.self_captions
                                      else None, a.self_caption_mode)
                if a.think:
                    msgs[0]["content"][0]["text"] = THINK_SYSTEM
                text = processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                if a.self_captions and a.self_caption_mode == "text":
                    enc = processor(text=[text], return_tensors="pt", padding=True)
                else:
                    enc = processor(text=[text], videos=[list(ex.frames)],
                                    video_metadata=[collator._metadata(ex)],
                                    return_tensors="pt", padding=True,
                                    do_sample_frames=False,
                                    cap_pixels_per_frame=True)
                enc = {k: (v.to(a.device) if hasattr(v, "to") else v)
                       for k, v in enc.items()}
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens,
                                     do_sample=False)
                raw = processor.batch_decode(
                    gen[:, enc["input_ids"].shape[1]:],
                    skip_special_tokens=True)[0]
                if a.think:
                    m = re.search(r"<answer>(.*?)(?:</answer>|$)", raw, re.S)
                    raw = m.group(1) if m else ""
                for it, pick in zip(chunk, parse_answers(raw, len(chunk))):
                    opts = it["_shuffled"]
                    chosen = (opts[_LETTERS.index(pick)]
                              if pick and _LETTERS.index(pick) < len(opts) else None)
                    unsure = chosen is not None and chosen.lower().startswith(
                        ("cannot tell", "the caption does not"))
                    correct = chosen is not None and chosen == it["answer"]
                    for key in (it["aspect"], ("ALL", it["verifier"])):
                        s = stats[key]
                        s["n"] += 1
                        s["correct"] += correct
                        s["unsure"] += unsure
                        s["answered"] += (not unsure) and pick is not None
                    fh.write(json.dumps({
                        "qid": it["qid"], "aspect": it["aspect"],
                        "verifier": it["verifier"], "chosen": chosen,
                        "answer": it["answer"], "correct": correct,
                        "unsure": unsure}, ensure_ascii=False) + "\n")
            if (n_ep + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  {n_ep + 1:,}/{len(eps):,} episodes  "
                      f"{(n_ep + 1) / el:.2f} ep/s", flush=True)

    def row(c):
        return (c["n"], c["correct"] / max(c["n"], 1),
                c["answered"] / max(c["n"], 1),
                c["correct"] / max(c["answered"], 1))

    print(f"\n{'aspect':24s} {'n':>7s} {'accuracy':>9s} {'answered':>9s} "
          f"{'precision':>10s}")
    for k in sorted(k for k in stats if isinstance(k, str)):
        n, acc, ans, pre = row(stats[k])
        print(f"  {k:22s} {n:7,d} {acc:9.3f} {ans:9.3f} {pre:10.3f}")
    for v in ("log", "vision"):
        if ("ALL", v) in stats:
            n, acc, ans, pre = row(stats[("ALL", v)])
            print(f"  {'ALL ' + v:22s} {n:7,d} {acc:9.3f} {ans:9.3f} {pre:10.3f}")
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
