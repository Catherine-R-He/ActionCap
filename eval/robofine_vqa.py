#!/usr/bin/env python
"""RoboFine-Bench VQA, answered by our captioner and by the base model.

    python eval/robofine_vqa.py --run data/runs/<name> \
        --out data/derived/robofine/vqa_ft.jsonl --device cuda:0
    python eval/robofine_vqa.py --run data/runs/<name> --no-adapter \
        --out data/derived/robofine/vqa_ots.jsonl --device cuda:1

This is the external check. ActionCap-Bench is built from our own action logs
with our own question generator. RoboFine-Bench is an independent benchmark with
its own videos, ten capabilities and human-reviewed answers.

1,030 multiple-choice questions over 500 clips from ten robot datasets, so 32
embodiments and camera rigs that are nothing like DROID's. The videos come from
the dataset repo rather than our disk, and each one is fetched once and cached.

The comparison that matters is against the majority-answer share, not against
zero. A question set with an imbalanced answer distribution can be beaten by a
model that has learned nothing except which option is usually right.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

SYSTEM = ("You answer multiple-choice questions about a robot manipulation "
          "video. Watch the video and pick the option it supports. Answer with "
          "the option letter only.")
_LETTERS = "ABCDEFGH"


class Clip:
    """The minimum an Example needs to be for QwenVLCollator._metadata.

    It reads `source_fps`, `start` and `stop` to work out the clip's real
    duration, which is what puts true timestamps in the video token block.
    Without them the model is told an 8 s clip is 0.3 s and every temporal
    claim is quietly wrong.
    """

    __slots__ = ("frames", "source_fps", "start", "stop")

    def __init__(self, frames, source_fps, n_source):
        self.frames = frames
        self.source_fps = source_fps
        self.start, self.stop = 0, n_source


def decode(path: str, n_frames: int, max_side: int):
    import av
    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    except Exception:
        return None
    if not frames:
        return None
    n_source = len(frames)
    idx = np.linspace(0, n_source - 1, min(n_frames, n_source)).astype(int)
    out = [frames[i] for i in idx]
    h, w = out[0].shape[:2]
    if max(h, w) > max_side:
        from PIL import Image
        s = max_side / max(h, w)
        out = [np.asarray(Image.fromarray(f).resize(
            (max(1, int(w * s)), max(1, int(h * s))))) for f in out]
    return np.stack(out), n_source


#: The view file is named differently in every source dataset: image.mp4,
#: primary.mp4, camera_top.mp4, head_rgb.mp4, image_0.mp4, wrist.mp4, so the
#: name is resolved from the repo listing. The wrist view is last on purpose.
#: Several clips ship both, and grading a scene question on a gripper close-up
#: would measure the wrong thing.
_VIEW_ORDER = ("primary", "image", "camera_top", "head_rgb", "image_0",
               "image_1", "wrist")


def video_map(cache: Path) -> dict[str, str]:
    """sample_id -> repo path, read from the repo listing and cached."""
    if cache.exists():
        return json.loads(cache.read_text())
    from huggingface_hub import HfApi

    files = [f for f in HfApi().list_repo_files("xlangai/RoboFine-bench",
                                                repo_type="dataset")
             if f.endswith(".mp4")]
    best: dict[str, tuple[int, str]] = {}
    for f in files:
        parts = f.split("/")
        if len(parts) < 4:
            continue
        sid, name = parts[2], parts[-1][:-4]
        rank = (_VIEW_ORDER.index(name) if name in _VIEW_ORDER
                else len(_VIEW_ORDER))
        if sid not in best or rank < best[sid][0]:
            best[sid] = (rank, f)
    out = {k: v[1] for k, v in best.items()}
    cache.write_text(json.dumps(out))
    return out


def _implicit_options(q: dict) -> list[str]:
    """Options for a question that ships without any."""
    if q.get("answer_type") == "yes_no":
        return ["yes", "no"]
    if q.get("answer_type") == "number":
        # The observed answers are small counts, so offer a span around the key
        # rather than an open number line.
        try:
            n = int(str(q["answer"]).strip())
        except (TypeError, ValueError):
            return ["0", "1", "2", "3"]
        return sorted({str(max(0, n + d)) for d in (-2, -1, 0, 1, 2)})
    return [str(q["answer"])]


def _fps(row: dict, n_source: int, default: float = 10.0) -> float:
    """The SOURCE fps of the clip, from its stated duration."""
    m = row.get("meta")
    if isinstance(m, str):
        try:
            m = ast.literal_eval(m)
        except (ValueError, SyntaxError):
            m = {}
    if not isinstance(m, dict):
        return default
    try:
        dur = float(m.get("duration_sec") or 0)
    except (TypeError, ValueError):
        return default
    return n_source / dur if dur > 0 else default


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a training run dir, for its config")
    ap.add_argument("--bench", default=os.path.join(
        os.environ.get("ACTIONCAP_DATA", "data"), "robofine"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-adapter", action="store_true")
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--max-side", type=int, default=320)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--caption-tokens", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="scale the fine-tuned update before merging: 1 is the "
                         "fine-tuned model, 0 the base, between is a weight "
                         "interpolation of the two (WiSE-FT)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="vqa", choices=("vqa", "caption"),
                    help="vqa: the model watches the clip and answers, which is "
                         "the VIDEO track. caption: the model writes a caption of "
                         "the clip and nothing else, which is the first half of "
                         "the CAPTION track. The judge reads those captions and "
                         "answers the same questions without ever seeing the clip, "
                         "and the two numbers separate a description problem from "
                         "a perception problem on somebody else's benchmark")
    ap.add_argument("--self-captions",
                    help="a --mode caption output for this model. Puts its own "
                         "caption of the clip in front of the questions, the "
                         "caption-then-answer test")
    ap.add_argument("--self-caption-mode", default="turns",
                    choices=["turns", "inline"],
                    help="turns: the caption as the model's own first turn under "
                         "the training caption prompt. inline: quoted before the "
                         "questions in one turn")
    ap.add_argument("--think", action="store_true",
                    help="the describe-then-answer format from trace training: "
                         "<think>reasoning</think> then <answer>letters</answer>, "
                         "and only the answer block is parsed")
    a = ap.parse_args()
    if a.think:
        a.max_new_tokens = max(a.max_new_tokens, 1536)
    selfcap = {}
    if a.self_captions:
        with open(a.self_captions) as fh:
            for line in fh:
                r = json.loads(line)
                selfcap[r["sample_id"]] = r["caption"]

    bench = Path(a.bench)
    qa = json.loads((bench / "QAEvalSets.json").read_text())
    samples = {s["sample_id"]: s for s in qa if s.get("status") == "ok"}
    meta = {s["sample_id"]: s for s in json.loads((bench / "EvalSets.json").read_text())}
    vids = video_map(bench / "video_paths.json")
    ids = [i for i in sorted(samples) if i in meta and i in vids]
    missing = [i for i in sorted(samples) if i not in vids]
    if missing:
        print(f"  {len(missing)} clips have no video in the repo", file=sys.stderr)
    if a.limit:
        ids = ids[: a.limit]
    n_q = sum(len(samples[i]["qas"]) for i in ids)
    print(f"{n_q:,} questions over {len(ids):,} clips", flush=True)

    from huggingface_hub import hf_hub_download

    from actioncap.train.collate import QwenVLCollator
    from actioncap.train.config import TrainConfig
    from actioncap.train.modeling import load_processor, resolve_model_class

    run = Path(a.run)
    cfg = TrainConfig.from_json(run / "train_config.json")
    full_ft = not cfg.lora.enabled and not a.no_adapter
    print(f"base model : {cfg.model_id}")
    print(f"weights    : {'none (baseline)' if a.no_adapter else run}")
    processor = load_processor(cfg)
    tok = getattr(processor, "tokenizer", processor)
    tok.padding_side = "left"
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

    rng = random.Random(a.seed)
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if outp.exists():
        with outp.open() as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["question_id"])
                except Exception:
                    pass

    stats = collections.defaultdict(collections.Counter)
    t0 = time.time()
    with outp.open("a") as fh, torch.inference_mode():
        for k, sid in enumerate(ids):
            qas = [q for q in samples[sid]["qas"] if q["question_id"] not in done]
            if not qas:
                continue
            ds_name = meta[sid]["dataset"]
            try:
                path = hf_hub_download("xlangai/RoboFine-bench", vids[sid],
                                       repo_type="dataset")
            except Exception as exc:
                print(f"  skip {sid}: {type(exc).__name__}: {str(exc)[:90]}",
                      file=sys.stderr)
                continue
            got = decode(path, a.num_frames, a.max_side)
            if got is None:
                print(f"  skip {sid}: could not decode", file=sys.stderr)
                continue
            frames, n_source = got
            # `meta` arrives as a dict on some rows and as its repr on others, so
            # it is read defensively.
            ex = Clip(frames, _fps(meta[sid], n_source), n_source)

            if a.mode == "caption":
                # Exactly the prompt the model was trained on, so this measures
                # the captioner rather than its ability to follow a new
                # instruction.
                from actioncap.train.dataset import SYSTEM_PROMPT, USER_PROMPT
                msgs = [{"role": "system",
                         "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": [
                            {"type": "video"},
                            {"type": "text", "text": USER_PROMPT}]}]
                text = processor.apply_chat_template(msgs, tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
                try:
                    enc = processor(text=[text], videos=[list(frames)],
                                    video_metadata=[collator._metadata(ex)],
                                    return_tensors="pt", padding=True,
                                    do_sample_frames=False, cap_pixels_per_frame=True)
                except Exception as exc:
                    print(f"  skip {sid}: processor: {type(exc).__name__}",
                          file=sys.stderr)
                    continue
                enc = {kk: (v.to(a.device) if hasattr(v, "to") else v)
                       for kk, v in enc.items()}
                gen = model.generate(**enc, max_new_tokens=a.caption_tokens,
                                     do_sample=False)
                cap = processor.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                             skip_special_tokens=True)[0].strip()
                fh.write(json.dumps({"episode_index": ids.index(sid),
                                     "sample_id": sid, "dataset": ds_name,
                                     "caption": cap}, ensure_ascii=False) + "\n")
                fh.flush()
                continue

            for i in range(0, len(qas), a.per_prompt):
                chunk = qas[i: i + a.per_prompt]
                lines = ["Answer these questions about the video."]
                shuf = []
                for n, q in enumerate(chunk, 1):
                    # Some questions ship with an empty options list, yes/no
                    # and counts. Rendered as they are they offer no letter to
                    # pick and would always score zero.
                    opts = list(q["options"]) or _implicit_options(q)
                    rng.shuffle(opts)
                    shuf.append(opts)
                    lines.append(f"\n{n}. {q['question']}")
                    for j, o in enumerate(opts):
                        lines.append(f"   {_LETTERS[j]}. {o}")
                lines.append(f"\nGive {len(chunk)} answers, one per line, letter only.")
                ask = "\n".join(lines)
                cap = selfcap.get(sid) if a.self_captions else None
                if cap and a.self_caption_mode == "turns":
                    from actioncap.train.dataset import SYSTEM_PROMPT, USER_PROMPT
                    msgs = [{"role": "system",
                             "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                            {"role": "user", "content": [
                                {"type": "video"},
                                {"type": "text", "text": USER_PROMPT}]},
                            {"role": "assistant",
                             "content": [{"type": "text", "text": cap}]},
                            {"role": "user",
                             "content": [{"type": "text", "text": ask}]}]
                else:
                    if cap:
                        ask = ("Your own description of this clip:\n" + cap +
                               "\n\nUse it, and the video, to answer.\n\n" + ask)
                    if a.think:
                        from actioncap.train.dataset import THINK_SYSTEM_PROMPT
                        system = THINK_SYSTEM_PROMPT
                    else:
                        system = SYSTEM
                    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                            {"role": "user", "content": [
                                {"type": "video"},
                                {"type": "text", "text": ask}]}]
                text = processor.apply_chat_template(msgs, tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
                try:
                    enc = processor(text=[text], videos=[list(frames)],
                                    video_metadata=[collator._metadata(ex)],
                                    return_tensors="pt", padding=True,
                                    do_sample_frames=False, cap_pixels_per_frame=True)
                except Exception as exc:
                    print(f"  skip {sid}: processor: {type(exc).__name__}",
                          file=sys.stderr)
                    break
                enc = {kk: (v.to(a.device) if hasattr(v, "to") else v)
                       for kk, v in enc.items()}
                gen = model.generate(**enc, max_new_tokens=a.max_new_tokens,
                                     do_sample=False)
                raw = processor.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                             skip_special_tokens=True)[0]
                if a.think:
                    m = re.search(r"<answer>(.*?)(?:</answer>|$)", raw, re.S)
                    raw = m.group(1) if m else ""
                picks: list[str | None] = [None] * len(chunk)
                for m in re.finditer(r"^\s*(\d+)\s*[.):]?\s*([A-H])\b", raw, re.M):
                    j = int(m.group(1)) - 1
                    if 0 <= j < len(chunk):
                        picks[j] = m.group(2)
                if not any(picks):
                    for j, ch in enumerate(re.findall(r"\b([A-H])\b", raw)[:len(chunk)]):
                        picks[j] = ch
                for q, opts, pick in zip(chunk, shuf, picks):
                    chosen = (opts[_LETTERS.index(pick)]
                              if pick and _LETTERS.index(pick) < len(opts) else None)
                    correct = chosen is not None and chosen == q["answer"]
                    for key in (q["capability"], "ALL"):
                        stats[key]["n"] += 1
                        stats[key]["correct"] += correct
                        stats[key]["answered"] += pick is not None
                    fh.write(json.dumps({
                        "question_id": q["question_id"], "sample_id": sid,
                        "dataset": ds_name, "capability": q["capability"],
                        "chosen": chosen, "answer": q["answer"],
                        "correct": correct}, ensure_ascii=False) + "\n")
                fh.flush()
            if (k + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  {k + 1:,}/{len(ids):,} clips  {(k + 1) / el:.2f} clip/s  "
                      f"running accuracy {stats['ALL']['correct'] / max(stats['ALL']['n'], 1):.3f}",
                      flush=True)

    # Chance is the majority answer, not zero.
    by_cap = collections.defaultdict(collections.Counter)
    for s in samples.values():
        for q in s["qas"]:
            by_cap[q["capability"]][q["answer"]] += 1
    print(f"\n{'capability':28s} {'n':>6s} {'accuracy':>9s} {'majority':>9s} {'lift':>7s}")
    for cap in sorted(k for k in stats if k != "ALL"):
        c = stats[cap]
        acc = c["correct"] / max(c["n"], 1)
        cnt = by_cap[cap]
        maj = max(cnt.values()) / sum(cnt.values()) if cnt else 0.0
        print(f"  {cap:26s} {c['n']:6,d} {acc:9.3f} {maj:9.3f} {acc - maj:+7.3f}")
    c = stats["ALL"]
    acc = c["correct"] / max(c["n"], 1)
    allc = collections.Counter(q["answer"] for s in samples.values() for q in s["qas"])
    maj = max(allc.values()) / sum(allc.values())
    print(f"  {'ALL':26s} {c['n']:6,d} {acc:9.3f} {maj:9.3f} {acc - maj:+7.3f}")
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
