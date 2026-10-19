#!/usr/bin/env python
"""The caption track: answer the checklist from a generated caption alone.

    export PATH="$VLLM_ENV/bin:$PATH"     # vLLM needs ninja from its venv
    python eval/judge_caption_track.py \
        --checklist data/bench/teleop.jsonl.gz \
        --captions data/runs/<name>/<preds>.jsonl \
        --out data/derived/judge/<tag>.jsonl

The judge sees ONLY the caption. It never sees the video, the action log or the
answer key. That is what makes this measure whether the caption carries the fact,
rather than whether the model that wrote it knew the fact.

Three numbers come out, following MotionAtlas, and they mean different things:

  coverage   the share of questions the judge could answer at all, rather than
             picking "the caption does not say". A caption that omits a fact
             fails here and is not penalised as an error.
  precision  accuracy over the questions it did answer. A caption that states a
             fact wrongly fails here.
  accuracy   correct over all questions, which is the two combined.

Collapsed into one number, a caption that says nothing would score the same as
one that says something false.

Only the caption track is run here. The video track needs the model to watch the
clip and is a different script.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import random
import re
import sys
from pathlib import Path

SYSTEM = """You answer multiple-choice questions about a robot manipulation clip.

You have NOT seen the clip. All you have is one written description of it. \
Answer each question using ONLY that description.

- Pick the option that the description supports.
- If the description does not say, pick the option that says so. That is a real \
answer, not a failure, and guessing instead makes the result worse.
- Do not use general knowledge about how robots usually behave. If the \
description does not contain it, the description does not say.

Answer with the option LETTER only, one per line, in the order the questions are \
asked, like:
1. C
2. A"""

_LETTERS = "ABCDEFGH"


def build_prompt(caption: str, items: list[dict]) -> str:
    out = [f"DESCRIPTION OF THE CLIP:\n{caption.strip()}\n", "QUESTIONS:"]
    for n, it in enumerate(items, 1):
        out.append(f"\n{n}. {it['text']}")
        for k, opt in enumerate(it["_shuffled"]):
            out.append(f"   {_LETTERS[k]}. {opt}")
    out.append(f"\nGive {len(items)} answers, one per line, letter only.")
    return "\n".join(out)


def parse_answers(raw: str, n: int) -> list[str | None]:
    """One letter per question. Missing or unreadable lines stay None."""
    got: list[str | None] = [None] * n
    for m in re.finditer(r"^\s*(\d+)\s*[.):]?\s*([A-H])\b", raw or "", re.M):
        i = int(m.group(1)) - 1
        if 0 <= i < n:
            got[i] = m.group(2)
    if not any(got):
        # A bare run of letters, which is what a terse model returns.
        letters = re.findall(r"\b([A-H])\b", raw or "")
        for i, ch in enumerate(letters[:n]):
            got[i] = ch
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checklist", required=True)
    ap.add_argument("--captions", required=True)
    ap.add_argument("--field", default="caption")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--per-prompt", type=int, default=12,
                    help="questions per request. Too many and the model loses "
                         "the numbering; too few and the caption is re-read "
                         "once per question")
    ap.add_argument("--limit-episodes", type=int)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    items = []
    # The shipped checklists are gzipped; 36 MB of JSONL is not a
    # thing to keep in git uncompressed.
    opener = gzip.open if a.checklist.endswith(".gz") else open
    with opener(a.checklist, "rt") as fh:
        for line in fh:
            it = json.loads(line)
            # Interval answers are not multiple choice and the caption track has
            # no way to score a free-form time range against a caption that
            # states no times. They belong to the video track.
            if it["track"] == "caption" and it.get("options"):
                items.append(it)
    caps = {}
    with open(a.captions) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get(a.field):
                caps[int(r["episode_index"])] = r[a.field]

    by_ep: dict[int, list[dict]] = collections.defaultdict(list)
    for it in items:
        if it["episode_index"] in caps:
            by_ep[it["episode_index"]].append(it)
    eps = sorted(by_ep)
    if a.limit_episodes:
        eps = eps[: a.limit_episodes]
    print(f"{sum(len(by_ep[e]) for e in eps):,} caption-track questions "
          f"over {len(eps):,} episodes", flush=True)
    if not eps:
        return 1

    rng = random.Random(a.seed)
    jobs = []
    for e in eps:
        qs = by_ep[e]
        for i in range(0, len(qs), a.per_prompt):
            chunk = qs[i: i + a.per_prompt]
            for it in chunk:
                # Shuffle per request so option position carries no signal.
                opts = list(it["options"])
                rng.shuffle(opts)
                it["_shuffled"] = opts
            jobs.append((e, chunk))

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="auto", max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, trust_remote_code=True,
              disable_log_stats=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": build_prompt(caps[e], chunk)}],
        tokenize=False, add_generation_prompt=True) for e, chunk in jobs]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                max_tokens=a.max_tokens))

    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(lambda: collections.Counter())
    with outp.open("w") as fh:
        for (e, chunk), o in zip(jobs, outs):
            picks = parse_answers(o.outputs[0].text, len(chunk))
            for it, pick in zip(chunk, picks):
                opts = it["_shuffled"]
                chosen = (opts[_LETTERS.index(pick)]
                          if pick and _LETTERS.index(pick) < len(opts) else None)
                # "The caption does not say" is an omission, not an error.
                omitted = chosen is not None and chosen.lower().startswith(
                    ("the caption does not", "cannot tell"))
                correct = chosen is not None and chosen == it["answer"]
                s = stats[it["aspect"]]
                s["n"] += 1
                s["unparsed"] += pick is None
                s["omitted"] += omitted
                s["answered"] += (not omitted) and pick is not None
                s["correct"] += correct
                stats[("ALL", it["verifier"])]["n"] += 1
                stats[("ALL", it["verifier"])]["correct"] += correct
                stats[("ALL", it["verifier"])]["omitted"] += omitted
                stats[("ALL", it["verifier"])]["answered"] += (
                    (not omitted) and pick is not None)
                fh.write(json.dumps({
                    "qid": it["qid"], "aspect": it["aspect"],
                    "verifier": it["verifier"], "chosen": chosen,
                    "answer": it["answer"], "correct": correct,
                    "omitted": omitted}, ensure_ascii=False) + "\n")

    def row(c):
        n = max(c["n"], 1)
        ans = max(c["answered"], 1)
        return (c["n"], c["correct"] / n, c["answered"] / n, c["correct"] / ans)

    print(f"\n{'aspect':24s} {'n':>7s} {'accuracy':>9s} {'coverage':>9s} "
          f"{'precision':>10s}")
    for k in sorted((k for k in stats if isinstance(k, str))):
        n, acc, cov, pre = row(stats[k])
        print(f"  {k:22s} {n:7,d} {acc:9.3f} {cov:9.3f} {pre:10.3f}")
    for v in ("log", "vision"):
        if ("ALL", v) in stats:
            n, acc, cov, pre = row(stats[("ALL", v)])
            print(f"  {'ALL ' + v:22s} {n:7,d} {acc:9.3f} {cov:9.3f} {pre:10.3f}")
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
