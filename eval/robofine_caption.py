#!/usr/bin/env python
"""RoboFine-Bench Caption track, run with RoboFine's own evaluation code.

    # 1. our captions, in their format
    python eval/robofine_caption.py steps \
        --captions data/derived/eval/<tag>/robofine_caption.jsonl \
        --out data/derived/robofine/<tag>_CaptionResult.jsonl

    # 2. their judge, their prompt, their scoring
    GEMINI_API_KEY=... python eval/robofine_caption.py judge \
        --caption data/derived/robofine/<tag>_CaptionResult.jsonl \
        --output-dir data/derived/robofine/judge_<tag>

This is the track that matches what a captioner produces. Their VQA track asks a
model to answer multiple choice from a clip; their Caption track asks it to
describe the clip and then scores the description against 11,631 human-reviewed
atomic facts over 500 videos, 23.3 facts a sample. Three metrics, theirs:

    Consistency        = (match + 0.5 * partial) / aligned facts
    Coverage           = (match + 0.5 * partial) / GT facts
    Anti-Hallucination = 1 - hallucinated / caption facts

**Everything that decides a number here is theirs and is imported, not
reimplemented**: the prompt `direct_alignment.txt`, the payload builder, the
response parser, the partial-credit alpha, the equal capability weights and the
summary. The one thing replaced is the transport. Their client posts to
DashScope and their published numbers use GPT-5.4. Here `call_api` is swapped
for a Gemini call or a local vLLM server, and everything downstream is untouched.

**So these numbers are comparable across models scored with the same judge and
are not directly comparable to their leaderboard**, because a different judge
model grades differently. Say which judge produced a number whenever one is
quoted.

We are natively in their HARD setting. Their Easy setting hands the model the
goal-level task instruction; our prompt is "Describe the robot's motion in this
clip" and names no task.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import types
from pathlib import Path

BENCH = Path(os.environ.get("ACTIONCAP_DATA", "data")) / "robofine"
OFFICIAL = BENCH / "FineVLA" / "RoboFine-Bench" / "caption_eval" / "atomic_eval"

_SENT = re.compile(r"(?<=[.!?])\s+")


def to_steps(caption: str) -> list[str]:
    """Their format is an ordered list of step descriptions, ours is a paragraph.

    Split on sentences. The grounded captions are already one sentence per step,
    "To pick up the blue ring, the arm ... . To set it down, ...", so this
    recovers the structure rather than imposing one. Their prompt reads the list
    as a whole narrative and allows cross-step inference, so the exact split
    granularity is not load-bearing.
    """
    text = " ".join((caption or "").split())
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def cmd_steps(a) -> int:
    n = 0
    with open(a.captions) as fh, open(a.out, "w") as w:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sid = r.get("sample_id")
            if not sid:
                continue
            w.write(json.dumps({"sample_id": sid,
                                "caption_result": to_steps(r.get("caption", ""))},
                               ensure_ascii=False) + "\n")
            n += 1
    print(f"{n:,} captions -> {a.out}")
    if "_CaptionResult" not in Path(a.out).name:
        print("NOTE: their pipeline reads the model name out of the filename, "
              "so it should end in _CaptionResult.jsonl", file=sys.stderr)
    return 0


def _install_local_transport(base_url: str, model: str):
    """Point their pipeline at a local vLLM server over plain HTTP.

    The cheap local judge is for comparing models during development, and
    Gemini is for the final numbers. Same prompt, same parser, same scoring.
    Only the transport differs, and every number should be labelled with the
    judge that produced it.
    """
    import httpx

    http = httpx.Client(timeout=600.0)
    url = base_url.rstrip("/") + "/chat/completions"

    def call_api(_client, system_prompt, user_payload, model=model, temperature=0.1,
                 max_retries=6, sample_id="unknown", enable_thinking=False, **kw):
        body = {"model": model, "temperature": temperature,
                "max_tokens": 16384,
                "messages": [{"role": "system", "content": system_prompt},
                             {"role": "user",
                              "content": json.dumps(user_payload, ensure_ascii=False,
                                                    indent=2)}]}
        for attempt in range(max_retries):
            try:
                r = http.post(url, json=body)
                r.raise_for_status()
                txt = (r.json()["choices"][0]["message"]["content"] or "").strip()
                if txt:
                    return txt
            except Exception as exc:                      # noqa: BLE001
                if attempt == max_retries - 1:
                    print(f"  {sample_id}: {type(exc).__name__}: {str(exc)[:120]}",
                          file=sys.stderr)
        return ""

    import atomic_eval.judge_client as jc
    import atomic_eval.pipeline as pl
    jc.call_api = call_api
    pl.call_api = call_api


def _install_gemini_transport(model: str, key: str):
    """Swap only the network call. Prompt, parsing and scoring stay theirs."""
    from google import genai
    from google.genai import types as gt

    client = genai.Client(api_key=key)

    def call_api(_client, system_prompt, user_payload, model=model, temperature=0.1,
                 max_retries=8, sample_id="unknown", enable_thinking=False, **kw):
        text = json.dumps(user_payload, ensure_ascii=False, indent=2)
        last = ""
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=text,
                    config=gt.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        # Their payloads are large and the reply is a fact-by-fact
                        # JSON, so a small budget truncates mid-object and the
                        # parser returns None on a response that was nearly right.
                        max_output_tokens=32768,
                    ),
                )
                last = (resp.text or "").strip()
                if last:
                    return last
            except Exception as exc:                      # noqa: BLE001
                last = ""
                if attempt == max_retries - 1:
                    print(f"  {sample_id}: {type(exc).__name__}: {str(exc)[:120]}",
                          file=sys.stderr)
        return last

    import atomic_eval.judge_client as jc
    import atomic_eval.pipeline as pl
    jc.call_api = call_api
    pl.call_api = call_api                                # pipeline imported by name
    return client


def cmd_judge(a) -> int:
    key = os.environ.get("GEMINI_API_KEY")
    if a.provider == "gemini" and not key:
        print("GEMINI_API_KEY is not set", file=sys.stderr)
        return 2
    if not OFFICIAL.exists():
        print(f"RoboFine's own code is not here: {OFFICIAL}\n"
              f"git clone --depth 1 https://github.com/xlang-ai/FineVLA.git "
              f"inside {BENCH}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(OFFICIAL))
    # Their client is constructed with the openai package, which is not installed
    # and is not used once the transport is swapped. A stub keeps the import.
    if "openai" not in sys.modules:
        stub = types.ModuleType("openai")
        stub.OpenAI = lambda **kw: types.SimpleNamespace(api_key="", base_url="")
        sys.modules["openai"] = stub

    if a.provider == "local":
        _install_local_transport(a.base_url, a.model)
    else:
        _install_gemini_transport(a.model, key)
    from atomic_eval.pipeline import run_direct_alignment

    args = argparse.Namespace(
        gt_facts=str(BENCH / "GT_AtomicFacts.jsonl"),
        caption=a.caption, output_dir=a.output_dir, rerun_all=a.rerun_all,
        model=a.model, temperature=0.1, max_retries=a.max_retries,
        num_workers=a.workers, enable_thinking=False,
        api_key="unused", base_url="unused",
    )
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    run_direct_alignment(args)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("steps", help="our captions into their CaptionResult format")
    s.add_argument("--captions", required=True)
    s.add_argument("--out", required=True)
    j = sub.add_parser("judge", help="their direct-alignment judge and scoring")
    j.add_argument("--caption", required=True)
    j.add_argument("--output-dir", required=True)
    j.add_argument("--provider", default="local", choices=("local", "gemini"),
                   help="local: a vLLM server, for comparing models. gemini: "
                        "for final reported numbers. Record which judge ran "
                        "beside every number either way")
    j.add_argument("--base-url", default="http://127.0.0.1:8011/v1")
    j.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    j.add_argument("--workers", type=int, default=8)
    j.add_argument("--max-retries", type=int, default=8)
    j.add_argument("--rerun-all", action="store_true")
    a = ap.parse_args()
    return cmd_steps(a) if a.cmd == "steps" else cmd_judge(a)


if __name__ == "__main__":
    raise SystemExit(main())
