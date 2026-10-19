#!/usr/bin/env bash
# RoboFine's caption track for the given eval TAGs, with one vLLM judge server.
#
#   eval/judge_robofine_captions.sh <tag1> <tag2> ...
#
# Reads $D/derived/eval/<TAG>/robofine_caption.jsonl, which eval/eval.sh
# writes, and leaves the score in <TAG>/robofine_caption_judge/dataset_summary.json.
# Their prompt, parser and scoring, imported from their repo. The judge is a
# local Qwen3-VL-8B-Instruct pinned to one revision, so scores are comparable
# across models and machines.
set -uo pipefail
cd "$(dirname "$0")/.."
D=${ACTIONCAP_DATA:-data}
E=$D/derived/eval
# vLLM venv. Its bin goes on PATH because vLLM calls ninja during warm-up.
VLLM_ENV=${VLLM_ENV:-$D/envs/vllm}
V=$VLLM_ENV
GPU=${GPU:-0}
PORT=${PORT:-8011}
JUDGE_REV=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
export HF_HOME=${HF_HOME:-$D/cache/hf} TOKENIZERS_PARALLELISM=false
say() { echo "=== rfjudge $* :: $(date -Is)"; }

CUDA_VISIBLE_DEVICES=$GPU PATH="$V/bin:$PATH" "$V/bin/vllm" serve Qwen/Qwen3-VL-8B-Instruct \
    --revision $JUDGE_REV --port $PORT --gpu-memory-utilization 0.85 \
    --max-model-len 32768 --served-model-name judge > "$E/rfjudge_server_$PORT.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for _ in $(seq 1 60); do
  curl -s http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && break
  sleep 20
done
curl -s http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 || {
  say "judge server never came up, see $E/rfjudge_server_$PORT.log"; exit 1; }

for t in "$@"; do
  [ -s "$E/$t/robofine_caption.jsonl" ] || { say "$t has no robofine_caption.jsonl"; continue; }
  python eval/robofine_caption.py steps \
      --captions "$E/$t/robofine_caption.jsonl" --out "$E/$t/${t}_CaptionResult.jsonl"
  python eval/robofine_caption.py judge --provider local \
      --base-url http://127.0.0.1:$PORT/v1 --model judge \
      --caption "$E/$t/${t}_CaptionResult.jsonl" \
      --output-dir "$E/$t/robofine_caption_judge" --workers 8
  say "$t rc=$?"
done
