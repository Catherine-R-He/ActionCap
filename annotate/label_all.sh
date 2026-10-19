#!/usr/bin/env bash
# Ground the whole DROID corpus with the LLM annotator.
#
# One shard per GPU, sharded on episode_index so the shards are a clean
# partition and any one of them can be re-run on its own. Every shard appends
# as it goes and skips what its output file already holds, so a killed run
# costs one chunk, not one shard.
#
#   ACTIONCAP_DATA=data DROID_ROOT=data/droid/molmoact2_droid \
#   VLLM_PYTHON=/path/to/vllm-env/bin/python NGPU=8 annotate/label_all.sh
#
# VLLM_PYTHON is the python of an environment with vLLM installed. It defaults
# to `python` on PATH. Re-running after a crash is the recovery procedure.
set -uo pipefail

REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${ACTIONCAP_DATA:-data}"
DROID="${DROID_ROOT:-data/droid/molmoact2_droid}"
ANNOT="${ANNOT:-$DATA/derived/captions/all.jsonl}"
OUT="${OUT:-$DATA/derived/ground}"
LOG="${LOG:-$DATA/logs/ground}"
PY="${VLLM_PYTHON:-python}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
NGPU="${NGPU:-8}"
CHUNK="${CHUNK:-200}"

PY_PATH="$(command -v "$PY")" || { echo "missing: $PY" >&2; exit 1; }
# vLLM shells out to ninja during kernel warm-up, so the environment's bin
# directory has to be on PATH, not just its python.
export PATH="$(dirname "$PY_PATH"):$PATH"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

for v in "$REPO/annotate/label.py" "$ANNOT" "$DROID"; do
  [ -e "$v" ] || { echo "missing: $v" >&2; exit 1; }
done
mkdir -p "$OUT" "$LOG"

echo "repo   $REPO"
echo "annot  $ANNOT"
echo "droid  $DROID"
echo "out    $OUT"
echo "model  $MODEL   shards $NGPU   chunk $CHUNK"

for r in $(seq 0 $((NGPU - 1))); do
  "$PY_PATH" "$REPO/annotate/label.py" \
      --annotations "$ANNOT" --dataset-root "$DROID" --model "$MODEL" \
      --rank "$r" --world "$NGPU" --gpus "$r" --chunk "$CHUNK" \
      --out "$OUT/shard-$(printf %02d "$r").jsonl" \
      > "$LOG/shard-$(printf %02d "$r").log" 2>&1 &
  echo "  rank $r -> GPU $r, log $LOG/shard-$(printf %02d "$r").log"
done

wait
echo "all shards exited at $(date -Is)"
wc -l "$OUT"/shard-*.jsonl
