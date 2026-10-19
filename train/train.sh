#!/usr/bin/env bash
# The ActionCap recipe: LoRA on grounded DROID captions mixed with log-verified
# questions, three cameras, 16 frames, two epochs, effective batch 24.
#
#   OUTPUT=data/runs/actioncap-4b train/train.sh
#   MODEL=Qwen/Qwen3-VL-8B-Instruct OUTPUT=data/runs/actioncap-8b train/train.sh
#   MODEL=Qwen/Qwen3.5-9B EXTRA="--lora-targets language_linears" \
#       OUTPUT=data/runs/actioncap-9b train/train.sh
#
# Qwen3.5 needs --lora-targets language_linears, since most of its layers use
# linear attention with different projection names. Keep the effective batch at
# 24, NGPU x BATCH x ACCUM. 8 x 3 x 1 is the default and 8 x 1 x 3 fits less memory.
# Extra arguments are passed on to train/train.py.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen3-VL-4B-Instruct}
OUTPUT=${OUTPUT:?set OUTPUT to a run directory}
NGPU=${NGPU:-8}
BATCH=${BATCH:-3}
ACCUM=${ACCUM:-1}
export HF_HOME="${HF_HOME:-${ACTIONCAP_DATA:-data}/cache/hf}"
# Each rank runs its own dataloader workers, so too many can starve the GPUs.
WORKERS=${WORKERS:-3}

exec torchrun --nproc_per_node="$NGPU" --master_port="${PORT:-29517}" train/train.py \
    --dataloader-workers "$WORKERS" \
    --model "$MODEL" ${EXTRA:-} \
    --captions data/train/captions.jsonl.gz \
    --caption-mode qualitative --supervision caption \
    --cameras exterior_1 exterior_2 wrist --val-episodes 1076 \
    --num-frames 16 --batch-size "$BATCH" --grad-accum "$ACCUM" --aux-weight 0.5 \
    --lr 1e-4 --lora-r 32 --epochs 2 --save-steps 1000 --eval-steps 4000 \
    --view-weight 0 \
    --train-qa data/train/questions.jsonl.gz \
    --qa-ratio 0.25 --qa-per-example 4 \
    --output "$OUTPUT" "$@"
