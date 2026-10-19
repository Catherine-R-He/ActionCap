#!/usr/bin/env bash
# All six tracks for one run at one blend weight, on six GPUs.
#
#   RUN=data/runs/actioncap-4b ALPHA=0.75 eval/eval.sh
#
# ALPHA scales the fine-tuned update before it is merged (WiSE-FT). ALPHA=0 is
# the base model through the same code path. The paper reports ALPHA=0.75.
set -uo pipefail
cd "$(dirname "$0")/.."

RUN=${RUN:?set RUN to a training output directory}
ALPHA=${ALPHA:-0.75}
TAG=${TAG:-$(basename "$RUN")_a$ALPHA}
D=${ACTIONCAP_DATA:-data}
OUT=$D/derived/eval/$TAG
mkdir -p "$OUT"
# The judges run in the vLLM environment, which must also be on PATH because
# vLLM calls ninja during warm-up. Everything else runs in the main environment.
VLLM_ENV=${VLLM_ENV:-$D/envs/vllm}
vllm_python() { PATH="$VLLM_ENV/bin:$PATH" "$VLLM_ENV/bin/python" "$@"; }
export HF_HOME=${HF_HOME:-$D/cache/hf} TOKENIZERS_PARALLELISM=false
S="--lora-scale $ALPHA"
UMI=data/test/umi_episodes.jsonl.gz

echo "== 1/3 captions and video-track answers"
python eval/caption_droid.py --run "$RUN" $S --split val --val-episodes 1076 \
    --cameras exterior_1 --out "$OUT/caption_teleop.jsonl" --device cuda:0 \
    > "$OUT/caption_teleop.log" 2>&1 &
python eval/caption_umi.py --mode finetuned --run "$RUN" $S --spec fastumi \
    --annotations $UMI --limit 1000 --num-frames 8 \
    --out "$OUT/caption_umi.jsonl" --gpus 1 > "$OUT/caption_umi.log" 2>&1 &
python eval/robofine_vqa.py --run "$RUN" $S --mode caption --num-frames 16 \
    --out "$OUT/robofine_caption.jsonl" --device cuda:2 > "$OUT/robofine_caption.log" 2>&1 &
python eval/video_track.py --run "$RUN" $S --checklist data/bench/teleop.jsonl.gz \
    --cameras exterior_1 --out "$OUT/teleop_video_track.jsonl" --device cuda:3 \
    > "$OUT/teleop_video_track.log" 2>&1 &
python eval/video_track.py --run "$RUN" $S --checklist data/bench/umi.jsonl.gz \
    --annotations $UMI --spec fastumi --out "$OUT/umi_video_track.jsonl" --device cuda:4 \
    > "$OUT/umi_video_track.log" 2>&1 &
python eval/robofine_vqa.py --run "$RUN" $S --out "$OUT/robofine_vqa.jsonl" --device cuda:5 \
    > "$OUT/robofine_vqa.log" 2>&1 &
wait

echo "== 2/3 caption track, a judge answers from the captions alone"
vllm_python eval/judge_caption_track.py --checklist data/bench/teleop.jsonl.gz \
    --captions "$OUT/caption_teleop.jsonl" --out "$OUT/teleop_caption_track.jsonl" --gpus 0 \
    > "$OUT/teleop_caption_track.log" 2>&1 &
vllm_python eval/judge_caption_track.py --checklist data/bench/umi.jsonl.gz \
    --captions "$OUT/caption_umi.jsonl" --out "$OUT/umi_caption_track.jsonl" --gpus 1 \
    > "$OUT/umi_caption_track.log" 2>&1 &
wait

echo "== 3/3 RoboFine captions, local judge"
GPU=2 eval/judge_robofine_captions.sh "$TAG" > "$OUT/robofine_judge.log" 2>&1

python eval/summarize.py "$OUT"
