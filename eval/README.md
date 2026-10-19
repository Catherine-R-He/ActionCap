# Evaluation

```Shell
RUN=data/runs/actioncap-4b ALPHA=0.75 eval/eval.sh
```

`eval/eval.sh` runs the six tracks on six GPUs, writes everything to
`data/derived/eval/<run>_a<ALPHA>/` and prints a summary. `ALPHA` scales the
fine-tuned update before it is merged (WiSE-FT). `ALPHA=0` is the base model,
and the paper reports `ALPHA=0.75` for every model.

| track | model output | scored by |
|---|---|---|
| teleoperated caption | `caption_droid.py`, exterior camera | `judge_caption_track.py` |
| teleoperated video | `video_track.py` | answer key |
| UMI caption | `caption_umi.py`, 8 frames | `judge_caption_track.py` |
| UMI video | `video_track.py --spec fastumi` | answer key |
| RoboFine-Bench VQA | `robofine_vqa.py` | answer key, over 1,014 distinct questions |
| RoboFine-Bench caption | `robofine_vqa.py --mode caption`, 16 frames | `judge_robofine_captions.sh` |

The caption-track judge is Qwen3-VL-8B-Instruct, which answers each question
from the caption alone. `judge_robofine_captions.sh` scores RoboFine captions
with a local Qwen3-VL-8B judge served by vLLM, using RoboFine's own prompt,
parser and scoring. The paper's RoboFine caption rows are judged by Gemini 3.8
Flash instead.

```Shell
E=data/derived/eval/actioncap-4b_a0.75
python eval/robofine_caption.py steps --captions $E/robofine_caption.jsonl --out $E/gemini_steps.jsonl
GEMINI_API_KEY=... python eval/robofine_caption.py judge --provider gemini --model gemini-3.8-flash \
    --caption $E/gemini_steps.jsonl --output-dir $E/robofine_caption_gemini
```
