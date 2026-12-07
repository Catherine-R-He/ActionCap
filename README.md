# ActionCap: Robot Action Logs as Free Supervision for Motion Captioning
> Authors: Ruozhen He, Qihua Dong, Nisarg A. Shah, Vicente Ordonez

[\[Project Page\]](https://catherine-r-he.github.io/ActionCap/)

![ActionCap overview](assets/overview.jpg)

### Requirements
Training and the video evaluations use the main environment. The caption-track
judges use vLLM, which pins its own torch build, so they get a second one.
```Shell
conda create -n actioncap python=3.10 && conda activate actioncap
pip install -e .

python -m venv data/envs/vllm
data/envs/vllm/bin/pip install vllm==0.28.0 ninja && data/envs/vllm/bin/pip install --no-deps -e .
```

### Data
- ActionCap-Bench is included: `data/bench/teleop.jsonl.gz` (teleoperated split, 1,000 held-out DROID episodes) and `data/bench/umi.jsonl.gz` (UMI split, 1,000 FastUMI episodes over 12 tasks). The training captions and questions are in `data/train/`. See [`data/README.md`](data/README.md) for the format.
- DROID, FastUMI and RoboFine-Bench are downloaded at the revisions used in the paper:
```Shell
python data/download.py droid fastumi robofine
```

### Train
Start from [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). The recipe is LoRA on three cameras with 16 frames, two epochs, captions mixed with questions at a ratio of 0.25, and an effective batch of 24 on eight GPUs. See [`train/README.md`](train/README.md) for batch and memory options.
```Shell
OUTPUT=data/runs/actioncap-4b train/train.sh
```
The same recipe trains the other models in the paper. Qwen3.5 needs `--lora-targets language_linears`, since most of its layers use linear attention.
```Shell
MODEL=Qwen/Qwen3-VL-8B-Instruct OUTPUT=data/runs/actioncap-8b train/train.sh
MODEL=Qwen/Qwen3.5-4B EXTRA="--lora-targets language_linears" OUTPUT=data/runs/actioncap-q35-4b train/train.sh
MODEL=Qwen/Qwen3.5-9B EXTRA="--lora-targets language_linears" OUTPUT=data/runs/actioncap-q35-9b train/train.sh
```
To build the captions and questions from the action logs yourself, see [`annotate/README.md`](annotate/README.md).

### Evaluation
`ALPHA` scales the fine-tuned update before it is merged, and `ALPHA=0` is the base model through the same code path. The paper reports `ALPHA=0.75`. This runs all six tracks: the caption and video tracks of both ActionCap-Bench splits, and RoboFine-Bench captioning and VQA. See [`eval/README.md`](eval/README.md) for details.
```Shell
RUN=data/runs/actioncap-4b ALPHA=0.75 eval/eval.sh
```

### BibTex
```Shell
@article{he2026actioncap,
  title={ActionCap: Robot Action Logs as Free Supervision for Motion Captioning},
  author={He, Ruozhen and Dong, Qihua and Shah, Nisarg A and Ordonez, Vicente},
  year={2026}
}
```
