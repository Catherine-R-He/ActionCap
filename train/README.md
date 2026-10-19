# Training

`train/train.sh` runs the paper's recipe with `torchrun` on all visible GPUs.
The run directory gets the LoRA adapter, `kinematics_head.pt` and
`train_config.json`. On Qwen3-VL-4B it is 16,922 steps.

```Shell
OUTPUT=data/runs/actioncap-4b train/train.sh
MODEL=Qwen/Qwen3-VL-8B-Instruct OUTPUT=data/runs/actioncap-8b train/train.sh
MODEL=Qwen/Qwen3.5-4B EXTRA="--lora-targets language_linears" OUTPUT=data/runs/actioncap-q35-4b train/train.sh
MODEL=Qwen/Qwen3.5-9B EXTRA="--lora-targets language_linears" OUTPUT=data/runs/actioncap-q35-9b train/train.sh
```

- **Qwen3.5** needs `--lora-targets language_linears`. Most of its layers use
  linear attention, whose projections have different names, so the default
  targets would leave them untrained.
- **Batch.** Keep the effective batch at 24, `NGPU x BATCH x ACCUM`. The
  default is 8 x 3 x 1, and `BATCH=1 ACCUM=3` needs less memory.
- **Other options.** Any extra argument goes on to `train/train.py`. Run
  `python train/train.py --help` for the full list, and add `--print-config` to
  see the resolved configuration without training.
