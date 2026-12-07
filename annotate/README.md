# Building captions and questions from action logs

The training files in `data/train/` were made with these four steps. You only
need them to rebuild the data or to apply ActionCap to another robot dataset.

**1. Motion facts.** Each episode's log is cut into moves, grasps and releases,
with the distance, rise, rotation and height of each measured from the log.
```Shell
python annotate/extract_facts.py --out data/derived/captions/all.jsonl
python annotate/extract_facts_umi.py --out data/derived/captions/fastumi_all.jsonl --target 1000
```

**2. Annotator labels.** The log cannot say which object is grasped or how the
fingers hold it. An LLM annotator labels each fact from one frame at the moment
it begins, from the wrist camera for grasps and releases. It is never asked for
a distance, an angle or a time.
```Shell
# one shard per GPU with a local vLLM model, resumable
VLLM_PYTHON=data/envs/vllm/bin/python annotate/label_all.sh
cat data/derived/ground/shard-*.jsonl > data/derived/ground/all.jsonl

# or send the same requests to an OpenAI-compatible server
python annotate/label.py --base-url http://localhost:8000/v1 --model <served-model> \
    --out data/derived/ground/http
cp data/derived/ground/http/ground.jsonl data/derived/ground/all.jsonl
```
The paper's training labels come from Qwen3.8-Flash-Next served this way.

**3. Captions.** A fixed composer writes each caption from the facts and the
labels, in a numeric and a qualitative rendering.
```Shell
python annotate/compose_captions.py --ground data/derived/ground/all.jsonl \
    --out data/derived/captions/grounded.jsonl
```

**4. Questions.** Multiple-choice questions whose answers are computed from the
log. Distractors come from the same field across the corpus, and the test
episodes are excluded. `--log-only` keeps the log-verified types, which is the
set the paper trains on. Read the `--audit` output, which reports the
majority-answer share of each type.
```Shell
python annotate/make_questions.py --ground data/derived/ground/all.jsonl --log-only \
    --out data/derived/trainqa/questions.jsonl.gz --audit
```
