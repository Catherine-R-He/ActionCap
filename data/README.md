# Data

```
data/
  bench/teleop.jsonl.gz       ActionCap-Bench, teleoperated split, 69,196 items
  bench/umi.jsonl.gz          ActionCap-Bench, UMI split, 83,243 items
  test/umi_episodes.jsonl.gz  motion facts of the 1,000 FastUMI test episodes
  train/captions.jsonl.gz     composed captions, 73,405 DROID episodes
  train/questions.jsonl.gz    training questions, 222,734
  download.py                 DROID, FastUMI and RoboFine-Bench
  fastumi_files.sha256        checksums of the FastUMI files used
```

Downloads go under `data/` by default. Set `DROID_ROOT`, `FASTUMI_ROOT` and
`ACTIONCAP_DATA` to put them elsewhere.

| what | source | default location |
|---|---|---|
| DROID, 74,604 episodes, 241 GB | `allenai/MolmoAct2-DROID-Dataset` at `e44d313` | `data/droid/molmoact2_droid` |
| FastUMI, 12 tasks, 12 GB | `IPEC-COMMUNITY/FastUMI_100k_lerobot` at `4cf7cca` | `data/fastumi/single_arm` |
| RoboFine-Bench and its scorer | `xlangai/RoboFine-bench`, `xlang-ai/FineVLA` at `8d02bf9` | `data/robofine` |

## ActionCap-Bench

The teleoperated split is the last 1,076 DROID episodes in dataset order, ids
73528 to 74603, and training holds all of them out. The 1,000 whose gripper
actuates are the test episodes. The UMI split is 1,000 FastUMI episodes spread
evenly over 12 tasks, recorded with a hand-held gripper.

Each fact is asked on two tracks. On the **caption track** a judge sees only a
generated caption, and every question has the option "the caption does not
say". On the **video track** the model sees only the clip, with the option
"cannot tell from the video".

```json
{"qid": "ep73528_axis_29", "track": "video", "aspect": "axis",
 "verifier": "log", "text": "Which way does the gripper move during the reach toward the orange packet?",
 "options": ["down and across", "straight down", "up and across", "straight up", "cannot tell from the video"],
 "answer": "down and across", "episode_index": 73528, "point_order": 0,
 "negative": false, "intervals": null}
```

- `verifier` is `"log"` when the answer is measured from the action log, about
  80% of items, and `"vision"` when it comes from the annotator reading the
  frames, such as which object or part.
- `negative: true` marks a question about something that never happened.
- Localisation items have the answer `"__interval__"` and the truth in
  `intervals`, in seconds. The paper's tables leave them out of both tracks.

There are 20 question types. From the log: `axis`, `magnitude`, `rotation`,
`height_at_event`, `drag_or_lift`, `endpoint_reference`, `order_pair`,
`magnitude_compare`, `density_count`, `hallucination`, `interval_action`,
`interval_gripper`, `localise_first_grasp`, `localise_all_grasps`,
`localise_transport`. From the annotator: `grasp_object`, `grasp_part`,
`grasp_grip`, `destination`, `event_object`.

## Training data

`train/captions.jsonl.gz` has one record per DROID training episode. The
captions are composed from the log's motion facts and the annotator's labels.
`caption` states distances and angles in numbers and `caption_qualitative` in
words. Training uses the qualitative one.

The file also covers 1,057 of the held-out episodes, ids 73528 and up.
`--val-episodes 1076` keeps them out of training, and the DROID evaluation
reads them to know which test episodes to caption.

```json
{"episode_index": 0, "instruction": "Pick up the blue ring from the table and put it in the wooden tray",
 "caption": "Pick up the blue ring ... the arm reaches 16 cm horizontally toward the top of the blue ring, ...",
 "caption_qualitative": "Pick up the blue ring ... the arm reaches about two gripper widths horizontally toward the top of the blue ring, ...",
 "steps": ["pick up the blue ring from the table", "set it down in the wooden tray"], "num_points": 6}
```

`train/questions.jsonl.gz` has multiple-choice questions whose answers are
computed from the log, over 72,017 training episodes. `span` is the time range
in seconds that the question is about.

```json
{"qid": "trainqa_44473_0", "episode_index": 44473, "capability": "trajectory_and_orientation",
 "slot": "rotation", "text": "Does the gripper turn as the arm reaches toward the pen?",
 "options": ["yes, a little", "no, it holds the same orientation", "yes, sharply", "it rotates a full turn"],
 "answer": "yes, sharply", "span": [0.2, 4.73]}
```
