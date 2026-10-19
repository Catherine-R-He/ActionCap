"""Torch dataset turning DROID windows into captioner training examples.

How a window is conditioned. The model is shown only the frames of the
requested window, so the cut is expressed by what it sees rather than by
timestamps in the prompt. Feeding the whole episode and naming a frame range in
text would be more faithful, but costs an order of magnitude more vision tokens
per example. The model still has to handle cuts that bisect motions, because the
sampler produces them (`windows.plan_episode`).

Supervision comes from one of two places, per `DataConfig.supervision`:

- ``caption``     teacher-VLM captions loaded from JSONL.
- ``descriptor``  the deterministic template string from the action log. No
                  teacher required, so this trains end-to-end on free supervision.
- ``mixed``       sampled per example.

Independently, `TrainConfig.aux_kinematics_weight > 0` attaches continuous
action-log targets to every example (`MotionDescriptor.to_targets`), regressed by
an auxiliary head. That is the most direct form of action-log supervision: the
numbers straight off the robot, with no text in between.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..data import LeRobotDataset
from ..data.compose import EpisodeAnnotation, annotate
from ..data.motion import GRIPPER_MIN_SPAN, describe_window
from ..data.windows import WindowPlan, random_windows
from .config import DataConfig

SYSTEM_PROMPT = (
    "You are a robot motion analyst. Describe what the robot's end-effector does "
    "in the clip: direction and distance of travel, any rotation, and exactly when "
    "the gripper opens or closes. Be specific and quantitative. Report directions "
    "in the robot's own frame (forward/backward, left/right, up/down)."
)

USER_PROMPT = "Describe the robot's motion in this clip."

#: The question-answering half. Worded to match the benchmarks rather than to
#: match our captioning prompt: RoboFine and our own video track both ask for a
#: letter per question and offer no way to abstain, so a model trained with an
#: escape hatch learns to abstain where they reward committing.
QA_SYSTEM_PROMPT = (
    "You answer multiple-choice questions about a robot manipulation clip. "
    "Watch the clip and pick the option each question supports. "
    "Answer with the option LETTER only, one per line, in the order asked."
)
QA_USER_PREFIX = "Answer these questions about the video."

#: Describe first, then answer. A model's captions can carry facts its direct
#: answers get wrong, so this format makes the answer read the description. It
#: also serves as the cold start for RL, so the policy does not spend its first
#: steps learning the tags.
THINK_SYSTEM_PROMPT = (
    "You answer multiple-choice questions about a robot manipulation clip. "
    "First look at the clip and reason about it inside <think></think>: what is "
    "being handled, what the arm and gripper do and when, and what settles each "
    "question. Then give the option LETTER for each question inside "
    "<answer></answer>, one per line, in the order asked."
)


@dataclass
class Example:
    """One training example, before tokenisation."""

    frames: np.ndarray  # (F, H, W, 3) uint8, sampled from the window
    target: str
    episode_index: int
    start: int
    stop: int
    kind: str
    source: str  # "caption" | "descriptor"
    aux_targets: np.ndarray | None  # (9,) float32, or None
    instructions: list[str]
    caption_mode: str = "metric"
    #: fps of the SOURCE episode (not of the sampled frames). With `start`/`stop`
    #: this lets the collator tell the model how much real time the clip spans.
    source_fps: float = 15.0
    #: Which camera these frames came from. One episode yields one example per
    #: camera, so this is what distinguishes them.
    camera: str = "exterior_1"
    #: Index of the WINDOW this came from. Every camera's view of one window
    #: shares it, which is what lets a batch know which examples are the same
    #: motion seen differently.
    group: int = -1
    #: A caption of this same clip that is wrong in exactly one stated fact, for
    #: the near-miss caption loss. None when the episode's points state too
    #: little to corrupt. The term then switches off for that row rather than
    #: falling back to a caption from somewhere else.
    negative: str | None = None
    #: When set, this example is a QUESTION example rather than a caption one:
    #: the same clip, asked instead of described. The video decode is shared, so
    #: mixing questions into training costs no extra frames.
    questions: list | None = None
    #: Which fact the negative corrupts, as an index into
    #: `actioncap.teacher.corrupt.KINDS`, or -1. Carried so the loss can be
    #: reported per fact. An aggregate over easy and hard negatives can hide a
    #: term that has saturated.
    negative_kind: int = -1


def _kind_index(kind: str | None) -> int:
    from ..teacher.corrupt import KINDS
    try:
        return KINDS.index(kind)
    except ValueError:
        return -1


class QuestionIndex:
    """Training questions by episode, from `annotate/make_questions.py`.

    The questions describe the WHOLE episode, so a window that covers only part
    of it can be asked something it does not contain. Questions carrying a span
    are therefore filtered against the window; questions without one, like the
    grasp count, are only asked of a window that covers the episode.
    """

    def __init__(self, path: str):
        self.by_ep: dict[int, list[dict]] = {}
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.by_ep.setdefault(int(r["episode_index"]), []).append(r)

    def __len__(self) -> int:
        return len(self.by_ep)

    def n_questions(self) -> int:
        return sum(len(v) for v in self.by_ep.values())

    def sample(self, episode_index: int, start_s: float, stop_s: float,
               whole: bool, k: int, rng) -> list[dict]:
        pool = self.by_ep.get(int(episode_index))
        if not pool:
            return []
        keep = []
        for q in pool:
            span = q.get("span")
            if span is None:
                if whole:
                    keep.append(q)
                continue
            # The anchor event has to sit inside the window, or the question is
            # about footage the model was never shown.
            if start_s <= span[0] and span[1] <= stop_s:
                keep.append(q)
        if not keep:
            return []
        idx = list(range(len(keep)))
        if hasattr(rng, "permutation"):
            idx = [int(i) for i in rng.permutation(len(keep))]
        else:
            rng.shuffle(idx)
        return [keep[i] for i in idx[:k]]


class TraceIndex:
    """Teacher reasoning traces by episode, from `make_traces.py export`.

    Each row carries its own questions with the options in the order the
    teacher saw, because the trace names letters. A trace describes the whole
    episode, so it is only used on a window that starts at the beginning.
    """

    def __init__(self, path: str):
        self.by_ep: dict[int, dict] = {}
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    self.by_ep[int(r["episode_index"])] = r

    def __len__(self) -> int:
        return len(self.by_ep)


class NegativeIndex:
    """Near-miss captions by episode, an optional training input.

    One episode carries several, each corrupting a different fact, and a new one
    is drawn per epoch rather than per item so a window does not see the same
    wrong sentence three times in one batch, once per camera. Three identical
    negatives in a batch is three copies of one gradient, not three negatives.
    """

    def __init__(self, path: str, caption_mode: str = "qualitative"):
        key = "caption" if caption_mode == "metric" else "caption_qualitative"
        self.by_ep: dict[int, list[tuple[str, int]]] = {}
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                caps = [(n["caption"], _kind_index(n.get("kind")))
                        for n in (r.get("negatives") or {}).get(key, [])
                        if n.get("caption")]
                if caps:
                    self.by_ep[int(r["episode_index"])] = caps

    def __len__(self) -> int:
        return len(self.by_ep)

    def get(self, episode_index: int, rng) -> tuple[str | None, int]:
        """`rng` may be a numpy Generator or a random.Random, so index rather
        than call `choice`: numpy's returns a `str_` and would put a numpy
        scalar into the tokeniser."""
        caps = self.by_ep.get(int(episode_index))
        if not caps:
            return None, -1
        i = (int(rng.integers(len(caps))) if hasattr(rng, "integers")
             else rng.randrange(len(caps)))
        return caps[i]


class CaptionIndex:
    """Teacher captions, keyed by episode and optionally by span.

    The teacher writes one record per EPISODE with no span, sharded across
    `shard-NN.jsonl` files; earlier window-based dumps carry explicit
    start/stop. Both are accepted, and a span key falls back to the episode key,
    so a per-episode teacher caption is found by a plan covering that episode.

    Records the teacher could not parse carry `teacher_caption: null`. Those fall
    back to the draft only when `use_draft_fallback` is set. Silently training
    on the template caption while believing it is distilling a teacher would
    make the ablation between them meaningless.
    """

    def __init__(self, by_episode: dict[int, str], by_span: dict[tuple[int, int, int], str],
                 stats: dict[str, int]):
        self.by_episode = by_episode
        self.by_span = by_span
        self.stats = stats

    def __len__(self) -> int:
        return len(self.by_episode) + len(self.by_span)

    def __bool__(self) -> bool:
        return bool(self.by_episode or self.by_span)

    def get(self, episode_index: int, start: int, stop: int) -> str | None:
        hit = self.by_span.get((episode_index, start, stop))
        return hit if hit is not None else self.by_episode.get(episode_index)

    def __contains__(self, key: tuple[int, int, int]) -> bool:
        return self.get(*key) is not None


def load_captions(path: str | Path, *, use_draft_fallback: bool = False,
                  caption_mode: str = "metric") -> CaptionIndex:
    """Load teacher captions from a JSONL file or a directory of shards.

    `caption_mode` selects between two renderings when a record carries both.
    The grounded annotator writes `caption` and `caption_qualitative` side by
    side in one file, so a qualitative run reads the same file as a metric
    one. Earlier versions wrote the two renderings into separate directories
    with the qualitative text sitting in `caption`, and those still load: the
    qualitative field is preferred when it is there and the ordinary fields are
    the fallback when it is not.
    """
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no .jsonl under {p}")

    by_episode: dict[int, str] = {}
    by_span: dict[tuple[int, int, int], str] = {}
    stats = {"records": 0, "teacher": 0, "draft_fallback": 0,
             "unparsed": 0, "errors": 0}

    for f in files:
        with f.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                stats["records"] += 1
                if r.get("error"):
                    stats["errors"] += 1
                    continue
                text = None
                if caption_mode == "qualitative":
                    text = (r.get("teacher_caption_qualitative")
                            or r.get("caption_qualitative"))
                text = text or r.get("teacher_caption") or r.get("caption")
                if not text:
                    stats["unparsed"] += 1
                    if not use_draft_fallback or not r.get("draft_caption"):
                        continue
                    text = r["draft_caption"]
                    stats["draft_fallback"] += 1
                else:
                    stats["teacher"] += 1
                ep = int(r["episode_index"])
                if r.get("start") is not None and r.get("stop") is not None:
                    by_span[(ep, int(r["start"]), int(r["stop"]))] = text
                else:
                    by_episode[ep] = text

    idx = CaptionIndex(by_episode, by_span, stats)
    if not idx:
        raise ValueError(
            f"no usable captions in {p} "
            f"(records={stats['records']}, unparsed={stats['unparsed']}, "
            f"errors={stats['errors']})"
        )
    return idx


def load_window_plan(path: str | Path) -> list[WindowPlan]:
    plans: list[WindowPlan] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            plans.append(WindowPlan(int(r["episode_index"]), int(r["start"]),
                                    int(r["stop"]), r.get("kind", "random")))
    return plans


def sample_frame_indices(length: int, num_frames: int) -> np.ndarray:
    """Uniformly spaced frame picks spanning the window, endpoints included.

    Endpoints matter here: net displacement and the final gripper state are read
    off the first and last frame, so dropping them loses the quantity being
    supervised.
    """
    if length <= num_frames:
        return np.arange(length)
    return np.linspace(0, length - 1, num_frames).round().astype(int)


class CaptionWindowDataset(Dataset):
    """Windows of a LeRobot dataset, paired with caption and/or log supervision."""

    def __init__(
        self,
        cfg: DataConfig,
        *,
        split: str = "train",
        with_aux_targets: bool = False,
        dataset: LeRobotDataset | None = None,
    ):
        self.cfg = cfg
        self.split = split
        self.with_aux_targets = with_aux_targets
        self.ds = dataset if dataset is not None else LeRobotDataset(cfg.dataset_root)
        self.rng = np.random.default_rng(cfg.seed)

        self.captions = (
            load_captions(cfg.captions_path,
                          use_draft_fallback=cfg.use_draft_fallback,
                          caption_mode=cfg.caption_mode)
            if cfg.captions_path else None
        )
        #: Near-miss captions, when a corpus was given.
        self.negatives = (
            NegativeIndex(cfg.negatives_path, cfg.caption_mode)
            if getattr(cfg, "negatives_path", None) else None
        )
        #: Training questions, when a corpus was given. Mixed in by replacing a
        #: fraction of caption targets, so the video decode is shared and asking
        #: costs no extra frames.
        self.questions = (
            QuestionIndex(cfg.train_qa_path)
            if getattr(cfg, "train_qa_path", None) else None
        )
        #: Teacher reasoning traces, when a corpus was given.
        self.traces = (
            TraceIndex(cfg.train_traces_path)
            if getattr(cfg, "train_traces_path", None) else None
        )
        self.plans = self._build_plans()
        # One example per (window, camera). DROID records the same motion from a
        # fixed exterior pair and a wrist camera, so the three views are three
        # genuinely different videos of one caption rather than an augmentation
        # of one. Each item decodes only its own camera, so the cost scales with
        # the number of examples and not with the number of cameras per example.
        if getattr(self.cfg, "view_sampling", "all") == "random":
            # ONE view per item instead of replicating each window across all
            # cameras. This keeps the view diversity at a third of the decodes,
            # and each camera gets roughly a third of the windows.
            #
            # The assignment is a hash, not a fresh draw, so it is identical
            # across ranks, dataloader workers and epochs. A fresh draw would
            # give each worker a different camera for the same window and make
            # the run unreproducible. Explicit arithmetic rather than builtin
            # hash(), whose behaviour depends on PYTHONHASHSEED for some types.
            # Keyed on the EPISODE, not the window, so a view stays consistent
            # within an episode even when the windowing yields several windows.
            cams = list(self.cfg.cameras)
            def _pick(ep: int) -> str:
                h = (int(ep) * 2654435761 + int(self.cfg.seed) * 40503) % 2**32
                return cams[h % len(cams)]
            self.items = [(i, _pick(self.plans[i].episode_index))
                          for i in range(len(self.plans))]
        else:
            self.items = [(i, cam) for i in range(len(self.plans))
                          for cam in self.cfg.cameras]
        if not self.plans:
            raise ValueError(
                f"no windows for split={split!r}; check episode_limit/val_episodes "
                "and that the dataset videos have finished downloading"
            )

    # ------------------------------------------------------------------ plan

    def _episode_ids(self) -> list[int]:
        ids = [e.episode_index for e in self.ds.episodes]
        if self.cfg.split_manifest_path:
            raise NotImplementedError("split manifests are not supported in this release")
        if self.cfg.episode_limit is not None:
            ids = ids[: self.cfg.episode_limit]
        # Deterministic held-out split: the last `val_episodes` by index. Kept
        # contiguous rather than random so a val episode is never a near-duplicate
        # of a train episode from the same collection session. Capped at a fifth
        # of what is available, so a small --episode-limit during development
        # does not leave the train split with one episode.
        n_val = min(self.cfg.val_episodes, len(ids) // 5)
        if not n_val:
            return ids
        return ids[:-n_val] if self.split == "train" else ids[-n_val:]

    def _build_plans(self) -> list[WindowPlan]:
        """One window per episode by default.

        A caption is a narrative over the whole episode, so the episode is the
        natural training unit. `random_window_ratio > 0` adds arbitrary spans as
        an ablation; they do not compose into a narrative, which is why they are
        off by default.
        """
        wanted = set(self._episode_ids())
        # Restrict to a chosen set of episodes, for example those with selected
        # reasoning traces.
        only = getattr(self.cfg, "episodes_path", None)
        if only and self.split == "train":
            opener = gzip.open if str(only).endswith(".gz") else open
            keep = set()
            with opener(only, "rt") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        keep.add(int(json.loads(line)["episode_index"])
                                 if line.startswith("{") else int(line))
            wanted &= keep
        if self.cfg.window_plan_path:
            return [p for p in load_window_plan(self.cfg.window_plan_path)
                    if p.episode_index in wanted]

        plans: list[WindowPlan] = []
        self.skipped_flat = 0
        # One vectorised pass over the shards. A read_state() per episode cost
        # minutes of startup on every rank before the first step.
        spans = (self.ds.gripper_span_by_episode()
                 if self.cfg.require_gripper else {})
        for ep_id in sorted(wanted):
            ep = self.ds.episode(ep_id)
            if ep.length < self.cfg.min_window_frames:
                continue
            # About 6.5% of DROID has a gripper column that never moves. Their
            # motion is still captioned, but the caption cannot mention a grasp,
            # which is misleading supervision for a task that plainly involves one.
            if self.cfg.require_gripper:
                if spans.get(ep_id, 0.0) < GRIPPER_MIN_SPAN:
                    self.skipped_flat += 1
                    continue
            plans.append(WindowPlan(ep_id, 0, ep.length, "episode"))
            if self.cfg.random_window_ratio > 0:
                n = max(1, int(round(self.cfg.random_window_ratio /
                                     max(1e-9, 1 - self.cfg.random_window_ratio))))
                plans.extend(random_windows(
                    ep.length, ep_id, n,
                    np.random.default_rng(self.cfg.seed + ep_id),
                    min_len=self.cfg.min_window_frames,
                    max_len=self.cfg.max_window_frames,
                ))
        if self.captions and self.cfg.supervision == "caption":
            plans = [p for p in plans
                     if (p.episode_index, p.start, p.stop) in self.captions]
        return plans

    # --------------------------------------------------------------- access

    def __len__(self) -> int:
        return len(self.items)

    def annotation_for(self, plan: WindowPlan) -> EpisodeAnnotation:
        """Composed caption + scorable points for this plan's span.

        Reads the FULL episode log even for a sub-span: the gripper threshold is
        calibrated on the episode's whole range.
        """
        pose, grip, extras = self.ds.read_state(plan.episode_index)
        stop = None if plan.stop >= len(grip) else plan.stop
        return annotate(pose, grip, self.ds.fps, plan.episode_index,
                        extras.get("instructions", []), plan.start, stop)

    def _choose_source(self, plan: WindowPlan) -> str:
        key = (plan.episode_index, plan.start, plan.stop)
        if self.cfg.supervision == "descriptor" or not self.captions or key not in self.captions:
            return "descriptor"
        if self.cfg.supervision == "caption":
            return "caption"
        return "descriptor" if self.rng.random() < self.cfg.descriptor_ratio else "caption"

    def __getitem__(self, idx: int) -> Example:
        plan_idx, camera = self.items[idx]
        plan = self.plans[plan_idx]
        length = plan.stop - plan.start
        picks = sample_frame_indices(length, self.cfg.num_frames)

        # Only the sampled frames are decoded (~45x faster on a long episode),
        # but the auxiliary kinematics target is a property of the WHOLE window,
        # so proprioception is read separately at full resolution. Computing it
        # from 12 subsampled points would quietly change what the head is
        # regressing towards.
        w = self.ds.read_window(
            plan.episode_index, plan.start, plan.stop,
            cameras=[camera], frame_indices=picks,
        )
        frames = w.frames[camera]

        # The kinematics head regresses over the WINDOW, not over the target
        # text, so a question row needs it exactly as a caption row does.
        # Computing it after the branch would hand the collator a None and it
        # raises on that, which is the right behaviour and the wrong place to
        # discover it.
        aux = None
        if self.with_aux_targets:
            pose, grip, _ = self.ds.read_state(plan.episode_index,
                                               plan.start, plan.stop)
            aux = describe_window(pose, grip, self.ds.fps,
                                  start=plan.start).to_targets()

        # Ask instead of describe, for a fraction of the items. The choice is
        # keyed on the item index rather than drawn fresh, so the same item is
        # always the same kind and the two epochs see the same split.
        #
        # Think items come from the bucket just above the question share, so
        # adding them leaves every plain question item where it was and takes
        # its rows from captioning. A think target still contains the whole
        # caption, so captioning keeps its supervision.
        # Trace items come from the bucket above the question and think shares,
        # so adding them leaves every other item where it was. A trace target is
        # the teacher's reasoning and the letters, with the options in the order
        # the teacher saw. Only on the cameras the trace was written from, since
        # it describes positions in that view.
        trace_ratio = getattr(self.cfg, "trace_ratio", 0.0)
        if self.traces and trace_ratio > 0:
            lo = self.cfg.qa_ratio + getattr(self.cfg, "think_ratio", 0.0)
            h = ((idx * 2654435761) % 2**32) / 2**32
            tr = self.traces.by_ep.get(int(plan.episode_index))
            if (lo <= h < lo + trace_ratio and tr and plan.start == 0
                    and camera in getattr(self.cfg, "trace_cameras", ("exterior_1",))):
                from .collate import render_questions
                _ask, ans = render_questions(tr["questions"])
                return Example(
                    frames=frames,
                    target=(f"<think>\n{tr['think']}\n</think>\n"
                            f"<answer>\n{ans}\n</answer>"),
                    episode_index=plan.episode_index, start=plan.start,
                    stop=plan.stop, kind=plan.kind, source="think",
                    aux_targets=aux, instructions=w.instructions,
                    caption_mode=self.cfg.caption_mode,
                    source_fps=self.ds.fps, camera=camera, group=plan_idx,
                    questions=tr["questions"])

        think_ratio = getattr(self.cfg, "think_ratio", 0.0)
        if self.questions and (self.cfg.qa_ratio > 0 or think_ratio > 0):
            h = ((idx * 2654435761) % 2**32) / 2**32
            think = self.cfg.qa_ratio <= h < self.cfg.qa_ratio + think_ratio
            caption = (self.captions.get(plan.episode_index, plan.start,
                                         plan.stop)
                       if think and self.captions else None)
            if (h < self.cfg.qa_ratio) or (think and caption):
                fps = self.ds.fps or 15.0
                qs = self.questions.sample(
                    plan.episode_index, plan.start / fps, plan.stop / fps,
                    whole=(plan.start == 0),
                    k=self.cfg.qa_per_example,
                    rng=np.random.default_rng(self.cfg.seed + idx))
                if qs:
                    from .collate import render_questions
                    _ask, ans = render_questions(qs)
                    if think:
                        ans = (f"<think>\n{caption}\n</think>\n"
                               f"<answer>\n{ans}\n</answer>")
                    return Example(
                        frames=frames, target=ans,
                        episode_index=plan.episode_index, start=plan.start,
                        stop=plan.stop, kind=plan.kind,
                        source="think" if think else "question",
                        aux_targets=aux, instructions=w.instructions,
                        caption_mode=self.cfg.caption_mode,
                        source_fps=self.ds.fps, camera=camera, group=plan_idx,
                        questions=qs)

        source = self._choose_source(plan)
        if source == "caption":
            target = self.captions.get(plan.episode_index, plan.start, plan.stop)
        else:
            ann = self.annotation_for(plan)
            target = (ann.caption if self.cfg.caption_mode == "metric"
                      else ann.caption_qualitative)
        if not target:
            raise ValueError(
                f"empty caption for episode {plan.episode_index} "
                f"[{plan.start},{plan.stop}); it should have been filtered at "
                "plan time -- see _build_plans"
            )

        negative, negative_kind = (
            self.negatives.get(plan.episode_index, self.rng)
            if self.negatives else (None, -1))

        return Example(
            frames=frames,
            target=target,
            negative=negative,
            negative_kind=negative_kind,
            episode_index=plan.episode_index,
            start=plan.start,
            stop=plan.stop,
            kind=plan.kind,
            source=source,
            aux_targets=aux,
            instructions=w.instructions,
            caption_mode=self.cfg.caption_mode,
            source_fps=self.ds.fps,
            camera=camera,
            group=plan_idx,
        )
