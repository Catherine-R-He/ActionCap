"""HTTP grounding with a sample gate, durable resume and explicit failures."""

from __future__ import annotations

import asyncio
import base64
import collections
import copy
import fcntl
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image

from actioncap.data import LeRobotDataset
from actioncap.data.compose import MotionPoint
from actioncap.data.invariant import derive
from actioncap.data.specs import SPECS
from actioncap.teacher.ground import (
    SYSTEM_GROUND,
    build_ground_prompt,
    frame_plan,
    parse_ground,
)


def prepare(r, dataset, args):
    cams = [args.camera] + (
        [args.wrist_camera]
        if args.wrist_camera and args.wrist_camera in SPECS[args.spec].cameras
        else []
    )

    def shrink(f):
        im = Image.fromarray(f)
        if max(im.size) > args.max_side:
            scale = args.max_side / max(im.size)
            im = im.resize(
                tuple(max(1, int(n * scale)) for n in im.size),
                Image.Resampling.BILINEAR,
            )
        return im

    all_pts = [MotionPoint(**p) for p in r["points"]]
    plan = frame_plan(all_pts, r["num_frames"])
    # Channels are derived over the WHOLE point list, before any of it is
    # dropped. Range to the next contact is defined against the real contact
    # sequence, so deriving it from a truncated list would move it.
    pose, _grip, _extras = dataset.read_state(
        int(r["episode_index"]), 0, r["num_frames"]
    )
    all_ch = derive(pose, all_pts)
    # Contact frames carry the answer to "which part", so they are the last
    # to be dropped when an episode has more points than the image budget.
    order = sorted(
        range(len(all_pts)),
        key=lambda i: (all_pts[i].kind not in ("grasp", "release"), i),
    )
    keep_idx = sorted(order[: args.max_images])
    pts = [all_pts[i] for i in keep_idx]
    chans = [all_ch[i] for i in keep_idx]
    picks = [plan[i][0] for i in keep_idx]
    want = [plan[i][1] for i in keep_idx]
    # Points share start frames -- a grasp at frame f and the movement that
    # begins at f are the same instant -- so the decoder returns one image
    # per DISTINCT frame. Index by frame value, not by position, or every
    # episode with a shared boundary silently loses its tail.
    uniq = sorted(set(picks))
    at = {f: j for j, f in enumerate(uniq)}
    w = dataset.read_window(
        int(r["episode_index"]),
        0,
        r["num_frames"],
        cameras=cams,
        frame_indices=np.array(uniq),
    )
    imgs = []
    for f, cam in zip(picks, want):
        src = w.frames.get(args.wrist_camera if cam == "wrist" else args.camera)
        if src is None or at[f] >= len(src):
            src = w.frames.get(args.camera)
        if src is None or at[f] >= len(src):
            raise ValueError("missing frame")
        imgs.append(shrink(src[at[f]]))
    if not imgs:
        raise ValueError("no frames decoded")
    text = build_ground_prompt(pts, chans, r["instructions"], r["num_frames"], r["fps"])
    content = []
    for im in imgs:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(buf.getvalue()).decode()
                },
            }
        )
    content.append({"type": "text", "text": text})
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_GROUND},
            {"role": "user", "content": content},
        ],
        "point_orders": [p.order for p in pts],
        "points": all_pts,
        "channels": all_ch,
        "image_count": len(imgs),
    }


def validate(raw, count, finish):
    if finish != "stop" or not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"empty or unfinished response: {finish}")
    s = raw.strip()
    if "```" in s:
        s = s.split("```")[1]
        if s.lower().startswith("json"):
            s = s[4:]
    s = s.strip()
    left, right = ("[", "]") if s.startswith("[") else ("{", "}")
    obj = json.loads(s[s.index(left) : s.rindex(right) + 1])
    if not isinstance(obj, (dict, list)):
        raise ValueError("response must be a JSON object or list")
    entries = obj if isinstance(obj, list) else obj.get("points")
    if not isinstance(entries, list):
        raise ValueError("missing points")
    indices = [e.get("index") if isinstance(e, dict) else None for e in entries]
    if any(type(i) is not int for i in indices) or sorted(indices) != list(
        range(count)
    ):
        raise ValueError(
            f"incomplete or duplicate indices: {indices}, expected {count}"
        )
    parsed = parse_ground(raw, count)
    if parsed is None:
        raise ValueError("unparseable labels")
    return parsed


def read_journal(path):
    """Discard only an incomplete final line; never hide interior corruption."""
    if not path.exists():
        return {}
    rows = {}
    with path.open("r+b") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if f.read(1):
                    raise ValueError(f"corrupt interior journal line at {offset}")
                f.truncate(offset)
                break
            rows[int(row["episode_index"])] = row
        f.seek(0, 2)
        end = f.tell()
        if end:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.seek(0, 2)
                f.write(b"\n")
    return rows


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sample_records(records):
    rng = random.Random(42)
    bins = [[] for _ in range(4)]
    for r in sorted(records, key=lambda x: int(x["episode_index"])):
        n = len(r["points"])
        bins[0 if n <= 6 else 1 if n <= 12 else 2 if n <= 24 else 3].append(r)
    if any(len(b) < 10 for b in bins):
        raise ValueError("sample gate requires 10 episodes in each point-count stratum")
    selected = [r for b in bins for r in rng.sample(b, 10)]
    # Start with two 12-image episodes to exercise both endpoints explicitly.
    return selected[20:22] + selected[:20] + selected[22:]


async def request(session, url, model, prepared, max_tokens=4096,
                  temperature=0.0, seed=None):
    payload = {
        "model": model,
        "messages": prepared["messages"],
        # A corpus run wants 0 and reproducibility. A VERIFICATION run wants a
        # genuinely different opinion, and at 0 the same model on the same
        # frames returns the same labels, so the comparison measures nothing.
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if seed is not None and temperature > 0:
        payload["seed"] = seed
    attempts = []
    retry_budget = max(8192, max_tokens * 2)
    for budget in [max_tokens, retry_budget]:
        payload["max_tokens"] = budget
        for retry in range(4):
            try:
                async with session.post(
                    url.rstrip("/") + "/chat/completions", json=payload
                ) as response:
                    body = await response.text()
                    if response.status != 200:
                        attempts.append({"status": response.status, "body": body})
                        if response.status != 429 and response.status < 500:
                            return None, attempts, f"HTTP {response.status}"
                        raise RuntimeError(f"HTTP {response.status}")
                    result = json.loads(body)
                    attempts.append({"max_tokens": budget, "response": result})
                    choice = result["choices"][0]
                    if choice.get("finish_reason") == "length" and budget == max_tokens:
                        break
                    try:
                        parsed = validate(
                            choice["message"].get("content"),
                            prepared["image_count"],
                            choice.get("finish_reason"),
                        )
                        return parsed, attempts, None
                    except (ValueError, TypeError, KeyError) as exc:
                        return None, attempts, str(exc)
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                RuntimeError,
                ValueError,
                KeyError,
            ) as exc:
                attempts.append({"error": str(exc)})
                if retry == 3:
                    return None, attempts, str(exc)
                await asyncio.sleep(2**retry)
    return None, attempts, f"truncated at {retry_budget} tokens"


def render(r, prepared, labels, steps):
    from actioncap.teacher.ground import GroundLabel
    from actioncap.teacher.render import compose_grounded

    aligned = [GroundLabel(i) for i in range(len(prepared["points"]))]
    for order, label in zip(prepared["point_orders"], labels):
        aligned[order] = GroundLabel(**{**vars(label), "index": order})
    running = 0
    for label in aligned:
        running = max(running, label.step)
        label.step = running
    instruction = (r.get("instructions") or [None])[0]
    return {
        "episode_index": int(r["episode_index"]),
        "instruction": instruction,
        "caption": compose_grounded(
            prepared["points"],
            prepared["channels"],
            aligned,
            steps,
            metric=True,
            instruction=instruction,
        ),
        "caption_qualitative": compose_grounded(
            prepared["points"],
            prepared["channels"],
            aligned,
            steps,
            metric=False,
            instruction=instruction,
        ),
        "steps": steps,
        "num_points": len(prepared["points"]),
    }


def complete_record(row, r, prepared, parsed, error):
    """Render a complete response; the caller records any failure explicitly."""
    if error:
        raise ValueError(error)
    labels, steps = parsed
    row.update(labels=[vars(label) for label in labels], steps=steps, parse_ok=True)
    row["rendered"] = render(r, prepared, labels, steps)
    row["success"] = True


def append_record(journal, row):
    """A returned write is durable before the episode is marked complete."""
    journal.write(json.dumps(row, ensure_ascii=False) + "\n")
    journal.flush()
    os.fsync(journal.fileno())


async def process_serial(args, records, dataset, root, state, journal):
    done = {ep for ep, row in state.items() if row.get("success")}
    pending = [r for r in records if int(r["episode_index"]) not in done]
    sem = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()
    processed = 0
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as session:

        async def one(r, number):
            async with sem:
                ep = int(r["episode_index"])
                row = {"episode_index": ep, "success": False, "parse_ok": False}
                try:
                    # Dataset shares parquet caches; keep preparation serialized.
                    prepared = prepare(r, dataset, args)
                    url = args.base_url[number % len(args.base_url)]
                    parsed, attempts, error = await request(
                        session,
                        url,
                        args.model,
                        prepared,
                        getattr(args, "max_tokens", 4096),
                        getattr(args, "temperature", 0.0),
                        getattr(args, "sampling_seed", None),
                    )
                    row.update(
                        endpoint=url,
                        image_count=prepared["image_count"],
                        point_orders=prepared["point_orders"],
                        attempts=attempts,
                    )
                    complete_record(row, r, prepared, parsed, error)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                append_record(journal, row)
                state[ep] = row

        for start in range(0, len(pending), args.chunk):
            batch = pending[start : start + args.chunk]
            await asyncio.gather(*(one(r, start + i) for i, r in enumerate(batch)))
            processed += len(batch)
            successes = sum(
                state.get(int(r["episode_index"]), {}).get("success", False)
                for r in records
            )
            rate = processed / max(time.monotonic() - started, 0.001)
            status = {
                "phase": "sample" if len(records) == 40 else "full",
                "state": "running",
                "total": len(records),
                "success": successes,
                "failed": sum(
                    not state[int(r["episode_index"])].get("success")
                    for r in records
                    if int(r["episode_index"]) in state
                ),
                "processed_this_run": processed,
                "episodes_per_second": rate,
                "eta_hours": (len(pending) - processed) / rate / 3600,
                "updated_at": time.time(),
            }
            atomic_json(root / "status.json", status)
            print(json.dumps(status), flush=True)


async def process(args, records, dataset, root, state, journal):
    workers = getattr(args, "decode_workers", 0)
    if workers == 0:
        return await process_serial(args, records, dataset, root, state, journal)
    if (
        min(workers, args.concurrency, args.prefetch, args.decode_threads, args.chunk)
        < 1
    ):
        raise ValueError(
            "worker, concurrency, prefetch, codec-thread and chunk counts must be positive"
        )
    done = {ep for ep, row in state.items() if row.get("success")}
    pending = [r for r in records if int(r["episode_index"]) not in done]
    if not pending:
        return
    started = time.monotonic()
    # Resolve immutable indexes once, then give each preparation thread its own
    # dataset and parquet cache. No shared mutable reader state across threads.
    if isinstance(dataset, LeRobotDataset):
        await asyncio.to_thread(lambda: dataset._by_id)
    local = threading.local()

    def build(r):
        if not hasattr(local, "dataset"):
            local.dataset = copy.copy(dataset)
            if isinstance(local.dataset, LeRobotDataset):
                local.dataset._table_cache = {}
                local.dataset.video_decode_threads = args.decode_threads
        t = time.monotonic()
        try:
            return prepare(r, local.dataset, args), None, time.monotonic() - t
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}", time.monotonic() - t

    ready = asyncio.Queue(maxsize=args.prefetch)
    source = iter(enumerate(pending))
    processed = 0
    wanted = {int(r["episode_index"]) for r in records}
    successes = sum(
        row.get("success", False) for ep, row in state.items() if ep in wanted
    )
    failures = sum(
        not row.get("success", False) for ep, row in state.items() if ep in wanted
    )
    prep_seconds = request_seconds = 0.0
    active_requests = peak_requests = 0

    def report():
        rate = processed / max(time.monotonic() - started, 0.001)
        status = {
            "phase": "sample" if len(records) == 40 else "full",
            "state": "running",
            "total": len(records),
            "success": successes,
            "failed": failures,
            "processed_this_run": processed,
            "episodes_per_second": rate,
            "eta_hours": (len(pending) - processed) / rate / 3600 if rate else None,
            "decode_workers": workers,
            "decode_threads": args.decode_threads,
            "concurrency": args.concurrency,
            "prefetch": args.prefetch,
            "ready_queue": ready.qsize(),
            "active_requests": active_requests,
            "peak_active_requests": peak_requests,
            "mean_prepare_seconds": prep_seconds / max(processed, 1),
            "mean_request_seconds": request_seconds / max(processed, 1),
            "updated_at": time.time(),
        }
        atomic_json(root / "status.json", status)
        print(json.dumps(status), flush=True)

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="ground-prepare"
    ) as pool:
        loop = asyncio.get_running_loop()

        async def producer():
            for number, r in source:
                built, error, elapsed = await loop.run_in_executor(pool, build, r)
                await ready.put((number, r, built, error, elapsed))

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=600),
            connector=aiohttp.TCPConnector(limit=args.concurrency),
        ) as session:

            async def consumer():
                nonlocal \
                    processed, \
                    successes, \
                    failures, \
                    prep_seconds, \
                    request_seconds, \
                    active_requests, \
                    peak_requests
                while True:
                    item = await ready.get()
                    if item is None:
                        ready.task_done()
                        return
                    number, r, prepared, error, elapsed = item
                    ep = int(r["episode_index"])
                    row = {
                        "episode_index": ep,
                        "success": False,
                        "parse_ok": False,
                        "prepare_seconds": elapsed,
                    }
                    prep_seconds += elapsed
                    try:
                        if error:
                            raise ValueError(error)
                        url = args.base_url[number % len(args.base_url)]
                        active_requests += 1
                        peak_requests = max(peak_requests, active_requests)
                        t = time.monotonic()
                        try:
                            parsed, attempts, error = await request(
                                session,
                                url,
                                args.model,
                                prepared,
                                getattr(args, "max_tokens", 4096),
                                getattr(args, "temperature", 0.0),
                                getattr(args, "sampling_seed", None),
                            )
                        finally:
                            active_requests -= 1
                            duration = time.monotonic() - t
                            request_seconds += duration
                            row["request_seconds"] = duration
                        row.update(
                            endpoint=url,
                            image_count=prepared["image_count"],
                            point_orders=prepared["point_orders"],
                            attempts=attempts,
                        )
                        complete_record(row, r, prepared, parsed, error)
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    append_record(journal, row)
                    old = state.get(ep)
                    if old is not None:
                        successes -= bool(old.get("success"))
                        failures -= not old.get("success", False)
                    state[ep] = row
                    successes += bool(row["success"])
                    failures += not row["success"]
                    processed += 1
                    ready.task_done()
                    if processed % args.chunk == 0 or processed == len(pending):
                        report()

            producers = [asyncio.create_task(producer()) for _ in range(workers)]
            consumers = [
                asyncio.create_task(consumer()) for _ in range(args.concurrency)
            ]

            async def finish_production():
                await asyncio.gather(*producers)
                for _ in consumers:
                    await ready.put(None)

            coordinator = asyncio.create_task(finish_production())
            try:
                # Observe consumer failures immediately, even if producers are
                # blocked on the bounded queue (for example a journal write error).
                await asyncio.gather(coordinator, *consumers)
            finally:
                for task in producers + consumers + [coordinator]:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(
                    *producers, *consumers, coordinator, return_exceptions=True
                )


def export(root, records, state):
    wanted = {int(r["episode_index"]) for r in records}
    failures = []
    coverage = collections.Counter()
    with (
        (root / "ground.jsonl.tmp").open("w") as ground,
        (root / "captions.jsonl.tmp").open("w") as captions,
    ):
        for ep in sorted(wanted):
            row = state.get(ep, {})
            if not row.get("success"):
                failures.append(
                    {"episode_index": ep, "error": row.get("error", "not attempted")}
                )
                continue
            ground.write(
                json.dumps(
                    {
                        k: row[k]
                        for k in [
                            "episode_index",
                            "point_orders",
                            "parse_ok",
                            "labels",
                            "steps",
                        ]
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            captions.write(json.dumps(row["rendered"], ensure_ascii=False) + "\n")
            used = {x["step"] for x in row["labels"]}
            coverage["unused_phases"] += len(set(range(len(row["steps"]))) - used)
            for label in row["labels"]:
                coverage["selected_points"] += 1
                for key in ["object", "part", "grip"]:
                    coverage[key] += bool(label.get(key))
    for name in ["ground.jsonl", "captions.jsonl"]:
        (root / (name + ".tmp")).replace(root / name)
    atomic_json(root / "failures.json", failures)
    summary = {
        "total": len(wanted),
        "success": len(wanted) - len(failures),
        "failed": len(failures),
        "state": "completed" if not failures else "incomplete",
        "coverage": dict(coverage),
        "updated_at": time.time(),
    }
    atomic_json(root / "summary.json", summary)
    return summary


RUNTIME_OPTIONS = {
    "concurrency",
    "chunk",
    "decode_workers",
    "decode_threads",
    "prefetch",
}


def update_manifest(root, config, accept_code_update=False):
    """Archive reviewed code/runtime changes, but never mix changed data or prompts silently."""
    path = root / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text())

        def inputs(value):
            result = {
                key: val
                for key, val in value.items()
                if key not in {"code_commit", "source_sha256"}
            }
            result["args"] = {
                key: val
                for key, val in value["args"].items()
                if key not in RUNTIME_OPTIONS
            }
            return result

        if inputs(previous) != inputs(config):
            raise ValueError(
                "annotation inputs or generation settings changed; use a new run directory"
            )
        source_changed = previous["source_sha256"] != config["source_sha256"]
        if source_changed and not accept_code_update:
            raise ValueError(
                "source changed; review it, then use --accept-code-update or a new output directory"
            )
        if previous != config:
            archive = root / "history" / f"resume-{time.time_ns()}"
            archive.mkdir(parents=True)
            shutil.copy2(path, archive / "manifest.json")
            if (root / "source").exists():
                shutil.copytree(root / "source", archive / "source")
            atomic_json(
                archive / "transition.json",
                {
                    "source_changed": source_changed,
                    "accepted_code_update": accept_code_update,
                    "updated_at": time.time(),
                },
            )
    atomic_json(path, config)


def validate_options(args):
    for name in [
        "concurrency",
        "chunk",
        "prefetch",
        "decode_threads",
        "max_images",
        "max_side",
        "max_tokens",
        "world",
    ]:
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.decode_workers < 0 or not 0 <= args.rank < args.world:
        raise ValueError("invalid decode worker count or shard rank")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")


def run(args, loader):
    validate_options(args)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = loader(args.annotations, args.limit, args.rank, args.world)
        ids = [int(r["episode_index"]) for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate source episodes")
        repo = Path(__file__).resolve().parents[2]
        sources = [
            Path(__file__),
            repo / "annotate/label.py",
            repo / "annotate/compose_captions.py",
            Path(__file__).with_name("ground.py"),
            Path(__file__).with_name("render.py"),
            repo / "actioncap/data/invariant.py",
            repo / "actioncap/data/lerobot.py",
        ]
        config = {
            "args": {k: v for k, v in vars(args).items() if k != "accept_code_update"},
            "annotations_sha256": hashlib.sha256(
                Path(args.annotations).read_bytes()
            ).hexdigest(),
            "code_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=repo
            ).strip(),
            "source_sha256": {
                str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
            "dataset_info_sha256": hashlib.sha256(
                (Path(args.dataset_root) / "meta/info.json").read_bytes()
            ).hexdigest(),
            "sample_seed": 42,
            "initial_max_tokens": args.max_tokens,
            "retry_max_tokens": max(8192, args.max_tokens * 2),
        }
        update_manifest(root, config, getattr(args, "accept_code_update", False))
        (root / "source").mkdir(exist_ok=True)
        for p in sources:
            (root / "source" / p.name).write_bytes(p.read_bytes())
        import urllib.request

        services = []
        for url in args.base_url:
            with urllib.request.urlopen(
                url.rstrip("/") + "/models", timeout=10
            ) as response:
                services.append({"endpoint": url, "models": json.load(response)})
        atomic_json(root / "services.json", services)
        dataset = LeRobotDataset(args.dataset_root, spec=SPECS[args.spec])
        state = read_journal(root / "attempts.jsonl")
        with (root / "attempts.jsonl").open("a") as journal:
            if args.auto_full:
                sample = sample_records(records)
                atomic_json(
                    root / "sample_manifest.json",
                    [int(r["episode_index"]) for r in sample],
                )
                asyncio.run(process(args, sample, dataset, root, state, journal))
                sample_root = root / "sample"
                sample_root.mkdir(exist_ok=True)
                summary = export(sample_root, sample, state)
                if summary["failed"]:
                    atomic_json(
                        root / "status.json",
                        {**summary, "phase": "sample", "state": "blocked"},
                    )
                    print("SAMPLE GATE FAILED", summary, flush=True)
                    return 1
                print("SAMPLE GATE PASSED; starting full corpus", flush=True)
            asyncio.run(process(args, records, dataset, root, state, journal))
        summary = export(root, records, state)
        atomic_json(root / "status.json", {**summary, "phase": "full"})
        print(json.dumps(summary), flush=True)
        return int(bool(summary["failed"]))
