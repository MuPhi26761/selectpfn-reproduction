"""Manual, budget-bounded Colab training of Table 6 networks, with hourly proofs.

This module never connects to Colab. The default notebook form is inert. A
single manual execution on a previously allocated L4 can run several blocks.
Each archive includes the complete training and profiling logs. Revalidate it
both in the runtime and after downloading, before continuing from that state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

RATE = 2.73
MAX_ALLOWANCE = 40
MARGIN = 30 * 60  # transfer, checkpoint checks and manual disconnection
TARGET = 40000
PROFILES = ("paper", "compact")
NAMES = tuple(f"omega-{w:02d}-{s}" for w in (0, 1, 3, 12, 30) for s in range(2 if w else 1))
# Announce the order before inspecting any of the compact estimates.
ORDER = tuple(
    f"omega-{w:02d}-{s}" for s, weights in ((0, (0, 30, 12, 3, 1)), (1, (30, 12, 3, 1))) for w in weights
)
LOGS = ("training.jsonl", "performance.jsonl")
REQUIRED = ("config.json", "latest.pt", *LOGS)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_run(profile, name, start=0):
    if profile not in PROFILES or name not in NAMES or type(start) is not int or not 0 <= start < TARGET:
        raise ValueError("Expected one Table 6 schedule and a nonterminal step")
    return Path(profile, "checkpoints", name)


def lineup(profile, name, count):
    """Keep the original single-model choice for a full-sized training batch."""
    validate_run(profile, name)
    if type(count) is not int or count < 1 or (profile != "compact" and count != 1):
        raise ValueError("Check number of models and training profile")
    offset = ORDER.index(name)
    if offset + count > len(ORDER):
        raise ValueError("The chosen series would include repeated or unknown runs")
    return ORDER[offset : offset + count]


def minutes(started, now, rate, allowance):
    """Use total elapsed time, including earlier block boundaries."""
    if (
        rate != RATE
        or not 0 < allowance <= MAX_ALLOWANCE
        or not math.isfinite(now - started)
        or started > now
    ):
        raise ValueError("Check L4 rate, budget and elapsed time")
    left = 3600 * allowance / rate - (now - started) - MARGIN
    return max(0, min(60, math.floor(left / 60)))


def store(path, data):
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise FileExistsError(path)
    else:
        with path.open("xb") as f:
            f.write(data)
    return path


def inspect_logs(before, after, first, last):
    if not 1 <= first <= last <= TARGET:
        raise ValueError("Invalid training window")
    windows = sorted({first, last, *range(((first + 49) // 50) * 50, last, 50)})
    for name in LOGS:
        prior = before.get(name, b"")
        data = after[name]
        if (
            not data.endswith(b"\n")
            or not data.startswith(prior)
            or (first == 1) != (prior == b"")
            or (
                prior
                and (not prior.endswith(b"\n") or json.loads(prior.splitlines()[-1])["step"] != first - 1)
            )
        ):
            raise ValueError(f"Different or incomplete predecessor for {name}")
        rows = [json.loads(line) for line in data[len(prior) :].splitlines()]
        if [r["step"] for r in rows] != windows:
            raise ValueError(f"Missing or repeated step in {name}")
        if name == "performance.jsonl":
            k = first - 1
            for r in rows:
                if (
                    r["updates"] != r["step"] - k
                    or r["checkpoint_cells"] != 388000
                    or any(not math.isfinite(r[t]) or r[t] < 0 for t in ("compute_s", "wait_s", "peak_gb"))
                ):
                    raise ValueError("Training and profiling counters disagree")
                k = r["step"]
    return len(windows)


def verify(path, expected, profile, name, *, cuda=True):
    """Validate training, optimizer, histories and the terminal inference state."""
    import torch

    from scripts.check_colab import verify as check
    from selectpfn.transfer import validate

    prefix = validate_run(profile, name).as_posix() + "/"
    if digest(path) != expected:
        raise ValueError("Wrong remote checksum")
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("Expected one standard network")
    result = check(path, profile, name)
    end = result["last"]["step"]
    names = list(REQUIRED)
    if end == TARGET:
        names.append(f"model-{end}.pt")
    with zipfile.ZipFile(path) as z:
        if result["archive_sha256"] != expected or set(z.namelist()) != {prefix + f for f in names}:
            raise ValueError("Different or unexpected export")
        state = validate(z.read(prefix + "latest.pt"), profile, name)
        if state["train_seconds"] != result["last"]["seconds"]:
            raise ValueError("Checkpoint time differs from training log")
        if end == TARGET:
            final = validate(z.read(prefix + f"model-{end}.pt"), profile, name, training=False)
            keys = ("step", "tasks", "cells", "config", "model_config", "train_seconds", "history")
            if any(state[k] != final[k] for k in keys) or any(
                not torch.equal(value, final["model"][key]) for key, value in state["model"].items()
            ):
                raise ValueError("Training and inference weights differ")
        logs = {n: z.read(prefix + n) for n in LOGS}
    history = result["history"]
    starts = [h["first_step"] for h in history]
    if not starts or starts[0] != 1 or starts != sorted(set(starts)) or starts[-1] > end:
        raise ValueError("Invalid restart history")
    if cuda and any(
        h["hardware"] != "NVIDIA L4"
        or h["device"] != "cuda"
        or h["precision"] != "bf16"
        or h["micro_cells"] != 380000
        for h in history
    ):
        raise ValueError("Different device, precision or batch splitting")
    # Verify every reporting window even when a previous block was lost in transit.
    if any(not logs[n].endswith(b"\n") for n in LOGS):
        raise ValueError("Incomplete final log")
    by_step = {n: [json.loads(line)["step"] for line in logs[n].splitlines()] for n in LOGS}
    want = sorted({*starts, *(k - 1 for k in starts[1:]), end, *range(50, end + 1, 50)})
    if any(v != want for v in by_step.values()):
        raise ValueError("Unexpected cumulative reporting windows")
    k = 0
    for line in logs["performance.jsonl"].splitlines():
        p = json.loads(line)
        if (
            p["step"] - k != p["updates"]
            or p["checkpoint_cells"] != 388000
            or any(not math.isfinite(p[t]) or p[t] < 0 for t in ("compute_s", "wait_s", "peak_gb"))
        ):
            raise ValueError("Incomplete profiling records")
        k = p["step"]
    return result, logs


def compare(current, previous=None):
    info, logs = current
    old, prior = previous or (
        dict(history=[], last=dict(step=0, tasks=0, cells=0, seconds=0), archive_sha256=None),
        {},
    )
    if previous and (old["config"] != info["config"] or old["profile"] != info["profile"]):
        raise ValueError("Mixed training plans")
    a, b = old["last"], info["last"]
    if any(b[k] <= a[k] for k in ("step", "tasks", "cells", "seconds")):
        raise ValueError("Counters did not increase")
    if info["history"][:-1] != old["history"] or info["history"][-1]["first_step"] != a["step"] + 1:
        raise ValueError("Expected exactly one continuation")
    windows = inspect_logs(prior, logs, a["step"] + 1, b["step"])
    return dict(
        profile=info["profile"],
        model=info["name"],
        previous=a["step"],
        previous_sha256=old["archive_sha256"],
        last=b["step"],
        sha256=info["archive_sha256"],
        checkpoint_sha256=info["checkpoint_sha256"],
        updates=b["step"] - a["step"],
        tasks=b["tasks"] - a["tasks"],
        cells=b["cells"] - a["cells"],
        seconds=b["seconds"] - a["seconds"],
        log_windows=windows,
        final_weights_verified=b["step"] == TARGET,
    )


def export(home, work, profile, name, previous=None, *, cuda=True):
    prefix = validate_run(profile, name)
    folder = work / prefix
    end = json.loads((folder / "training.jsonl").read_bytes().splitlines()[-1])["step"]
    stem = f"SelectPFN-{profile}-{name}-{end}"
    tmp = home / f"{stem}.partial"
    with zipfile.ZipFile(tmp, "x") as z:
        for file in (*REQUIRED, *([f"model-{end}.pt"] if end == TARGET else [])):
            info = zipfile.ZipInfo((prefix / file).as_posix())
            info.external_attr = 0o100644 << 16
            z.writestr(
                info, (folder / file).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=1
            )
    sha = digest(tmp)
    check = verify(tmp, sha, profile, name, cuda=cuda)
    receipt = compare(check, previous)
    path = home / f"{stem}-{sha}.zip"
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)
    store(home / f"{stem}.receipt.json", json.dumps(receipt, indent=2, allow_nan=False).encode())
    return path, check


def restore(path, sha, work, profile, name, start, *, cuda=True):
    prefix = validate_run(profile, name, start)
    checked = verify(path, sha, profile, name, cuda=cuda)
    if checked[0]["last"]["step"] != start:
        raise ValueError("Wrong initial update")
    folder = work / prefix
    folder.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(path) as z:
        for n in REQUIRED:
            store(folder / n, z.read((prefix / n).as_posix()))
    return checked


def command(work, profile, name, duration):
    validate_run(profile, name)
    if type(duration) is not int or not 1 <= duration <= 60:
        raise ValueError("Expected a bounded training duration")
    return [
        sys.executable,
        "-u",
        "-m",
        "scripts.colab_segment",
        "--work",
        str(work),
        "--run",
        name,
        "--profile",
        profile,
        "--minutes",
        str(duration),
        "--workers",
        "5",
        "--log-every",
        "50",
        "--save-every",
        "250",
        "--micro-cells",
        "380000",
        "--checkpoint-cells",
        "388000",
        "--memory",
    ]


def run(root, home, profile, name, start, sha, blocks, rate, allowance, send):
    """A fixed manual run. Time guards include all blocks since the meter was started."""
    prefix = validate_run(profile, name, start)
    if type(blocks) is not int or not 1 <= blocks <= 14:
        raise ValueError("Set one to fourteen blocks")
    if (start and not re.fullmatch("[a-f0-9]{64}", sha)) or (not start and sha):
        raise ValueError("Verify the starting update and checksum")
    if not minutes(0, 0, rate, allowance):
        raise ValueError("Insufficient time after the export margin")
    meter = home / "SelectPFN-omega-meter.json"
    if not meter.exists():
        store(meter, json.dumps(dict(start=time.monotonic(), rate=rate, allowance=allowance)).encode())
    limit = json.loads(meter.read_bytes())
    if limit["rate"] != rate or not 0 < allowance <= limit["allowance"] <= MAX_ALLOWANCE:
        raise ValueError("Billing settings changed")
    minutes(limit["start"], time.monotonic(), rate, allowance)
    import torch

    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_name(0) != "NVIDIA L4"
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Requires the verified L4 configuration")
    work = home / "SelectPFN-omega-runs"
    folder = work / prefix
    previous = None
    if start:
        path = home / f"SelectPFN-{profile}-{name}-{start}-{sha}.zip"
        previous = restore(path, sha, work, profile, name, start)
    elif sha or folder.exists():
        raise FileExistsError("Choose the verified continuation instead of restarting")
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    for _ in range(blocks):
        if (work / "PAUSE").exists() or (folder / "PAUSE").exists() or start == TARGET:
            break
        if previous:
            if json.loads((folder / "config.json").read_bytes()) != previous[0]["config"]:
                raise ValueError("Training schedule changed")
            if digest(folder / "latest.pt") != previous[0]["checkpoint_sha256"]:
                raise ValueError("Unverified current weights")
            if any((folder / n).read_bytes() != previous[1][n] for n in LOGS):
                raise ValueError("Training logs changed since the latest export")
        duration = minutes(limit["start"], time.monotonic(), rate, allowance)
        if duration == 0:
            break
        with (home / "SelectPFN-omega-train.log").open("a", buffering=1) as log:
            subprocess.run(
                command(work, profile, name, duration),
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=60 * duration + 180,
            )
        path, previous = export(home, work, profile, name, previous)
        start = previous[0]["last"]["step"]
        print("Verified", path.name, flush=True)
        send(str(path))
    print(name, "stopped after", start, "steps.", flush=True)
    return start


def run_series(root, home, profile, name, count, start, sha, blocks, rate, allowance):
    """One finite experiment with independent model states and a single shared time limit."""
    names = lineup(profile, name, count)
    root_dir = home / "SelectPFN-omega-runs"
    if any((root_dir / validate_run(profile, n)).exists() for n in names[1:]):
        raise FileExistsError("Another model in this series already has a working directory")
    finished = []
    for i, current in enumerate(names):
        directory = root_dir / validate_run(profile, current)
        if (root_dir / "PAUSE").exists() or (directory / "PAUSE").exists():
            break
        end = run(
            root,
            home,
            profile,
            current,
            start if i == 0 else 0,
            sha if i == 0 else "",
            blocks,
            rate,
            allowance,
            lambda path: print("Ready in Files", path, flush=True),
        )
        if end != TARGET:
            break
        finished.append(current)
        if (directory / "PAUSE").exists():
            break
    print("Finished", finished, "Save the files and disconnect the runtime.", flush=True)
    return tuple(finished)
