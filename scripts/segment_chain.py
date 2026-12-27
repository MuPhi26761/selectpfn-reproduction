"""Check a new Colab download against the immediately preceding main-0 export.

Run this *before* importing a downloaded training segment. This additionally
checks the log boundary, optimizer history and the final inference weights.
It never writes to the checkpoint store or requests a runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

from scripts import a100_recovery, check_colab

REL = a100_recovery.REL
FINAL = 80_000
NAMES = ("training.jsonl", "performance.jsonl")


def suffix(old, new, first, last):
    """Require the original bytes and exactly one matching log per reporting window."""
    if not a100_recovery.START < first <= last <= FINAL:
        raise ValueError("Expected new main-model updates after the optimization study")
    windows = sorted({first, last, *range(((first + 49) // 50) * 50, last, 50)})
    reports = {}
    for name in NAMES:
        before = old[name]
        after = new[name]
        if not before.endswith(b"\n") or not after.startswith(before) or not after.endswith(b"\n"):
            raise ValueError(f"Changed or unfinished log at {name}")
        if json.loads(before.splitlines()[-1])["step"] != first - 1:
            raise ValueError("Wrong starting checkpoint")
        rows = [json.loads(line) for line in after[len(before) :].splitlines()]
        if [r["step"] for r in rows] != windows:
            raise ValueError(f"Missing, duplicated or unexpected reporting window at {name}")
        reports[name] = rows
    start = first - 1
    for r in reports["performance.jsonl"]:
        if r["updates"] != r["step"] - start or r["updates"] < 1:
            raise ValueError("Profiling and training update counts differ")
        if any(not math.isfinite(r[k]) or r[k] < 0 for k in ("compute_s", "wait_s", "peak_gb")):
            raise ValueError("Invalid profiling measurement")
        start = r["step"]
    return len(windows)


def continuation(before, after):
    if (
        any(
            not d["schedule_verified"] or d["profile"] != "paper" or d["name"] != "main-0"
            for d in (before, after)
        )
        or before["config"] != after["config"]
    ):
        raise ValueError("Different training plan")
    a, b = before["last"], after["last"]
    if not all(a[k] < b[k] for k in ("step", "tasks", "cells", "seconds")):
        raise ValueError("Non-increasing cumulative training counters")
    extra = after["history"][len(before["history"]) :]
    if (
        len(extra) != 1
        or after["history"][:-1] != before["history"]
        or extra[0]["first_step"] != a["step"] + 1
    ):
        raise ValueError("Not a single continuation of the last verified update")
    return extra[0]


def match_milestone(latest, final):
    import torch

    if latest["step"] != FINAL or any(
        latest[k] != final[k]
        for k in ("step", "tasks", "cells", "config", "model_config", "history", "train_seconds")
    ):
        raise ValueError("The inference checkpoint has different metadata")
    aa, bb = latest["model"], final["model"]
    if aa.keys() != bb.keys() or any(
        aa[k].dtype != bb[k].dtype or not torch.equal(aa[k], bb[k]) for k in aa
    ):
        raise ValueError("The inference checkpoint has different tensors")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(path, previous, expected, output=Path("output")):
    source = output / "colab" / f"main-0-paper-{previous}.zip"
    before = a100_recovery.read(output / "verification" / f"colab-main-0-paper-{previous}.json")
    return check_pair(path, previous, expected, source, before)


def check_pair(path, previous, expected, source, before, *, same_settings=False):
    """Check consecutive archives using the same tests locally and on a live GPU."""
    from selectpfn.transfer import validate

    if before["last"]["step"] != previous or sha(source) != before["archive_sha256"]:
        raise ValueError("Previous export does not match its saved receipt")
    if sha(path) != expected:
        raise ValueError("Download SHA-256 differs from the value printed in Colab")
    after = check_colab.verify(path, "paper", "main-0")
    if after["archive_sha256"] != expected:
        raise ValueError("Export changed during verification")
    settings = continuation(before, after)
    if same_settings and settings != {**before["history"][-1], "first_step": previous + 1}:
        raise ValueError("The validated GPU setup changed between blocks")
    a, b = before["last"], after["last"]
    names = {"config.json", "latest.pt", *NAMES}
    if b["step"] == FINAL:
        names.add(f"model-{FINAL}.pt")
    with zipfile.ZipFile(source) as v, zipfile.ZipFile(path) as w:
        if set(w.namelist()) != {REL + n for n in names}:
            raise ValueError("Unexpected files for this training milestone")
        logs = [{n: z.read(REL + n) for n in NAMES} for z in (v, w)]
        count = suffix(*logs, previous + 1, b["step"])
        state = validate(w.read(REL + "latest.pt"), "paper", "main-0")
        if state["train_seconds"] != b["seconds"]:
            raise ValueError("Training clocks differ")
        if b["step"] == FINAL:
            inference = validate(w.read(REL + f"model-{FINAL}.pt"), "paper", "main-0", training=False)
            match_milestone(state, inference)
    return dict(
        previous=previous,
        first=previous + 1,
        last=b["step"],
        updates=b["step"] - previous,
        tasks=b["tasks"] - a["tasks"],
        cells=b["cells"] - a["cells"],
        seconds=b["seconds"] - a["seconds"],
        hardware=settings["hardware"],
        precision=settings["precision"],
        previous_sha256=before["archive_sha256"],
        sha256=expected,
        log_windows=count,
        final_weights_verified=b["step"] == FINAL,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--previous", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.archive, args.previous, args.sha256)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        a100_recovery.same_file(args.out, text.encode())
    print(text, end="")
