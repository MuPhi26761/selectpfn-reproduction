"""Confirm continuation of a saved full-batch CUDA checkpoint on the Mac."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.check_studies import checksum, verify_run
from selectpfn.transfer import validate


def changes(initial, current):
    if initial.keys() != current.keys():
        raise ValueError("Unexpected set of quantities")
    norm = delta = 0.0
    changed = count = 0
    for key, value in initial.items():
        a, b = value.double(), current[key].double()
        if a.shape != b.shape:
            raise ValueError("Changed tensor shape")
        norm += float(a.square().sum())
        delta += float((b - a).square().sum())
        changed += int((a != b).sum())
        count += a.numel()
    if not changed or not norm or not math.isfinite(delta):
        raise ValueError("No finite continuation")
    return dict(count=count, changed=changed, relative_l2=math.sqrt(delta / norm))


def check(start, end, evidence):
    proof = json.loads(evidence.read_text())
    if not proof["schedule_verified"] or checksum(start / "latest.pt") != proof["checkpoint_sha256"]:
        raise ValueError("Incorrect Colab source")
    content = (start / "training.jsonl").read_bytes()
    continued = (end / "training.jsonl").read_bytes()
    if not continued.startswith(content) or len(continued) <= len(content):
        raise ValueError("The training logs do not agree")
    old, new = [validate((p / "latest.pt").read_bytes(), "paper", "main-0") for p in (start, end)]
    audit = verify_run(end, "paper")[0]
    if new["history"][: len(old["history"])] != old["history"] or new["history"][-1]["device"] != "mlx":
        raise ValueError("Unexpected provenance")
    counters = {k: new[k] - old[k] for k in ("step", "tasks", "cells", "train_seconds")}
    if min(counters.values()) <= 0:
        raise ValueError("The saved state failed to advance")
    drift = dict(parameters=changes(old["model"], new["model"]))
    for name in ("exp_avg", "exp_avg_sq"):
        drift[name] = changes(
            *({i: x[name] for i, x in s["optimizer"]["state"].items()} for s in [old, new])
        )
    return dict(
        purpose="Separate CUDA to Metal continuation test. Excluded from Colab counters and reported scores.",
        original_checkpoint_sha256=proof["checkpoint_sha256"],
        continued_checkpoint_sha256=checksum(end / "latest.pt"),
        start=old["step"],
        stop=new["step"],
        added=counters,
        seconds_per_update=counters["train_seconds"] / counters["step"],
        state_change=drift,
        schedule_verified=audit["schedule_verified"],
        log_prefix_bytes=len(content),
        steps=[json.loads(s) for s in continued[len(content) :].splitlines()],
        devices=new["history"][len(old["history"]) :],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--start", type=Path, default=Path("runs/colab/main-0-paper-36662/paper/checkpoints/main-0")
    )
    p.add_argument("--end", type=Path, default=Path("runs/metal-recovery/paper/checkpoints/main-0"))
    p.add_argument(
        "--evidence", type=Path, default=Path("output/verification/colab-main-0-paper-36662.json")
    )
    p.add_argument("--out", type=Path, default=Path("output/verification/metal_continuation.json"))
    args = p.parse_args()
    result = check(args.start, args.end, args.evidence)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["start"], result["stop"], result["added"], result["state_change"])
