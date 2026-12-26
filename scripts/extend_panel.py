"""Measure the effect of evaluation sample size with the trained weights fixed.

Every extension starts from *all* original balanced rows. The only new rows
are later replicates, up to the original sample count. This never changes the
primary panel or counts an extra trained model.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from scripts.budget_panel import eligible, selected, validate_model, weights
from scripts.budget_plan import schedule
from selectpfn.bench import recover
from selectpfn.budget import record_count

# Complete the original case counts in this order as hardware becomes available.
# Each group is independent and can be resumed. No scores enter the schedule.
GROUPS = {
    "main": [("main", f"main-{k}") for k in range(3)],
    "gp": [("gp", name) for name in ("gp-25k", "gp-100k", "gp-large")],
    "real": [("known", "main-0"), ("response", "main-0")],
    "low": [("low", m) for m in ("main-0", "ablation", "large")],
    "ablation": [("main", "ablation")],
    "large": [("main", "large"), ("known", "large"), ("response", "large")],
    "weight": [("sweep", r["method"]) for r in schedule("budget") if r["method"].startswith("omega-")],
    "calibration": [("calibration", f"main-{k}") for k in range(3)],
    "large-calibration": [("calibration", "large")],
    "sweep": [("sweep", name) for name in ("main-0", "main-1", "main-2", "ablation")],
    "large-sweep": [("sweep", "large")],
    "knockoff": [("knockoff", "knockoff")],
    "support": [("support", name) for name in ("main-0", "main-1", "main-2", "ablation")],
    "large-support": [("support", "large")],
    "prediction": [("prediction", "main-0"), ("support_predict", "main-0")],
    "large-prediction": [("prediction", "large"), ("support_predict", "large")],
}


def descriptor(study, method):
    (job,) = (j for j in schedule("budget") if (j["study"], j["method"]) == (study, method))
    return job


def base_rows(root, job):
    st, m = job["study"], job["method"]
    desired = eligible(st, "balanced", m)
    meta, rows = selected(root, st, m, desired, strict=True)
    if not meta or len(rows) != len(desired):
        raise ValueError(f"Complete the balanced {st}/{m} run before extending it")
    validate_model(job, meta)
    return meta, rows


def verify(base, out, job, *, recover_tail=False):
    """Return a validated nested pair in canonical order, independent of write order."""
    st, m = job["study"], job["method"]
    meta, first = base_rows(base, job)
    wanted = eligible(st, "paper", m)
    if recover_tail:
        recover(out / st / (m + ".jsonl"))
    new, all_rows = selected(out, st, m, wanted, strict=True)
    if new != meta:
        raise ValueError(f"Checkpoint or numerical environment changed at {st}/{m}")
    if any(all_rows.get(key) != raw for key, raw in first.items()):
        raise ValueError(f"The extension changed balanced results at {st}/{m}")
    if list(all_rows) != list(wanted[: len(all_rows)]):
        raise ValueError(f"Expected consecutive replicates at {st}/{m}")
    return meta, first, all_rows


def prepare(base, out, job):
    st, m = job["study"], job["method"]
    if out.resolve().is_relative_to(base.resolve()) or base.resolve().is_relative_to(out.resolve()):
        raise ValueError("Use separate input and extension directories")
    source = base / st / (m + ".jsonl")
    path = out / st / source.name
    meta, _ = base_rows(base, job)
    validate_model(job, meta, weights(base.parent / "checkpoints", job))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.with_suffix(".meta.json").exists():
            raise ValueError("Unpaired metadata file in extension")
        shutil.copyfile(source.with_suffix(".meta.json"), path.with_suffix(".meta.json"))
        shutil.copyfile(source, path)
    return verify(base, out, job, recover_tail=True)


def run(groups, minutes=0, base=Path("runs/budget/results"), out=Path("runs/extended/results")):
    if not math.isfinite(minutes) or minutes < 0:
        raise ValueError("Use nonnegative minutes, with zero for preview")
    until = time.monotonic() + 60 * minutes
    for group in groups:
        for st, m in GROUPS[group]:
            job = descriptor(st, m)
            target = record_count(st, "paper")
            print(st, m, record_count(st, "balanced"), "to", target, flush=True)
            if not minutes:
                continue
            if time.monotonic() >= until:
                return
            meta, _, observed = prepare(base, out, job)
            if len(observed) == target:
                continue
            remaining = (until - time.monotonic()) / 60
            if remaining <= 0:
                return
            ckpt = base.parent / "checkpoints" / job["model"] / f"model-{job['step']}.pt"
            use_fast = st in ("gp", "response", "prediction", "support_predict")
            if (
                meta["device"] != "mlx"
                or meta["precision"] != "bf16"
                or bool(meta.get("packed")) != use_fast
            ):
                raise ValueError("The local extension requires the same Metal evaluation protocol")
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.fast_eval" if use_fast else "selectpfn.evaluate",
                    "--root",
                    str(out),
                    "--checkpoint",
                    str(ckpt),
                    "--study",
                    st,
                    "--panel",
                    "paper",
                    "--precision",
                    "bf16",
                    "--device",
                    "mlx",
                    "--packed",
                    "--draws",
                    "64",
                    "--max-cells",
                    "60000",
                    "--minutes",
                    str(remaining),
                ],
                check=True,
            )
            _, _, rows = verify(base, out, job)
            print("Verified", st, m, len(rows), flush=True)
            if len(rows) < target:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    parser.add_argument("--minutes", type=float, default=0, help="Preview unless positive")
    args = parser.parse_args()
    run(args.groups, args.minutes)
