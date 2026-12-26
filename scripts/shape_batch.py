"""Independent same-shape batches for the prior-weight sweep.

This script targets throughput for the fixed 30 cells per replicate only. The
ordinary CLI remains the source for single-dataset inference timing. Group
membership never depends on predictor values, scores or completion order.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from selectpfn.bench import parts, recover
from selectpfn.data import dataset, grid, standardize
from selectpfn.evaluate import source_info
from selectpfn.inference import Predictor
from selectpfn.power import paused
from selectpfn.scoring import score


def groups(reps, cell_cap):
    if cell_cap < 1:
        raise ValueError("A positive cell budget is required")
    for (_, n, p), group in itertools.groupby(grid("sweep", reps), key=lambda c: (c.rep, c.n, c.p)):
        cases = list(group)
        size = max(1, cell_cap // (n * (p + 1)))
        for i in range(0, len(cases), size):
            yield cases[i : i + size]


def measure(net, data):
    if len({d.X.shape for d in data}) != 1:
        raise ValueError("Only equal-shaped arrays are supported")
    start = time.monotonic()
    q = net.apply(np.stack([standardize(d.X) for d in data]), np.stack([standardize(d.y) for d in data]))
    dt = time.monotonic() - start
    return [
        score(d, v, v > 0.5, q=v.tolist(), seconds=dt / len(data), batch_size=len(data), batch_seconds=dt)
        for d, v in zip(data, q, strict=True)
    ]


def compare(net, reps, cell_cap, trial_output):
    groups_ = [[dataset(c, m=0) for c in g] for g in groups(reps, cell_cap)]
    original = [d for group in groups_ for d in group]
    singleton = [net.measure(d) for d in original]
    batched = [r for g in groups_ for r in measure(net, g)]
    reversed_ = [r for g in groups_ for r in measure(net, list(reversed(g)))[::-1]]
    error = []
    for a, b, c in zip(singleton, batched, reversed_, strict=True):
        if a["key"] != b["key"] or a["key"] != c["key"] or a["fingerprint"] != b["fingerprint"]:
            raise AssertionError("Results reordered or unpaired")
        error.append(
            dict(
                key=a["key"],
                batch_size=b["batch_size"],
                single_seconds=a["seconds"],
                multiple_seconds=b["seconds"],
                reversed_seconds=c["seconds"],
                max_pip_change=float(np.max(np.abs(np.subtract(a["q"], b["q"])))),
                max_reversal_change=float(np.max(np.abs(np.subtract(c["q"], b["q"])))),
                changed=a["indices"] != b["indices"],
                reversal_changed=c["indices"] != b["indices"],
                ap_difference=b["auprc"] - a["auprc"],
            )
        )
    audit = dict(
        source=source_info(net)[1],
        datasets=len(original),
        batches=len(groups_),
        cell_cap=cell_cap,
        single_seconds=sum(a["seconds"] for a in singleton),
        multiple_seconds=sum(a["seconds"] for a in batched),
        reversed_seconds=sum(a["seconds"] for a in reversed_),
        changed=sum(v["changed"] for v in error),
        reversal_changed=sum(v["reversal_changed"] for v in error),
        max_pip_change=max(v["max_pip_change"] for v in error),
        max_reversal_change=max(v["max_reversal_change"] for v in error),
        max_ap_change=max(abs(v["ap_difference"]) for v in error),
    )
    print({k: v for k, v in audit.items() if k != "source"})
    trial_output.parent.mkdir(parents=True, exist_ok=True)
    trial_output.write_text(json.dumps({**audit, "diagnostics": error}, indent=2, allow_nan=False) + "\n")
    if audit["changed"] or audit["reversal_changed"] or audit["max_reversal_change"] > 1e-5:
        raise ValueError("The tested configuration changed the selected variables")


def run(net, root, reps, cell_cap, minutes):
    method, metadata = source_info(net)
    if not method.startswith("omega-"):
        raise ValueError("Use the standard evaluator for other studies")
    base = root / "sweep"
    base.mkdir(exist_ok=True, parents=True)
    dest = base / (method + ".jsonl")
    spec = dest.with_suffix(".meta.json")
    details = {
        **metadata,
        "study": "sweep",
        "draws": None,
        "batch_cells": cell_cap,
        "timing_kind": "batch throughput, wall seconds per case",
    }
    if spec.exists() and json.loads(spec.read_text()) != details:
        raise ValueError("Incompatible checkpoint, execution options or existing results")
    if not spec.exists() and dest.exists():
        raise ValueError("Missing metadata")
    spec.write_text(json.dumps(details, indent=2) + "\n")
    recover(dest)
    existing = [r["key"] for r in parts(dest)]
    start = time.monotonic()
    groups_ = list(groups(reps, cell_cap))
    keys = [c.key for g in groups_ for c in g]
    if keys[: len(existing)] != existing or len(keys) != 30 * reps or len(set(keys)) != len(keys):
        raise ValueError("Unexpected ordering or missing sweep cells")
    done = set(existing)
    count = 0
    with dest.open("a", buffering=1) as f:
        for group in groups_:
            if all(c.key in done for c in group):
                continue
            if paused(root) or paused(base) or dest.with_suffix(".PAUSE").exists():
                raise SystemExit(75)
            obs = measure(net, [dataset(c, m=0) for c in group])
            for r in obs:
                if r["key"] in done:
                    continue
                count += 1
                r.update(method=method, model=metadata["sha256"][:16], step=metadata["step"])
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=f)
                k = len(done) + count
                if count == 1 or k % 50 == 0 or k == len(keys):
                    dt = time.monotonic() - start
                    print(
                        f"{method} sweep {k}/{len(keys)} in {dt:.1f}s, ETA {(len(keys) - k) * dt / count / 60:.1f}min",
                        flush=True,
                    )
            if minutes > 0 and time.monotonic() - start >= 60 * minutes:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/short/results"))
    p.add_argument("--device", choices=("mlx", "cpu", "cuda"), default="mlx")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--cell-cap", type=int, default=160000)
    p.add_argument("--reps", type=int)
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--validate", type=Path, help="Compare to single examples and save only a diagnostic")
    a = p.parse_args()
    model = Predictor(a.checkpoint, device=a.device, precision=a.precision)
    if a.validate:
        compare(model, a.reps or 1, a.cell_cap, a.validate)
    else:
        run(model, a.root, a.reps or 100, a.cell_cap, a.minutes)
