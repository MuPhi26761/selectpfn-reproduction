"""Extend the eight-estimator Table 15 control one feature count at a time.

The initial diagnostic with one estimator stays available. A completed
feature count covers 48 settings with one replicate. Only the complete
1,440-case study is eligible for the paper's multiple-testing family.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from scripts.budget_panel import put, selected
from scripts.importance_pairs import MODEL, records
from selectpfn.data import grid, seed
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

ROOT = Path("runs/tab-perm-8/results")
METHOD = "tab_perm"
WIDTHS = (50, 200, 500)
TABLE = "permutation_ensemble.csv"
HEADER = dict(method=METHOD, study="main", options={}, ensemble=8, device="mlx", precision="fp32")


def cases():
    return {c.key: c.metadata() for c in grid("main", 1)}


def groups(width):
    offset = 6 * WIDTHS.index(width)
    chosen = range(offset, offset + 6)
    items = cases()
    keys = [k for k, c in items.items() if c["p"] == width]
    if len(keys) != 48 or [k for i, k in enumerate(items) if i % 18 in chosen] != keys:
        raise ValueError("Unexpected permutation grid order")
    return chosen, keys


def inspect(source, *, strict=False):
    targets = cases()
    spec, raw = selected(source, "main", METHOD, targets, strict=strict)
    if spec is not None and spec != HEADER:
        raise ValueError("Expected the eight-estimator FP32 permutation run")
    for k, line in raw.items():
        row = json.loads(line)
        if (
            row["method"] != METHOD
            or row["method_seed"] != str(seed(k, METHOD) % (2**31 - 1))
            or (row["backend"], row["precision"], row["ensemble"]) != ("mlx", "fp32", 8)
            or not row["fingerprint"]
            or any(row[field] != v for field, v in targets[k].items())
            or not (0 <= row["auprc"] <= 1 and 0 <= row["auroc"] <= 1)
        ):
            raise ValueError("Invalid permutation case or settings")
    return raw


def extend(width, minutes):
    """Run on a prepared Mac using the same cached-context TabPFN implementation."""
    from selectpfn.bench import recover, run

    shards, keys = groups(width)
    if not 0 <= minutes <= 900:
        raise ValueError("Use a bounded time allocation in minutes")
    original = inspect(Path("results"))
    first = next(iter(cases()))
    if list(original) != [first]:
        raise ValueError("Expected one initial TabPFN case")
    directory = ROOT / "main"
    if minutes:
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.update(
            TAB_DEVICE="mlx",
            TAB_ENSEMBLE="8",
            TAB_METAL_PRECISION="fp32",
            TAB_CHUNK_CELLS="60000",
            MLX_ENABLE_TF32="0",
            SELECTPFN_PACE="1",
        )
        for i in shards:
            recover(directory / f"{METHOD}.{i}-of-18.jsonl")
    initial = inspect(ROOT, strict=True)
    if first in initial and initial[first] != original[first]:
        raise ValueError("Different initial permutation measurement")
    print(width, "variables,", sum(k in initial for k in keys), "of 48 ready", flush=True)
    if not minutes:
        return
    if width == 50 and first not in initial:
        # Store the existing reference as the first record of its own shard.
        path = directory / f"{METHOD}.0-of-18.jsonl"
        if path.exists() and path.stat().st_size:
            raise ValueError("Missing first row in a nonempty shard")
        path.with_suffix(".meta.json").write_text(json.dumps(HEADER, indent=2) + "\n")
        with path.open("ab") as f:
            f.write(original[first])
    start = time.monotonic()
    for i in shards:
        left = minutes - (time.monotonic() - start) / 60
        if left <= 0:
            break
        run("main", METHOD, reps=1, root=ROOT, shard=i, shards=18, minutes=left)
        verified = inspect(ROOT, strict=True)
        print(width, "variables,", sum(k in verified for k in keys), "of 48 verified", flush=True)


def freeze(source, control, dest):
    """Keep whole strata only. A partial trailing row in the live job may still be in flight."""
    raw = inspect(source)
    complete = [p for p in WIDTHS if all(k in raw for k in groups(p)[1])]
    if not complete:
        return []
    picked = {k: raw[k] for k, r in cases().items() if r["p"] in complete}
    for key, line in inspect(control, strict=True).items():
        if key in picked and picked[key] != line:
            raise ValueError("The initial eight-estimator control changed")
    put(dest, "main", METHOD, HEADER, picked)
    return complete


def compare(raw, one, standard, *, draws=2000):
    """Use the same tasks and random seeds in the 1- and 8-estimator controls."""
    items = cases()
    complete = [p for p in WIDTHS if all(k in raw for k in groups(p)[1])]
    if not complete or len(raw) != 48 * len(complete):
        raise ValueError("Incomplete feature-count grid")
    eight = {k: json.loads(line) for k, line in raw.items()}
    for k, r in eight.items():
        if (
            one[k]["method_seed"] != r["method_seed"]
            or not r["fingerprint"] == one[k]["fingerprint"] == standard[k]["fingerprint"]
        ):
            raise ValueError("Mismatched permutation tasks or splits")
    results = []
    for p in [*complete, *(["all"] if len(complete) == 3 else [])]:
        keys = sorted(k for k in items if p == "all" or items[k]["p"] == p)
        a, b, c = [np.array([d[k]["auprc"] for k in keys]) for d in (standard, one, eight)]
        for kind, diff in [("standard_minus_eight", a - c), ("eight_minus_one", c - b)]:
            results.append(
                dict(
                    features=p,
                    cases=len(keys),
                    contrast=kind,
                    standard=float(a.mean()),
                    single=float(b.mean()),
                    ensemble=float(c.mean()),
                    wins=int((diff > 0).sum()),
                    ties=int((diff == 0).sum()),
                    losses=int((diff < 0).sum()),
                    **bootstrap(diff, ("permutation-ensemble", p, kind), draws),
                )
            )
    return results


def evaluate(primary, budget, controls, frozen, dest):
    raw = inspect(frozen, strict=True)
    original = inspect(controls, strict=True)
    if not original or any(raw[k] != line for k, line in original.items() if k in raw):
        raise ValueError("Initial permutation reference missing or modified")
    _, one = records(budget, "main", METHOD, None, cases())
    header, final = records(primary, "main", MODEL, 80000, cases())
    values = compare(raw, one, final)
    write_csv(dest / TABLE, [dict(r, sha256=header["sha256"]) for r in values])
    return [dict(panel="permutation_eight", cases=len(raw), planned=1440, complete=False)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("features", type=int, choices=WIDTHS)
    cli.add_argument("--minutes", type=int, default=0, help="Omit for a read-only preflight")
    args = cli.parse_args()
    extend(args.features, args.minutes)
