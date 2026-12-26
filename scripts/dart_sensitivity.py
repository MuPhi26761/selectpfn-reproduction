"""Vary only DART ensemble size on the fixed 2,000 GP test tasks.

The primary 200-tree fit remains as recorded regardless of this sensitivity
analysis. Half- and quarter-size fits use identical task-level seeds, burn-in,
posterior sample counts and query rows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.gp_controls import one, read_tasks
from selectpfn.bench import parts, recover
from selectpfn.data import seed
from selectpfn.power import paused
from selectpfn.prior import Prior, task_at
from selectpfn.report import write_csv
from selectpfn.rmodels import worker
from selectpfn.statistics import bootstrap

TREES = (50, 100)
FIELDS = ("agreement", "unambiguous", "mae", "nll_gap", "regret", "selected", "spurious", "missed")


def trial(i, reference):
    t = task_at(i, prior=Prior("gp"), study="exact")
    n = t.n
    x = t.x
    y = t.info["y_raw"]
    if (
        n != reference["n"]
        or reference["p"] != x.shape[1]
        or reference["active"] != np.flatnonzero(t.mask).tolist()
    ):
        raise ValueError(f"Different task {i}")
    s = seed("gp-dart", i)
    result = {}
    for trees in TREES:
        seconds, _, chosen, q, _, lp = worker().fit("dart", x[:n], y[:n], x[n:], y[n:], s, trees=trees)
        result[str(trees)] = dict(
            mask=chosen.tolist(), pip=q.tolist(), log_pred=lp.tolist(), seconds=float(seconds)
        )
    return dict(key=str(i), rep=i, seed=str(s), draws=1000, burn=100, results=result)


def summarize(path, reference, original):
    seen = set()
    aligned = []
    for r in parts(path):
        i = int(r["key"])
        if (
            i in seen
            or int(r["seed"]) != seed("gp-dart", i)
            or r["rep"] != i
            or set(r["results"]) != {str(t) for t in TREES}
            or (r["draws"], r["burn"]) != (1000, 100)
        ):
            raise ValueError(f"Inconsistent DART fit at {i}")
        seen.add(i)
        aligned.append(
            {
                200: one(reference[i], original[i]),
                **{t: one(reference[i], r["results"][str(t)]) for t in TREES},
            }
        )
    if not aligned:
        raise ValueError("No paired results")
    rows = []
    for trees in (*TREES, 200):
        for field in FIELDS:
            use = [r for r in aligned if field in r[200]]
            if not use:
                continue
            delta = [r[trees][field] - r[200][field] for r in use]
            effect = bootstrap(delta, ("tree_count", field))
            rows.append(
                dict(
                    trees=trees,
                    metric=field,
                    n=len(use),
                    average=float(np.mean([r[trees][field] for r in use])),
                    change=effect["estimate"],
                    lo=effect.get("lo"),
                    hi=effect.get("hi"),
                )
            )
    write_csv(path.with_suffix(".csv"), rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit <= 2000:
        p.error("Expected one to 2,000 tasks")
    ref = read_tasks(args.root / "numerics" / "gp.jsonl", 2000)
    primary = read_tasks(args.root / "numerics" / "dart.jsonl", 2000)
    output = args.root / "sensitivity" / "gp_dart_sizes.jsonl"
    output.parent.mkdir(exist_ok=True, parents=True)
    if not args.summary_only:
        recover(output)
        done = {int(row["key"]) for row in parts(output)}
        todo = [i for i in range(args.limit) if i not in done]
        start = time.monotonic()
        with output.open("a", buffering=1) as f:
            for j, i in enumerate(todo, 1):
                if paused(output.parent) or paused(args.root):
                    raise SystemExit(75)
                f.write(json.dumps(trial(i, ref[i]), separators=(",", ":"), allow_nan=False) + "\n")
                if j == 1 or j % 50 == 0 or j == len(todo):
                    dt = time.monotonic() - start
                    print(
                        f"{j}/{len(todo)} tasks in {dt:.1f}s, ETA {(len(todo) - j) * dt / j / 60:.1f}min",
                        flush=True,
                    )
    for r in summarize(output, ref, primary):
        if r["metric"] in ("agreement", "nll_gap", "mae"):
            print(r["trees"], r["metric"], r["n"], round(r["average"], 5), flush=True)
