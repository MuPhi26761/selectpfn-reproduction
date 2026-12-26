"""Hold inputs, initialization and optimizer fixed while inspecting ML-II convergence.

This is a numerical diagnostic for one paired main-grid replicate. Snapshot
the iterations of a longer L-BFGS-B run, then verify the 80-iteration estimate
against the existing baseline before reporting any differences.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import auc, precision_recall_curve

from selectpfn import baselines
from selectpfn.bench import parts, recover
from selectpfn.data import dataset, grid, standardize
from selectpfn.power import paused
from selectpfn.report import write_csv
from selectpfn.scoring import score
from selectpfn.statistics import bootstrap

STEPS = (10, 20, 40, 80, 160)
EXTENDED = (*STEPS, 320, 640, 1280)


def trace(data, ref, steps=STEPS):
    if data.fingerprint() != ref["fingerprint"] or data.case.key != ref["key"]:
        raise ValueError("A different dataset was supplied")
    x = standardize(np.vstack((data.X, data.test)), data.case.n)[: data.case.n]
    y = standardize(data.y)
    path = []
    observed = {}

    def wrapper(fun, x0, **kwargs):
        def collect(intermediate_result):
            theta = intermediate_result.x.copy()
            path.append((theta, float(intermediate_result.fun)))

        return minimize(fun, x0, callback=collect, **kwargs)

    with patch.object(baselines, "minimize", wrapper):
        length = baselines.gp_ard(x, y, maxiter=max(steps), diagnostics=observed)[0]
    if not path:
        raise ArithmeticError("No L-BFGS-B updates")
    if len(path) != observed["iterations"] or not np.allclose(
        length, np.exp(path[-1][0][:-2]), rtol=0, atol=0
    ):
        raise ArithmeticError("Recorded final point does not match the solver")
    at = {}
    for k in steps:
        theta, nll = path[min(len(path), k) - 1]
        z = 1.0 / np.exp(theta[:-2])
        scores = score(data, z)
        if k == 80 and max(abs(ref[key] - scores[key]) for key in ("auprc", "auroc")) > 1.0e-12:
            raise ValueError(f"80-step scores differ for {data.case.key}")
        prec, rec, _ = precision_recall_curve(data.truth, z)
        at[str(k)] = dict(
            nll=nll,
            steps=min(len(path), k),
            converged=bool(len(path) <= k and observed["converged"]),
            auprc=scores["auprc"],
            auroc=scores["auroc"],
            trapezoid=float(auc(rec, prec)),
            tied=int(len(z) - len(np.unique(z))),
            boundary=int(np.count_nonzero(theta[:-2] >= np.log(1.0e3) - 1.0e-9)),
            variance=float(np.exp(theta[-1])),
        )
    return dict(key=data.case.key, p=x.shape[1], n=x.shape[0], fingerprint=data.fingerprint(), path=at)


def summarize(rows, dest, steps=STEPS):
    estimates = []
    for p in (0, 50, 200, 500):
        subset = [r["path"] for r in rows if not p or r["p"] == p]
        if not subset:
            continue
        for k in steps:
            for field in (
                "auprc",
                "auroc",
                "trapezoid",
                "nll",
                "steps",
                "converged",
                "tied",
                "boundary",
                "variance",
            ):
                vals = np.array([v[str(k)][field] for v in subset], float)
                base = np.array([v["80"][field] for v in subset], float)
                paired = bootstrap(vals - base, ("gp-ard-iterations", p, k, field))
                estimates.append(
                    dict(
                        p=p or "all",
                        cap=k,
                        metric=field,
                        cases=len(vals),
                        mean=float(vals.mean()),
                        change=paired["estimate"],
                        lo=paired.get("lo"),
                        hi=paired.get("hi"),
                    )
                )
    write_csv(dest, estimates)
    for r in estimates:
        if r["p"] == "all" and r["metric"] in ("auprc", "converged", "nll"):
            print(r["cap"], r["metric"], *(round(r[k], 6) for k in ("mean", "change")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--long", action="store_true", help="Continue to 1280 iterations and verify against the first panel"
    )
    parser.add_argument("--panel", type=Path, default=Path("results/sensitivity/ard_path.jsonl"))
    parser.add_argument("--limit", type=int, default=144)
    a = parser.parse_args()
    steps = EXTENDED if a.long else STEPS
    if not 1 <= a.limit <= 144:
        parser.error("Choose between 1 and 144 settings.")
    if not a.out:
        a.out = a.panel.with_name("ard_extended.jsonl") if a.long else a.panel
    if a.long and a.out.resolve() == a.panel.resolve():
        parser.error("Use a new path for the extended run.")
    paired = {r["key"]: r for r in parts(a.panel)} if a.long else {}

    def validate(r):
        if set(r["path"]) != {str(k) for k in steps}:
            raise ValueError("A different iteration schedule was saved")
        if a.long:
            other = paired[r["key"]]
            if other["fingerprint"] != r["fingerprint"]:
                raise ValueError("Mismatched dataset")
            for k, baseline in other["path"].items():
                for name, value in baseline.items():
                    # SciPy's iteration-cap status can differ precisely at 160.
                    if name != "converged" and abs(value - r["path"][k][name]) > 1e-10:
                        raise ValueError(f"{name} changed at {k} on {r['key']}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    recover(a.out)
    ref = {r["key"]: r for r in parts(a.root / "main/gpard.jsonl")}
    rows = list(parts(a.out))
    for r in rows:
        validate(r)
    cases = list(grid("main", 1))[: a.limit]
    if [r["key"] for r in rows] != [c.key for c in cases[: len(rows)]]:
        raise ValueError("Unexpected case order")
    start = time.monotonic()
    with a.out.open("a", buffering=1) as f:
        for i, c in enumerate(cases[len(rows) :], 1):
            if paused(a.out.parent) or paused(a.root):
                raise SystemExit(75)
            row = trace(dataset(c, m=0), ref[c.key], steps)
            validate(row)
            rows.append(row)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
            if i == 1 or i % 12 == 0 or len(rows) == len(cases):
                dt = time.monotonic() - start
                print(
                    f"{len(rows)}/{len(cases)} validated in {dt:.1f}s, {(len(cases) - len(rows)) * dt / i / 60:.1f}min left",
                    flush=True,
                )
    summarize(rows, a.out.with_suffix(".csv"), steps)


if __name__ == "__main__":
    main()
