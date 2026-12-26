"""Sensitivity of the oracle least-squares baseline to design D's undisclosed weights.

The original fixed draw (seed 0) stays in the primary experiment. Each other
network is drawn once and reused over the full design-D grid with identical
covariates, active supports, standardized noise, and train/test splits.
"""

import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .bench import parts, recover
from .data import _d_weights, dataset, grid, signal
from .power import paused


def stack_weights(count):
    nets = [_d_weights(i) for i in range(count)]
    return [
        (np.stack([net[j][0] for net in nets]), np.stack([net[j][1] for net in nets])[:, None, :])
        for j in range(3)
    ]


def single(case, weights):
    obs = dataset(case)
    x = np.vstack((obs.X[:, obs.active], obs.test[:, obs.active]))
    n = case.n
    Y = np.r_[obs.y, obs.ytest]
    noise = (Y - signal("D", x)) / obs.sigma
    a = x
    for w, b in weights[:2]:
        a = a @ w + b
        np.tanh(a, out=a)
    w, b = weights[2]
    f = (a @ w + b)[:, :, 0].T
    y = f * np.sqrt(case.snr) / f[:n].std(0) + noise[:, None]
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.pinv(X[:n]) @ y[:n]
    ratio = np.mean((X[n:] @ beta - y[n:]) ** 2, axis=0) ** 0.5
    return dict(
        key=case.key,
        n=n,
        rep=case.rep,
        snr=case.snr,
        p=case.p,
        rho=case.rho,
        ratios=ratio.tolist(),
        fingerprint=obs.fingerprint(),
    )


def study(count=65, root="results", reps=30, limit=None):
    if count < 2:
        raise ValueError("At least two fixed networks are required")
    root = Path(root)
    folder = root / "sensitivity"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"design_D_{count}.jsonl"
    recover(file)
    done = {r["key"] for r in parts(file)}
    panel = [c for c in grid("support", reps) if c.design == "D"][:limit]
    todo = [c for c in panel if c.key not in done]
    weights = stack_weights(count)
    start = monotonic()
    with file.open("a", buffering=1) as out:
        for i, c in enumerate(todo, 1):
            row = single(c, weights)
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 100 == 0 or i in (1, len(todo)):
                print(f"{i}/{len(todo)}, {monotonic() - start:.1f}s", flush=True)
            if paused(folder) or paused(root):
                raise SystemExit(75)
    records = list(parts(file))
    ols = {r["key"]: r for r in parts(root / "support" / "ols.jsonl") if r["design"] == "D"}
    check = []
    for r in records:
        if r["key"] in ols:
            ref = ols[r["key"]]
            assert r["fingerprint"] == ref["fingerprint"]
            check.append(abs(r["ratios"][0] - ref["ratio_noise"]))
    if check and max(check) > 1e-8:
        raise ArithmeticError("Primary OLS verification failed")
    metrics = dict(
        networks=count,
        cases=len(records),
        verification_count=len(check),
        max_ols_difference=max(check, default=None),
        sensitivity={},
    )
    with file.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["n", "fixed_seed", "cases", "geometric_mean_rmse_over_noise"])
        for n in (100, 300, 800):
            z = np.array([r["ratios"] for r in records if r["n"] == n])
            if not len(z):
                continue
            ratios = np.exp(np.log(z).mean(0))
            writer.writerows((n, i, len(z), float(v)) for i, v in enumerate(ratios))
            limits = np.quantile(ratios[1:], [0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0]).tolist()
            metrics["sensitivity"][str(n)] = dict(
                n=len(z),
                fixed=float(ratios[0]),
                **dict(zip(("min", "p025", "p25", "median", "p75", "p975", "max"), limits)),
            )
    file.with_suffix(".json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(metrics)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=65)
    p.add_argument("--root", default="results")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--limit", type=int)
    study(**vars(p.parse_args()))
