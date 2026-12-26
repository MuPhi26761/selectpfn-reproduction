"""Independent spectral calculation of the exact Table 7 reference.

Choose task IDs by (p, n, ID) only. Neither observations nor classifier output
enter that choice. Verify selection, integrated evidence and all test densities.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from selectpfn.prior import Prior, task_at


def spectral(x, y, n):
    """Integrate over subsets and 27 hyperparameters without Cholesky or library GP code."""
    p = x.shape[1]
    test_size = len(x) - n
    by_var = (x.T[:, :, None] - x.T[:, None, :n]) ** 2
    idx = np.arange(p)
    # The beta-binomial prior implies P(|S|=s)=2(p+1-s)/[(p+1)(p+2)].
    # Enumerate unordered subsets by size and share that mass uniformly.
    param = list(itertools.product([0.5, 1.0, 2.0], [0.05, 0.2, 0.5]))
    signal, noise = np.asarray(param).T[:, :, None]
    evidence = []
    features = []
    log_two_pi = math.log(2 * math.pi)
    for s in range(p + 1):
        mass = 2 * (p + 1 - s) / ((p + 1) * (p + 2))
        shift = math.log(mass / math.comb(p, s) / 27)
        for subset in itertools.combinations(idx, s):
            d2 = by_var[list(subset)].sum(0)
            scores = []
            for length in (0.5, 1.0, 2.0):
                K = np.exp(-d2 / (2 * length * length))
                eig, basis = np.linalg.eigh(K[:n])
                transformed_y = y[:n] @ basis
                proj = K[n:] @ basis
                # One eigendecomposition handles all nine variance settings.
                den = signal * eig + noise
                ll = -0.5 * (n * log_two_pi + (np.log(den) + transformed_y**2 / den).sum(1))
                pred = (signal * transformed_y / den) @ proj.T
                var = signal + noise - (signal**2 / den) @ (proj**2).T
                if var.min() <= 0 or den.min() <= 0:
                    raise ArithmeticError("Invalid spectral variance")
                density = -0.5 * (log_two_pi + np.log(var) + (y[n:] - pred) ** 2 / var)
                assert density.shape == (9, test_size)
                scores.append(np.c_[ll, ll[:, None] + density])
            evidence.append(logsumexp(np.vstack(scores), axis=0) + shift)
            features.append(np.isin(idx, subset))
    a = np.array(evidence)
    joint = logsumexp(a, axis=0)
    post = np.exp(a[:, 0] - joint[0])
    assert abs(post.sum() - 1) < 1e-10
    return dict(pip=post @ np.array(features), log_evidence=joint[0], log_pred=joint[1:] - joint[0])


def validate(i, row):
    t = task_at(i, prior=Prior("gp"), study="exact")
    n, p = t.n, t.x.shape[1]
    assert (row["n"], row["p"], row["active"]) == (n, p, np.flatnonzero(t.mask).tolist())
    out = spectral(t.x, t.info["y_raw"], n)
    residual = {k: float(np.max(np.abs(v - row[k]))) for k, v in out.items()}
    if not np.array_equal(out["pip"] > 0.5, np.asarray(row["pip"]) > 0.5) or max(residual.values()) > 1e-6:
        raise ArithmeticError(f"Spectral mismatch on task {i} {residual}")
    return dict(i=i, n=n, p=p, components=(2**p) * 27, queries=len(row["log_pred"]), errors=residual)


def compare(records, out):
    with records.open() as f:
        rows = {int(r["key"]): r for r in map(json.loads, f)}
    # First qualifying task for each dimension and three longer contexts.
    if len(rows) < 200:
        raise ValueError("Need the first 200 GP results")
    cases = []
    for p in range(6, 13):
        cases.append(min(i for i, r in rows.items() if r["p"] == p and r["n"] < 80))
        if p <= 8:
            cases.append(min(i for i, r in rows.items() if r["p"] == p and r["n"] >= 200))
    checks = []
    start = time.monotonic()
    for i in cases:
        row = validate(i, rows[i])
        checks.append(row)
        print(i, row["p"], row["n"], row["errors"], flush=True)
    stats = dict(
        tests=len(checks),
        variables=sum(r["p"] for r in checks),
        components=sum(r["components"] for r in checks),
        queries=sum(r["queries"] for r in checks),
        max_abs={k: max(r["errors"][k] for r in checks) for k in checks[0]["errors"]},
        same_mpm=True,
        seconds=time.monotonic() - start,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(dict(summary=stats, cases=checks), indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("results/numerics/gp.jsonl"))
    p.add_argument("--out", type=Path, default=Path("output/verification/gp_spectral.json"))
    args = p.parse_args()
    compare(args.records, args.out)
