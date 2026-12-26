"""Stratified paired uncertainty for the independent Appendix B.5 replication."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit

from selectpfn.bench import parts
from selectpfn.data import seed
from selectpfn.numerics import TOY_K2, TOY_N, TOY_SD, toy_results
from selectpfn.report import dump, write_csv


def solve_likelihood(values, totals, index):
    """Vectorized grouped-binomial fits, with the same score equations as weighted_t50."""
    x = np.log(index)
    center = x.mean()
    x = x - center
    a = np.zeros(values.shape[:-1])
    b = np.zeros_like(a)
    for _ in range(75):
        p = expit(a[..., None] + b[..., None] * x)
        v = p * (1.0 - p) * totals
        r = values - p * totals
        g0, g1 = r.sum(-1), r @ x
        h00, h01, h11 = v.sum(-1), v @ x, v @ (x * x)
        det = h00 * h11 - h01**2
        if not (det > 1.0e-10).all():
            raise ArithmeticError("Separated bootstrap cell")
        u = (h11 * g0 - h01 * g1) / det
        w = (h00 * g1 - h01 * g0) / det
        a += u
        b += w
        if np.max(abs(u) + abs(w)) < 1e-10:
            break
    else:
        raise ArithmeticError("Logistic score did not converge")
    if np.min(b) <= 0:
        raise ArithmeticError("Nonpositive slope")
    return np.exp(center - a / b)


def refit(ts, L):
    h = np.column_stack([np.sqrt(L), np.ones(len(L))])
    line = np.column_stack([L, np.ones(len(L))])

    def residuals(data, X):
        y = data @ np.linalg.pinv(X).T @ X.T
        return np.mean((y - data) ** 2, axis=-1) ** 0.5

    return residuals(ts - 2.0 * L, h), residuals(ts, line)


def main(draws=2000):
    src = Path("results/numerics/toy.jsonl")
    rows = list(parts(src))
    z = toy_results(rows)
    assert len(rows) == len({r["key"] for r in rows}) == 2100
    cells = [(n, sigma) for n in TOY_N for sigma in TOY_SD]
    x = np.array([n * TOY_K2 / sigma**2 for n, sigma in cells])
    hits = np.empty((len(cells), 60, 7))
    odds = np.empty((len(cells), 60))
    for j, key in enumerate(cells):
        group = sorted([r for r in rows if (r["n"], r["sigma"]) == key], key=lambda r: r["rep"])
        assert [r["rep"] for r in group] == list(range(60))
        hits[j] = np.array([r["pip"] for r in group]) > 0.5
        odds[j] = [r["log_spurious_ratio"] < np.log(0.5) for r in group]
    point = solve_likelihood(hits.sum(1).T, 60, x)
    assert np.allclose(point, z["threshold"], rtol=1.0e-10, atol=1.0e-10)
    r = np.random.default_rng(seed("toy-stratified-bootstrap"))
    count = np.empty((draws, 7, len(cells)))
    fraction = np.zeros(draws)
    for c in range(len(cells)):
        w = r.multinomial(60, np.full(60, 1 / 60), size=draws)
        count[:, :, c] = w @ hits[c]
        fraction += w @ odds[c] / len(rows)
    boot = solve_likelihood(count, 60, x)
    L = np.asarray(z["L"])
    a, b = refit(boot, L)

    def interval(vals):
        lo, hi = np.quantile(vals, [0.025, 0.975])
        return dict(lower=float(lo), upper=float(hi), se=float(np.std(vals, ddof=1)))

    desc = []
    for i, ell in enumerate(L):
        desc.append(dict(weight=z["omega"][i], L=ell, t50=float(point[i]), **interval(boot[:, i])))
    d = dict(
        method="2,000 stratified bootstrap replicates sharing resampled datasets across all prior weights",
        simulations=len(rows),
        conditions=len(cells),
        draws=draws,
        threshold=desc,
        rmse_curve=dict(estimate=z["heuristic_rmse"], **interval(a)),
        rmse_line=dict(estimate=z["straight_rmse"], **interval(b)),
        rmse_difference=dict(estimate=z["heuristic_rmse"] - z["straight_rmse"], **interval(a - b)),
        spurious=dict(estimate=float(odds.mean()), **interval(fraction)),
        threshold_covariance=np.cov(boot, rowvar=False).tolist(),
        monotone_bootstrap_fraction=float(np.mean((np.diff(boot, axis=1) > 0).all(1))),
        above_asymptote_fraction=float(np.mean((boot > 2 * L).all(1))),
        initial_ratio=dict(estimate=z["ratio"][0], **interval(boot[:, 0] / L[0])),
        final_ratio=dict(estimate=z["ratio"][-1], **interval(boot[:, -1] / L[-1])),
    )
    dest = Path("results/sensitivity")
    dest.mkdir(exist_ok=True, parents=True)
    dump(dest / "toy_bootstrap.json", d)
    write_csv(dest / "toy_bootstrap.csv", desc)
    print("Paired RMSE difference", d["rmse_difference"])
    print("Log-odds fraction", d["spurious"])
    print("Intervals", [(round(u["lower"], 2), round(u["upper"], 2)) for u in desc])


if __name__ == "__main__":
    main()
