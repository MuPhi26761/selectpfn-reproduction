"""Sensitivity to the treatment of empty supports in Table 14.

This checks generator conventions at the initial label draw. It never changes
the primary generator, training configuration or experimental outcomes.
"""

import csv
from pathlib import Path

import numpy as np

from selectpfn.data import seed


def distribution(p, a, b, u, w, r):
    # After an empty draw keep 10% of empty masks and resample the rest.
    def sample(k, nu):
        return r.beta(k, nu)

    def fresh(size):
        k = np.exp(r.uniform(0, np.log(np.minimum(20, size / 3)))) / size
        nu = np.exp(r.uniform(np.log(2), np.log(50), len(size)))
        return sample(k * nu, (1.0 - k) * nu)

    s = r.binomial(p, w)
    retry = (s == 0) & (u < 0.9)
    yield "unconditioned", s
    z = s.copy()
    z[retry] = 1
    yield "force_one", z
    z = s.copy()
    z[retry] = r.binomial(p[retry], w[retry])
    yield "single_retry_at_w", z
    # Draw conditional on nonemptiness at fixed w by locating the first success.
    n = p[retry]
    h = w[retry]
    j = np.floor(r.random(len(n)) * n).astype(int)
    ok = h >= 1.0e-14
    logq = np.log1p(-h[ok])
    j[ok] = np.floor(np.log1p(r.random(ok.sum()) * np.expm1(n[ok] * logq)) / logq).astype(int)
    j = np.clip(j, 0, n - 1)
    z = s.copy()
    z[retry] = 1 + r.binomial(n - 1 - j, h)
    yield "condition_on_w_primary", z
    z = s.copy()
    candidates = retry.copy()
    for _ in range(4):
        z[candidates] = r.binomial(p[candidates], sample(a[candidates], b[candidates]))
        candidates &= z == 0
    yield "beta_retry_up_to_four", z
    z = s.copy()
    candidates = retry.copy()
    for _ in range(4):
        z[candidates] = r.binomial(p[candidates], fresh(p[candidates]))
        candidates &= z == 0
    yield "hyperprior_retry_up_to_four", z
    z = s.copy()
    candidates = retry.copy()
    while candidates.any():
        z[candidates] = r.binomial(p[candidates], fresh(p[candidates]))
        candidates &= (z == 0) & (r.random(len(z)) < 0.9)
    yield "recursive_hyperprior", z
    z = s.copy()
    candidates = retry.copy()
    while candidates.any():
        z[candidates] = r.binomial(p[candidates], fresh(p[candidates]))
        candidates &= z == 0
    yield "condition_on_p", z


def experiment(n=200000, dest=Path("results/sensitivity")):
    dest.mkdir(exist_ok=True, parents=True)
    r = np.random.default_rng(seed("initial_support_sensitivity"))
    p = np.rint(np.exp(r.uniform(np.log(5), np.log(500), n))).astype(int)
    k = np.exp(r.uniform(0, np.log(np.minimum(20, p / 3)))) / p
    nu = np.exp(r.uniform(np.log(2), np.log(50), n))
    a, b = k * nu, (1.0 - k) * nu
    u = r.random(n)
    w = r.beta(a, b)
    result = []
    for name, s in distribution(p, a, b, u, w, r):
        row = {"initial_draw": name, "tasks": n, "pairs": int(p.sum())}
        for label, idx in {
            "null": s == 0,
            "one_to_three": (s > 0) & (s <= 3),
            "four_to_ten": (s >= 4) & (s <= 10),
            "more_than_ten": s > 10,
        }.items():
            estimate = np.average(idx, weights=p)
            row[label] = float(estimate)
            row[label + "_se"] = float(np.std(p * (idx - estimate), ddof=1) / p.mean() / np.sqrt(n))
        result.append(row)
    for row in result:
        print(
            row["initial_draw"],
            [round(row[k], 4) for k in ("null", "one_to_three", "four_to_ten", "more_than_ten")],
        )
    with (dest / "redraw.csv").open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(result[0]))
        out.writeheader()
        out.writerows(result)


if __name__ == "__main__":
    experiment()
