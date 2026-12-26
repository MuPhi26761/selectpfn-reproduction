"""Sensitivity of the support-size law to the scope of redrawing an empty mask.

Every protocol precedes the weak-effect screen, which can only remove variables.
No variant is chosen according to its agreement with the manuscript.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import betaln

from scripts.meta_law import prior_null, rounded_log_uniform
from selectpfn.bench import parts
from selectpfn.data import seed
from selectpfn.report import dump, write_csv


def cap_distribution(p, a, b):
    """Beta-binomial integrated over w, capped at 40 as in the generator."""
    a, b = np.broadcast_arrays(np.atleast_1d(a), np.atleast_1d(b))
    if p < 1 or np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Invalid beta-binomial distribution")
    u = np.zeros((*a.shape, 41))
    u[..., 0] = np.exp(betaln(a, b + p) - betaln(a, b))
    for k in range(min(39, p)):
        u[..., k + 1] = u[..., k] * ((p - k) / (k + 1)) * (a + k) / (b + p - k - 1)
    if p >= 40:
        u[..., 40] = np.maximum(0, 1 - u[..., :40].sum(-1))
    if np.max(abs(u.sum(-1) - 1)) > 1.0e-10:
        raise ArithmeticError("Invalid total mass")
    return u


def adjusted(mass, rule):
    """Conditionally draw a fresh w, either retaining or redrawing its hyperparameters."""
    t = mass[..., 0]
    if rule == "positive":
        e = 0.1 * t
    elif rule == "repeat":
        e = 0.1 * t / (1 - 0.9 * t)
    elif rule == "once":
        e = t * (0.1 + 0.9 * t)
    else:
        raise ValueError(rule)
    result = mass * ((1 - e) / (1 - t))[..., None]
    result[..., 0] = e
    if np.max(abs(result.sum(-1) - 1)) > 1e-10:
        raise ArithmeticError("Invalid redraw law")
    return result


def crosscheck():
    """Compare the recurrence and upper tail with an independent library on the actual range."""
    from scipy.stats import betabinom

    largest = 0.0
    for p in (5, 10, 39, 40, 41, 50, 189, 300, 500):
        for expected in (1.0, min(p / 3, 20.0)):
            for nu in (2.0, 8.0, 50.0):
                a = expected / p * nu
                b = nu - a
                prob = betabinom.pmf(np.arange(p + 1), p, a, b)
                expected_law = np.bincount(np.minimum(np.arange(p + 1), 40), weights=prob, minlength=41)
                measured = cap_distribution(p, a, b)[0]
                largest = max(largest, float(np.max(np.abs(measured - expected_law))))
    if largest > 1.0e-10:
        raise ArithmeticError("Beta-binomial check failed")
    return largest


def analytic(order):
    """Integrate over LU sparsity hyperparameters at each integer p."""
    dims, weight = rounded_log_uniform(5, 500)
    t, w = np.polynomial.legendre.leggauss(order)
    z = (1 + t) / 2
    nu = np.exp(np.log(2) + z * np.log(25))
    ww = np.outer(w, w).ravel() / 4
    laws = {}
    for d, pr in zip(dims, weight, strict=True):
        expected = np.exp(z * np.log(min(20, d / 3))) / d
        a = expected[:, None] * nu
        b = (1 - expected[:, None]) * nu
        mass = cap_distribution(d, a, b).reshape(-1, 41)
        prior = ww @ mass
        weighted = {"before_redraw": prior}
        for rule in ("positive", "repeat", "once"):
            weighted[rule + "_new_w"] = ww @ adjusted(mass, rule)
            weighted[rule + "_new_hyperparameters"] = adjusted(prior, rule)
        for label, law in weighted.items():
            laws.setdefault(label, np.zeros((2, 41)))
            laws[label][0] += pr * law
            laws[label][1] += pr * d * law
    return laws


def conditional_sizes(rng, p, w):
    """One mask. For rejected empty masks use the first-success law at the same w."""
    counts = rng.binomial(p, w)
    idx = np.flatnonzero((counts == 0) & (rng.random(len(p)) < 0.9))
    width = p[idx]
    prob = w[idx]
    # At w below 1e-14 the conditional distribution is a singleton to
    # machine precision for these tasks. The first-success position is immaterial.
    j = np.zeros(len(width), dtype=np.int64)
    keep = prob >= 1.0e-14
    u = rng.random(keep.sum())
    tiny = np.minimum(prob[keep], np.nextafter(1.0, 0.0))
    logq = np.log1p(-tiny)
    j[keep] = np.minimum(
        width[keep] - 1, np.floor(np.log1p(u * np.expm1(width[keep] * logq)) / logq)
    ).astype(int)
    counts[idx] = 1 + rng.binomial(width - 1 - j, prob)
    return np.minimum(counts, 40)


def empirical(p, k):
    n = len(p)
    return np.stack((np.bincount(k, minlength=41) / n, np.bincount(k, weights=p, minlength=41) / n))


def simulate(repetitions):
    """Use a separate, fixed stream of dimensions and beta draws."""
    rng = np.random.default_rng(seed("independent-mask-counts", 0))
    total = np.zeros((2, 41))
    for start in range(0, repetitions, 65536):
        n = min(65536, repetitions - start)
        p = np.rint(np.exp(rng.uniform(np.log(5), np.log(500), n))).astype(int)
        f = np.exp(rng.uniform(0, np.log(np.minimum(20, p / 3)))) / p
        nu = np.exp(rng.uniform(np.log(2), np.log(50), n))
        w = rng.beta(f * nu, (1 - f) * nu)
        counts = conditional_sizes(rng, p, w)
        total += empirical(p, counts) * n
    return total / repetitions


def summary(label, data):
    k = np.arange(41)
    tasks, pairs = data
    p = pairs / pairs.sum()
    return dict(
        rule=label,
        task_empty=float(tasks[0]),
        pair_empty=float(p[0]),
        pair_1_3=float(p[1:4].sum()),
        pair_4_10=float(p[4:11].sum()),
        pair_11_40=float(p[11:].sum()),
        pair_le_3=float(p[:4].sum()),
        pair_le_10=float(p[:11].sum()),
        mean_support=float(tasks @ k),
        active_fraction=float(tasks @ k / pairs.sum()),
    )


def actual(path):
    records = list(parts(path))
    if len(records) != 10000 or len({r["key"] for r in records}) != 10000:
        raise ValueError("Incomplete meta calibration grid")
    p = np.asarray([r["p"] for r in records])
    k = np.asarray([len(r["active"]) for r in records])
    frozen = np.asarray([r["frozen"] for r in records])
    if not (np.all(frozen >= 0) and np.all(k + frozen <= np.minimum(p, 40))):
        raise ValueError("Inconsistent frozen labels")
    deltas = {}
    for cutoff in (0, 3, 10):
        flip = (k <= cutoff) & (k + frozen > cutoff)
        deltas[str(cutoff)] = dict(tasks=int(flip.sum()), pairs=int(p[flip].sum()))
    return (
        {"observed_before": empirical(p, k + frozen), "observed_after": empirical(p, k)},
        dict(tasks_with_freezing=int((frozen > 0).sum()), frozen=int(frozen.sum()), crossed=deltas),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/numerics/meta.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    parser.add_argument("--repetitions", type=int, default=2**20)
    a = parser.parse_args()
    base = prior_null(32)
    alternative_check = crosscheck()
    laws = analytic(32)
    check = analytic(16)
    gap = max(np.max(abs(laws[k] - check[k])) for k in laws)
    obs, extra = actual(a.input)
    raw = simulate(a.repetitions)
    result = [summary(k, v) for k, v in {**laws, "positive_same_w": raw, **obs}.items()]
    with Path("reference/targets.csv").open(newline="") as src:
        tags = {
            r["row"]: int(r["published"])
            for r in csv.DictReader(src)
            if r["table"] == "17" and r["row"].startswith("|S|") and r["metric"] == "pairs"
        }
    limits = np.asarray([tags[k] for k in ("|S|=0", "|S|=1-3", "|S|=4-10", "|S|>=10")])
    reference = limits / limits.sum()
    for rec in result:
        print(
            rec["rule"],
            *[
                round(rec[k], 6)
                for k in ("pair_empty", "pair_1_3", "pair_4_10", "pair_11_40", "active_fraction")
            ],
        )
    print("Published share", reference, "Screen", extra)
    a.out.mkdir(exist_ok=True, parents=True)
    write_csv(a.out / "redraw_law.csv", result)
    dump(
        a.out / "redraw_law.json",
        dict(
            published_counts=limits.tolist(),
            published_shares=reference.tolist(),
            conditional_trials=a.repetitions,
            analytic_order=32,
            order_16_to_32_max_change=float(gap),
            betabinom_max_gap=alternative_check,
            fixed_odds_expected_pair_empty=base["post_redraw_pair_null"],
            observed_filter=extra,
        ),
    )
    if abs(summary("fixed", raw)["pair_empty"] - base["post_redraw_pair_null"]) > 0.003:
        raise ValueError("Null fraction failed Monte Carlo control")


if __name__ == "__main__":
    main()
