"""Conditional check of the Table 3 BART false discovery interval.

Keep the primary 2,000 resamples unchanged. Reconstruct the population
bootstrap law by polynomial multiplication. Sample only four order statistics
to quantify finite-resample variation without ever searching bootstrap seeds.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from selectpfn.data import seed


def sum_law(mass, n):
    """Integer support starting at zero. Compose independent sums in O(log n) products."""
    p = np.asarray(mass, dtype=np.float64)
    if n < 1 or p.ndim != 1 or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid discrete law")
    out = np.ones(1)
    while n:
        if n & 1:
            out = np.convolve(out, p)
        n //= 2
        if n:
            p = np.convolve(p, p)
    return out / out.sum()


def order_pair(cdf, rng, count):
    """Integer numerators for the linear 2.5/97.5 percentiles, denominator 40.

    For 2,000 samples NumPy's linear interpolation uses zero-indexed ranks
    49.975 and 1949.025. The CDF transform preserves ties.
    """
    spacings = rng.dirichlet([50, 1, 1899, 1, 50], size=count)
    u = np.cumsum(spacings[:, :4], axis=1)
    x = np.searchsorted(cdf, u)
    return np.column_stack((x[:, 0] + 39 * x[:, 1], 39 * x[:, 2] + x[:, 3]))


def prints(x, denominator, half_up=False):
    """Round rational data to thousandths with no floating-point boundary errors."""
    q, r = np.divmod(x * 1000, denominator)
    tie = 2 * r == denominator
    inc = (2 * r > denominator) | (tie & (half_up | (q % 2 == 1)))
    return q + inc, tie


def run(root, report, out, trials):
    path = root / "low/bart.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    n = len(rows)
    if n != 2400 or len({r["key"] for r in rows}) != n:
        raise ValueError("Expected a complete 2,400-case panel")
    if any(r["p"] != 20 or sorted(r["indices"]) != list(range(20)) for r in rows):
        raise ValueError("Constant all-variable selection is required")
    counts = np.asarray([20 - len(r["active"]) for r in rows])
    assert np.allclose(counts / 20, [r["fdp"] for r in rows], rtol=0, atol=1e-14)
    offset = int(counts.min())
    mass = np.bincount(counts - offset) / n
    law = sum_law(mass, n)
    support = (np.arange(law.size) + n * offset) / (20 * n)
    mean = float(law @ support)
    sd = float(np.sqrt(law @ (support - mean) ** 2))
    assert abs(mean - counts.mean() / 20) < 1e-13
    assert abs(sd - counts.std() / 20 / np.sqrt(n)) < 1e-13
    cdf = np.minimum(1, np.cumsum(law))
    cdf[-1] = 1.0
    population = support[np.searchsorted(cdf, [0.025, 0.975])]
    with (report / "comparison.csv").open(newline="") as src:
        entries = {
            r["statistic"]: r
            for r in csv.DictReader(src)
            if (r["table"], r["row"], r["metric"]) == ("3", "bart", "fdp")
        }
    endpoints = [entries[s] for s in ("lo", "hi")]
    assert all(r["coverage"] == "complete" for r in endpoints)
    labels = {
        "published": [r["published"] for r in endpoints],
        "observed": [r["display"] for r in endpoints],
    }
    targets = {k: np.rint(np.asarray(v, float) * 1000).astype(int) for k, v in labels.items()}
    rng = np.random.default_rng(seed("bart-conditional-bootstrap", "low", 2000))
    simulated = np.concatenate(
        [order_pair(cdf, rng, min(32768, trials - i)) for i in range(0, trials, 32768)]
    )
    numerators = simulated + 40 * n * offset
    denominator = 40 * 20 * n
    checks = {}
    for tie_rule in ("even", "up"):
        values, tie = prints(numerators, denominator, half_up=tie_rule == "up")
        checks[tie_rule] = {
            k: float(np.mean(np.all(values == target, axis=1))) for k, target in targets.items()
        }
    result = dict(
        cases=n,
        selected=20,
        false_counts={str(int(k)): int((counts == k).sum()) for k in sorted(set(counts))},
        mean=mean,
        bootstrap_se=sd,
        limiting_percentiles=population.tolist(),
        original_resamples=2000,
        primary_estimates=[float(r["measured"]) for r in endpoints],
        printed=labels,
        simulated_intervals=trials,
        finite_pair_probability=checks,
        max_mc_standard_error=0.5 / np.sqrt(trials),
        probability_of_midpoint_per_endpoint=tie.mean(0).tolist(),
        marginal_central_95=np.quantile(numerators / denominator, [0.025, 0.975], axis=0).T.tolist(),
        interpretation="Independent finite-resampling variation conditional on this observed all-variable panel. The author's resampling seed, tie handling and historical selections are unknown.",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--report", type=Path, default=Path("output/report"))
    p.add_argument("--out", type=Path, default=Path("output/verification/bart_bootstrap.json"))
    p.add_argument("--trials", type=int, default=524288)
    args = p.parse_args()
    print(json.dumps(run(args.root, args.report, args.out, args.trials), indent=2))
