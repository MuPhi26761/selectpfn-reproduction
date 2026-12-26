"""Independent calibration generator checks, before looking at any predictor.

Estimate sampling variability at dataset level. The pair counts in Table 17
are denominators, and each of the 10,000 datasets contributes all p columns.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import betaln
from scipy.stats import norm

from selectpfn.report import dump, write_csv
from selectpfn.statistics import holm, strata


def rounded_log_uniform(lo, hi):
    x = np.arange(lo, hi + 1)
    prob = np.log(np.minimum(hi, x + 0.5) / np.maximum(lo, x - 0.5)) / np.log(hi / lo)
    if abs(prob.sum() - 1) > 1e-12:
        raise ArithmeticError("Dimension probabilities do not sum to one")
    return x, prob


def prior_null(order=32):
    """E[p 1_{S empty}]/E[p] before effect checking, via Gauss-Legendre on log-parameters."""
    p, pmf = rounded_log_uniform(5, 500)
    t, w = np.polynomial.legendre.leggauss(order)
    z = (1 + t) / 2
    nu = np.exp(np.log(2) + z * np.log(25))
    empty = np.empty(len(p))
    for j, d in enumerate(p):
        mean = np.exp(z * np.log(min(20, d / 3))) / d
        a = mean[:, None] * nu
        b = (1 - mean[:, None]) * nu
        # Integrate P(Binomial(d, Beta(a,b))=0) exactly over the Beta distribution.
        prob = np.exp(betaln(a, b + d) - betaln(a, b))
        empty[j] = w @ prob @ w / 4
    mu = float(pmf @ p)
    ratio = float(pmf @ (p * empty) / mu)
    # Dataset-level delta method for the ratio estimator with 10,000 tasks.
    q = 0.1 * ratio
    var = pmf @ (p**2 * (0.1 * empty * (1 - 2 * q) + q**2))
    return dict(
        order=order,
        expected_p=mu,
        sd_p=float(np.sqrt(pmf @ (p - mu) ** 2)),
        initial_pair_null=ratio,
        post_redraw_pair_null=q,
        post_redraw_task_null=float(0.1 * pmf @ empty),
        ratio_se_10000=float(np.sqrt(var / 10000) / mu),
    )


def known_shapes():
    p, pr = rounded_log_uniform(5, 500)
    n, nr = rounded_log_uniform(50, 1000)

    def below(t):
        # Under n=round(N*U), U in [.5,.9], the boundary at t is t-.5.
        return float(nr @ np.clip(((t - 0.5) / n - 0.5) / 0.4, 0, 1))

    out = {f"dependence={k}": 0.25 for k in ("ar1", "block", "factor", "indep")}
    for label, valid in [("5-20", p <= 20), ("21-100", (p > 20) & (p <= 100)), ("101-500", p > 100)]:
        out["p=" + label] = float(pr @ (p * valid) / (pr @ p))
    out.update({"n=<100": below(100), "n=100-299": below(300) - below(100), "n=>=300": 1 - below(300)})
    return out


def analyze(rows, ref):
    if len(rows) != 10000 or {int(r["key"]) for r in rows} != set(range(10000)):
        raise ValueError("Check requires the full calibration grid")
    p = np.asarray([r["p"] for r in rows])
    active = np.asarray([len(r["active"]) for r in rows])
    groups = [strata(r) for r in rows]
    if set(ref) != set().union(*groups):
        raise KeyError("Unexpected stratum labels")
    total = sum(v for k, v in ref.items() if k.startswith("p="))
    if not all(
        sum(v for k, v in ref.items() if k.startswith(prefix)) == total
        for prefix in ("n=", "SNR=", "family=", "dependence=", "|S|")
    ):
        raise ValueError("Inconsistent pair totals")
    shape = known_shapes()
    ans = []
    for k, target in ref.items():
        w = p * np.asarray([k in g for g in groups])
        val = w.sum() / p.sum()
        # Under a common law, both independent 10,000-task panels contribute
        # equally to the variance of their difference. Only one panel has raw
        # data. This is a descriptive common-law calculation, conditional on
        # the reconstruction's joins, shape law and label conventions.
        se = np.std(w - val * p, ddof=1) / p.mean() / np.sqrt(len(p))
        se_gap = se * np.sqrt(2)
        diff = val - target / total
        z = diff / se_gap
        ans.append(
            dict(
                stratum=k,
                reference_count=target,
                independent_count=int(w.sum()),
                reference_fraction=target / total,
                independent_fraction=val,
                analytic_shape_fraction=shape.get(k),
                gap=diff,
                dataset_se=se,
                gap_se=se_gap,
                gap_lower=diff - 1.959964 * se_gap,
                gap_upper=diff + 1.959964 * se_gap,
                z=z,
                p_common=2 * norm.sf(abs(z)),
            )
        )
    adj = holm({a["stratum"]: a["p_common"] for a in ans})
    for a in ans:
        a["p_holm"] = adj[a["stratum"]]
    return ans, dict(
        tasks=len(p),
        pairs=int(p.sum()),
        active=int(active.sum()),
        reference_pairs=total,
        pair_active=float(active.sum() / p.sum()),
        empty_tasks=int((active == 0).sum()),
        null_pair_count=int(p[active == 0].sum()),
        sd_p=float(p.std(ddof=1)),
        n_eff_equal_column_probability=float(p.sum() ** 2 / (p.astype(float) @ p)),
        discrepancy_labels=[a["stratum"] for a in ans if a["p_holm"] < 0.05],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("results/numerics/meta.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    args = parser.parse_args()
    with Path("reference/targets.csv").open() as f:
        ref = {
            r["row"]: int(r["published"])
            for r in csv.DictReader(f)
            if r["table"] == "17" and r["metric"] == "pairs"
        }
    with args.records.open() as f:
        ans, stats = analyze(list(map(json.loads, f)), ref)
    law = prior_null(32)
    law["quadrature_change_16_to_32"] = abs(
        law["post_redraw_pair_null"] - prior_null(16)["post_redraw_pair_null"]
    )
    stats["theory_pre_filter"] = law
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "meta_counts.csv", ans)
    dump(args.out / "meta_counts.json", stats)
    print(json.dumps(stats, indent=2))
    for r in ans:
        if r["stratum"] in stats["discrepancy_labels"]:
            print(r["stratum"], round(r["gap"], 5), round(r["z"], 3), r["p_holm"])


if __name__ == "__main__":
    main()
