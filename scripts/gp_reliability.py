"""Independent calibration and support-size checks on the exactly enumerated GP posterior.

The uncertainty intervals resample complete tasks. A variable-level binomial
calculation would ignore dependence within each posterior.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.data import seed
from selectpfn.prior import Prior, task_at
from selectpfn.report import write_csv
from selectpfn.statistics import equal_mass


def prepare(row):
    p, n = row["p"], row["n"]
    task = task_at(int(row["key"]), prior=Prior("gp"), study="exact")
    a = task.mask
    if not (a.size == p and task.n == n and np.flatnonzero(a).tolist() == row["active"]):
        raise ValueError(f"GP task {row['key']} is not paired")
    v = np.asarray(row["pip"], float)
    if v.shape != (p,) or not np.isfinite(v).all() or v.min() < -1e-10 or v.max() > 1 + 1e-10:
        raise ValueError(f"Invalid posterior in {row['key']}")
    s = int(a.sum())
    labels = [
        ("pooled", "all"),
        ("observed", "n < 100" if n < 100 else "100 <= n < 200" if n < 200 else "n >= 200"),
        ("observed", "p = 6-8" if p < 9 else "p = 9-12"),
        ("design", task.dep),
        ("latent", "s = 0" if not s else "s = 1-3" if s <= 3 else "s = 4-10" if s <= 10 else "s > 10"),
    ]
    return labels, (v, a)


def summarize(kind, label, pairs, resamples=2000):
    """Estimate E[1_active - pi] per variable, a ratio of sums over tasks."""
    n = len(pairs)
    sizes = np.array([len(q) for q, _ in pairs])
    q, active = (np.concatenate(v) for v in zip(*pairs))
    offsets = np.cumsum(sizes) - sizes
    residual = np.add.reduceat(active - q, offsets)
    gap = float(residual.sum() / sizes.sum())
    rng = np.random.default_rng(seed("gp-reliability", kind, label))
    boot = np.empty(resamples)
    for begin in range(0, resamples, 100):
        length = min(resamples - begin, 100)
        idx = rng.integers(0, n, (length, n))
        boot[begin : begin + length] = residual[idx].sum(1) / sizes[idx].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    y = active.astype(float)
    paper = equal_mass(q, y, 10)
    detail = []
    order = np.argsort(q, kind="stable")
    for j, idx in enumerate(np.array_split(order, min(10, len(q))), 1):
        diff = float((y[idx] - q[idx]).mean())
        detail.append(
            dict(
                group=kind,
                label=label,
                bin=j,
                pairs=len(idx),
                posterior=float(q[idx].mean()),
                actual=float(y[idx].mean()),
                gap=diff,
            )
        )
    if abs(max(abs(r["gap"]) for r in detail) - paper["deviation"]) > 1e-13:
        raise ArithmeticError("Inconsistent maximum calibration gap")
    return dict(
        group=kind,
        label=label,
        tasks=n,
        pairs=len(q),
        posterior=float(q.mean()),
        actual=float(y.mean()),
        gap=gap,
        lo=lo,
        hi=hi,
        **paper,
        brier=float(np.square(q - y).mean()),
        expected_brier=float((q * (1 - q)).mean()),
        near_ties=int((abs(q - 0.5) < 0.1).sum()),
        resamples=resamples,
    ), detail


def run(rows, out, *, expect=2000):
    groups = defaultdict(list)
    used = set()
    for r in rows:
        key = int(r["key"])
        if key in used:
            raise ValueError("Repeated task")
        used.add(key)
        labels, pair = prepare(r)
        for k in labels:
            groups[k].append(pair)
    if used != set(range(expect)):
        raise ValueError(f"Expected tasks 0 to {expect - 1}, received {len(used)}")
    output, bins = [], []
    for (group, label), entries in groups.items():
        stats, sub = summarize(group, label, entries)
        output.append(stats)
        bins.extend(sub)
    for kind in ("latent", "design"):
        partition = [r for r in output if r["group"] == kind]
        if sum(r["tasks"] for r in partition) != expect:
            raise ValueError("Incomplete partition")
        if (
            abs(sum(r["gap"] * r["pairs"] for r in partition) - output[0]["gap"] * output[0]["pairs"])
            > 1e-8
        ):
            raise ArithmeticError("The mean residual must pool across strata")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "gp_reliability.csv", output)
    write_csv(out / "gp_reliability_bins.csv", bins)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    setup = parser.parse_args()
    for r in run(parts(setup.root / "numerics" / "gp.jsonl"), setup.out):
        print(
            f"{r['label']:18s} {r['tasks']:5} {r['pairs']:6} {r['gap']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] max abs {r['deviation']:.4f}"
        )
