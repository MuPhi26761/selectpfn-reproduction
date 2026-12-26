"""Independent decision, density and uncertainty checks for the non-neural Table 7 results."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from selectpfn.bench import parts
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap


def read_tasks(file, n):
    table = {}
    for r in parts(file):
        i = int(r["key"])
        if int(r["rep"]) != i or i in table:
            raise ValueError(f"{file}: repeated or inconsistent task")
        table[i] = r
    if set(table) != set(range(n)):
        raise ValueError(f"{file}: expected all {n} tasks")
    return table


def one(base, fit):
    p = base["p"]
    pi = base["pip"]
    mpm = {i for i, v in enumerate(pi) if v > 0.5}
    chosen = {i for i, v in enumerate(fit["mask"]) if v}
    if not (len(pi) == len(fit["mask"]) == p) or not all(isinstance(v, bool) for v in fit["mask"]):
        raise ValueError("Invalid decision record")
    if len(base["log_pred"]) != 32 or len(fit["log_pred"]) != 32:
        raise ValueError("Expected 32 paired query rows")
    gap = mean(x - y for x, y in zip(base["log_pred"], fit["log_pred"], strict=True))
    errors = chosen.symmetric_difference(mpm)
    if not math.isfinite(gap):
        raise ValueError("Nonfinite predictive score")
    out = dict(
        agreement=int(not errors),
        spurious=len(chosen - mpm),
        missed=len(mpm - chosen),
        variable_disagreement=len(errors) / p,
        nll_gap=gap,
        regret=math.fsum(abs(1 - 2 * pi[i]) for i in errors) / p,
        selected=len(chosen),
        exact_size=len(mpm),
    )
    if all(abs(t - 0.5) >= 0.1 for t in pi):
        out["unambiguous"] = out["agreement"]
    if fit.get("pip") is not None:
        q = fit["pip"]
        if len(q) != p or {i for i, v in enumerate(q) if v > 0.5} != chosen:
            raise ValueError("Saved DART set differs from threshold")
        out["mae"] = mean(abs(u - v) for u, v in zip(pi, q, strict=True))
    return out


def evaluate(root, n=2000):
    data = {name: read_tasks(root / "numerics" / (name + ".jsonl"), n) for name in ("gp", "dart", "gpard")}
    base = data["gp"]
    by_method = {
        name: [one(base[i], fits[i]) for i in range(n)] for name, fits in data.items() if name != "gp"
    }
    group_keys = {"all": list(range(n))}
    for i, r in base.items():
        s = len(r["active"])
        group_keys.setdefault(
            "null" if s == 0 else "1-3" if s <= 3 else "4-6" if s <= 6 else "7+", []
        ).append(i)
    output = []
    for group, keys in group_keys.items():
        for name, rows in by_method.items():
            for measure in sorted(set().union(*(rows[i] for i in keys))):
                keep = [i for i in keys if measure in rows[i]]
                vals = [rows[i][measure] for i in keep]
                other = by_method["dart"]
                summary = bootstrap(vals, ("gp_control", group, measure))
                output.append(
                    dict(
                        support=group,
                        method=name,
                        metric=measure,
                        tasks=len(vals),
                        estimate=summary["estimate"],
                        lo=summary.get("lo"),
                        hi=summary.get("hi"),
                    )
                )
                if name == "gpard" and all(measure in other[i] for i in keep):
                    diff = [rows[i][measure] - other[i][measure] for i in keep]
                    delta = bootstrap(diff, ("gp_control", group, measure))
                    output.append(
                        dict(
                            support=group,
                            method="gpard-dart",
                            metric=measure,
                            tasks=len(vals),
                            estimate=delta["estimate"],
                            lo=delta.get("lo"),
                            hi=delta.get("hi"),
                        )
                    )
    return output


def verify(rows, published):
    obs = {(r["method"], r["metric"]): r["estimate"] for r in rows if r["support"] == "all"}
    with published.open() as f:
        targets = [
            r
            for r in csv.DictReader(f)
            if r["table"] == "7" and r["row"] in {"dart", "gpard"} and r["statistic"] == "estimate"
        ]
    if len(targets) != 7:
        raise ValueError("Missing comparisons")
    for row in targets:
        key = row["row"], row["metric"]
        if row["coverage"] != "complete" or abs(float(row["measured"]) - obs[key]) > 1e-12:
            raise ValueError(f"Unable to recover result for {key}")
    return len(targets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--comparison", type=Path, default=Path("output/report/comparison.csv"))
    p.add_argument("--out", type=Path, default=Path("output/verification/gp_controls.csv"))
    a = p.parse_args()
    table = evaluate(a.root)
    count = verify(table, a.comparison)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(a.out, table)
    print(f"Recovered {count} completed Table 7 estimates from the raw arrays.")
    for row in table:
        if row["support"] == "all" and row["metric"] in ("agreement", "nll_gap", "regret"):
            print(
                f"{row['method']:12s} {row['metric']:10s} {row['estimate']:.5f} [{row['lo']:.5f}, {row['hi']:.5f}]"
            )
