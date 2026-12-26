"""Check the marginal moments of design C at the actual random positions.

The first two moments address different questions. Linear covariance is
sensitive to correlation with the sixth active predictor. A dependence
between the squared response and squared predictors persists even when
the predictors are independent.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.comparability import collect_witnesses, paired_equal
from selectpfn.data import dataset, grid, signal
from selectpfn.report import write_csv

VAR_F = 2 - 1 / (2 * np.sqrt(5))
COV_SQUARE = 2 / (5 * np.sqrt(5))


def random_placement(p, rho):
    if p < 2 or not (0 <= rho < 1):
        raise ValueError("Invalid AR(1) parameters")
    distances = np.arange(1, p)
    return float((p - distances) @ np.power(float(rho), distances) / (p * (p - 1)))


def position_covariance(pos, rho):
    offset = np.abs(np.asarray(pos[2:4], int) - int(pos[5]))
    if np.min(offset) < 1:
        raise ValueError("Duplicate column")
    return 0.5 * np.power(float(rho), offset)


def case_list():
    seen = {}
    for study in ("low", "main", "support", "sweep"):
        for case in grid(study):
            if case.design != "C":
                continue
            if case != seen.setdefault(case.key, case):
                raise ValueError("Case identity mismatch")
    return list(seen.values())


def observe(c):
    d = dataset(c, m=0)
    active = d.active
    x = d.X[:, active]
    pair = x[:, 2:4]
    centered = d.y - d.y.mean()
    theory = position_covariance(active, c.rho)
    sample = pair.T @ centered / (c.n - 1)
    result = dict(
        key=c.key,
        n=c.n,
        p=c.p,
        rho=c.rho,
        snr=c.snr,
        rep=c.rep,
        fingerprint=d.fingerprint(),
        i3=active[2],
        i4=active[3],
        i6=active[5],
        cov3=sample[0],
        cov4=sample[1],
        population3=theory[0],
        population4=theory[1],
        placement=random_placement(c.p, c.rho),
    )
    if not c.rho:
        f = signal("C", x)
        expected_square = VAR_F * (1 + (1 - 1 / c.n) / c.snr)
        # Standard-normal inputs and a zero-mean response. Subtract a constant
        # from y^2 for variance reduction. Both instruments have expectation 0.
        weight = (pair * pair - 1).mean(1)
        threshold = (x[:, 4] > 0).astype(float) - 0.5
        factor = 1 + (c.n - 1) / (c.n * c.n * c.snr)
        result.update(
            sine_squared_mean=float(weight @ (f * f - VAR_F) / c.n),
            sine_squared_observed=float(weight @ (d.y * d.y - expected_square) / c.n),
            sine_squared_theory=COV_SQUARE * factor,
            threshold_observed=float(threshold @ (d.y * d.y - expected_square) / c.n),
            threshold_theory=0.25 * factor,
        )
    return result


def meanse(vals):
    a = np.asarray(vals, dtype=float)
    return dict(mean=float(a.mean()), se=float(a.std(ddof=1) / np.sqrt(len(a))))


def summarize(records, dest):
    valid = case_list()
    if [r["key"] for r in records] != [c.key for c in valid]:
        raise ValueError("Expected the complete union of design C tasks")
    by = defaultdict(list)
    for c, r in zip(valid, records, strict=True):
        if float(r["rho"]) != c.rho or int(r["p"]) != c.p:
            raise ValueError("Wrong predictor setting")
        by[c.p, c.rho].append(r)
    first = []
    for (p, rho), group in sorted(by.items()):
        direct = [(float(r["cov3"]) + float(r["cov4"])) / 2 for r in group]
        expected = [(float(r["population3"]) + float(r["population4"])) / 2 for r in group]
        stats = meanse(direct)
        error = meanse(np.subtract(direct, expected))
        first.append(
            dict(
                p=p,
                rho=rho,
                cases=len(group),
                rows=sum(int(r["n"]) for r in group),
                placement=random_placement(p, rho),
                fixed_indices=float(np.mean(expected)),
                observed=stats["mean"],
                residual=error["mean"],
                residual_se=error["se"],
            )
        )
    write_csv(dest / "design_c_linear.csv", first)
    second = []
    independent = [r for r in records if float(r["rho"]) == 0]
    for metric, ref in (
        ("sine_squared_mean", COV_SQUARE),
        ("sine_squared_observed", "sine_squared_theory"),
        ("threshold_observed", "threshold_theory"),
    ):
        x = [float(r[metric]) for r in independent]
        y = [float(r[ref]) if isinstance(ref, str) else ref for r in independent]
        observed = meanse(x)
        delta = meanse(np.subtract(x, y))
        second.append(
            dict(
                moment=metric,
                cases=len(x),
                rows=sum(int(r["n"]) for r in independent),
                observed=observed["mean"],
                expected=float(np.mean(y)),
                residual=delta["mean"],
                residual_se=delta["se"],
            )
        )
    write_csv(dest / "design_c_quadratic.csv", second)
    return first, second


def check_selection(records, root, dest, label="controls"):
    rec = {r["key"]: r for r in records}
    table = []
    for study in ("low", "main", "support"):
        eligible = {c.key for c in grid(study) if c.design == "C"}
        for path in sorted((root / study).glob("*.jsonl")):
            seen = set()
            samples = defaultdict(list)
            for x in parts(path):
                if x["key"] not in eligible or "indices" not in x:
                    continue
                r = rec[x["key"]]
                if x["key"] in seen or not paired_equal(x["key"], x["fingerprint"], r["fingerprint"]):
                    raise ValueError(f"Unpaired dataset {x['key']}")
                seen.add(x["key"])
                if [int(r["i" + str(i)]) for i in (3, 4, 6)] != [x["active"][j] for j in (2, 3, 5)]:
                    raise ValueError("Changed active positions")
                if not x["rho"]:
                    continue
                for j in (3, 4):
                    # Only compare direct AR(1) neighbours to other placements
                    # within identical design, p, n, rho and SNR strata.
                    neighbour = abs(int(r[f"i{j}"]) - int(r["i6"])) == 1
                    hit = int(int(r[f"i{j}"]) in x["indices"])
                    samples[(x["n"], x["p"], x["rho"], x["snr"])].append((neighbour, hit))
            if seen != eligible:
                continue
            rows = []
            for key, sub in samples.items():
                close = [h for flag, h in sub if flag]
                other = [h for flag, h in sub if not flag]
                if close and other:
                    rows.append((np.mean(close), np.mean(other), len(close), len(other)))
            if rows:
                a, b, n, m = np.asarray(rows).T
                table.append(
                    dict(
                        study=study,
                        method=path.stem,
                        strata=len(rows),
                        available_strata=len(samples),
                        adjacent=int(n.sum()),
                        other=int(m.sum()),
                        adjacent_hit=float(a.mean()),
                        other_hit=float(b.mean()),
                        difference=float(np.mean(a - b)),
                    )
                )
    if table:
        if label not in {"controls", "models"}:
            raise ValueError("Invalid panel label")
        write_csv(dest / ("design_c_selection_" + label + ".csv"), table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("results/sensitivity/design_c_moments.csv"))
    parser.add_argument("--out", type=Path, default=Path("output/verification"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--label", choices=("controls", "models"), default="controls")
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.regenerate or not args.cases.is_file():
        a = case_list()
        results = []
        for i, c in enumerate(a, 1):
            results.append(observe(c))
            if i % 500 == 0:
                print(i, len(a), flush=True)
        args.cases.parent.mkdir(exist_ok=True, parents=True)
        write_csv(args.cases, results)
    with args.cases.open() as f:
        rows = list(csv.DictReader(f))
    first, second = summarize(rows, args.out)
    print(len(rows), len(first), "groups", second, flush=True)
    if args.root:
        with collect_witnesses(True):
            print(check_selection(rows, args.root, args.out, args.label), flush=True)


if __name__ == "__main__":
    main()
