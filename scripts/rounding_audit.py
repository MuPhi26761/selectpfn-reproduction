"""Conservative interval and integer reconstructions from the paper alone.

All derived constraints refer to the author's records and never enter a model,
a task seed, an independent evaluation, or the choice of a training schedule.
"""

from __future__ import annotations

import csv
import json
import math
from decimal import Decimal as D
from itertools import product
from pathlib import Path
from statistics import mean, stdev

REF = Path("reference")


def save(name, rows):
    with (REF / name).open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def bounds(label):
    """Closed envelope for nearest-place rounding, including boundary ties."""
    if label.startswith("<"):
        return D(0), D(label[1:])
    x = D(label)
    radius = D("0.5").scaleb(x.as_tuple().exponent)
    return x - radius, x + radius


def intersection(a, b):
    return max(a[0], b[0]), min(a[1], b[1])


def integer_counts(label, den):
    lo, hi = bounds(label)
    return max(math.ceil(lo * den), 0), min(math.floor(hi * den), den)


class DifferenceRanges:
    """Close all pairwise linear bounds using shortest paths."""

    def __init__(self):
        self.edges = []

    def add(self, i, limits, j="origin"):
        a, b = limits
        self.edges.extend(((j, i, D(b)), (i, j, -D(a))))

    def close(self):
        names = sorted({i for i, j, c in self.edges})
        dist = {(i, j): D(0) if i == j else D("Infinity") for i in names for j in names}
        for i, j, c in self.edges:
            dist[i, j] = min(c, dist[i, j])
        for k in names:
            for i, j in product(names, names):
                dist[i, j] = min(dist[i, j], dist[i, k] + dist[k, j])
        if any(dist[i, i] < 0 for i in names):
            raise ValueError("Incompatible differences")
        return {k: (-dist[k, "origin"], dist["origin", k]) for k in names if k != "origin"}


def read_reference():
    with (REF / "targets.csv").open(newline="") as fp:
        return {
            (int(z["table"]), z["row"], z["metric"], z["statistic"]): z["published"]
            for z in csv.DictReader(fp)
        }


def mean_bounds(published, table, paired, designs):
    equations = DifferenceRanges()
    methods = [m for t, m, k, s in published if t == table and k == "auprc" and s == "estimate"]
    orig = {}
    for m in methods:
        lo, hi = bounds(published[table, m, "auprc", "estimate"])
        equations.add(m, (lo, hi))
        orig[m] = (lo, hi)
        vals = [bounds(published[key]) for key in designs(m) if key in published]
        if len(vals) == 4:
            equations.add(m, tuple(mean(a) for a in zip(*vals)))
    for t, name, field, s in published:
        if t != paired or field != "delta" or s != "estimate":
            continue
        a, b = name.split("-vs-")
        size = int(published[t, name, "count", "estimate"])
        for method in (a, b):
            if size > int(published[table, method, "count", "estimate"]):
                raise ValueError("Impossible case count")
        # A comparison to a reduced panel does not use the same aggregate.
        if size != int(published[table, a, "count", "estimate"]):
            a += f"@{size}"
            equations.add(a, (0, 1))
        if size != int(published[table, b, "count", "estimate"]):
            b += f"@{size}"
            equations.add(b, (0, 1))
        equations.add(a, bounds(published[t, name, field, s]), b)
    feasible = equations.close()
    return [
        dict(
            table=table,
            method=m,
            printed=published.get((table, m, "auprc", "estimate"), ""),
            lower=lo,
            upper=hi,
            panel_only=m not in orig,
            tightened=m in orig and (lo, hi) != orig[m],
        )
        for m, (lo, hi) in feasible.items()
    ]


def holm_ranges(published, table):
    keys = [key for key in published if key[0] == table and key[2:] == ("p", "estimate")]
    keys.sort(key=lambda key: bounds(published[key]))
    result = []
    prev = D(0), D(0)
    for n, key in enumerate(keys):
        raw = published[key]
        target = published[table, key[1], "holm", "estimate"]
        multiplier = len(keys) - n
        lo, hi = bounds(raw)
        prev = (max(prev[0], lo * multiplier), min(D(1), max(prev[1], hi * multiplier)))
        if raw.startswith("<"):
            # Values below the reporting threshold can be arbitrarily close
            # to zero. Their exact rank and multiplier are not recoverable.
            if not target.startswith("<"):
                raise ValueError("Unexpected censoring pattern")
            label = "censored"
        else:
            a, b = intersection(prev, bounds(target))
            label = "compatible" if b >= a else "incompatible"
        result.append(
            dict(
                table=table,
                row=key[1],
                published_p=raw,
                published_holm=target,
                rank_multiplier=multiplier if label != "censored" else "",
                lower=prev[0],
                upper=prev[1],
                result=label,
            )
        )
    return result


def discrete(published):
    rows = []
    for (t, name, k, stat), s in published.items():
        if stat != "estimate":
            continue
        denominator = None
        if t == 1 and k == "exact":
            denominator = int(published[t, name, "count", "estimate"])
        if t == 11 and name != "mean" and k == "exact":
            denominator = 7200
        if t == 11 and name != "mean" and k == "exact_C800":
            denominator = 540
        if t == 18 and k.endswith("_exact"):
            denominator = 540
        if t == 18 and k.endswith("_fnr"):
            active = {"L": 5, "L10": 10, "A": 5, "B": 5, "C": 6, "D": 8}[name.split("-")[0]]
            denominator = active * 540
        if t == 6 and k in ("det_800", "det_1000"):
            denominator = 200
        if t == 7 and k == "agreement":
            denominator = 2000
        if t == 10 and name.startswith("big-") and k.startswith("power"):
            denominator = 20 * int(published[t, name, "count", "estimate"])
        if denominator is None:
            continue
        a, b = integer_counts(s, denominator)
        if b < a:
            raise ValueError(f"No integer count for {t}/{name}/{k}")
        rows.append(
            dict(
                table=t,
                row=name,
                metric=k,
                published=s,
                denominator=denominator,
                smallest=a,
                largest=b,
                unique=(a == b),
                rate_if_unique=(a / denominator if a == b else ""),
            )
        )
    return rows


def seed_check(published):
    """Feasible witnesses within rounding ranges. No particular unrounded value is assumed."""
    rows = []
    for field in ("auprc", "C", "exact", "exact_C800", "ece"):
        labels = [published[11, f"main-{i}", field, "estimate"] for i in range(3)]
        target_mean = published[11, "mean", field, "estimate"]
        target_sd = published[11, "mean", field, "sd"]
        low1, high1 = map(float, bounds(target_mean))
        low2, high2 = map(float, bounds(target_sd))
        den = {"exact": 7200, "exact_C800": 540}.get(field)
        arrays = []
        for p in labels:
            if den:
                a, b = integer_counts(p, den)
                arrays.append([k / den for k in range(a, b + 1)])
            else:
                lo, hi = map(float, bounds(p))
                arrays.append([lo + (hi - lo) * i / 20 for i in range(1, 20)])
        feasible = False
        for x, y, z in product(*arrays):
            a = (x + y + z) / 3
            if not low1 < a < high1:
                continue
            sd = math.sqrt(((x - a) ** 2 + (y - a) ** 2 + (z - a) ** 2) / 2)
            if low2 < sd < high2:
                feasible = True
                break
        rows.append(
            dict(
                field=field,
                reported_mean=target_mean,
                reported_sd=target_sd,
                naive_sd=stdev([float(x) for x in labels]),
                denominator=den or "",
                feasible=feasible,
                method="integer counts" if den else "interior rounding grid",
            )
        )
    return rows


def main():
    data = read_reference()
    means = mean_bounds(data, 1, 15, lambda m: [(16, i, m, "estimate") for i in "ABCD"])
    means.extend(mean_bounds(data, 3, 20, lambda m: [(3, m, i, "estimate") for i in "ABCD"]))
    pvalues = holm_ranges(data, 15) + holm_ranges(data, 20)
    counts = discrete(data)
    checks = seed_check(data)
    save("implied_auprc.csv", means)
    save("implied_counts.csv", counts)
    save("holm_rounding.csv", pvalues)
    save("seed_rounding.csv", checks)
    result = dict(
        scope="Constraints on reported values only. Independent measurements are excluded.",
        mean_ranges=len(means),
        paired_subpanels=sum(z["panel_only"] for z in means),
        means_narrowed=sum(z["tightened"] for z in means),
        holm_censored=sum(z["result"] == "censored" for z in pvalues),
        holm_valid=sum(z["result"] == "compatible" for z in pvalues),
        holm_conflicts=[z["row"] for z in pvalues if z["result"] == "incompatible"],
        counts=len(counts),
        unique_counts=sum(z["unique"] for z in counts),
        feasible_seeds=sum(z["feasible"] for z in checks),
    )
    (REF / "rounding_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
