"""Separate changes in the first three designs from the fixed random network.

Only complete, balanced evaluations are entered. The uncertainty limits below
come from rounding constraints on source means. They are not confidence limits.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from pathlib import Path

from scripts.rounding_audit import bounds


def rows(p):
    with p.open(newline="") as fp:
        return list(csv.DictReader(fp))


def interval_diagnostics(source):
    """Compare completed interval triples, allowing for rounding in the source."""
    data = {}
    for r in rows(source / "comparison.csv"):
        if r["coverage"] != "complete" or r["kind"] != "performance" or r["reduced"] != "False":
            continue
        data.setdefault((r["table"], r["row"], r["metric"]), {})[r["statistic"]] = r
    for (table, name, metric), items in data.items():
        if not {"estimate", "lo", "hi"} <= items.keys():
            continue
        triple = [items[k] for k in ("estimate", "lo", "hi")]
        try:
            (x, lo, hi) = [Decimal(r["measured"]) for r in triple]
            (estimate_bin, lower_bins, upper_bins) = [bounds(r["published"]) for r in triple]
        except ArithmeticError:
            continue
        if not all(t.is_finite() for t in (x, lo, hi)) or lo > hi or lower_bins[0] > upper_bins[1]:
            raise ValueError(f"Bad interval at {table}/{name}/{metric}")
        far = max(Decimal(0), lo - upper_bins[1], lower_bins[0] - hi)
        if far > 0:
            overlap = "disjoint"
        elif lo <= upper_bins[0] and hi >= lower_bins[1]:
            overlap = "overlap"
        else:
            overlap = "rounding dependent"
        yield dict(
            table=table,
            row=name,
            metric=metric,
            observations=triple[0]["available"],
            paper=triple[0]["published"],
            reference_lo=triple[1]["published"],
            reference_hi=triple[2]["published"],
            measured=x,
            lo=lo,
            hi=hi,
            estimate_match=triple[0]["status"] == "match",
            triple_match=all(r["status"] == "match" for r in triple),
            interval_relation=overlap,
            minimum_interval_separation=far,
            minimum_estimate_separation=max(Decimal(0), x - estimate_bin[1], estimate_bin[0] - x),
        )


def project(table, low, high, group):
    # With one equality linking the sum of four bounded real variables, a
    # group's feasible sum is the intersection of two intervals.
    a, b = map(Decimal, (low, high))
    within = [table[k] for k in group]
    rest = [table[k] for k in "ABCD" if k not in group]
    lo = max(sum(k[0] for k in within), 4 * a - sum(k[1] for k in rest))
    hi = min(sum(k[1] for k in within), 4 * b - sum(k[0] for k in rest))
    if lo > hi:
        raise ValueError(f"No feasible rounding for group {group}")
    return lo, hi


def calculate(source, *, low=False):
    inputs = rows(source / "comparison.csv")
    table = "3" if low else "1"
    points = {
        (r["series"], r["x"]): Decimal(r["y"])
        for r in rows(Path("reference/markers.csv"))
        if r["figure"] == "1" and not low
    }
    primary = {
        r["row"]: r
        for r in inputs
        if r["table"] == table and r["metric"] == "auprc" and r["statistic"] == "estimate"
    }
    strata = {
        (r["metric"], r["row"]): r for r in inputs if r["table"] == "16" and r["statistic"] == "estimate"
    }
    if low:
        strata = {
            (r["row"], r["metric"]): r
            for r in inputs
            if r["table"] == "3" and r["statistic"] == "estimate" and r["metric"] in tuple("ABCD")
        }
    reports = {r["method"]: r for r in rows(Path("reference/implied_auprc.csv")) if r["table"] == table}
    summary = []
    for name in sorted(set(m for m, d in strata)):
        model = primary[name]
        estimates = {d: strata[name, d] for d in "ABCD"}
        if any(a["coverage"] != "complete" for a in [model, *estimates.values()]):
            continue
        n = int(model["available"])
        assert all(4 * int(a["available"]) == n for a in estimates.values())
        observed = {d: Decimal(a["measured"]) for d, a in estimates.items()}
        assert abs(sum(observed.values()) - 4 * Decimal(model["measured"])) < Decimal("1e-10")
        ranges = {d: bounds(a["published"]) for d, a in estimates.items()}
        r = reports[name]
        for group in ["ABCD", "ABC", "D", "A", "B", "C"]:
            source_min, source_max = project(ranges, r["lower"], r["upper"], group)
            total = sum(observed[d] for d in group)
            source_point = sum(points[name, d] for d in group) if (name, "A") in points else None
            if source_point is not None:
                pad = Decimal(".00001")
                assert source_min - pad <= source_point <= source_max + pad, (name, group)
            summary.append(
                dict(
                    method=name,
                    designs=group,
                    cases=n * len(group) // 4,
                    digitized_source=float(source_point / len(group)) if source_point is not None else None,
                    digitized_contribution=float((total - source_point) / 4)
                    if source_point is not None
                    else None,
                    source_min=float(source_min / len(group)),
                    source_max=float(source_max / len(group)),
                    measured=float(total / len(group)),
                    change_min=float((total - source_max) / len(group)),
                    change_max=float((total - source_min) / len(group)),
                    contribution_min=float((total - source_max) / 4),
                    contribution_max=float((total - source_min) / 4),
                )
            )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("output/report"))
    p.add_argument("--out", type=Path, default=Path("output/verification/design_contributions.csv"))
    a = p.parse_args()
    evidence = calculate(a.source)
    if not evidence:
        raise SystemExit("No complete methods with design-specific means")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    low = calculate(a.source, low=True)
    if low:
        with a.out.with_name("low_design_contributions.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=low[0])
            writer.writeheader()
            writer.writerows(low)
    triples = list(interval_diagnostics(a.source))
    if triples:
        with a.out.with_name("interval_diagnostics.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=triples[0])
            writer.writeheader()
            writer.writerows(triples)
    with a.out.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=evidence[0])
        writer.writeheader()
        writer.writerows(evidence)
    for r in evidence:
        if r["designs"] in ("ABCD", "ABC", "D"):
            print(
                f"{r['method']} {r['designs']} new {r['measured']:.5f} contributes "
                f"[{r['contribution_min']:+.5f}, {r['contribution_max']:+.5f}] to total AUPRC difference"
            )


if __name__ == "__main__":
    main()
