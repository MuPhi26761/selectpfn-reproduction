"""Separate changes in the first three designs from the fixed random network.

Only complete, balanced evaluations are entered. The uncertainty limits below
come from rounding constraints on source means. They are not confidence limits.
"""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from scripts.rounding_audit import bounds, intersection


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


def standard_reference(folder=Path("reference")):
    """Keep vector-figure readings separate from bounds implied by rounded tables."""
    tables = {t["table"]: t for t in json.loads((folder / "tables.json").read_text())}
    first = tables[1]["rows"][0]
    designs = tables[16]
    if first[:2] != ["SelectPFN", "7200"] or designs["header"][1] != "SelectPFN":
        raise ValueError("Unexpected SelectPFN column in Tables 1 or 16")
    ranges = {r[0]: bounds(r[1].split()[0]) for r in designs["rows"]}
    if set(ranges) != set("ABCD") or len(designs["rows"]) != 4:
        raise ValueError("Expected four design means")
    # Table 5 has an extra decimal on C. Table 1 and the paired comparisons
    # constrain the possible average across the four equally sized designs.
    ranges["C"] = intersection(ranges["C"], bounds(tables[5]["rows"][0][2]))
    (reported,) = [
        r for r in rows(folder / "implied_auprc.csv") if r["table"] == "1" and r["method"] == "main-0"
    ]
    if reported["printed"] != first[2].split()[0]:
        raise ValueError("Inconsistent source for the standard AUPRC")
    limit = (reported["lower"], reported["upper"])
    markers = [
        r
        for r in rows(folder / "markers.csv")
        if r["figure"] == "1" and r["series"] == "main-0" and r["panel"] == "main"
    ]
    points = {r["x"]: Decimal(r["y"]) for r in markers}
    if len(markers) != 4 or set(points) != set(ranges):
        raise ValueError("Incomplete or duplicated Figure 1 readings")
    targets = {}
    for group in ("ABCD", "ABC", "A", "B", "C", "D"):
        lower, upper = project(ranges, *limit, group)
        total = sum(points[k] for k in group)
        if not lower <= total <= upper:
            raise ValueError(f"Figure 1 incompatible with printed rounding for {group}")
        targets[group] = total, lower, upper
    return targets


def checkpoint_designs(grid):
    """Decompose a signed difference of averages. The figure is only an approximate reference."""
    from scripts.learning_curve import STEPS

    by_step = {}
    for r in grid:
        if r["metric"] != "auprc" or not r["method"].startswith("paper-"):
            continue
        step, group = int(r["step"]), r["group"]
        counts = tuple(int(r[k]) for k in ("initial_cases", "additional_cases", "full_cases"))
        actual = Decimal(str(r["full"]))
        values = by_step.setdefault(step, {})
        if (
            step not in STEPS
            or r["method"] != f"paper-{step}"
            or r["origin"] != ("final" if step == 80000 else "interim")
            or group not in ("all", "A", "B", "C", "D")
            or counts != ((720, 6480, 7200) if group == "all" else (180, 1620, 1800))
            or group in values
            or not actual.is_finite()
            or not 0 <= actual <= 1
        ):
            raise ValueError(f"Invalid Table 1 grid at {step}/{group}")
        values[group] = actual
    targets = standard_reference()
    result = []
    for step, values in sorted(by_step.items()):
        if set(values) != {"all", *"ABCD"} or abs(
            sum(values[k] for k in "ABCD") - 4 * values["all"]
        ) > Decimal("1e-12"):
            raise ValueError(f"Designs do not reconstruct Table 1 at {step}")
        for group, (source, lo, hi) in targets.items():
            total = sum(values[d] for d in group)
            n = len(group)
            result.append(
                dict(
                    step=step,
                    final=step == 80000,
                    designs=group,
                    cases=n * 1800,
                    measured=float(total / n),
                    figure_mean=float(source / n),
                    paper_min=float(lo / n),
                    paper_max=float(hi / n),
                    contribution_figure=float((total - source) / 4),
                    contribution_min=float((total - hi) / 4),
                    contribution_max=float((total - lo) / 4),
                )
            )
    return result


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
