"""Recompute Table 8 and the observable strata in Table 17 for a frozen selection model.

Sort and integrate the precision-recall steps directly. Check bin definitions and
the effect of ordering tied probabilities. These estimates never replace a
measurement from a completed training run.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.paired_prediction import MODEL_HASH
from selectpfn.bench import parts
from selectpfn.report import write_csv


def labels(r):
    return (
        "dependence=" + r["dep"],
        "n=" + ("<100" if r["n"] < 100 else ">=300" if r["n"] >= 300 else "100-299"),
        "p=" + ("5-20" if r["p"] <= 20 else "101-500" if r["p"] > 100 else "21-100"),
    )


def probabilities(rows):
    q = np.concatenate([r["q"] for r in rows]).astype(np.float64)
    z = np.zeros(len(q), dtype=int)
    a = 0
    for r in rows:
        ids = np.asarray(r["active"], dtype=int)
        if len(set(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= r["p"]) or len(r["q"]) != r["p"]:
            raise ValueError("Unexpected active columns or probabilities")
        z[a + ids] = 1
        a += r["p"]
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)) or a != len(q):
        raise ValueError("Invalid probabilities")
    return q, z


def metrics(q, z, bins):
    # One stable sort. Tied scores enter the precision calculation at once.
    order = q.argsort(kind="stable")
    values = q[order]
    active = z[order]
    steps = np.r_[0, 1 + np.flatnonzero(np.diff(values))]
    positives = np.add.reduceat(active, steps)
    precision = positives[::-1].cumsum()[::-1] / (len(q) - steps)
    ap = float(np.dot(positives, precision) / max(1, z.sum()))
    base, remainder = divmod(len(q), bins)
    sizes = base + (np.arange(bins) < remainder).astype(int)
    start = np.cumsum(sizes) - sizes
    observed = np.add.reduceat(active, start)
    expected = np.add.reduceat(values, start)
    error = np.abs(observed - expected)
    return dict(
        bins=bins,
        pairs=len(q),
        positives=int(z.sum()),
        auprc=ap,
        ece=float(error.sum() / len(q)),
        deviation=float(np.max(error / sizes)),
        boundaries_in_ties=int((values[start[1:]] == values[start[1:] - 1]).sum()),
    )


def compare(ours, reference, fields):
    for key in fields:
        if not np.isclose(ours[key], reference[key], atol=1e-12, rtol=0):
            raise ValueError(f"Calibration mismatch {key}: {ours[key]} vs {reference[key]}")


def random_count_distribution(observed, edges):
    """Hypergeometric law for the positive count after uniform tie-breaking."""
    distribution = {observed: Fraction(1)}
    for total, positives, slots, actual in edges:
        lower = max(0, positives + slots - total)
        upper = min(positives, slots)
        if lower == upper:
            continue
        denom = math.comb(total, slots)
        expanded = defaultdict(Fraction)
        for k in range(lower, upper + 1):
            probability = Fraction(math.comb(positives, k) * math.comb(total - positives, slots - k), denom)
            for base, weight in distribution.items():
                expanded[base - actual + k] += weight * probability
        distribution = expanded
    if sum(distribution.values()) != 1:
        raise ValueError("Incomplete count distribution")
    return distribution


def tie_envelope(q, z, bins=10, threshold=0.05):
    """Exact largest possible calibration gap across permutations inside score ties.

    Only ties that touch the two edges of a bin can change its positive count.
    For a group of t tied scores with k positives, an overlap of h slots can
    contain between max(0, h+k-t) and min(h, k) positives, inclusively. Both
    endpoints are attainable. We maximize over one bin at a time, so there
    is no assumption that the extremes of all bins can occur together.
    """
    if not 1 <= bins <= len(q) or len(q) != len(z):
        raise ValueError("Empty bin or mismatched input")
    order = np.argsort(q, kind="stable")
    values = q[order]
    labels = z[order]
    active = np.r_[0, labels.cumsum(dtype=np.int64)]
    rows = []
    base, remainder = divmod(len(q), bins)
    a = 0
    for j in range(bins):
        b = a + base + int(j < remainder)
        observed = int(active[b] - active[a])
        low = high = observed
        edges = []
        for value in sorted({values[a], values[b - 1]}):
            i = int(values.searchsorted(value, side="left"))
            k = int(values.searchsorted(value, side="right"))
            start, stop = max(a, i), min(b, k)
            actual = int(active[stop] - active[start])
            count = int(active[k] - active[i])
            slots = stop - start
            edges.append((k - i, count, slots, actual))
            low += max(0, count + slots - (k - i)) - actual
            high += min(slots, count) - actual
        prediction = float(values[a:b].mean())
        measured = abs(observed / (b - a) - prediction)
        worst = max(abs(low / (b - a) - prediction), abs(high / (b - a) - prediction))
        if not (0 <= low <= observed <= high <= b - a and measured <= worst + 1e-14):
            raise ValueError("Invalid calibration range")
        exceed = Fraction(0)
        if worst > threshold:
            distribution = random_count_distribution(observed, edges)
            exceed = sum(
                (
                    weight
                    for count, weight in distribution.items()
                    if abs(count / (b - a) - prediction) > threshold
                ),
                Fraction(0),
            )
        rows.append(
            dict(
                bin=j + 1,
                n=b - a,
                prediction=prediction,
                observed=observed,
                minimum=low,
                maximum=high,
                observed_gap=measured,
                max_gap=worst,
                random_exceedance=float(exceed),
                exact_exceedance=str(exceed),
            )
        )
        a = b
    return rows


def audit(root, controls, out, report=None, optional=False):
    path = root / "calibration/main-0.jsonl"
    if optional and not path.exists():
        return
    rows = list(parts(path))
    if len(rows) < 10000 and optional:
        return
    info = json.loads(path.with_suffix(".meta.json").read_text())
    if info["sha256"] != MODEL_HASH or info["step"] != 36662 or info["full_schedule"]:
        raise ValueError("Expected the 36,662-step intermediate model")
    checks = list(parts(controls / "numerics/meta.jsonl"))
    wanted = {str(i) for i in range(10000)}
    if any(len(series) != 10000 or {t["key"] for t in series} != wanted for series in [checks, rows]):
        raise ValueError("Both samples must include exactly the same 10,000 tasks")
    refs = {r["key"]: r for r in checks}
    ordered = sorted(rows, key=lambda r: r["key"])
    groups = defaultdict(list)
    for r in ordered:
        a = refs[r["key"]]
        if (
            r["step"] != 36662
            or r["model"] != MODEL_HASH[:16]
            or any(r[k] != a[k] for k in ("n", "p", "family", "dep", "snr", "active"))
        ):
            raise ValueError("Different held-out task or checkpoint")
        for label in labels(r):
            groups[label].append(r)
    if len(groups) != 10:
        raise ValueError("Missing observable strata")
    q, z = probabilities(ordered)
    overall = metrics(q, z, 10)
    convention = []
    for name, series in [
        ("report", ordered),
        ("numeric", sorted(rows, key=lambda r: int(r["key"]))),
        ("reverse", ordered[::-1]),
    ]:
        v, b = probabilities(series)
        for k in [5, 10, 20, 50] if name == "report" else [10]:
            row = metrics(v, b, k)
            compare(row, overall, ("auprc", "pairs"))
            convention.append(dict(order=name, **row))
    envelope = []

    def attach_ties(group, preds, truth, row):
        limits = tie_envelope(preds, truth)
        compare(row, {"deviation": max(d["observed_gap"] for d in limits)}, ["deviation"])
        row["max_over_ties"] = max(d["max_gap"] for d in limits)
        row["always_within"] = row["max_over_ties"] <= 0.05
        envelope.extend(dict(group=group, **d) for d in limits)

    attach_ties("overall", q, z, overall)
    strata = []
    for label, subset in sorted(groups.items()):
        preds, truth = probabilities(subset)
        row = metrics(preds, truth, 10)
        attach_ties(label, preds, truth, row)
        strata.append(dict(group=label, tasks=len(subset), **row, within=bool(row["deviation"] <= 0.05)))
    overall.update(
        within=sum(r["within"] for r in strata),
        observable=len(strata),
        robust_groups=sum(r["always_within"] for r in strata),
    )
    possible = [d for d in envelope if d["group"] != "overall" and d["max_gap"] > 0.05]
    if len(possible) == 1:
        # No assumption of independence between bins or observable groups.
        overall["only_sensitive_bin"] = possible[0]
    fixed = []
    for j in range(10):
        ids = (q >= j / 10) & (q < (j + 1) / 10 if j != 9 else q <= 1)
        n = int(ids.sum())
        if not n:
            continue
        predicted = float(q[ids].mean())
        observed = float(z[ids].mean())
        fixed.append(dict(bin=j, n=n, x=predicted, y=observed - predicted, observed=observed))
    if sum(r["n"] for r in fixed) != len(q):
        raise ValueError("Unassigned variables")
    if report:
        check = json.loads((report / "details.json").read_text())["calibration"]["main-0"]
        compare(overall, check["summary"], ("auprc", "ece", "deviation", "pairs", "within", "observable"))
        for item in strata:
            compare(item, check["groups"][item["group"]], ("ece", "deviation", "pairs"))
        for a, b in zip(fixed, check["reliability"], strict=True):
            compare(a, b, ("x", "y", "n", "bin"))
    proof = dict(
        scope="Separate analysis of an intermediate checkpoint",
        model=MODEL_HASH,
        step=36662,
        tasks=len(rows),
        summary=overall,
        checked_report=bool(report),
        integration="One precision value per distinct score. All tied variables enter together.",
        report_order="Stable ordering by string task key and column index before sorting by probability.",
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "intermediate_calibration_strata.csv", strata)
    write_csv(out / "intermediate_calibration_bins.csv", convention)
    write_csv(out / "intermediate_calibration_ties.csv", envelope)
    write_csv(out / "intermediate_reliability.csv", fixed)
    (out / "intermediate_calibration.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/interim/step-36662/results"))
    p.add_argument("--controls", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("output/verification"))
    p.add_argument("--report", type=Path)
    p.add_argument("--optional", action="store_true")
    audit(**vars(p.parse_args()))
