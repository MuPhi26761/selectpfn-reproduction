"""Recover counts and refit the pooled prior-weight curves from published vector marks.

All calculations here are conditioned on the manuscript figures. They never
produce an independent case record.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from selectpfn.numerics import weighted_t50

REF = Path("reference")


def rows(path):
    with (REF / path).open(newline="") as fp:
        return list(csv.DictReader(fp))


def save(file, records):
    with (REF / file).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def recover_powers(markers):
    out = []
    lookup = {(r["series"], float(r["x"]), r["panel"]): r for r in markers if r["figure"] == "5"}
    for m in ("knockoff", "lasso", "rf"):
        for level in (0.1, 0.2):
            mark = lookup[m, level, "power"]
            power = float(mark["y"])
            trials = 1600 * 20
            counts = round(power * trials)
            error = abs(counts / trials - power)
            # Even allowing one millionth for reading the axes, the integer is unique.
            assert error < 1.0e-6 and 2.0e-6 * trials < 1
            r = lookup[m, level, "fdr"]
            fdr = float(r["y"])
            se = (float(r["hi"]) - float(r["lo"])) / 4
            assert abs(float(r["hi"]) + float(r["lo"]) - 2 * fdr) < 1.0e-6
            out.append(
                dict(
                    method=m,
                    alpha=level,
                    datasets=1600,
                    active_per_dataset=20,
                    true_discoveries=counts,
                    opportunities=trials,
                    power=counts / trials,
                    discrepancy_from_marker=error,
                    plotted_fdr=fdr,
                    plotted_se=se,
                )
            )
    return out


def pooled_curves(markers):
    grid = defaultdict(list)
    for r in rows("figure3_counts.csv"):
        grid[float(r["weight"])].append(r)
    panel = defaultdict(list)
    for r in markers:
        if r["figure"] != "3" or r["panel"] == "pooled":
            continue
        num = round(200 * float(r["y"]))
        assert abs(num / 200 - float(r["y"])) < 1.0e-6
        panel[float(r["x"]), r["panel"]].append(num)
    stats = []
    per_product = defaultdict(list)
    for w, data in sorted(grid.items()):
        index = np.array([float(r["index"]) for r in data])
        rate = np.array([float(r["rate"]) for r in data])
        trials = np.array([int(r["trials"]) for r in data])
        detected = np.array([int(r["detected"]) for r in data])
        nseeds = 1 + int(w > 0)
        assert np.array_equal(rate, detected / trials)
        assert sum(trials) == 6000 * nseeds
        by_product = {int(r["n_times_snr"]): r for r in data}
        for product, r in by_product.items():
            per_product[product].append(float(r["rate"]))
        # The (800,5) and (200,20) cells share an index. Remove the former
        # using its second panel and verify integer feasibility in the latter.
        at4000 = int(by_product[4000]["detected"])
        at800 = sum(panel[w, "800_5"])
        at200 = at4000 - at800
        maximum = sum(panel[w, "1000_20"])
        assert 0 <= at200 <= 200 * nseeds and len(panel[w, "800_5"]) == nseeds
        assert maximum == int(by_product[20000]["detected"])
        t, slope = weighted_t50(index, rate, trials)
        fitted = expit(slope * (np.log(index) - math.log(t)))
        score = max(
            abs((detected - trials * fitted) @ np.column_stack([np.ones(len(index)), np.log(index)]))
        )
        assert score < 1.0e-7
        stats.append(
            dict(
                weight=w,
                seeds=nseeds,
                total_variables=int(sum(trials)),
                total_detections=int(sum(detected)),
                mean_detection=float(sum(detected) / sum(trials)),
                index_4000_hits=at4000,
                hits_800_5=at800,
                rate_800_5=at800 / (200 * nseeds),
                residual_hits_200_20=at200,
                residual_rate_200_20=at200 / (200 * nseeds),
                hits_1000_20=maximum,
                rate_1000_20=maximum / (200 * nseeds),
                pooled_t50=float(t) if min(index) <= t <= max(index) else "outside grid",
                slope=float(slope),
                max_logistic_score_residual=float(score),
            )
        )
    # Check every plotted index separately from the aggregate claim.
    monotone = []
    for product, rates in sorted(per_product.items()):
        assert len(rates) == 5
        diffs = np.diff(rates)
        monotone.append(
            dict(
                product=product,
                **{f"rate_{k:02d}": v for k, v in zip([0, 1, 3, 12, 30], rates)},
                decreases=int((diffs < 0).sum()),
                largest_drop=max(0.0, float(-min(diffs))),
            )
        )
    return stats, monotone


def main():
    markers = rows("markers.csv")
    powers = recover_powers(markers)
    fits, orders = pooled_curves(markers)
    save("figure5_counts.csv", powers)
    save("figure3_refit.csv", fits)
    save("figure3_order.csv", orders)
    audit = dict(
        source="Derived from published figures only",
        n_powers=len(powers),
        max_power_roundoff=max(r["discrepancy_from_marker"] for r in powers),
        pooled_thresholds=[r["pooled_t50"] for r in fits],
        aggregate_increases=bool((np.diff([r["mean_detection"] for r in fits]) > 0).all()),
        ordered_products=sum(r["decreases"] == 0 for r in orders),
        total_products=len(orders),
        adjacent_decreases=sum(r["decreases"] for r in orders),
        largest_reversal=max(r["largest_drop"] for r in orders),
        residual_rates_200_20=[r["residual_rate_200_20"] for r in fits],
    )
    (REF / "graphic_checks.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(audit)


if __name__ == "__main__":
    main()
