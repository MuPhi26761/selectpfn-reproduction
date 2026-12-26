"""Forecast the remaining time for the original-batch model only.

Pair each hardware trial by step before comparing the two phases. Replace
estimates with complete within-phase training windows as they become available.
Time spent testing or transferring artifacts is outside the training forecast.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from scripts import a100_audit as audit
from scripts.a100_recovery import device, filenames, read
from scripts.a100_report import pool

START = 48067
BOUNDARY = 53334
END = 80000


def shape_cost(records, low, high):
    pairs = {}
    for row in records:
        if not low < row["step"] <= high:
            continue
        values = pairs.setdefault(row["step"], {})
        if row["round"] in values or not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("Nonfinite or duplicate measurement")
        values[row["round"]] = row["seconds"]
    if not pairs or any(set(x) != {0, 1} for x in pairs.values()):
        raise ValueError("Expected both rounds on the same step")
    return statistics.mean(statistics.mean(x.values()) for x in pairs.values())


def observed(rows, after, through):
    windows = []
    for a, b in zip(rows, rows[1:]):
        if not after <= a[0] < b[0] <= through:
            continue
        windows.append((b[0] - a[0], b[1] - a[1]))
    # Prefer recent windows once more than 3,000 full updates are available.
    n = elapsed = 0
    for count, seconds in reversed(windows):
        n += count
        elapsed += seconds
        if n >= 3000:
            break
    return n, elapsed / n if n >= 100 else None


def project(records, rows, validation, rate):
    if (
        not rows
        or rows[0][0] != START
        or not START <= rows[-1][0] <= END
        or any(not math.isfinite(t) or t < 0 for s, t in rows)
        or any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(rows, rows[1:]))
        or not math.isfinite(rate)
        or rate <= 0
        or not math.isfinite(validation)
        or validation <= 0
    ):
        raise ValueError("Check rate, timing and starting counters")
    last = rows[-1][0]
    t2 = shape_cost(records, START, BOUNDARY)
    t3 = shape_cost(records, BOUNDARY, END)
    n2, s2 = observed(rows, START, BOUNDARY)
    n3, s3 = observed(rows, BOUNDARY, END)
    remaining2 = max(0, BOUNDARY - last)
    remaining3 = END - max(last, BOUNDARY)
    base = s2 or validation
    future = s3 or base * t3 / t2
    hours = (remaining2 * base + remaining3 * future) / 3600
    # A planning scenario only. No fixed confidence level or service guarantee.
    buffered = hours * 1.15 + math.ceil(hours * 1.15) * (2 / 60)
    return dict(
        step=last,
        remaining=END - last,
        rate=rate,
        measured_phase2_updates=n2,
        measured_phase3_updates=n3,
        isolated_phase2_s=t2,
        isolated_phase3_s=t3,
        phase2_s=base,
        phase3_s=future,
        from_flow=s2 is None,
        third_extrapolated=s3 is None,
        training_hours=hours,
        training_units=rate * hours,
        buffered_hours=buffered,
        buffered_units=rate * buffered,
    )


def forecast(root, rate):
    dest = root / "a100"
    evidence = read(dest / "audit.json")
    target = device(evidence["gpu"])
    pair, stream = [dest / n for n in filenames(target)]
    audit.match_sha(pair, evidence["benchmark_sha256"])
    audit.match_sha(stream, evidence["flow"]["validation_sha256"])
    if audit.end_to_end(stream, pair) != evidence["flow"]:
        raise ValueError("Unverified trial selection")
    choice = evidence["flow"]["selected"]
    status = pool(evidence["flow"]["trials"], choice)
    if not status["passed"] or status["n"] != 2:
        raise ValueError("Require both tests")
    records = read(pair)["variants"][choice["variant"]]["records"]
    with (root / "cuda_log.csv").open() as f:
        rows = [
            (int(r["step"]), float(r["seconds"]))
            for r in csv.DictReader(f)
            if r["profile"] == "paper" and r["run"] == "main-0" and int(r["step"]) >= START
        ]
    info = project(records, rows, status["s_step"], rate)
    info["hardware"] = evidence["gpu"]["name"]
    info["validation_s"] = status["s_step"]
    info["speedup_in_validation"] = choice["speedup"]
    info["validation_sha256"] = evidence["flow"]["validation_sha256"]
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("output/verification"))
    p.add_argument("--rate", type=float, required=True)
    args = p.parse_args()
    saved = forecast(args.root, args.rate)
    output = json.dumps(saved, ensure_ascii=False, allow_nan=False, indent=2)
    (args.root / "a100" / "forecast.json").write_text(output + "\n")
    print(output)
