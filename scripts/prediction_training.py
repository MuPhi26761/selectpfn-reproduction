"""Compare three fitted SelectPFN networks on a common Table 9 test grid.

The denominator is another SelectPFN network. The original Table 9 comparison
to TabPFN remains independent of these additional training comparisons.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scripts.budget_panel import put, selected
from scripts.check_runs import audit
from scripts.tab_prediction import PER_REPEAT, STUDY, compare_prefix, keys, through
from selectpfn.data import grid
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap

FILE = "prediction_training.csv"
PLAN = "prediction-training"
REPS = (30, 40, 50)
STAGES = {80000: "main-0", 4000: "main-0", 6000: "large"}
PAIRS = ((80000, 6000), (6000, 4000), (80000, 4000))


def freeze(budget: Path, extended: Path, live: Path, dest: Path):
    """Keep 30, 40 or 50 repeats without copying a completed large study twice."""
    if not (extended / STUDY / "main-0.jsonl").exists():
        return 0
    done = (extended / STUDY / "large.jsonl").exists()
    stage = extended if done else live
    header, rows = selected(stage, STUDY, "large", keys(50), strict=done)
    if not rows:
        return 0
    n = through(rows, 50)
    if done and n != 50:
        raise ValueError("Incomplete large-model extension")
    if n < REPS[0]:
        return 0
    if not done:
        # A concurrent evaluation might finish after the full-study snapshot.
        n = min(n, 40)
    original = selected(budget, STUDY, "large", keys(1), strict=True)
    if tuple(original[1]) != keys(1):
        raise ValueError("Missing large-model starting grid")
    compare_prefix(original, (header, rows), "large")
    dest.mkdir(parents=True, exist_ok=False)
    if not done:
        put(dest, STUDY, "large", header, {k: rows[k] for k in keys(n)})
        audit(dest, verify_rounding=True)
    dump(dest / "design.json", dict(repeats=n, draws=64, settings=PER_REPEAT))
    return n


def read_group(folder, budget, step, n):
    """Verify inference protocol and starting cases before comparing test errors."""
    method = STAGES[step]
    header, rows = selected(folder, STUDY, method, keys(n), strict=step == 6000)
    if tuple(rows) != keys(n):
        raise ValueError(f"Incomplete prediction grid for {method} at step {step}")
    if (
        header["step"] != step
        or header["config"]["seed"] != 0
        or header["config"]["cells"] != (350000 if step == 80000 else 16000)
        or header["full_schedule"] is not (step == 80000)
        or header["packed"] is not True
        or header["draws"] != 64
        or (header["device"], header["precision"]) != ("mlx", "bf16")
        or len(header["sha256"]) != 64
    ):
        raise ValueError("Unexpected network or Table 9 inference settings")
    if step != 80000:
        first = selected(budget, STUDY, method, keys(1), strict=True)
        if tuple(first[1]) != keys(1):
            raise ValueError("Incomplete initial prediction panel")
        compare_prefix(first, (header, rows), method)
    return header["sha256"], rows


def summarize(series, n, draws=2000):
    """Average RMSE over repeats before computing the geometric mean across settings."""
    if n not in REPS or set(series) != set(STAGES) or len({h for h, _ in series.values()}) != 3:
        raise ValueError("Expected three different networks and a registered prediction grid")
    cases = list(grid(STUDY, n))
    if any(tuple(r) != keys(n) for h, r in series.values()):
        raise ValueError("Mismatched or missing Table 9 inputs")
    matched, values = {}, {}
    for step, (digest, rows) in series.items():
        errors = np.empty((n, PER_REPEAT))
        for i, c in enumerate(cases):
            row = json.loads(rows[c.key])
            if (
                i // PER_REPEAT != c.rep
                or any(row[k] != v for k, v in c.metadata().items())
                or row["model"] != digest[:16]
                or row["step"] != step
                or row["method"] != STAGES[step]
                or row["draws"] != 64
                or not row["fingerprint"]
                or not row["test_fingerprint"]
                or row["rmse"] != row["bma_rmse"]
                or not 0 < row["rmse"] < math.inf
                or not 0 < row["ratio_noise"] < math.inf
            ):
                raise ValueError(f"Different prediction protocol at {c.key}")
            pair = (row["fingerprint"], row["test_fingerprint"], row["active"])
            noise = row["rmse"] / row["ratio_noise"]
            ref, scale = matched.setdefault(c.key, (pair, noise))
            if pair != ref or not math.isclose(scale, noise, rel_tol=1e-12):
                raise ValueError(f"Unpaired prediction data at {c.key}")
            errors[c.rep, i % PER_REPEAT] = row["rmse"]
        values[step] = errors
    result = []
    for a, b in PAIRS:
        x, y = values[a], values[b]
        first, second = x.mean(axis=0), y.mean(axis=0)
        result.append(
            dict(
                first=a,
                second=b,
                first_weights=series[a][0],
                second_weights=series[b][0],
                repeats=n,
                settings=PER_REPEAT,
                cases=n * PER_REPEAT,
                setting_wins=int((first < second).sum()),
                setting_ties=int((first == second).sum()),
                case_wins=int((x < y).sum()),
                case_ties=int((x == y).sum()),
                **bootstrap(first / second, ("prediction_training", a, b, n), draws, geo=True),
            )
        )
    return result


def evaluate(primary, budget, extended, folder, out):
    design = json.loads((folder / "design.json").read_bytes())
    n = design["repeats"]
    if n not in REPS or design != dict(repeats=n, settings=PER_REPEAT, draws=64):
        raise ValueError("Unknown prediction training comparison")
    if (folder / STUDY / "large.jsonl").exists() == (n == 50):
        raise ValueError("Unexpected source for large-model predictions")
    sources = {80000: primary, 4000: extended, 6000: extended if n == 50 else folder}
    series = {step: read_group(base, budget, step, n) for step, base in sources.items()}
    write_csv(out / FILE, summarize(series, n))
    return [dict(panel="prediction_training", cases=n * PER_REPEAT, planned=7200, complete=n == 50)]
