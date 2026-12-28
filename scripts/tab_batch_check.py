"""Verify grouping of the same 256 held-out queries for the Table 9 comparator.

Use two preselected 500-predictor simulations, one for each training size.
Compare every prediction and full record except elapsed time. The only
difference allowed between the two runs is the maximum query batch length.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from selectpfn import tab
from selectpfn.bench import evaluate, parts
from selectpfn.data import DEFAULT_TEST, grid
from selectpfn.power import paused

LIMITS = (60000, 200000)
TESTS = [("C", 100, 500, 0.5, 5, 1), ("D", 300, 500, 0.8, 1, 1)]
HEADER = dict(study="prediction", method="tab_all", options={}, ensemble=8, device="mlx", precision="fp32")
ROOT = Path("runs/tab-prediction-5/results")
REPORT = Path("output/verification/tab_prediction_chunk_check.json")


def without_time(r):
    return {k: v for k, v in r.items() if k != "seconds"}


def same_values(original, larger):
    if len(original) != 2 or len(larger) != 2:
        raise ValueError("Both full and oracle predictions are required")
    evidence = {}
    for tag, a, b in zip(("all", "oracle"), original, larger, strict=True):
        if (
            a.shape != (DEFAULT_TEST,)
            or b.shape != a.shape
            or a.dtype != b.dtype
            or not np.isfinite(a).all()
            or a.tobytes() != b.tobytes()
        ):
            raise ValueError(f"Different {tag} predictions after grouping")
        evidence[tag] = dict(
            length=len(a), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest()
        )
    return evidence


def remeasure(case, limit):
    predict = tab.predictions
    arrays = []

    def capture(model, x):
        pred = predict(model, x)
        arrays.append(pred.copy())
        return pred

    with (
        patch.dict(
            os.environ,
            TAB_DEVICE="mlx",
            TAB_METAL_PRECISION="fp32",
            MLX_ENABLE_TF32="0",
            TAB_ENSEMBLE="8",
            TAB_CHUNK_CELLS=str(limit),
        ),
        patch.object(tab, "predictions", capture),
    ):
        (row,) = evaluate((case, ["tab_all"], {}))
    print(case.key, limit, row["seconds"], row["rmse"], row["oracle_rmse"], flush=True)
    return row, arrays


def audit(root=ROOT):
    source = root / "prediction/tab_all.jsonl"
    if json.loads(source.with_suffix(".meta.json").read_bytes()) != HEADER:
        raise ValueError("Different ensemble, device or precision")
    records = list(parts(source))
    keys = [c for c in grid("prediction", 5)]
    if [r["key"] for r in records] != [c.key for c in keys[: len(records)]]:
        raise ValueError("Require one contiguous prediction panel")
    selected = {(c.design, c.n, c.p, c.rho, c.snr, c.rep): (c, r) for c, r in zip(keys, records)}
    comparisons = []
    for spec in TESTS:
        case, record = selected[spec]
        outputs = []
        for size in LIMITS:
            if paused(root) or paused(root / "prediction"):
                raise SystemExit(75)
            row, arrays = remeasure(case, size)
            if without_time(row) != without_time(record):
                raise ValueError("The complete result differs from the original saved case")
            outputs.append((arrays, row["seconds"]))
        (a, base), (b, wide) = outputs
        comparisons.append(
            dict(
                key=case.key,
                fingerprint=record["fingerprint"],
                test_fingerprint=record["test_fingerprint"],
                values=same_values(a, b),
                rmse=record["rmse"],
                oracle_rmse=record["oracle_rmse"],
                original_seconds=base,
                grouped_seconds=wide,
            )
        )
    return dict(
        header=HEADER,
        limits=LIMITS,
        comparisons=comparisons,
        identical=True,
        speedup=sum(r["original_seconds"] for r in comparisons)
        / sum(r["grouped_seconds"] for r in comparisons),
    )


if __name__ == "__main__":
    result = audit()
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("All predictions identical. Wall time ratio", result["speedup"], flush=True)
