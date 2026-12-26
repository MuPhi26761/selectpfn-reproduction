"""Replay held-out data rows and independently solve the oracle regression with QR."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from selectpfn.bench import parts, recover
from selectpfn.data import DEFAULT_TEST, Case, dataset
from selectpfn.power import battery_sample


def replay(row):
    c = Case(**{k: row[k] for k in ("design", "n", "p", "rho", "snr", "rep", "source")})
    data = dataset(c, m=DEFAULT_TEST)
    train = data.fingerprint()
    test = data.test_fingerprint()
    if train != row["fingerprint"] or c.key != row["key"]:
        raise ValueError(f"Training cases differ at {c.key}")
    item = dict(key=c.key, fingerprint=train, test_fingerprint=test, held_out=len(data.ytest))
    if row["method"] == "ols":
        # Separate solver from the SVD used in the original experiment.
        xa = data.X[:, data.active]
        xq = data.test[:, data.active]
        q, r = np.linalg.qr(np.column_stack([np.ones(len(xa)), xa]), mode="reduced")
        coef = solve_triangular(r, q.T @ data.y)
        pred = coef[0] + xq @ coef[1:]
        error = np.linalg.norm(pred - data.ytest) / math.sqrt(len(xq))
        item.update(rmse_qr=error, ratio_qr=error / data.sigma)
    return item


def exercise(root, out, fraction, battery_floor):
    if not 0 < fraction <= 1:
        raise ValueError("Invalid active fraction")
    path = out / "held_out.jsonl"
    out.mkdir(exist_ok=True, parents=True)
    recover(path)
    seen = {r["key"]: r for r in parts(path)}
    records = defaultdict(list)
    for study in ("response", "support"):
        for f in sorted((root / study).glob("*.jsonl")):
            for r in parts(f):
                if "rmse" in r and (study == "response" or r["method"] == "ols"):
                    records[r["key"]].append(r)
    report = dict(
        datasets=0,
        legacy_rows=0,
        verified_test_hashes=0,
        oracle_cases=0,
        real_splits=0,
        max_abs_rmse_error=0.0,
        max_abs_ratio_error=0.0,
    )
    checkpoint = time.monotonic()
    elapsed = 0.0
    with path.open("a", buffering=1) as log:
        for i, (k, rows) in enumerate(records.items(), 1):
            t = time.monotonic()
            if k not in seen:
                row = replay(rows[0])
                log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                seen[k] = row
            row = seen[k]
            report["datasets"] += 1
            if "rmse_qr" not in row:
                report["real_splits"] += 1
            for v in rows:
                if (
                    v["fingerprint"] != row["fingerprint"]
                    or v.get("test_fingerprint", row["test_fingerprint"]) != row["test_fingerprint"]
                ):
                    raise ValueError("Source mismatch for " + k)
                report["legacy_rows" if "test_fingerprint" not in v else "verified_test_hashes"] += 1
                if v["method"] == "ols":
                    report["oracle_cases"] += 1
                    for a, b, tag in (
                        ("rmse", "rmse_qr", "max_abs_rmse_error"),
                        ("ratio_noise", "ratio_qr", "max_abs_ratio_error"),
                    ):
                        delta = abs(v[a] - row[b])
                        if delta > 1e-10:
                            raise ValueError(f"{k} {a} differs by {delta}")
                        report[tag] = max(delta, report[tag])
            elapsed += time.monotonic() - t
            if i % 500 == 0:
                print(i, len(records), flush=True)
            if time.monotonic() - checkpoint > 50:
                checkpoint = time.monotonic()
                sample = battery_sample() if battery_floor else None
                if sample and sample[0] <= battery_floor and sample[2] < 0:
                    print("Pausing replay to conserve battery.", flush=True)
                    return
            if fraction < 1 and elapsed > 0.03:
                time.sleep(elapsed * (1 / fraction - 1))
                elapsed = 0.0
    report.update(
        test_rows=sum(x["held_out"] for x in seen.values()),
        detail="Historical exports without a test hash were replayed with the case RNG. The QR re-fit checks the original OLS metrics. Real split replay establishes the keyed test rows only.",
    )
    print(json.dumps(report, indent=2))
    (out / "held_out.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("output/verification"))
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--battery-floor", type=int, default=0)
    args = p.parse_args()
    exercise(args.root, args.out, args.fraction, args.battery_floor)
