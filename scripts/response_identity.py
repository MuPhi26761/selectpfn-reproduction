"""Verify every held-out split used for the real responses of Table 13.

The original TabPFN run did not log test digests for its earliest cases.
Use replays only for those cases and require bit-identical reported scores.
No raw data, fitted model or inference library is needed for the replay.
"""

from __future__ import annotations

import json
import math

import numpy as np

from scripts.budget_panel import selected, verified_response_rerun
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

TABLE = "response_pairs.csv"
PLAN = {"study": "response", "models": ["main-0", "large"], "draws": 64, "ensemble": 8, "cases": 350}


def baseline(root, replay, cases):
    keys = list(cases)
    spec, rows = selected(root, "response", "tab_all", keys, strict=True)
    if not spec or spec.get("ensemble") != 8 or spec.get("options") or list(rows) != keys:
        raise ValueError("Incomplete eight-estimator TabPFN comparison")
    missing = {k: v for k, v in rows.items() if not json.loads(v).get("test_fingerprint")}
    if missing:
        if replay is None:
            raise ValueError("Missing historical test digests")
        repeated, count = verified_response_rerun(spec, missing, replay, list(missing))
        if count != len(missing):
            raise ValueError("Incomplete TabPFN recheck")
        rows.update(repeated)
    result = {k: json.loads(v) for k, v in rows.items()}
    for k, r in result.items():
        if (
            r["method"] != "tab_all"
            or r["ensemble"] != 8
            or not 0 < r["rmse"] < math.inf
            or any(r[f] != v for f, v in cases[k].items())
            or not r["test_fingerprint"]
            or not r["fingerprint"]
        ):
            raise ValueError(f"Different response control for {k}")
    return result, set(missing)


def check(row, control, identity):
    for key in ("key", "n", "source", "columns", "data_seed", "fingerprint", "test_fingerprint"):
        if row[key] != control[key]:
            raise ValueError(f"Different response {key} at {row['key']}")
    if any(row[k] != identity[k] for k in ("key", "fingerprint", "test_fingerprint")):
        raise ValueError("Real-response data differ from the frozen source")
    q, boundary = np.asarray(row["q"]), int(identity["p"])
    if (
        row["columns"] != min(2 * boundary, 500)
        or q.shape != (row["columns"],)
        or not np.all((0 <= q) & (q <= 1))
        or row["draws"] != 64
        or not 0 < row["rmse"] == row["bma_rmse"] < math.inf
    ):
        raise ValueError("Invalid response scores or inference options")
    idx = np.flatnonzero(q > 0.5)
    nulls = int(np.sum(idx >= boundary))
    if (
        idx.tolist() != row["indices"]
        or len(idx) != row["selected"]
        or nulls != row["nulls"]
        or nulls / max(1, len(idx)) != row["null_share"]
    ):
        raise ValueError("Invalid selection of added predictors")
    return row["rmse"] / control["rmse"]


def evaluate(controls, replay, ranges, sources, out):
    cases = {c.key: c.metadata() for c in grid("response")}
    rows_by_key = {r["key"]: r for r in ranges}
    if len(cases) != PLAN["cases"] or len(ranges) != len(cases) or rows_by_key.keys() != cases.keys():
        raise ValueError("Different response grid")
    ref, historical = baseline(controls, replay, cases)
    summaries, coverage = [], []
    seen = set()
    for source, method, step in sources:
        header, raw = selected(source, "response", method, cases, strict=True)
        if len(raw) != len(cases):
            continue
        if (
            (method, step) in seen
            or header["step"] != step
            or header["draws"] != 64
            or header["full_schedule"] is not (step == 80000)
            or method not in PLAN["models"]
        ):
            raise ValueError("Unexpected Table 13 model or inference schedule")
        seen.add((method, step))
        results, ratios = {}, {}
        for key in sorted(cases):
            row = json.loads(raw[key])
            if (
                row["model"] != header["sha256"][:16]
                or row["method"] != method
                or row["step"] != step
                or any(row[k] != v for k, v in cases[key].items())
            ):
                raise ValueError("Incorrect real-response model, data or step")
            ratios[key] = check(row, ref[key], rows_by_key[key])
            results[key] = row
        for name in ["all", *sorted({r["source"] for r in results.values()})]:
            ids = [k for k in results if name == "all" or results[k]["source"] == name]
            v = np.asarray([ratios[k] for k in ids])
            tag = (13, method, "tab_ratio")
            stat = bootstrap(v, tag if name == "all" else (*tag, name), geo=True)
            summaries.append(
                dict(
                    model=method,
                    step=step,
                    source=name,
                    cases=len(ids),
                    historical_rechecks=sum(k in historical for k in ids),
                    lower_rmse=int(np.sum(v < 1)),
                    tied_rmse=int(np.sum(v == 1)),
                    empty=sum(results[k]["selected"] == 0 for k in ids),
                    selected=float(np.mean([results[k]["selected"] for k in ids])),
                    nulls=float(np.mean([results[k]["nulls"] for k in ids])),
                    null_share=float(np.mean([results[k]["null_share"] for k in ids])),
                    **stat,
                )
            )
        coverage.append(dict(panel=f"response_{method}_{step}", cases=len(raw), planned=350, complete=True))
    if not coverage:
        raise ValueError("No complete real-response panels")
    write_csv(out / TABLE, summaries)
    return coverage
