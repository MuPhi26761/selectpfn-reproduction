"""Decompose the real-response criterion exactly by source and training size.

The multiplicative scale matters. Each source contributes its share of
the mean log RMSE ratio. Counterfactual removals are diagnostics only.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.budget import repetitions
from selectpfn.comparability import collect_witnesses
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import paired

FILES = ("response_breakdown.csv", "response_components.csv")


def metrics(row):
    x, y = row
    for field in ("key", "source", "columns", "n"):
        if x[field] != y[field]:
            raise ValueError(f"Different {field} at {x['key']}")
    if min(x["rmse"], y["rmse"]) <= 0:
        raise ValueError("A positive denominator and numerator are needed")
    if len(set(x["indices"])) != x["selected"] or x["columns"] % 2:
        raise ValueError("Invalid feature indices or incompletely augmented matrix")
    null = int(sum(j >= x["columns"] // 2 for j in x["indices"]))
    if null != x["nulls"] or x["null_share"] != null / max(1, x["selected"]):
        raise ValueError("Recorded null statistics differ from the selected set")
    return dict(
        log=float(np.log(x["rmse"] / y["rmse"])),
        rmse=x["rmse"],
        tab_rmse=y["rmse"],
        null_share=x["null_share"],
        nulls=x["nulls"],
        selected=x["selected"],
        zero=x["selected"] == 0,
    )


def decompose(records, method):
    n = len(records)
    details = []
    grouped = defaultdict(list)
    for x, y in records:
        a = metrics((x, y))
        for key in (("all", 0), (x["source"], 0), (x["source"], x["n"])):
            grouped[key].append(a)
    for (source, count), data in sorted(grouped.items()):
        avg = {key: float(np.mean([d[key] for d in data])) for key in data[0]}
        total = avg.pop("log")
        results = dict(
            method=method,
            source=source,
            n=count or "all",
            cases=len(data),
            ratio=float(np.exp(total)),
            mean_log_ratio=total,
            contribution=total * len(data) / n,
            **avg,
        )
        details.append(results)
    overall = next(z for z in details if z["source"] == "all")
    by_source = [z for z in details if z["source"] != "all" and z["n"] == "all"]
    compact = []
    for group in [by_source, [z for z in details if z["n"] != "all"]]:
        if not np.isclose(
            sum(z["contribution"] for z in group), overall["mean_log_ratio"], rtol=0, atol=1.0e-13
        ):
            raise ValueError(f"Failed to recover {method} geometric mean")
    for item in by_source:
        total = overall["mean_log_ratio"]
        value = item["contribution"]
        without = (total - value) * n / (n - item["cases"])
        compact.append(
            dict(
                method=method,
                source=item["source"],
                count=item["cases"],
                total=n,
                all_ratio=overall["ratio"],
                source_ratio=item["ratio"],
                contribution=value,
                log_share=value / total if abs(total) > 1e-12 else None,
                without_source=float(np.exp(without)),
                largest=value == max(z["contribution"] for z in by_source),
            )
        )
    return details, compact


def evaluate(root, dest, controls=None, reference=None, panel="paper"):
    eligible = {c.key for c in grid("response", repetitions("response", panel))}
    base = list(parts((controls or root) / "response/tab_all.jsonl"))
    if len(base) != len(eligible):
        return []
    if {r["key"] for r in base} != eligible or any(r["ensemble"] != 8 for r in base):
        raise ValueError(f"The complete eight-estimator TabPFN {panel} grid is required")
    check = {}
    if reference:
        with reference.open() as f:
            check = {
                r["row"]: float(r["measured"])
                for r in csv.DictReader(f)
                if r["table"] == "13"
                and r["metric"] == "tab_ratio"
                and r["statistic"] == "estimate"
                and r["measured"]
            }
    table = []
    summary = []
    all_methods = defaultdict(list)
    for folder in dict.fromkeys(path for path in (root, controls) if path):
        for file in sorted((folder / "response").glob("*.jsonl")):
            method = file.name.split(".")[0]
            if method != "tab_all":
                all_methods[method].extend(parts(file))
    with collect_witnesses(True):
        for method, rows in sorted(all_methods.items()):
            if len(rows) < len(eligible):
                continue
            if len(rows) != len(eligible) or {r["key"] for r in rows} != eligible:
                raise ValueError(f"Incomplete or duplicated grid {method}")
            pairs = sorted(paired(rows, base), key=lambda p: p[0]["key"])
            details, compact = decompose(pairs, method)
            if method in check and abs(compact[0]["all_ratio"] - check[method]) > 1.0e-12:
                raise ValueError("The independently recomputed ratio does not match the main table")
            table.extend(details)
            summary.extend(compact)
    if table:
        dest.mkdir(exist_ok=True, parents=True)
        for name, output in zip(FILES, (table, summary), strict=True):
            write_csv(dest / name, output)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--controls-root", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    for r in evaluate(a.root, a.dest, a.controls_root, a.reference):
        if r["largest"]:
            print(r["method"], r["source"], r["log_share"], r["all_ratio"], r["without_source"])
