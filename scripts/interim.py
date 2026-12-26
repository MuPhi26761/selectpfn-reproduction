"""Audit the saved 36,662-step main model independently of completed schedules.

The precision panel is an earlier, independent forward pass over the first
replicate of each of the two simulation grids. Match every shared probability
to the saved vector and record changes instead of silently overwriting a fit.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from selectpfn.bench import parts
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

ROOT = Path("output/verification")
PANEL = ROOT / "precision/main-0-36662-mlx"
MEASURES = ("auprc", "auroc", "tpr", "fdp", "exact", "selected")
RANKING = ("main", "low", "known", "support", "sweep")


def evaluate(root, out=ROOT, panel=PANEL):
    previous = json.loads((panel / "config.json").read_text())["bf16"]
    if previous["full_schedule"] or previous["step"] != 36662 or previous["config"]["steps"] != 80000:
        raise ValueError("Expected the interrupted main model")
    priors = {(r["study"], r["key"]): r for r in parts(panel / "rows.jsonl")}
    if len(priors) != 192:
        raise ValueError("Incomplete reference panel")
    summary = []
    comparisons = []
    for path in sorted(root.glob("*/main-0.jsonl")):
        study = path.parent.name
        spec = json.loads(path.with_suffix(".meta.json").read_text())
        if spec["study"] != study or any(previous[k] != spec.get(k) for k in previous):
            raise ValueError(f"Different checkpoint or settings for {study}")
        if study not in RANKING:
            continue
        expected = list(grid(study))
        records = list(parts(path))
        if [r["key"] for r in records] != [c.key for c in expected[: len(records)]]:
            raise ValueError(f"Nonconsecutive dataset sequence for {study}")
        for r in records:
            if r["step"] != spec["step"] or r["model"] != spec["sha256"][:16]:
                raise ValueError(f"Incorrect model for {r['key']}")
            ref = priors.get((study, r["key"]))
            if ref:
                if (ref["fingerprint"], ref["active"]) != (r["fingerprint"], r["active"]):
                    raise ValueError(f"Dataset mismatch for {r['key']}")
                a, b = np.array(ref["bf16"]["q"]), np.array(r["q"])
                comparisons.append(
                    dict(
                        study=study,
                        key=r["key"],
                        variables=len(a),
                        changed_decisions=int(np.count_nonzero((a > 0.5) != (b > 0.5))),
                        max_abs_change=float(np.max(np.abs(a - b))),
                        changed_scores=int(np.count_nonzero(a != b)),
                    )
                )
        totals = Counter(c.design for c in expected)
        for design, planned in [("all", len(expected)), *sorted(totals.items())]:
            subset = [r for r in records if design == "all" or r["design"] == design]
            if not subset:
                continue
            for metric in MEASURES:
                values = [r[metric] for r in subset]
                stats = bootstrap(values, ("interim-36662", study, design, metric))
                summary.append(
                    dict(
                        study=study,
                        design=design,
                        cases=len(values),
                        planned=planned,
                        complete_grid=len(values) == planned,
                        metric=metric,
                        estimate=stats["estimate"],
                        lo=stats.get("lo"),
                        hi=stats.get("hi"),
                        step=spec["step"],
                        full_schedule=False,
                        sha256=spec["sha256"],
                    )
                )
    if not summary:
        raise ValueError("No intermediate ranking observations")
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "interim.csv", summary)
    if comparisons:
        write_csv(out / "interim_recheck.csv", comparisons)
    return summary, comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    results, checked = evaluate(args.root, args.out)
    for item in results:
        if item["design"] == "all" and item["metric"] == "auprc":
            print(item["study"], item["cases"], item["estimate"], flush=True)
    print(
        "Repeated datasets",
        len(checked),
        "changed scores",
        sum(z["changed_scores"] for z in checked),
        "changed decisions",
        sum(z["changed_decisions"] for z in checked),
    )
