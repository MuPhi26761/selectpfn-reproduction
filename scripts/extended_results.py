"""Compare nested analysis samples for a fixed, already trained model.

Only complete extensions enter this diagnostic. The added cases do not
replace the initial panel. The two panels have identical scores on their
intersection, verified by byte comparison of the raw JSONL rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.budget_analysis import METRICS, RATIOS
from scripts.budget_panel import eligible, put, selected
from scripts.check_runs import audit
from scripts.extend_panel import GROUPS, descriptor, verify
from selectpfn.bench import parts
from selectpfn.budget import record_count
from selectpfn.report import write_csv
from selectpfn.statistics import calibration, gp_comparison, paired

FILENAME = "extended_results.csv"


def jobs():
    for group, members in GROUPS.items():
        for study, method in members:
            yield group, descriptor(study, method)


def freeze(base: Path, live: Path, dest: Path):
    """Collect complete, verified runs. Omit work in progress."""
    if dest.exists():
        raise FileExistsError("Use a new destination for the extension snapshot")
    # The sign check already has all 20 swaps in the reduced panel.
    if (base / "sign/knockoff.jsonl").exists():
        keys = eligible("sign", "paper", "knockoff")
        sign_meta, swaps = selected(base, "sign", "knockoff", keys, strict=True)
        if len(swaps) == len(keys):
            put(dest, "sign", "knockoff", sign_meta, swaps)
    for _, job in jobs():
        st, m = job["study"], job["method"]
        if not (live / st / (m + ".jsonl")).exists():
            continue
        desired = eligible(st, "paper", m)
        meta, records = selected(live, st, m, desired)
        if len(records) != len(desired):
            continue
        put(dest, st, m, meta, records)
        verify(base, dest, job)
    if dest.is_dir():
        return audit(dest, verify_rounding=True)


def summarize(study, method, data, controls):
    if study in ("support", "prediction", "support_predict", "knockoff"):
        # The two knockoff constructions share the same underlying task.
        # Keep their point estimates separate to preserve the original strata.
        summary = {}
        groups = [("", data)]
        if study == "knockoff":
            groups = [
                (f"{kind}_{size}_", [r for r in data if r["type"] == kind and r["group"] == size])
                for kind in ("exact", "second")
                for size in ("small", "big")
            ]
            if any(not group for _, group in groups) or sum(len(g) for _, g in groups) != len(data):
                raise ValueError("Incomplete knockoff strata")
        for prefix, group in groups:
            for name in METRICS[study]:
                scores = np.asarray([r[name] for r in group], float)
                if name in RATIOS and (scores <= 0).any():
                    raise ValueError("Expected positive error")
                summary[prefix + name] = float(
                    np.exp(np.log(scores).mean()) if name in RATIOS else scores.mean()
                )
        return summary
    if study in ("main", "known", "low", "sweep"):
        metrics = {
            "main": ("auprc", "exact", "tpr", "fdp"),
            "known": ("auprc", "fdp"),
            "low": ("auprc", "tpr", "fdp"),
            "sweep": ("auprc", "hit34", "hit12"),
        }[study]
        return {k: float(np.mean([r[k] for r in data])) for k in metrics}
    if study == "response":
        base = list(parts(controls / "response/tab_all.jsonl"))
        pairs = list(paired(data, base))
        if len(pairs) != len(data) or any(r["ensemble"] != 8 for _, r in pairs):
            raise ValueError("Missing real-response comparison")
        return dict(
            null_share=float(np.mean([r["null_share"] for r in data])),
            tab_ratio=float(np.exp(np.mean([np.log(a["rmse"] / b["rmse"]) for a, b in pairs]))),
        )
    if study == "gp":
        exact = list(parts(controls / "numerics/gp.jsonl"))
        stats, _ = gp_comparison(exact, data, method)
        if len(stats["agreement"]) != len(data):
            raise ValueError("Missing exact GP comparison")
        return {k: float(np.mean(stats[k])) for k in ("mae", "agreement", "nll_gap")}
    if study == "calibration":
        outcome = calibration(sorted(data, key=lambda r: r["key"]), 10)["summary"]
        return {k: outcome[k] for k in ("ece", "auprc")}
    raise ValueError(study)


def split_metrics(study, method, initial, full, controls):
    new = [json.loads(raw) for k, raw in full.items() if k not in initial]
    if not new or not initial or any(full.get(k) != raw for k, raw in initial.items()):
        raise ValueError("Expected an identical initial panel and additional cases")
    original = [json.loads(raw) for raw in initial.values()]
    both = [json.loads(raw) for raw in full.values()]
    a, b, c = (summarize(study, method, group, controls) for group in (original, new, both))
    for metric, value in a.items():

        def n(rows):
            if study != "knockoff":
                return len(rows)
            return sum(metric.startswith(f"{r['type']}_{r['group']}_") for r in rows)

        n_a, n_b, n_c = n(original), n(new), n(both)
        if not np.isfinite([value, b[metric], c[metric]]).all():
            raise ValueError("Undefined comparison")
        # ECE and calibration AUPRC are pooled over predictor pairs. Their
        # bins and ranks can change upon pooling. Other metrics are case means.
        if study != "calibration":
            x, y, z = value, b[metric], c[metric]
            if metric == "tab_ratio" or metric in RATIOS:
                x, y, z = np.log([x, y, z])
            if not np.isclose(x * n_a + y * n_b, z * n_c, rtol=1e-12, atol=1e-10):
                raise ValueError("The two disjoint groups do not recover the overall estimate")

        yield dict(
            study=study,
            method=method,
            metric=metric,
            initial_cases=n_a,
            additional_cases=n_b,
            full_cases=n_c,
            initial=value,
            additional=b[metric],
            full=c[metric],
            change=c[metric] - value,
        )


def evaluate(base, extended, controls, out):
    entries = []
    coverage = []
    seen = set()
    if (extended / "sign/knockoff.jsonl").exists():
        keys = eligible("sign", "paper", "knockoff")
        original = selected(base, "sign", "knockoff", keys, strict=True)
        copied = selected(extended, "sign", "knockoff", keys, strict=True)
        if original != copied or len(original[1]) != len(keys):
            raise ValueError("The sign check must be reused unchanged")
        seen.add(("sign", "knockoff"))
    for group, job in jobs():
        st, m = job["study"], job["method"]
        if not (extended / st / (m + ".jsonl")).is_file():
            continue
        meta, first, full = verify(base, extended, job)
        target = record_count(st, "paper")
        if len(full) != target:
            raise ValueError("Only complete extra grids can be reported")
        seen.add((st, m))
        for row in split_metrics(st, m, first, full, controls):
            entries.append(dict(group=group, **row, step=meta["step"], sha256=meta["sha256"]))
        coverage.append(dict(panel=f"replicates_{st}_{m}", cases=len(full), planned=target, complete=True))
    if {(f.parent.name, f.stem) for f in extended.glob("*/*.jsonl")} != seen:
        raise ValueError("Unknown extension dataset")
    if entries:
        write_csv(out / FILENAME, entries)
    return coverage
