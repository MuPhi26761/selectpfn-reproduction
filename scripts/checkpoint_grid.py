"""Extend archived seed-zero evaluations to the 7,200 cases in the first table.

This is a secondary analysis. The grid, checkpoints and baselines are fixed
before running the extensions. An interim checkpoint is never counted as
a trained paper model. Bootstrap intervals condition on these fitted models.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scripts.budget_panel import eligible, put, selected
from scripts.check_runs import audit
from scripts.learning_curve import (
    MODEL,
    STEPS,
    check_header,
    match_cases,
    verified_model,
)
from selectpfn.bench import recover
from selectpfn.budget import record_count
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

STUDY = "main"
MAIN = Path("runs/trajectory")
EARLY = Path("runs/interim/step-36662/results")
MEASURES = ("auprc", "auroc", "exact", "tpr", "fdp")
CONTROLS = (
    "bart",
    "dart",
    "dc",
    "enet",
    "gpard",
    "group",
    "hsic",
    "lasso",
    "lassonet",
    "mcp",
    "scad",
    "sparse",
)
ESTIMATES = "full_main_grid.csv"
CONTRASTS = "full_main_contrasts.csv"
BLOCKS = "full_main_blocks.csv"
ABLATION = "ablation_by_design.csv"
DESIGN_PLAN = "main_designs.json"
DESIGN_GROUPS = ["ABCD", "ABC", "A", "B", "C", "D"]
DESIGN_REPORT = "main_designs.csv"
TABLE1 = "main_intervals.csv"


def check_nested(anchor, grid, *, completed=False):
    """Keep every original row, even the timing, unchanged."""
    a, first = selected(anchor, STUDY, MODEL, eligible(STUDY, "balanced", MODEL), strict=True)
    wanted = eligible(STUDY, "paper", MODEL)
    b, rows = selected(grid, STUDY, MODEL, wanted, strict=True)
    if not a or len(first) != record_count(STUDY, "balanced") or b != a:
        raise ValueError("The initial and expanded panels must use identical model settings")
    if any(rows.get(k) != v for k, v in first.items()):
        raise ValueError("The original observations changed")
    if list(rows) != list(wanted[: len(rows)]) or (completed and len(rows) != len(wanted)):
        raise ValueError("The expanded panel is missing observations")
    return a, rows


def prepare(k):
    identity = verified_model(k)
    if k == 36662:
        spec, records = selected(EARLY, STUDY, MODEL, eligible(STUDY, "paper", MODEL), strict=True)
        check_header(spec, k, STUDY, identity)
        if len(records) != record_count(STUDY, "paper"):
            raise ValueError("The previously completed intermediate grid is incomplete")
        return EARLY, EARLY, len(records)
    src = MAIN / f"step-{k}/results"
    dest = MAIN / f"step-{k}/main-grid"
    target = dest / "main/main-0.jsonl"
    if not target.exists():
        meta, group = selected(src, STUDY, MODEL, eligible(STUDY, "balanced", MODEL), strict=True)
        if len(group) != record_count(STUDY, "balanced"):
            raise ValueError("Complete the balanced set before extending it")
        check_header(meta, k, STUDY, identity)
        put(dest, STUDY, MODEL, meta, group)
    recover(target)
    meta, panel = check_nested(src, dest)
    check_header(meta, k, STUDY, identity)
    return src, dest, len(panel)


def run(steps, minutes=0.0):
    if not math.isfinite(minutes) or minutes < 0:
        raise ValueError("Use a nonnegative duration")
    until = time.monotonic() + 60 * minutes
    for k in steps:
        print(k, "main", record_count(STUDY, "balanced"), "to", record_count(STUDY, "paper"), flush=True)
        if not minutes:
            continue
        if time.monotonic() >= until:
            return
        src, dest, n = prepare(k)
        if n == record_count(STUDY, "paper"):
            continue
        left = (until - time.monotonic()) / 60
        if left <= 0:
            return
        checkpoint = Path(f"runs/colab/main-0-paper-{k}/paper/checkpoints/main-0/latest.pt")
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "selectpfn.evaluate",
                "--checkpoint",
                str(checkpoint),
                "--root",
                str(dest),
                "--study",
                "main",
                "--panel",
                "paper",
                "--precision",
                "bf16",
                "--device",
                "mlx",
                "--packed",
                "--draws",
                "64",
                "--max-cells",
                "60000",
                "--minutes",
                str(left),
            ],
            check=True,
        )
        _, group = check_nested(src, dest)
        print("Verified", k, len(group), flush=True)
        if len(group) < record_count(STUDY, "paper"):
            return


def freeze(live, frozen):
    """Verify nestedness against the exact frozen 720-case panel including its metadata."""
    checked = {}
    for k in STEPS:
        source = live / f"step-{k}/main-grid"
        if not (source / "main/main-0.jsonl").is_file():
            continue
        anchor = frozen / f"step-{k}"
        desired = eligible(STUDY, "paper", MODEL)
        spec, rows = selected(source, STUDY, MODEL, desired)
        if len(rows) != len(desired):
            continue
        target = frozen / f"full-{k}"
        identity = json.loads((anchor / "identity.json").read_text())
        check_header(spec, k, STUDY, identity)
        put(target, STUDY, MODEL, spec, rows)
        check_nested(anchor, target, completed=True)
        checked[k] = audit(target, verify_rounding=True)
    if checked:
        # Older archives predate the post hoc decomposition and keep their original inventory.
        (frozen / DESIGN_PLAN).write_text(json.dumps(DESIGN_GROUPS) + "\n")
    return checked


def vectorize(records, reference, method, *, control=False):
    """Test dataset identity before reducing records to scalar statistics."""
    if set(records) != set(reference):
        raise ValueError("Mismatched samples")
    rows = [json.loads(records[key]) for key in reference]
    if any(r["method"] != method for r in rows):
        raise ValueError("Mixed models")
    ref = list(reference.values())
    if control:
        for a, b in zip(ref, rows, strict=True):
            for key in ("key", "data_seed", "fingerprint", "n", "p"):
                if not b.get(key) or a[key] != b[key]:
                    raise ValueError(f"Control task mismatch at {a['key']}")
            if "active" in b and a["active"] != b["active"]:
                raise ValueError("Active variables differ")
    else:
        match_cases("main", ref, rows)
    values = {}
    for metric in MEASURES:
        if not any(metric in r for r in rows) and control and metric not in ("auprc", "auroc"):
            continue
        x = np.asarray([r[metric] for r in rows], float)
        if not np.isfinite(x).all() or (x < 0).any() or (x > 1 + 1e-12).any():
            raise ValueError("Invalid performance value")
        values[metric] = x
    return values


def estimates(measures, is_initial, designs):
    for group in ["all", *"ABCD"]:
        idx = np.ones(len(is_initial), dtype=bool) if group == "all" else designs == group
        a, b = idx & is_initial, idx & ~is_initial
        if not a.any() or not b.any():
            raise ValueError("Both samples must cover every design")
        for metric, x in measures.items():
            prior, extra, whole = (float(np.mean(x[mask])) for mask in [a, b, idx])
            if not np.isclose(prior * a.sum() + extra * b.sum(), whole * idx.sum(), atol=1e-10, rtol=1e-12):
                raise ValueError("Case-weighted estimate disagrees")
            yield dict(
                group=group,
                metric=metric,
                initial_cases=int(a.sum()),
                additional_cases=int(b.sum()),
                full_cases=int(idx.sum()),
                initial=prior,
                additional=extra,
                full=whole,
                change=whole - prior,
            )


def main_intervals(models, keys, draws):
    """Rebuild the five Table 1 intervals with the same case order and RNG keys as Ledger."""
    if len(keys) != 7200 or len(set(keys)) != len(keys) or draws < 2:
        raise ValueError("Table 1 requires all 7,200 unique datasets and resampling")
    order = np.asarray(sorted(range(len(keys)), key=keys.__getitem__))
    for step in (4000, *STEPS):
        label = MODEL if step == 4000 else f"paper-{step}"
        if label not in models:
            continue
        series = models[label]
        if set(series) != set(MEASURES):
            raise ValueError(f"Missing Table 1 measures at {step}")
        for metric in MEASURES:
            values = np.asarray(series[metric], dtype=float)
            if (
                values.shape != (7200,)
                or not np.isfinite(values).all()
                or np.any((values < 0) | (values > 1 + 1e-12))
            ):
                raise ValueError(f"Invalid Table 1 sample at {step}/{metric}")
            if metric == "exact" and not np.isin(values, [0, 1]).all():
                raise ValueError("Exact recovery must be binary per dataset")
            yield dict(
                method=label,
                step=step,
                metric=metric,
                cases=len(keys),
                draws=draws,
                final=step == 80000,
                **bootstrap(values[order], (1, MODEL, metric), draws),
            )


def contrasts(models, pairs, draws):
    for method, baseline in pairs:
        if method not in models or baseline not in models:
            continue
        a, b = models[method], models[baseline]
        for metric in MEASURES:
            if metric not in a or metric not in b:
                continue
            x, y = a[metric], b[metric]
            if x.shape != y.shape or x.ndim != 1:
                raise ValueError("Cannot resample different samples")
            # Draw the *same* case indices for all outcomes of a contrast.
            stats = bootstrap(x - y, ("full-main", method, baseline), draws)
            if not np.isclose(stats["estimate"], x.mean() - y.mean(), rtol=1e-11, atol=1e-12):
                raise ValueError("Inconsistent paired effect")
            yield dict(
                method=method,
                baseline=baseline,
                metric=metric,
                cases=len(x),
                value=float(x.mean()),
                baseline_value=float(y.mean()),
                **stats,
            )


def ablation_by_design(models, designs, draws):
    """Table 5 diagnostic, holding the update count and simulated cases fixed."""
    pair = (MODEL, "ablation")
    if "ablation" not in models:
        return
    designs = np.asarray(designs)
    if designs.ndim != 1 or set(designs) != set("ABCD"):
        raise ValueError("Expected the four main designs")
    labels, sizes = np.unique(designs, return_counts=True)
    if not np.all(sizes == sizes[0]):
        raise ValueError("Unbalanced ablation grid")
    for group in ["all", *labels.tolist()]:
        mask = designs == group if group != "all" else np.ones(len(designs), bool)
        by_design = {m: {k: x[mask] for k, x in models[m].items()} for m in pair}
        for row in contrasts(by_design, [pair], draws):
            yield dict(group=group, **row)


def replicate_blocks(ref, initial, models, pairs):
    """Describe all ten disjoint 720-case panels with identical design balance."""
    cases = list(ref.values())
    reps = np.asarray([r["rep"] for r in cases])
    cells = [tuple(r[k] for k in ("design", "n", "p", "rho", "snr")) for r in cases]
    if (
        reps.dtype.kind not in "iu"
        or set(reps) != set(range(50))
        or len(cases) != 7200
        or len(set(cells)) != 144
        or len(set(zip(cells, reps, strict=True))) != len(cases)
        or not np.array_equal(reps < 5, initial)
    ):
        raise ValueError("The 144-setting grid or initial replicate block changed")
    blocks = reps // 5
    comparisons = [(name, "") for name in models] + list(pairs)
    for method, baseline in comparisons:
        if method not in models or (baseline and baseline not in models):
            continue
        for metric, x in models[method].items():
            if baseline and metric not in models[baseline]:
                continue
            vals = x - models[baseline][metric] if baseline else x
            means = np.array([vals[blocks == j].mean() for j in range(10)])
            if not np.isclose(means.mean(), vals.mean(), atol=1e-12, rtol=0):
                raise ValueError("Block summaries disagree with the full panel")
            yield dict(
                method=method,
                baseline=baseline,
                metric=metric,
                block_cases=720,
                full_cases=7200,
                full=float(vals.mean()),
                minimum=float(means.min()),
                maximum=float(means.max()),
                sd=float(means.std(ddof=1)),
                positive=int((means > 0).sum()) if baseline else "",
                negative=int((means < 0).sum()) if baseline else "",
                tied=int((means == 0).sum()) if baseline else "",
                **{f"rep_{5 * i:02d}_{5 * i + 4:02d}": float(v) for i, v in enumerate(means)},
            )


def evaluate(budget, extended, trajectory, controls, out, draws=2000, interim=None):
    """Recompute from records without loading weights or using a printed paper value."""
    if not (extended / "main/main-0.jsonl").exists():
        return []
    _, primary = check_nested(budget, extended, completed=True)
    keys = eligible(STUDY, "paper", MODEL)
    small = set(eligible(STUDY, "balanced", MODEL))
    ref = {key: json.loads(primary[key]) for key in keys}
    initial = np.asarray([k in small for k in keys])
    designs = np.asarray([r["design"] for r in ref.values()])
    models, rows, panels = {}, [], []

    def add(label, name, step, origin, records, control=False):
        x = vectorize(records, ref, name, control=control)
        models[label] = x
        for row in estimates(x, initial, designs):
            rows.append(dict(method=label, origin=origin, step=step, **row))

    for m in (MODEL, "main-1", "main-2", "ablation", "large"):
        if (extended / f"main/{m}.jsonl").is_file():
            spec, group = selected(extended, STUDY, m, keys, strict=True)
            add(m, m, spec["step"], "reduced", group)
    for m in CONTROLS:
        spec, group = selected(controls, STUDY, m, keys)
        if len(group) == len(keys):
            add(m, m, "", "control", group, control=True)
    pairs = [(MODEL, m) for m in ("ablation", "large", "main-1", "main-2", *CONTROLS)]
    for i, k in enumerate(STEPS):
        source = interim if k == 36662 and interim else trajectory / f"full-{k}"
        if not source.is_dir():
            continue
        anchor = trajectory / f"step-{k}"
        spec, group = check_nested(anchor, source, completed=True)
        identity = json.loads((anchor / "identity.json").read_text())
        check_header(spec, k, STUDY, identity)
        for key, raw in group.items():
            row = json.loads(raw)
            if row["step"] != k or row["model"] != identity["weights"][:16]:
                raise ValueError(f"Wrong checkpoint for {key}")
        label = f"paper-{k}"
        add(label, MODEL, k, "final" if k == 80000 else "interim", group)
        pairs.extend((label, m) for m in (MODEL, *CONTROLS))
        if i > 0:
            pairs.append((label, f"paper-{STEPS[i - 1]}"))
        panels.append(dict(panel=f"full_main_{k}", cases=len(group), planned=len(keys), complete=True))
    write_csv(out / ESTIMATES, rows)
    if (trajectory / DESIGN_PLAN).is_file():
        from scripts.design_contributions import checkpoint_designs

        if json.loads((trajectory / DESIGN_PLAN).read_text()) != DESIGN_GROUPS:
            raise ValueError("Unexpected group definitions for the Table 1 comparison")
        decomposition = checkpoint_designs(rows)
        if not decomposition or [r["designs"] for r in decomposition] != DESIGN_GROUPS * len(panels):
            raise ValueError("Missing or repeated main grid in the Table 1 comparison")
        write_csv(out / DESIGN_REPORT, decomposition)
        write_csv(out / TABLE1, list(main_intervals(models, keys, draws)))
    write_csv(out / BLOCKS, list(replicate_blocks(ref, initial, models, pairs)))
    if "ablation" in models:
        matched = [r for r in rows if r["method"] in (MODEL, "ablation") and r["group"] == "all"]
        if len({r["step"] for r in matched}) != 1:
            raise ValueError("The main and ablation schedules must match")
        write_csv(out / ABLATION, list(ablation_by_design(models, designs, draws)))
    paired = list(contrasts(models, pairs, draws))
    if paired:
        write_csv(out / CONTRASTS, paired)
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int, choices=STEPS, nargs="+")
    parser.add_argument("--minutes", type=float, default=0)
    args = parser.parse_args()
    run(args.steps, args.minutes)
