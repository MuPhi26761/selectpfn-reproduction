"""Matched synthetic prediction checks for 1 and 5 of the 50 published replicates.

Keep the MLX TabPFN ensemble (8 components) separate from the one-component
feature permutation experiment. Never enlarge a panel with unmatched cases.
The first replicate is nested in the five-replicate extension.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scripts.budget_panel import put, selected
from scripts.check_runs import audit
from scripts.learning_curve import STEPS
from selectpfn.data import grid, seed
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap

STUDY = "prediction"
CONTROL = "tab_all"
FILE = "tab_prediction_pairs.csv"
REPEATS = (1, 5)
SPEC = {"replicates": list(REPEATS), "ensemble": 8, "draws": 64, "paper_replicates": 50}
CONTROL_HEADER = dict(method=CONTROL, study=STUDY, options={}, ensemble=8, device="mlx", precision="fp32")


def keys(reps):
    if reps not in REPEATS:
        raise ValueError("Use one or five complete replicates")
    return tuple(c.key for c in grid(STUDY, reps))


def candidates(budget, trajectory):
    yield "adapted", "main-0", 4000, budget
    yield "adapted", "large", 6000, budget
    for k in STEPS:
        yield f"step-{k}", "main-0", k, trajectory / f"step-{k}"


def compare_prefix(initial, extension, name):
    first, anchor = initial
    header, rows = extension
    if first != header or any(rows.get(key) != raw for key, raw in anchor.items()):
        raise ValueError(f"Different inference settings or initial records for {name}")


def frozen_prefix(anchor, source, dest, method):
    """Freeze exactly five repeats if complete, retaining the first one verbatim."""
    one, five = keys(1), keys(5)
    initial = selected(anchor, STUDY, method, one, strict=True)
    if len(initial[1]) != len(one):
        return False
    header, raw = selected(source, STUDY, method, five)
    if len(raw) != len(five):
        return False
    compare_prefix(initial, (header, raw), method)
    put(dest, STUDY, method, header, raw)
    return True


def freeze(budget, trajectory, dest, tab, adapted, full):
    """Only publish an extension if both the control and a model are complete."""
    if dest.exists():
        raise FileExistsError(dest)
    if not (budget / STUDY / "tab_all.jsonl").exists():
        return {}
    dest.mkdir(parents=True)
    dump(dest / "design.json", SPEC)
    proof = {}
    if len(selected(tab, STUDY, CONTROL, keys(5))[1]) < len(keys(5)):
        return proof
    for label, method, k, folder in candidates(budget, trajectory):
        if label != "adapted" and k != 80000:
            continue
        live = adapted if label == "adapted" else full
        if frozen_prefix(folder, live, dest / label, method):
            proof[label] = audit(dest / label, verify_rounding=True)
    if proof:
        if not frozen_prefix(budget, tab, dest / "control", CONTROL):
            raise ValueError("Incomplete first TabPFN replicate")
        proof["control"] = audit(dest / "control", verify_rounding=True)
    return proof


def paired_ratios(left, right, method, step, weights):
    """Check both the training data and the held-out rows, including the noise scale."""
    if not left or list(left) != list(right):
        raise ValueError("Expected identical ordered prediction cases")
    ratios = {"bma_tab": [], "oracle_tab_oracle": []}
    for key, raw in left.items():
        a, b = json.loads(raw), json.loads(right[key])
        for field in (
            "key",
            "design",
            "rep",
            "n",
            "p",
            "rho",
            "snr",
            "data_seed",
            "fingerprint",
            "test_fingerprint",
        ):
            if a.get(field) is None or a[field] != b.get(field):
                raise ValueError(f"Unpaired {field} in {key}")
        if a["key"] != key or not a["fingerprint"] or not a["test_fingerprint"]:
            raise ValueError(f"Missing data identity in {key}")
        if (a["method"], a["step"], a["model"], a["draws"]) != (method, step, weights[:16], 64):
            raise ValueError(f"Mixed SelectPFN models in {key}")
        if (b["method"], b["ensemble"], b["backend"], b["precision"]) != (CONTROL, 8, "mlx", "fp32"):
            raise ValueError(f"Wrong TabPFN ensemble in {key}")
        if b["method_seed"] != str(seed(key, CONTROL) % (2**31 - 1)):
            raise ValueError(f"Wrong TabPFN method seed in {key}")
        for row in (a, b):
            for field in ("rmse", "oracle_rmse", "ratio_noise"):
                if not math.isfinite(row[field]) or row[field] <= 0:
                    raise ValueError(f"Invalid prediction error for {key}")
        if a["rmse"] != a["bma_rmse"] or not math.isclose(
            a["rmse"] / a["ratio_noise"], b["rmse"] / b["ratio_noise"], rel_tol=1e-12
        ):
            raise ValueError(f"Different prediction target or noise level in {key}")
        ratios["bma_tab"].append(a["bma_rmse"] / b["rmse"])
        ratios["oracle_tab_oracle"].append(a["oracle_rmse"] / b["oracle_rmse"])
    return ratios


def evaluate(budget: Path, trajectory: Path, folder: Path, out: Path, draws=2000):
    if json.loads((folder / "design.json").read_text()) != SPEC:
        raise ValueError("Unexpected prediction study")
    summaries, coverage = [], []
    for reps in REPEATS:
        ids = keys(reps)
        target = budget if reps == 1 else folder / "control"
        control = selected(target, STUDY, CONTROL, ids, strict=True)
        if not control[1] and reps == 5:
            if any(folder.glob("*/prediction/*.jsonl")):
                raise ValueError("Model extension without control")
            continue
        if control[0] != CONTROL_HEADER or tuple(control[1]) != ids:
            raise ValueError("Incomplete TabPFN benchmark")
        if reps > 1:
            compare_prefix(selected(budget, STUDY, CONTROL, keys(1), strict=True), control, CONTROL)
        n_models = 0
        for label, method, step, origin in candidates(budget, trajectory):
            root = origin if reps == 1 else folder / label
            header, rows = selected(root, STUDY, method, ids, strict=True)
            if not rows or (reps == 1 and len(rows) < len(ids)):
                continue
            if tuple(rows) != ids:
                raise ValueError("Incomplete prediction extension")
            if reps > 1:
                first = selected(origin, STUDY, method, keys(1), strict=True)
                if tuple(first[1]) != keys(1) or (step != 80000 and label != "adapted"):
                    raise ValueError("Missing initial model or unexpected extension")
                compare_prefix(first, (header, rows), method)
            wanted = dict(
                step=step,
                draws=64,
                packed=True,
                device="mlx",
                precision="bf16",
                full_schedule=step == 80000,
            )
            if any(header.get(k) != v for k, v in wanted.items()) or len(header.get("sha256", "")) != 64:
                raise ValueError(f"Wrong prediction settings for {label}/{method}")
            stats = paired_ratios(rows, control[1], method, step, header["sha256"])
            designs = np.array([c.design for c in grid(STUDY, reps)])
            for group in ("all", "A", "B", "C", "D"):
                mask = np.ones(len(ids), bool) if group == "all" else designs == group
                for measure, observations in stats.items():
                    subset = np.array(observations)[mask]
                    ci = bootstrap(
                        subset, ("tab-prediction", label, method, reps, group, measure), draws, geo=True
                    )
                    summaries.append(
                        dict(
                            model=method,
                            step=step,
                            sha256=header["sha256"],
                            replicates=reps,
                            group=group,
                            cases=len(subset),
                            measure=measure,
                            **ci,
                        )
                    )
            coverage.append(
                dict(
                    panel=f"tab_prediction_{label}_{method}_{reps}",
                    cases=len(ids),
                    planned=len(ids),
                    complete=True,
                )
            )
            n_models += 1
        if reps == 5 and not n_models:
            raise ValueError("No complete model comparison for the TabPFN extension")
    if summaries:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / FILE, summaries)
    return coverage
