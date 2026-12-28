"""Matched synthetic prediction checks on fixed nested grids of up to 50 repeats.

Keep the MLX TabPFN ensemble (8 components) separate from the one-component
feature permutation experiment. Never enlarge a panel with unmatched cases.
Every extension contains its original replicate verbatim. Each model can have
fewer complete repeats than the reference and the other networks.
"""

from __future__ import annotations

import json
import math
import tempfile
from functools import lru_cache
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
TABLE = "table9_estimates.csv"
SETTINGS = "table9_settings.csv"
REPEATS = (1, 5, 10, 15, 20, 30, 40, 50)
PER_REPEAT = 144
SPEC = {"replicates": list(REPEATS), "ensemble": 8, "draws": 64, "paper_replicates": 50}
ORIGINAL = dict(SPEC, replicates=[1, 5])
CONTROL_HEADER = dict(method=CONTROL, study=STUDY, options={}, ensemble=8, device="mlx", precision="fp32")


@lru_cache(maxsize=len(REPEATS), typed=True)
def keys(reps):
    if type(reps) is not int or reps not in REPEATS:
        raise ValueError("Use a complete registered prediction grid")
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


def through(records, limit):
    """Keep only whole comparison grids shared by a model and its reference."""
    ids = keys(limit)
    if tuple(records) != ids[: len(records)]:
        raise ValueError("Missing or nonconsecutive prediction cases")
    return max((k for k in REPEATS if PER_REPEAT * k <= len(records)), default=0)


def primary_control(local, live, dest):
    """Freeze a whole reference grid without editing the original or the running experiment."""
    header, anchor = selected(local, STUDY, CONTROL, keys(50), strict=True)
    if header != CONTROL_HEADER or not anchor or len(anchor) != PER_REPEAT * through(anchor, 50):
        raise ValueError("Invalid initial TabPFN prediction panel")
    spec, raw = selected(live, STUDY, CONTROL, keys(50))
    count = through(raw, 50)
    if PER_REPEAT * count <= len(anchor):
        return 0
    compare_prefix((header, anchor), (spec, raw), CONTROL)
    keep = {}
    for case in grid(STUDY, count):
        record = raw[case.key]
        r = json.loads(record)
        if (
            any(r.get(k) != v for k, v in case.metadata().items())
            or (r["method"], r["ensemble"], r["backend"], r["precision"]) != (CONTROL, 8, "mlx", "fp32")
            or r["method_seed"] != str(seed(case.key, CONTROL) % (2**31 - 1))
            or not r["fingerprint"]
            or not r["test_fingerprint"]
            or any(not 0 < r[k] < math.inf for k in ("rmse", "oracle_rmse", "ratio_noise"))
        ):
            raise ValueError(f"Invalid TabPFN reference at {case.key}")
        keep[case.key] = record
    put(dest, STUDY, CONTROL, spec, keep)
    return count


def frozen_prefix(anchor, source, dest, method, limit=5):
    """Keep the largest predeclared prefix and verify the first replicate byte for byte."""
    initial = selected(anchor, STUDY, method, keys(1), strict=True)
    if tuple(initial[1]) != keys(1):
        return 0
    header, raw = selected(source, STUDY, method, keys(limit))
    count = through(raw, limit)
    if count <= 1:
        return 0
    compare_prefix(initial, (header, raw), method)
    put(dest, STUDY, method, header, {k: raw[k] for k in keys(count)})
    return count


def freeze(budget, trajectory, dest, tab, adapted, full):
    """Only publish an extension if both the control and a model are complete."""
    if dest.exists():
        raise FileExistsError(dest)
    if not (budget / STUDY / "tab_all.jsonl").exists():
        return {}
    dest.mkdir(parents=True)
    dump(dest / "design.json", SPEC)
    proof = {}
    limit = through(selected(tab, STUDY, CONTROL, keys(50))[1], 50)
    if limit <= 1:
        return proof
    longest = 0
    for label, method, k, folder in candidates(budget, trajectory):
        if label != "adapted" and k != 80000:
            continue
        live = adapted if label == "adapted" else full
        reps = frozen_prefix(folder, live, dest / label, method, limit)
        if reps:
            longest = max(longest, reps)
            proof[label] = audit(dest / label, verify_rounding=True)
    if proof:
        if frozen_prefix(budget, tab, dest / "control", CONTROL, longest) != longest:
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


def frozen_grid(root, method, limit):
    header, rows = selected(root, STUDY, method, keys(limit), strict=True)
    if not rows:
        return header, rows
    count = through(rows, limit)
    if count <= 1 or len(rows) != PER_REPEAT * count:
        raise ValueError("Incomplete frozen prediction extension")
    return header, rows


def by_setting(header, rows, tab, method, reps, draws=2000):
    """Run the primary Table 9 estimator on a verified common prefix.

    The diagnostic in tab_prediction_pairs.csv averages ratios over individual
    datasets. The paper divides the mean errors within each setting first, then
    pools the resulting 144 ratios. Those estimates can differ after repeat 1.
    """
    from selectpfn.aggregate import Ledger

    cases = list(grid(STUDY, reps))
    if tuple(rows) != keys(reps) or tuple(tab) != keys(reps):
        raise ValueError("Both methods must cover every setting and repeat")
    for case in cases:
        x, y = json.loads(rows[case.key]), json.loads(tab[case.key])
        if any(x.get(k) != v or y.get(k) != v for k, v in case.metadata().items()):
            raise ValueError(f"Different prediction simulation at {case.key}")
        if any(not 0 < x[m] < math.inf for m in ("mpm_rmse", "crps")):
            raise ValueError("Invalid median-model error or predictive score")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        put(path, STUDY, CONTROL, CONTROL_HEADER, tab)
        put(path, STUDY, method, header, rows)
        ledger = Ledger(path, draws=draws)
        ledger.prediction()
    details = ledger.details[STUDY][method]
    estimates = {
        metric if statistic == "estimate" else statistic: value["measured"]
        for (t, name, metric, statistic), value in ledger.entries.items()
        if t == 9 and name == method
    }
    values = details["by_setting"]
    if (
        len(values) != PER_REPEAT
        or len({v["setting"] for v in values}) != PER_REPEAT
        or details["paired"] != len(cases)
        or estimates["denominator"] != PER_REPEAT
        or any(v["datasets"] != reps for v in values)
        or any(a["n"] != len(cases) for a in ledger.entries.values())
        or sum(v["bma_tab"] > 1.05 for v in values) != estimates["exceed"]
        or max(v["bma_tab"] for v in values) != estimates["worst"]
        or not math.isclose(
            math.prod(v["bma_tab"] ** (1 / PER_REPEAT) for v in values), estimates["bma_tab"], rel_tol=1e-12
        )
    ):
        raise ValueError("Inconsistent Table 9 group counts or relative errors")
    model = dict(model=method, step=header["step"], sha256=header["sha256"], replicates=reps)
    metrics = dict(
        **model,
        cases=len(cases),
        full_training=header["full_schedule"],
        complete=header["full_schedule"] and reps == 50,
        **estimates,
    )
    fields = ("design", "n", "p", "rho", "snr")
    cells = [
        dict(
            **model,
            **dict(zip(fields, v["setting"], strict=True)),
            cases=v["datasets"],
            bma_tab=v["bma_tab"],
            oracle_tab_s0=v["oracle_tab"],
        )
        for v in values
    ]
    return metrics, cells


def evaluate(budget: Path, trajectory: Path, folder: Path, out: Path, draws=2000):
    design = json.loads((folder / "design.json").read_text())
    if design not in (SPEC, ORIGINAL):
        raise ValueError("Unexpected prediction study")
    reference = frozen_grid(folder / "control", CONTROL, design["replicates"][-1])
    max_reps = len(reference[1]) // PER_REPEAT
    longer = {}
    for label, method, _, _ in candidates(budget, trajectory):
        extended = frozen_grid(folder / label, method, max(1, max_reps))
        if extended[1]:
            longer[label, method] = extended
    if not max_reps and any(folder.glob("*/prediction/*.jsonl")):
        raise ValueError("Model extension without control")
    summaries, coverage, tables, settings = [], [], [], []
    for reps in design["replicates"]:
        if reps > max(1, max_reps):
            continue
        ids = keys(reps)
        if reps == 1:
            control = selected(budget, STUDY, CONTROL, ids, strict=True)
        else:
            control = reference[0], {k: reference[1][k] for k in ids}
        if control[0] != CONTROL_HEADER or tuple(control[1]) != ids:
            raise ValueError("Incomplete TabPFN benchmark")
        if reps > 1:
            compare_prefix(selected(budget, STUDY, CONTROL, keys(1), strict=True), control, CONTROL)
        n_models = 0
        for label, method, step, origin in candidates(budget, trajectory):
            if reps == 1:
                header, rows = selected(origin, STUDY, method, ids, strict=True)
                if len(rows) < len(ids):
                    continue
            else:
                header, rows = longer.get((label, method), (None, {}))
                if len(rows) < len(ids):
                    continue
                rows = {k: rows[k] for k in ids}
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
            if design == SPEC:
                metrics, cells = by_setting(header, rows, control[1], method, reps, draws)
                tables.append(metrics)
                settings.extend(cells)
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
        if reps > 1 and not n_models:
            raise ValueError("No complete model comparison for the TabPFN extension")
    if summaries:
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / FILE, summaries)
        write_csv(out / TABLE, tables)
        write_csv(out / SETTINGS, settings)
    return coverage
