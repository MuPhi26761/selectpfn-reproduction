"""Paired validation of the prediction errors in Table 19.

The original OLS runs lack test-set digests. A separate deterministic CPU
replay supplies them after an exact check of the recorded errors, inputs and
seeds. Additional prediction replicates are admitted only as complete grids.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scripts.budget_panel import put, selected
from scripts.check_runs import audit
from scripts.tab_prediction import candidates, compare_prefix
from selectpfn.data import DEFAULT_TEST, grid
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap

STUDY = "support_predict"
REPEATS = (1, 5, 10, 20, 30)
PER_REPEAT = 324
FILENAME = "support_prediction_pairs.csv"
TRAINING = "support_prediction_training.csv"
SPEC = dict(repeats=list(REPEATS), rows=DEFAULT_TEST, draws=64, study=STUDY, table=19)
OLS = dict(study="support", method="ols", options={})


def keys(reps):
    return tuple(c.key for c in grid("support", reps))


def check_ols(initial, replay):
    """Exclude time and allow the replay to add the missing held-out fingerprint."""
    a, b = map(json.loads, (initial, replay))
    a.pop("seconds")
    b.pop("seconds")
    old, new = a.pop("test_fingerprint", None), b.pop("test_fingerprint", "")
    if a != b or a.get("method") != "ols" or not new or (old is not None and old != new):
        raise ValueError(f"Different least squares replay for {a.get('key')}")
    return new


def control(root, replay):
    ids = keys(REPEATS[-1])
    h0, base = selected(root, "support", "ols", ids, strict=True)
    h, rows = selected(replay, "support", "ols", ids, strict=True)
    if not (h0 == h == OLS and tuple(base) == tuple(rows) == ids):
        raise ValueError("Incomplete OLS panel or nonstandard controls")
    for key in ids:
        check_ols(base[key], rows[key])
    return rows


def complete_size(records):
    """Round down to the last complete predeclared block in replicate order."""
    return max((PER_REPEAT * k for k in REPEATS if PER_REPEAT * k <= records), default=0)


def freeze(controls, replay, budget, trajectory, dest, adapted, full):
    if not (replay / "support/ols.jsonl").exists():
        return {}
    if dest.exists():
        raise FileExistsError(dest)
    rows = control(controls, replay)
    put(dest / "control", "support", "ols", OLS, rows)
    dump(dest / "design.json", SPEC)
    proof = {"control": audit(dest / "control", verify_rounding=True)}
    for label, method, step, origin in candidates(budget, trajectory):
        if label != "adapted" and step != 80000:
            continue
        base = selected(origin, STUDY, method, keys(1), strict=True)
        if tuple(base[1]) != keys(1):
            continue
        source = adapted if label == "adapted" else full
        header, data = selected(source, STUDY, method, tuple(rows))
        n = complete_size(len(data))
        if n <= PER_REPEAT:
            continue
        if tuple(data) != tuple(rows)[: len(data)]:
            raise ValueError(f"Nonconsecutive replicates for {label}/{method}")
        compare_prefix(base, (header, data), method)
        put(dest / label, STUDY, method, header, {key: data[key] for key in tuple(rows)[:n]})
        proof[label] = audit(dest / label, verify_rounding=True)
    return proof


def matched(model, baseline, case, method, step, weights):
    for key, value in case.metadata().items():
        if model.get(key) != value or baseline.get(key) != value:
            raise ValueError(f"Different support test configuration at {case.key}/{key}")
    for field in ("fingerprint", "test_fingerprint"):
        if not model.get(field) or model[field] != baseline.get(field):
            raise ValueError(f"Unpaired {field} at {case.key}")
    if (model["method"], model["model"], model["draws"], model["step"]) != (method, weights[:16], 64, step):
        raise ValueError(f"Different model or draw schedule at {case.key}")
    if baseline["method"] != "ols" or model["bma_rmse"] != model["rmse"]:
        raise ValueError("Unexpected least squares or model-averaged error")
    for result, fields in [
        (baseline, ("rmse", "ratio_noise")),
        (model, ("rmse", "ratio_noise", "oracle_rmse", "oracle_noise")),
    ]:
        if not all(math.isfinite(result[key]) and result[key] > 0 for key in fields):
            raise ValueError(f"Invalid error at {case.key}")
    noise = baseline["rmse"] / baseline["ratio_noise"]
    for raw, scaled in [("rmse", "ratio_noise"), ("oracle_rmse", "oracle_noise")]:
        if not math.isclose(model[raw] / model[scaled], noise, rel_tol=1e-12):
            raise ValueError(f"Noise level differs at {case.key}")
    return model["ratio_noise"], model["oracle_noise"], baseline["ratio_noise"]


def groups(cases):
    grouped = {"all": list(range(len(cases)))}
    for idx, c in enumerate(cases):
        grouped.setdefault(f"{c.design}-{c.n}", []).append(idx)
    if len(grouped) != 19 or any(
        18 * len(ids) != len(cases) for group, ids in grouped.items() if group != "all"
    ):
        raise ValueError("Unbalanced Table 19 groups")
    return grouped.items()


def summarize(values, cases, key, draws):
    """Geometric means per design and sample size, with a paired comparison against OLS."""
    for group, indices in groups(cases):
        subset = values[indices]
        bma, oracle, ols = np.exp(np.log(subset).mean(axis=0))
        paired = bootstrap(subset[:, 0] / subset[:, 2], ("table19", key, group), draws, geo=True)
        if not math.isclose(paired["estimate"], bma / ols, rel_tol=1e-12):
            raise ValueError(f"Unpaired aggregate for {key}/{group}")
        yield dict(
            group=group,
            cases=len(subset),
            bma=bma,
            oracle=oracle,
            ols=ols,
            bma_vs_ols=paired["estimate"],
            lo=paired["lo"],
            hi=paired["hi"],
        )


def training_pairs(profiles, cases, draws):
    """Compare two fitted predictors on shared cases, also giving each the true active set."""
    if not {4000, 80000} <= profiles.keys():
        return
    before, short, active = profiles[4000]
    after, full, truth = profiles[80000]
    size = min(len(short), len(full))
    if any(len(x) != complete_size(len(x)) for x in (short, full)):
        raise ValueError("Incomplete Table 19 grid")
    if size < 5 * PER_REPEAT:
        return
    if (
        before == after
        or len(cases) < size
        or len(active) != len(short)
        or len(truth) != len(full)
        or active[:size] != truth[:size]
        or any(not columns for columns in truth[:size])
        or not np.array_equal(short[:size, 2], full[:size, 2])
    ):
        raise ValueError("Table 19 needs distinct weights and identical supports and OLS references")
    # Both matrices were matched against the same ordered train/test digests and noise levels.
    # Within each group the bootstrap key stays fixed for all three contrasts.
    for group, ids in groups(cases[:size]):
        a, b = short[ids, :2], full[ids, :2]
        bma, known = (b / a).T
        key = ("table19-training", size, group)
        row = dict(
            group=group, cases=len(ids), replicates=size // PER_REPEAT, adapted=before, standard=after
        )
        for field, ratio in (("bma", bma), ("known", known), ("relative", bma / known)):
            stats = bootstrap(ratio, key, draws, geo=True)
            row[field] = stats["estimate"]
            row[field + "_lo"] = stats["lo"]
            row[field + "_hi"] = stats["hi"]
        if not math.isclose(row["relative"], row["bma"] / row["known"], rel_tol=1e-12):
            raise ValueError("Invalid training contrast")
        yield row


def evaluate(controls: Path, budget: Path, trajectory: Path, folder: Path, out: Path, draws=2000):
    if json.loads((folder / "design.json").read_text()) != SPEC:
        raise ValueError("Unexpected Table 19 design")
    reference = control(controls, folder / "control")
    cases = tuple(grid("support"))
    results = []
    coverage = [dict(panel="ols_replay", cases=len(reference), planned=len(cases), complete=True)]
    seen = set()
    profiles = {}
    for label, method, step, origin in candidates(budget, trajectory):
        base = selected(origin, STUDY, method, keys(1), strict=True)
        header, data = selected(folder / label, STUDY, method, tuple(reference), strict=True)
        if data:
            if (label != "adapted" and step != 80000) or tuple(base[1]) != keys(1):
                raise ValueError("Unexpected Table 19 extension or missing first replicate")
            if (
                len(data) <= PER_REPEAT
                or len(data) != complete_size(len(data))
                or tuple(data) != tuple(reference)[: len(data)]
            ):
                raise ValueError("Only completed test blocks can be reported")
            compare_prefix(base, (header, data), method)
            seen.add(folder / label / STUDY / (method + ".jsonl"))
        elif tuple(base[1]) == keys(1):
            header, data = base
        else:
            continue
        required = dict(
            method=method,
            step=step,
            draws=64,
            precision="bf16",
            device="mlx",
            packed=True,
            full_schedule=step == 80000,
        )
        if any(header.get(k) != v for k, v in required.items()) or len(header.get("sha256", "")) != 64:
            raise ValueError("Wrong Table 19 prediction settings")
        weights = header["sha256"]
        values = np.asarray(
            [
                matched(json.loads(data[c.key]), json.loads(reference[c.key]), c, method, step, weights)
                for c in cases[: len(data)]
            ]
        )
        if method == "main-0" and step in (4000, 80000):
            active = [tuple(json.loads(data[c.key])["active"]) for c in cases[: len(data)]]
            profiles[step] = weights, values, active
        for reps in REPEATS:
            size = PER_REPEAT * reps
            if size > len(values):
                break
            for row in summarize(values[:size], cases[:size], (method, step, reps), draws):
                results.append(dict(model=method, step=step, sha256=weights, replicates=reps, **row))
        coverage.append(
            dict(
                panel=f"support_prediction_{method}_{step}",
                cases=len(data),
                planned=len(cases),
                complete=len(data) == len(cases),
            )
        )
    if set(folder.glob("*/support_predict/*.jsonl")) != seen:
        raise ValueError("Unrecognized support prediction archive")
    if results:
        write_csv(out / FILENAME, results)
    comparisons = list(training_pairs(profiles, cases, draws))
    if comparisons:
        write_csv(out / TRAINING, comparisons)
    return coverage
