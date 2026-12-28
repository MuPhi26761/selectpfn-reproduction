"""Matched comparison of the seed-zero checkpoints under a common inference protocol.

Freezing and raw replay are deliberately separate. Only the freezer uses model
weights. All comparisons use completed, predeclared sets of balanced tasks.
"""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from scripts.budget_analysis import METRICS, RATIOS
from scripts.budget_panel import eligible, put, selected
from scripts.check_runs import audit
from selectpfn.evaluate import COMMON, PREDICT, state_hash
from selectpfn.plan import profile_options
from selectpfn.prior import batch_spec
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap, calibration
from selectpfn.train import config, init_net
from selectpfn.transfer import validate

MODEL = "main-0"
STEPS = (7698, 21543, 36662, 48067, 80000)
LOCAL = 4000
SCHEDULE = (LOCAL, *STEPS)
REPORT = "checkpoint_estimates.csv"
PAIRS = "checkpoint_pairs.csv"
SUMMARY = "checkpoint_cases.csv"
SWEEP_CELLS = [[800, 5], [1000, 20]]
SWEEP_PLAN = "sweep_conditions.json"


def cfg_at(k):
    if k not in SCHEDULE:
        raise ValueError("Unexpected checkpoint")
    return config(MODEL, **profile_options("budget" if k == LOCAL else "paper", MODEL))


def expected_counts():
    totals = {}
    for phase in [[LOCAL], STEPS]:
        cells = tasks = 0
        cfg = cfg_at(phase[-1])
        for index in range(phase[-1]):
            n, _, p, b = batch_spec(index, cfg)
            cells += n * p * b
            tasks += b
            if index + 1 in phase:
                totals[index + 1] = (tasks, cells)
    return totals


def verified_model(k):
    return verify_checkpoint(k, cfg_at(k))


def verify_checkpoint(k, expected_config):
    """Validate the running state and recompute the tensor identity outside the evaluator."""
    folder = Path(f"runs/colab/main-0-paper-{k}/paper/checkpoints") / MODEL
    proof = json.loads(Path(f"output/verification/colab-main-0-paper-{k}.json").read_text())
    state = (folder / "latest.pt").read_bytes()
    digest = hashlib.sha256(state).hexdigest()
    if not proof["schedule_verified"] or proof["checkpoint_sha256"] != digest:
        raise ValueError(f"Unverified paper state for {k}")
    ckpt = validate(state, "paper", MODEL, training=True)
    if ckpt["config"] != expected_config or ckpt["step"] != k:
        raise ValueError(f"Wrong checkpoint at {k}")
    if any(proof["last"][key] != ckpt[key] for key in ("step", "cells", "tasks")):
        raise ValueError(f"Inconsistent counters at {k}")
    net = init_net(ckpt["config"])
    net.load_state_dict(ckpt["model"], strict=True)
    return dict(
        step=k,
        tasks=ckpt["tasks"],
        cells=ckpt["cells"],
        seconds=proof["last"]["seconds"],
        checkpoint_sha256=digest,
        weights=state_hash(net),
        history=ckpt["history"],
    )


def check_header(spec, k, study, identity):
    verify_inference(spec, k, study, identity, cfg_at(k))


def verify_inference(spec, k, study, identity, expected_config):
    wanted = dict(
        method=MODEL,
        study=study,
        step=k,
        config=expected_config,
        sha256=identity["weights"],
        tasks=identity["tasks"],
        cells=identity["cells"],
        device="mlx",
        precision="bf16",
        full_schedule=k == 80000,
        draws=64 if study in PREDICT else None,
    )
    if any(spec.get(f) != v for f, v in wanted.items()) or spec.get("history") != identity["history"]:
        raise ValueError(f"Mixed model, device or settings for {k}/{study}")
    if bool(spec.get("packed")) != (study in PREDICT):
        raise ValueError(f"Different prediction batching protocol for {k}/{study}")


def freeze(live, dest):
    if dest.exists():
        raise FileExistsError(dest)
    evidence = {}
    for k in STEPS:
        root = live / f"step-{k}" / "results"
        if not root.is_dir() and k != 36662:
            continue
        identity = verified_model(k)
        target = dest / f"step-{k}"
        for study in COMMON:
            # All but support_predict are already available at the earlier anchor.
            source = (
                Path("runs/interim/step-36662/results")
                if k == 36662 and study != "support_predict"
                else root
            )
            ids = eligible(study, "balanced", MODEL)
            meta, data = selected(source, study, MODEL, ids)
            if len(data) != len(ids):
                continue
            check_header(meta, k, study, identity)
            put(target, study, MODEL, meta, data)
        if target.exists():
            dump(target / "identity.json", identity)
            evidence[k] = audit(target, verify_rounding=True)
    if evidence:
        # Record the two Table 6 settings in the snapshot. Older releases
        # supplied only the overall sweep and must replay byte-for-byte.
        dump(dest / SWEEP_PLAN, SWEEP_CELLS)
    return evidence


def data_rows(root, k, study, identity):
    ids = eligible(study, "balanced", MODEL)
    spec, group = selected(root, study, MODEL, ids, strict=True)
    if not spec or list(group) != list(ids):
        raise ValueError(f"Missing or incomplete {k}/{study}")
    check_header(spec, k, study, identity)
    data = [json.loads(group[key]) for key in sorted(group)]
    for row in data:
        if row["method"] != MODEL or row["step"] != k or row["model"] != identity["weights"][:16]:
            raise ValueError("A row belongs to a different model")
    return data


def match_cases(study, first, second):
    if not first or len(first) != len(second):
        raise ValueError("Different samples")
    fields = ("key", "n", "p")
    if study != "response":
        fields += ("active",)
    if study == "calibration":
        fields += ("snr", "family", "dep")
    else:
        fields += ("fingerprint", "data_seed")
        if study in PREDICT:
            fields += ("test_fingerprint",)
    for a, b in zip(first, second, strict=True):
        if any(n not in a or n not in b or a[n] != b[n] for n in fields):
            raise ValueError(f"Input mismatch at {a['key']}")
        if study != "calibration" and (
            not a["fingerprint"] or (study in PREDICT and not a["test_fingerprint"])
        ):
            raise ValueError(f"Input identity is absent at {a['key']}")


def recovery_cases(rows):
    """Reconstruct the 90 exact-set decisions from the seed-zero probability vectors."""
    subset = [r for r in rows if r["design"] == "C" and r["n"] == 800]
    wanted = set(product((50, 200, 500), (0.0, 0.5, 0.8), (1, 5), range(5)))
    got = {(r["p"], r["rho"], r["snr"], r["rep"]) for r in subset}
    if got != wanted or len(subset) != len(wanted):
        raise ValueError("Incomplete or duplicated Table 11 C-800 settings")
    for r in subset:
        p, q = r["p"], np.asarray(r["q"], dtype=float)
        active = set(r["active"])
        if (
            q.shape != (p,)
            or not np.isfinite(q).all()
            or (q < 0).any()
            or (q > 1).any()
            or len(active) != 6
            or len(r["active"]) != 6
            or not all(type(j) is int and 0 <= j < p for j in active)
        ):
            raise ValueError("Invalid Table 11 C-800 probabilities or active columns")
        selected = np.flatnonzero(q > 0.5).tolist()
        chosen = set(selected)
        if (
            selected != r["indices"]
            or (active == chosen) != r["exact"]
            or not np.isclose(len(active - chosen) / 6, r["fnr"], atol=1e-12, rtol=0)
            or not np.isclose(len(chosen - active) / (p - 6), r["fpr"], atol=1e-12, rtol=0)
        ):
            raise ValueError("Inconsistent Table 11 C-800 selection")
    return subset


def groups(study, rows, *, sweep_cells=False):
    yield "all", rows
    if study in ("main", "low"):
        for code in "ABCD":
            yield code, [r for r in rows if r["design"] == code]
    if study == "main":
        for p in [50, 200, 500]:
            yield f"p={p}", [r for r in rows if r["p"] == p]
    if study == "support":
        yield "C-800", recovery_cases(rows)
    if study == "sweep" and sweep_cells:
        for n, snr in SWEEP_CELLS:
            portion = [r for r in rows if r["n"] == n and r["snr"] == snr]
            if len(portion) != 20 or {r["rep"] for r in portion} != set(range(20)):
                raise ValueError(f"Incomplete Table 6 setting at n={n}, SNR={snr}")
            for r in portion:
                if r["design"] != "C" or r["p"] != 50 or r["rho"] != 0:
                    raise ValueError("Wrong Table 6 design")
                q = np.asarray(r["q"], dtype=float)
                idx = np.asarray(r["active"])
                if (
                    q.shape != (50,)
                    or not np.isfinite(q).all()
                    or (q < 0).any()
                    or (q > 1).any()
                    or idx.shape != (6,)
                    or idx.dtype.kind not in "iu"
                    or (idx < 0).any()
                    or (idx >= 50).any()
                    or len(set(idx)) != 6
                    or (q[idx[2:4]] > 0.5).mean() != r["hit34"]
                ):
                    raise ValueError("Inconsistent interaction detection in Table 6")
            yield f"n={n},snr={snr}", portion


def values(study, rows):
    if study == "calibration":
        s = calibration(rows, 10)["summary"]
        for field in ("auprc", "ece", "deviation"):
            yield field, s[field], None
        return
    for metric in METRICS[study]:
        raw = np.array([r[metric] for r in rows], float)
        if not len(raw) or not np.isfinite(raw).all() or (metric in RATIOS and (raw <= 0).any()):
            raise ValueError(f"Invalid {study} measure {metric}")
        estimate = float(np.exp(np.log(raw).mean()) if metric in RATIOS else raw.mean())
        yield metric, estimate, raw


def paired_rows(study, group, arrays, draws):
    """The two error values for a dataset enter the same resampling draw."""
    seq = [k for k in SCHEDULE if k in arrays]
    for i, k in enumerate(seq[1:], 1):
        for base in dict.fromkeys((LOCAL, seq[i - 1])):
            # A preceding checkpoint comparison is only legal if no interim
            # checkpoint was skipped. A contrast with the budget fit is always legal.
            if base != LOCAL and SCHEDULE.index(k) != SCHEDULE.index(base) + 1:
                continue
            for metric, (y, b) in arrays[k].items():
                x, a = arrays[base][metric]
                geo = metric in RATIOS
                val = y / x if geo else y - x
                bounds = {}
                if a is not None:
                    bounds = bootstrap(
                        b / a if geo else b - a, ("learning", study, group, metric, k, base), draws, geo
                    )
                    if not np.isclose(val, bounds["estimate"], atol=1e-12, rtol=1e-11):
                        raise ValueError("Paired statistic differs from panel means")
                yield dict(
                    study=study,
                    group=group,
                    step=k,
                    baseline=base,
                    metric=metric,
                    baseline_value=x,
                    value=y,
                    effect="ratio" if geo else "difference",
                    estimate=val,
                    lo=bounds.get("lo"),
                    hi=bounds.get("hi"),
                )


def evaluate(budget, root, out, draws=2000):
    """Replay without loading a model. Require the agreed shape-stream counters."""
    planned = expected_counts()
    identities = {}
    for k in STEPS:
        file = root / f"step-{k}" / "identity.json"
        if file.exists():
            info = json.loads(file.read_text())
            if info["step"] != k or (info["tasks"], info["cells"]) != planned[k]:
                raise ValueError(f"Invalid counters for {k}")
            if not all(len(info[v]) == 64 for v in ("weights", "checkpoint_sha256")):
                raise ValueError("Missing digest")
            identities[k] = info
    if not identities:
        raise ValueError("No checked run available")
    sweep_plan = root / SWEEP_PLAN
    separate = sweep_plan.is_file()
    if separate and json.loads(sweep_plan.read_text()) != SWEEP_CELLS:
        raise ValueError("Unexpected Table 6 conditions")
    if len({v["weights"] for v in identities.values()}) != len(identities):
        raise ValueError("Model reused across different steps")
    summary = []
    points = []
    contrasts = []
    for study in COMMON:
        file = budget / study / "main-0.meta.json"
        if not file.exists():
            continue
        spec = json.loads(file.read_text())
        if (spec["tasks"], spec["cells"]) != planned[LOCAL]:
            raise ValueError("Adapted counters changed")
        identity = {**spec, "weights": spec["sha256"]}
        runs = {LOCAL: data_rows(budget, LOCAL, study, identity)}
        for k, info in identities.items():
            source = root / f"step-{k}"
            if (source / study / "main-0.jsonl").is_file():
                rows = data_rows(source, k, study, info)
                match_cases(study, runs[LOCAL], rows)
                runs[k] = rows
        if len(runs) == 1:
            continue
        all_groups = {}
        for k, data in runs.items():
            info = identity if k == LOCAL else identities[k]
            summary.append(
                dict(
                    step=k,
                    study=study,
                    cases=len(data),
                    tasks=info["tasks"],
                    cells=info["cells"],
                    train_seconds=info.get("seconds", ""),
                    weights=info["weights"],
                    inputs="task IDs and descriptors"
                    if study == "calibration"
                    else "train and held-out fingerprints"
                    if study in PREDICT
                    else "train fingerprints",
                )
            )
            for group, portion in groups(study, data, sweep_cells=separate):
                measurements = {m: (v, x) for m, v, x in values(study, portion)}
                all_groups.setdefault(group, {})[k] = measurements
                for m, (v, _) in measurements.items():
                    points.append(
                        dict(
                            study=study,
                            group=group,
                            step=k,
                            cases=len(portion),
                            metric=m,
                            estimate=v,
                            statistic="geometric mean"
                            if m in RATIOS
                            else "pooled"
                            if study == "calibration"
                            else "mean",
                        )
                    )
        sizes = {g: len(r) for g, r in groups(study, runs[LOCAL], sweep_cells=separate)}
        for group, arrays in all_groups.items():
            for row in paired_rows(study, group, arrays, draws):
                contrasts.append(dict(**row, cases=sizes[group]))
    if not contrasts:
        raise ValueError("No paired studies")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / SUMMARY, summary)
    write_csv(out / REPORT, points)
    write_csv(out / PAIRS, contrasts)
    return [
        dict(
            panel=f"balanced_main_{k}",
            cases=sum(r["cases"] for r in summary if r["step"] == k),
            planned=4998,
            complete=sum(r["cases"] for r in summary if r["step"] == k) == 4998,
        )
        for k in identities
    ]
