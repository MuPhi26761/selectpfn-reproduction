"""Compare the GP learning schedules on the same enumerated tasks.

A predictor can have high agreement by always choosing the empty mask. Report
that baseline and within-task score variation alongside the paper's metrics.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.budget_panel import eligible, put, selected
from scripts.check_runs import audit
from scripts.gp_controls import read_tasks
from selectpfn.evaluate import state_hash
from selectpfn.plan import profile_options
from selectpfn.prior import batch_spec
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap, gp_comparison
from selectpfn.train import config, init_net, milestones
from selectpfn.transfer import validate

NAMES = ("gp-25k", "gp-100k", "gp-large")
REPORT = "gp_schedules.csv"
PAIRS = "gp_schedule_pairs.csv"


@lru_cache(maxsize=None)
def expected(profile, method):
    model = "gp-large" if method == "gp-large" else "gp"
    cfg = config(model, **profile_options(profile, model))
    pos = milestones(cfg)[0 if method == "gp-25k" else -1]
    tasks = cells = 0
    for i in range(pos):
        n, _, p, b = batch_spec(i, cfg)
        tasks += b
        cells += n * p * b
    return dict(
        config=cfg,
        step=pos,
        tasks=tasks,
        cells=cells,
        method=method,
        study="gp",
        precision="bf16",
        device="mlx",
        draws=64,
        packed=True,
        full_schedule=False,
    )


def check(meta, profile, method):
    if not meta or any(meta.get(k) != v for k, v in expected(profile, method).items()):
        raise ValueError(f"Unexpected settings for {profile}/{method}")
    if len(meta.get("sha256", "")) != 64:
        raise ValueError("Missing GP weight digest")


def freeze_compact(src: Path, dest: Path):
    """Archive complete paper-count GP grids at reduced batch size, after rehashing model tensors."""
    if dest.exists():
        raise FileExistsError(dest)
    for method in NAMES[:2]:
        desired = eligible("gp", "paper", method)
        meta, raw = selected(src, "gp", method, desired)
        if len(raw) != len(desired):
            continue
        check(meta, "compact", method)
        ckpt = src.parent / "checkpoints" / "gp" / f"model-{meta['step']}.pt"
        model = validate(ckpt.read_bytes(), "compact", "gp", training=False)
        if any(meta[k] != model[k] for k in ("step", "cells", "tasks", "config", "history")):
            raise ValueError("Different GP checkpoint")
        net = init_net(meta["config"])
        net.load_state_dict(model["model"], strict=True)
        if state_hash(net) != meta["sha256"]:
            raise ValueError("GP weights do not match metadata")
        put(dest, "gp", method, meta, raw)
    if dest.exists():
        return audit(dest, verify_rounding=True)


def describe(reference, predictions, method):
    if len(reference) != len(predictions) or not predictions:
        raise ValueError("A common exact GP reference is required")
    # Every vector in the paired comparisons follows the exact task order.
    by_id = {r["key"]: r for r in predictions}
    if len(by_id) != len(reference) or set(by_id) != {r["key"] for r in reference}:
        raise ValueError("Missing or repeated GP task")
    predictions = [by_id[r["key"]] for r in reference]
    stats, _ = gp_comparison(reference, predictions, method)
    target = [np.asarray(row["pip"]) > 0.5 for row in reference]
    ref = np.array([v.any() for v in target])
    q = [np.array(a["pip"], float) for a in predictions]
    if any(not np.isfinite(v).all() or (v < 0).any() or (v > 1).any() for v in q):
        raise ValueError("Invalid inclusion probability")
    any_pred = np.array([np.any(v > 0.5) for v in q])
    if not ref.any():
        raise ValueError("Cannot estimate agreement on nonempty reference models")
    matched = np.asarray(stats["agreement"], float)
    if len(matched) != len(ref):
        raise ValueError("Missing GP comparison")
    missed = np.array([(a & ~(b > 0.5)).any() for a, b in zip(target, q, strict=True)])
    extra = np.array([(~a & (b > 0.5)).any() for a, b in zip(target, q, strict=True)])
    if not np.array_equal(~(missed | extra), matched):
        raise ValueError("GP set differences inconsistent with exact agreement")
    var = np.concatenate(q)
    details = dict(
        task_count=len(ref),
        predictors=len(var),
        mean_p=float(var.mean()),
        pooled_sd=float(var.std()),
        within_sd=float(np.mean([v.std() for v in q])),
        min_p=float(var.min()),
        max_p=float(var.max()),
        empty=int((~any_pred).sum()),
        empty_reference=int((~ref).sum()),
        empty_baseline=float((~ref).mean()),
        reference_nonempty_agreement=float(matched[ref].mean()),
        nonempty_correct=int(matched[ref].sum()),
        exact_cases=int(matched.sum()),
        missed_only=int((missed & ~extra).sum()),
        extra_only=int((extra & ~missed).sum()),
        both_errors=int((missed & extra).sum()),
        unambiguous_cases=len(stats["unambiguous"]),
    )
    stats["gain_over_empty"] = matched - (~ref).astype(float)
    stats["prior_mae"] = [float(np.mean(abs(np.asarray(a["pip"]) - 1 / 3))) for a in reference]
    for key, x in stats.items():
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid GP statistic")
        details[key] = float(np.mean(x))
    return details, stats


def differences(values, n, draws=2000):
    pairs = []
    for method in NAMES[:2]:
        pairs.extend([(("budget", method), ("short", method)), (("compact", method), ("budget", method))])
    for profile in ("short", "budget", "compact"):
        pairs.append(((profile, "gp-100k"), (profile, "gp-25k")))
    pairs.append((("budget", "gp-large"), ("budget", "gp-100k")))
    for left, right in pairs:
        if left not in values or right not in values:
            continue
        for metric in ("mae", "agreement", "unambiguous", "nll_gap"):
            a, b = (np.asarray(values[k][metric], float) for k in (left, right))
            if len(a) != len(b) or (metric != "unambiguous" and len(a) != n):
                raise ValueError("Mismatched GP denominators")
            yield dict(
                profile=left[0],
                method=left[1],
                reference_profile=right[0],
                reference_method=right[1],
                grid=n,
                metric=metric,
                cases=len(a),
                value=float(a.mean()),
                baseline_value=float(b.mean()),
                **bootstrap(a - b, ("gp-grid", left, right, n), draws),
            )


def evaluate(controls, short, budget, extended, compact, out, draws=2000):
    truth = read_tasks(controls / "numerics/gp.jsonl", 2000)
    inventory = [
        ("short", short, 2000),
        ("budget", budget, 500),
        ("budget", extended, 2000),
        ("compact", compact, 2000),
    ]
    summaries, pairs = [], []
    results = {500: {}, 2000: {}}
    coverage = []
    for profile, root, n in inventory:
        if not root or not root.is_dir():
            continue
        for m in NAMES:
            f = root / "gp" / f"{m}.jsonl"
            if not f.exists():
                continue
            meta = json.loads(f.with_suffix(".meta.json").read_text())
            check(meta, profile, m)
            panel = "paper" if n == 2000 else "balanced"
            _, rows = selected(root, "gp", m, eligible("gp", panel, m), strict=True)
            if len(rows) != n:
                if root == budget:
                    continue
                raise ValueError("Only complete GP panels are eligible")
            study = read_tasks(f, n)
            data = [study[i] for i in range(n)]
            if any(
                r["model"] != meta["sha256"][:16] or r["draws"] != 64 or r["step"] != meta["step"]
                for r in data
            ):
                raise ValueError("Mixed GP case file")
            for size in [500, 2000]:
                if size > n or (profile, m) in results[size]:
                    continue
                if root == extended and size == 500:
                    raise ValueError("Missing balanced GP anchor")
                details, raw = describe([truth[i] for i in range(size)], data[:size], m)
                results[size][profile, m] = raw
                summaries.append(
                    dict(
                        profile=profile,
                        method=m,
                        step=meta["step"],
                        target_cells=meta["config"]["cells"],
                        training_tasks=meta["tasks"],
                        training_cells=meta["cells"],
                        weights=meta["sha256"],
                        **details,
                    )
                )
            if profile == "compact":
                coverage.append(dict(panel=f"compact_{m}", cases=n, planned=n, complete=True))
    for n, group in results.items():
        pairs.extend(differences(group, n, draws))
    if summaries:
        write_csv(out / REPORT, summaries)
    if pairs:
        write_csv(out / PAIRS, pairs)
    return coverage
