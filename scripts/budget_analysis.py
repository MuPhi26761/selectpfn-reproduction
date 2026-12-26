"""Paired model comparisons on the predeclared resource-limited panel.

The estimates have their own denominators. None qualifies as a full replication
of an experiment whose sample size or training schedule was reduced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.budget_panel import inventory, selected, shared_numerics
from scripts.seed_stability import results as seed_results
from selectpfn.aggregate import Ledger
from selectpfn.comparability import collect_witnesses
from selectpfn.plan import profile_options
from selectpfn.report import dump, write_csv
from selectpfn.statistics import bootstrap, calibration, paired
from selectpfn.train import config

FILES = (
    "panel_coverage.csv",
    "panel_summary.json",
    "panel_estimates.csv",
    "paired_effects.csv",
    "training_seeds.csv",
)
METRICS = {
    "main": ("auprc", "auroc", "exact", "tpr", "fdp"),
    "known": ("auprc", "fdp"),
    "low": ("auprc", "tpr", "fdp"),
    "sweep": ("auprc", "hit34", "hit12", "fpr"),
    "support": ("exact", "fnr", "fpr"),
    "prediction": ("bma_rmse", "mpm_rmse", "oracle_rmse", "crps"),
    "response": ("rmse", "null_share", "selected", "nulls"),
    "support_predict": ("ratio_noise", "oracle_noise"),
    "knockoff": ("fdr_10", "power_10", "fdr_20", "power_20"),
}
RATIOS = ("ratio_noise", "oracle_noise", "bma_rmse", "mpm_rmse", "rmse", "oracle_rmse")


def groups(study, rows):
    """Do not count the same simulated knockoff task twice for an interval."""
    if study == "knockoff":
        for kind in ("exact", "second"):
            for group in ("small", "big"):
                yield f"{kind}-{group}", [r for r in rows if r["type"] == kind and r["group"] == group]
        return
    yield "all", rows
    if study == "support":
        yield "C-800", [r for r in rows if r["design"] == "C" and r["n"] == 800]
    if study in ("main", "low"):
        yield "C", [r for r in rows if r["design"] == "C"]
    if study == "main" and rows and all("n" in r and "p" in r for r in rows):
        # A smaller training target may affect short, wide tables differently.
        # Retain the full cross of sample size and dimension, including partial runs.
        for n, p in sorted({(r["n"], r["p"]) for r in rows}):
            yield f"n={n} p={p}", [r for r in rows if (r["n"], r["p"]) == (n, p)]


def estimates(data, jobs, draws):
    for job in jobs:
        study, method = job["study"], job["method"]
        rows = data.get(study, method)
        if not rows or job["role"] != "model":
            continue
        head = dict(study=study, method=method, update=job["update"], panel_complete=job["complete"])
        if study in ("sign", "calibration"):
            if study == "sign":
                vals = dict(
                    max_absolute_flip=max(r["flip_max"] for r in rows),
                    fraction_bit_equal=np.mean([r["bit_equal"] for r in rows]),
                )
            else:
                cal = calibration(rows, 10)["summary"]
                vals = {k: cal[k] for k in ("ece", "deviation", "auprc") if cal[k] is not None}
            for field, value in vals.items():
                yield dict(
                    **head,
                    group="all",
                    metric=field,
                    cases=len(rows),
                    statistic="pooled",
                    estimate=value,
                    lo=None,
                    hi=None,
                )
            continue
        if study == "gp":
            from selectpfn.statistics import gp_comparison

            metrics, _ = gp_comparison(data.get("numerics", "gp"), rows, method)
            for field in ("agreement", "mae", "unambiguous", "nll_gap"):
                values = metrics[field]
                if len(values):
                    ci = bootstrap(values, ("budget", study, method, field), draws)
                    yield dict(
                        **head,
                        group="all",
                        metric=field,
                        cases=len(values),
                        statistic="mean",
                        estimate=ci["estimate"],
                        lo=ci.get("lo"),
                        hi=ci.get("hi"),
                    )
            continue
        fields = METRICS[study]
        if study == "main":
            rows = [dict(r, no_selection=int(r["selected"] == 0)) for r in rows]
            fields += ("selected", "no_selection")
        for name, subset in groups(study, rows):
            for field in fields:
                values = [r[field] for r in subset if field in r]
                if not values:
                    continue
                if len(values) != len(subset):
                    raise ValueError(f"Unequal denominators for {study}/{method}/{field}")
                geo = field in RATIOS
                ci = bootstrap(values, ("budget", study, method, name, field), draws, geo)
                yield dict(
                    **head,
                    group=name,
                    metric=field,
                    cases=len(values),
                    statistic="geometric mean" if geo else "mean",
                    estimate=ci["estimate"],
                    lo=ci.get("lo"),
                    hi=ci.get("hi"),
                )


def comparison(study, method, baseline, left, right, draws, fields=None):
    if not left or not right:
        return
    if len({r["key"] for r in left}) != len(left) or len({r["key"] for r in right}) != len(right):
        raise ValueError("Repeated observation in a comparison")
    fields = fields or [(field, field) for field in METRICS[study]]
    for name, portion in groups(study, left):
        matches = list(paired(portion, right))
        if not matches:
            continue
        for a, b in matches:
            if a.get("active") is not None and b.get("active") is not None and a["active"] != b["active"]:
                raise ValueError("Different active predictors")
            if a.get("data_seed") != b.get("data_seed"):
                raise ValueError("Different case seeds")
        for af, bf in fields:
            if not all(af in a and bf in b for a, b in matches):
                continue
            x, y = np.asarray([(a[af], b[bf]) for a, b in matches], float).T
            geo = af in RATIOS
            if geo and (min(x) <= 0 or min(y) <= 0):
                raise ValueError("Nonpositive RMSE in a paired analysis")
            interval = bootstrap(
                x / y if geo else x - y, ("budget pair", study, method, baseline, name, af, bf), draws, geo
            )
            held = sum(bool(a.get("test_fingerprint") and b.get("test_fingerprint")) for a, b in matches)
            yield dict(
                study=study,
                group=name,
                method=method,
                reference=baseline,
                metric=af,
                reference_metric=bf,
                pairs=len(matches),
                both_test_hashes=held if geo else "",
                effect="geometric ratio" if geo else "mean difference",
                estimate=interval["estimate"],
                lo=interval.get("lo"),
                hi=interval.get("hi"),
                higher=int(np.sum(x > y)),
                lower=int(np.sum(x < y)),
                ties=int(np.sum(x == y)),
            )


def reference(root, label, study, method, requested):
    spec, rows = selected(root, study, method, requested)
    if not rows:
        return None, []
    cfg = spec["config"]
    profile = {"short": "short", "colab": "budget"}.get(label, "paper")
    if cfg != config(cfg["name"], **profile_options(profile, cfg["name"])):
        raise ValueError(f"Unexpected reference training profile for {label}/{method}")
    step = spec["step"]
    if label == "interim" and step != 36662:
        raise ValueError("Unrecognized intermediate run")
    if label != "interim" and step != cfg["steps"]:
        raise ValueError("Reference schedule is incomplete")
    records = [json.loads(row) for row in rows.values()]
    if not all(r["model"] == spec["sha256"][:16] and r["step"] == step for r in records):
        raise ValueError("Inconsistent comparison model")
    return f"{label}/{method}/{step}", records


def contrasts(data, jobs, references, draws):
    for job in jobs:
        study, method = job["study"], job["method"]
        if not job["observed"] or job["role"] != "model" or study not in METRICS:
            continue
        left = data.get(study, method)
        others = []
        if method in ("large", "main-0"):
            if study in ("main", "low", "known", "response"):
                others = [
                    (j["method"], None) for j in jobs if j["role"] == "control" and j["study"] == study
                ]
            if study == "prediction":
                others = [("tab_all", [("bma_rmse", "rmse"), ("oracle_rmse", "oracle_rmse")])]
            if study == "support_predict":
                yield from comparison(
                    study,
                    method,
                    "ols",
                    left,
                    data.get("support", "ols"),
                    draws,
                    [("ratio_noise", "ratio_noise")],
                )
        if method == "knockoff":
            others = [("lasso", None), ("rf", None)]
        if method == "main-0":
            others.extend((name, None) for name in ("ablation", "main-1", "main-2"))
        if method == "large":
            others.append(("main-0", None))
        if method.startswith("omega-") and method != "omega-00-0":
            others.append(("omega-00-0", None))
            if method.endswith("-1"):
                others.append((method[:-1] + "0", None))
        for right, fields in others:
            yield from comparison(study, method, right, left, data.get(study, right), draws, fields)
        for label, root in references.items():
            if label not in ("short", "paper", "interim", "colab"):
                raise ValueError("Unknown comparison source")
            if label == "colab" and method != "main-0":
                continue
            other, rows = reference(root, label, study, method, [r["key"] for r in left])
            if rows:
                yield from comparison(study, method, other, left, rows, draws)


def evaluate(root, dest, references=None, panel="balanced", draws=2000):
    dest.mkdir(exist_ok=True, parents=True)
    jobs = inventory(root, panel)
    data = Ledger(root, draws)
    write_csv(dest / FILES[0], jobs)
    totals = {}
    for role in ("model", "control"):
        source = [r for r in jobs if r["role"] == role]
        totals[role] = dict(
            jobs=len(source),
            complete=sum(r["complete"] for r in source),
            observed=sum(r["observed"] for r in source),
            planned=sum(r["target"] for r in source),
            original=sum(r["paper"] for r in source),
        )
    totals["panel"] = panel
    common = shared_numerics(root)
    if common:
        totals["shared_numerics"] = common
    totals["draws"] = draws
    totals["settings"] = (
        "Cases selected before scoring. All planned repetitions retained within each completed cell."
    )
    totals["inference"] = (
        "Bootstrap whole cases within each reported group. Pair by case before resampling. Intervals are descriptive and exclude training-seed uncertainty."
    )
    with collect_witnesses(True):
        stats = list(estimates(data, jobs, draws))
        deltas = list(contrasts(data, jobs, references or {}, draws))
        seeds, selection = seed_results(data, jobs, draws)
        if selection:
            totals["seed_selection"] = selection
        if references and "colab" in references:
            from scripts.budget_cloud import summarize

            totals["colab"] = summarize(root, references["colab"])
    write_csv(dest / FILES[2], stats)
    write_csv(dest / FILES[3], deltas)
    if seeds:
        write_csv(dest / FILES[4], seeds)
        totals["seed_metrics"] = len(seeds)
    totals["estimates"] = len(stats)
    totals["contrasts"] = len(deltas)
    dump(dest / FILES[1], totals)
    active = [True, True, bool(stats), bool(deltas), bool(seeds)]
    return [f for f, use in zip(FILES, active, strict=True) if use]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for label in ("short", "interim", "paper", "colab"):
        parser.add_argument("--" + label, type=Path)
    args = parser.parse_args()
    print(
        evaluate(
            args.root, args.out, {k: v for k, v in vars(args).items() if k not in ("root", "out") and v}
        )
    )
