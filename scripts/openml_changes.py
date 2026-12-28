"""Compare the two trained checkpoints on identical OpenML cases in Tables 12 and 13."""

from __future__ import annotations

import json

import numpy as np

from scripts.budget_panel import eligible, selected
from scripts.learning_curve import MODEL, match_cases
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

SOURCES = {"superconduct": 100, "tecator": 50, "topo_2_1": 100, "us_crime": 100}
TABLE = "openml_changes.csv"
MEASURES = {"known": ("auprc", "fdp"), "response": ("null_share", "rmse")}


def load_cases(source, study, step):
    keys = eligible(study, "paper", MODEL)
    header, records = selected(source, study, MODEL, keys, strict=True)
    if list(records) != list(keys):
        return []
    if (
        header["method"] != MODEL
        or header["step"] != step
        or header["full_schedule"] is not (step == 80000)
        or header["precision"] != "bf16"
        or header["study"] != study
        or (study == "response" and header["draws"] != 64)
    ):
        raise ValueError(f"Different OpenML model at {step}/{study}")
    ref = {c.key: c.metadata() for c in grid(study)}
    rows = []
    for key in sorted(keys):
        row = json.loads(records[key])
        if (
            row["step"] != step
            or row["model"] != header["sha256"][:16]
            or row["method"] != MODEL
            or any(row[k] != expected for k, expected in ref[key].items())
        ):
            raise ValueError(f"Different OpenML observations at {key}")
        rows.append(row)
    return rows


def contrast(earlier, later, study, source, metric):
    """Use paired resampling, with a geometric mean for within-case RMSE ratios."""
    if metric not in MEASURES[study]:
        raise ValueError("Invalid OpenML statistic")
    match_cases(study, earlier, later)
    if any(
        a["source"] != b["source"] or (source != "all" and source != a["source"])
        for a, b in zip(earlier, later, strict=True)
    ):
        raise ValueError("Different OpenML sources")
    values = np.array([[r[metric] for r in rows] for rows in (earlier, later)], dtype=float)
    ratio = metric == "rmse"
    valid = (values > 0) if ratio else ((values >= 0) & (values <= 1))
    if not (np.all(np.isfinite(values)) and np.all(valid)):
        raise ValueError("Invalid OpenML metric")
    old, new = values
    diff = new / old if ratio else new - old
    ref = 1.0 if ratio else 0.0
    return dict(
        study=study,
        source=source,
        metric=metric,
        cases=len(new),
        earlier=36662,
        later=80000,
        contrast="ratio" if ratio else "difference",
        decreases=int((diff < ref).sum()),
        ties=int((diff == ref).sum()),
        increases=int((diff > ref).sum()),
        **bootstrap(diff, ("checkpoint-openml", study, source, metric), geo=ratio),
    )


def evaluate(interim, final, destination):
    results = []
    for study in MEASURES:
        second = load_cases(final, study, 80000)
        if not second:
            continue
        first = load_cases(interim, study, 36662)
        match_cases(study, first, second)
        for src, n in {"all": 350, **SOURCES}.items():
            subset = [
                [r for r in sample if src == "all" or r["source"] == src] for sample in (first, second)
            ]
            if len(subset[0]) != n * (4 if study == "known" else 1):
                raise ValueError("Mismatched OpenML replicate counts")
            results.extend(contrast(*subset, study, src, metric) for metric in MEASURES[study])
    if results:
        write_csv(destination / TABLE, results)
    return results
