"""Recheck the seed-zero comparisons in Tables 15 and 20 from individual games.

Restrict this diagnostic to comparators on the entire 50-replicate grid.
The primary report separately tracks the two smaller TabPFN grids. Never
apply a multiple-comparison correction to an incomplete family.
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import rankdata

from scripts.budget_panel import selected
from selectpfn.aggregate import PAIRS, N, expected
from selectpfn.comparability import paired_equal
from selectpfn.data import grid
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap, signed

FILE = "standard_pairs.csv"
MODEL = "main-0"
STUDIES = {"main": 15, "low": 20}


def methods(study):
    return [
        other
        for model, other in PAIRS[STUDIES[study]]
        if model == MODEL and expected(study, other) == N[study]
    ]


def plan():
    return {s: dict(table=t, cases=N[s], comparisons=methods(s)) for s, t in STUDIES.items()}


def eligible_final(primary):
    """Keep earlier or reduced studies replayable, even with no full-size comparator."""
    for study in STUDIES:
        keys = [c.key for c in grid(study)]
        header, data = selected(primary, study, MODEL, keys, strict=True)
        if (
            not header
            or header.get("step") != 80000
            or not header.get("full_schedule")
            or len(data) != N[study]
        ):
            return False
    return True


def log_probability(difference):
    """Two-sided normal approximation with zero differences removed and average tied ranks."""
    d = np.asarray(difference, dtype=float)
    if d.ndim != 1 or len(d) <= 50 or not np.isfinite(d).all():
        raise ValueError("Require a finite, nonempty large-sample vector")
    d = d[d != 0]
    if not len(d):
        return 0.0
    ranks = rankdata(np.abs(d), method="average")
    z = abs(float(np.sum(np.sign(d) * ranks))) / math.sqrt(float(np.sum(ranks**2)))
    return float((math.log(2) + log_ndtr(-z)) / math.log(10))


def analyze(study, other, focal, reference):
    """Match by canonical key, checking design, generator and actual data identity."""
    if other not in methods(study):
        raise ValueError("Unknown full-grid comparison")
    cases = {c.key: c.metadata() for c in grid(study)}
    if focal.keys() != cases.keys() or reference.keys() != cases.keys():
        raise ValueError("Missing or unexpected case in paired comparison")
    values, rounding = [], 0
    for key in sorted(cases):
        a, b = focal[key], reference[key]
        for name, row in ((MODEL, a), (other, b)):
            if (
                row["method"] != name
                or not row["fingerprint"]
                or any(row[k] != v for k, v in cases[key].items())
                or not 0 <= row["auprc"] <= 1
            ):
                raise ValueError(f"Incorrect score or dataset at {key}")
        if ("active" in b and a["active"] != b["active"]) or not paired_equal(
            key, a["fingerprint"], b["fingerprint"]
        ):
            raise ValueError(f"Different data at {key}")
        rounding += a["fingerprint"] != b["fingerprint"]
        values.append([a["auprc"], b["auprc"]])
    x, y = np.array(values).T
    d = x - y
    table = STUDIES[study]
    estimates = bootstrap(d, (table, f"{MODEL}-vs-{other}", "delta"))
    log_p = log_probability(d)
    p = signed(d)
    if not math.isclose(10**log_p, p, rel_tol=2e-10, abs_tol=1e-305):
        raise ValueError("Independent signed-rank statistics disagree")
    return dict(
        table=table,
        study=study,
        step=80000,
        reference=other,
        cases=len(d),
        rounding_witnesses=rounding,
        wins=int(np.sum(d > 0)),
        ties=int(np.sum(d == 0)),
        losses=int(np.sum(d < 0)),
        standard_mean=float(x.mean()),
        reference_mean=float(y.mean()),
        **estimates,
        wilcoxon_p=p,
        log10_p=log_p,
    )


def records(root, study, name):
    keys = [c.key for c in grid(study)]
    header, data = selected(root, study, name, keys, strict=True)
    if not header or list(data) != keys or len(data) != N[study]:
        raise ValueError(f"Incomplete grid for {study}/{name}")
    rows = {k: json.loads(v) for k, v in data.items()}
    if name == MODEL:
        if (
            header["step"] != 80000
            or header["full_schedule"] is not True
            or len(header["sha256"]) != 64
            or header["config"]["seed"] != 0
            or any(r["step"] != 80000 or r["model"] != header["sha256"][:16] for r in rows.values())
        ):
            raise ValueError("Require one completed standard model")
    elif header.get("options") or header.get("ensemble") not in (None, 8):
        raise ValueError("Unexpected reduced comparator")
    return header, rows


def evaluate(primary, controls, out, studies=tuple(STUDIES)):
    rows, counts = [], []
    identity = None
    for study in studies:
        header, focal = records(primary, study, MODEL)
        if identity is not None and header["sha256"] != identity:
            raise ValueError("Different final models in Tables 15 and 20")
        identity = header["sha256"]
        for name in methods(study):
            _, reference = records(controls, study, name)
            rows.append(analyze(study, name, focal, reference))
        counts.append(
            dict(panel=f"standard_pairs_{study}", cases=len(focal), planned=N[study], complete=True)
        )
    write_csv(out / FILE, rows)
    return counts
