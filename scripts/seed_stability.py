"""Count simulated datasets once when comparing the three Table 11 training seeds."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from selectpfn.aggregate import SEEDS
from selectpfn.data import seed
from selectpfn.statistics import calibration, paired

DESIGN = ("design", "n", "p", "rho", "snr")


def align(runs, calibration_study=False):
    """Require a complete one-to-one match, including labels and design parameters."""
    if len(runs) != 3 or not runs[0]:
        raise ValueError("Expected three nonempty evaluation sets")
    fields = (
        ("n", "p", "dep", "snr", "family", "active")
        if calibration_study
        else (*DESIGN, "rep", "data_seed", "active", "fingerprint")
    )
    keys = [r["key"] for r in runs[0]]
    ordered = []
    for rows in runs:
        index = {r["key"]: r for r in rows}
        if len(keys) != len(index) or len(rows) != len(index) or set(keys) != index.keys():
            raise ValueError("Missing or duplicated dataset across seeds")
        series = [index[k] for k in keys]
        # In calibration the identity is the numbered simulation and recorded prior parameters.
        pairs = zip(runs[0], series, strict=True) if calibration_study else paired(runs[0], series)
        for a, b in pairs:
            if any(a[x] != b[x] for x in fields):
                raise ValueError(f"Dataset metadata changed across seeds at {a['key']}")
        ordered.append(series)
    return list(zip(*ordered, strict=True))


def within_cell(triples, metric, label, draws):
    """Resample datasets within settings with all three fitted models kept together."""
    grouped = defaultdict(list)
    for rows in triples:
        grouped[tuple(rows[0][k] for k in DESIGN)].append(rows)
    if not grouped or len({len(v) for v in grouped.values()}) != 1:
        raise ValueError("Expected the same number of replicates for each setting")
    values = np.asarray(
        [[[r[metric] for r in rows] for rows in group] for group in grouped.values()], dtype=float
    )
    if not np.isfinite(values).all() or values.shape[2] != 3:
        raise ValueError("Expected three finite estimates per dataset")
    cells, reps = values.shape[:2]
    means = values.mean(axis=(0, 1))
    ci = [None, None]
    if reps > 1 and draws:
        rng = np.random.default_rng(seed("within-setting seed averages", label))
        out = np.empty(draws)
        center = values.mean(axis=2)
        chunk = max(1, 500_000 // (cells * reps))
        for pos in range(0, draws, chunk):
            part = out[pos : pos + chunk]
            ix = rng.integers(reps, size=(len(part), cells, reps), dtype=np.int32)
            part[:] = center[np.arange(cells)[:, None], ix].mean(axis=(1, 2))
        ci = np.quantile(out, [0.025, 0.975]).tolist()
    row = summarize(label, means, len(triples), cells, reps, ci)
    if metric == "exact" and np.all(values == 0):
        # The independent observations are datasets. On each dataset, success
        # means that any of the three fixed networks found exactly the truth.
        # AM-GM bounds the probability of no successes by (1-mean(p))**N.
        row["upper_95_any_fit"] = float(-np.expm1(np.log(0.05) / len(triples)))
    return row


def summarize(label, means, datasets, settings, reps, ci):
    return dict(
        metric=label,
        datasets=datasets,
        evaluations=datasets * 3,
        settings=settings,
        repetitions=reps,
        seed_0=float(means[0]),
        seed_1=float(means[1]),
        seed_2=float(means[2]),
        estimate=float(np.mean(means)),
        seed_sd=float(np.std(means, ddof=1)),
        case_lo=ci[0],
        case_hi=ci[1],
        upper_95_any_fit=None,
    )


def results(data, jobs, draws):
    complete = {(j["study"], j["method"]) for j in jobs if j["complete"] and j["role"] == "model"}
    table = []
    selection = {}
    for study in ("main", "support", "calibration"):
        if not all((study, method) in complete for method in SEEDS):
            continue
        runs = [data.get(study, m) for m in SEEDS]
        cluster = align(runs, study == "calibration")
        if study == "calibration":
            means = [calibration(rows, 10)["summary"]["ece"] for rows in runs]
            table.append(summarize("ece", means, len(cluster), 1, len(cluster), [None, None]))
        elif study == "main":
            for name, field in [("auprc", "auprc"), ("exact", "exact"), ("C", "auprc")]:
                subset = [t for t in cluster if name != "C" or t[0]["design"] == "C"]
                table.append(within_cell(subset, field, name, draws))
            sets = [[frozenset(r["indices"]) for r in t] for t in cluster]
            selection = dict(
                datasets=len(sets),
                agree=sum(len(set(t)) == 1 for t in sets),
                all_empty=sum(not any(t) for t in sets),
                any_exact=sum(any(r["exact"] for r in t) for t in cluster),
                all_exact=sum(all(r["exact"] for r in t) for t in cluster),
            )
        else:
            subset = [t for t in cluster if t[0]["design"] == "C" and t[0]["n"] == 800]
            table.append(within_cell(subset, "exact", "exact_C800", draws))
    return table, selection
