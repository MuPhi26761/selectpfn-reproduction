"""Audit the left panel of Figure 3 at each observed prior weight and information index."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from scripts.omega_fit import NAMES
from selectpfn.data import grid
from selectpfn.numerics import C_VAR, SIN_K2

FILE = "omega_pooled.csv"
REFERENCE = Path(__file__).resolve().parents[1] / "reference/figure3_counts.csv"


def pooled(scores, metadata, source=REFERENCE):
    """Count both interaction positions, pooling equal n × SNR and training seeds.

    The published integer counts are inferred from the plotted points. A
    positive weight requires both seeds for the original denominator. A
    one-seed measurement is retained separately with no matched difference.
    """
    with source.open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    products = np.asarray([c.n * c.snr for c in grid("sweep", 100)])
    if not scores or not set(scores) <= set(NAMES) or scores.keys() != metadata.keys():
        raise ValueError("Expected matched training metadata for the Table 6 variants")
    steps = {v["steps"] for v in metadata.values()}
    if len(steps) != 1 or len(products) != 3000:
        raise ValueError("Compare only complete grids on one training schedule")
    step = steps.pop()
    groups = {}
    for model, values in scores.items():
        name = metadata[model]
        seed, weight = int(model[-1]), int(model[6:8])
        hits = 2 * np.asarray(values["hit34"], float)
        if (
            name["seed"] != seed
            or name["omega"] != weight / 100
            or name["cases"] != len(products)
            or hits.shape != products.shape
            or not np.isin(hits, [0, 1, 2]).all()
        ):
            raise ValueError("Wrong Table 6 seed, weight, grid or number of selected interactions")
        groups.setdefault(weight, {})[seed] = hits.astype(np.int8)
    seen = set()
    results = []
    for row in reference:
        weight = round(100 * float(row["weight"]))
        value = int(row["n_times_snr"])
        mask = products == value
        n = int(mask.sum())
        required = 1 if weight == 0 else 2
        slots = int(row["trials"])
        printed = int(row["detected"])
        rate = float(row["rate"])
        x = float(row["index"])
        key = (weight, value)
        if (
            key in seen
            or not n
            or weight / 100 != float(row["weight"])
            or slots != 2 * n * required
            or not (0 <= printed <= slots)
            or not math.isclose(printed / slots, rate, abs_tol=1e-12)
            or not math.isfinite(x)
            or x <= 0
        ):
            raise ValueError("Different Figure 3 point or denominator")
        seen.add(key)
        if weight not in groups:
            continue
        selected = groups[weight]
        total = sum(int(v[mask].sum()) for v in selected.values())
        observed = 2 * n * len(selected)
        complete = observed == slots
        results.append(
            dict(
                steps=step,
                weight=weight / 100,
                n_times_snr=value,
                seed_0=0 in selected,
                seed_1=1 in selected,
                cases_per_seed=n,
                index=value * SIN_K2 / C_VAR,
                paper_index=x,
                hits=total,
                slots=observed,
                detection=total / observed,
                inferred_paper_hits=printed,
                paper_slots=slots,
                inferred_paper_rate=rate,
                same_seed_count=complete,
                difference=total / observed - rate if complete else None,
                same_count=total == printed if complete else None,
            )
        )
    if seen != {(w, v) for w in (0, 1, 3, 12, 30) for v in set(products)}:
        raise ValueError("Missing or repeated Figure 3 index")
    return results


def summaries(rows, models, step):
    """Reconcile the 20 plotted index values with the 30 original conditions."""
    overview = []
    weights = {int(name[6:8]) for name in models}
    if not weights or len(rows) != len(weights) * 20 or not set(models) <= set(NAMES):
        raise ValueError("Inconsistent Figure 3 models")
    for w in sorted(weights):
        subset = [r for r in rows if float(r["weight"]) == w / 100]
        seeds = [f"omega-{w:02d}-{s}" in models for s in (0, 1)]
        n = sum(seeds)
        required = 2 if w > 0 else 1
        complete = n == required
        if (
            len(subset) != 20
            or len({int(r["n_times_snr"]) for r in subset}) != 20
            or sum(int(r["cases_per_seed"]) for r in subset) != 3000
        ):
            raise ValueError("Missing Figure 3 observations")
        for r in subset:
            hits, slots = int(r["hits"]), int(r["slots"])
            paper_hits, paper_slots = int(r["inferred_paper_hits"]), int(r["paper_slots"])
            m = int(r["cases_per_seed"])
            if (
                int(r["steps"]) != step
                or [r["seed_0"], r["seed_1"]] != list(map(str, seeds))
                or (slots, paper_slots) != (2 * m * n, 2 * m * required)
                or not (0 <= hits <= slots and 0 <= paper_hits <= paper_slots and m > 0)
                or r["same_seed_count"] != str(complete)
                or r["same_count"] != (str(hits == paper_hits) if complete else "")
                or not math.isclose(hits / slots, float(r["detection"]), abs_tol=1e-12)
                or not math.isclose(
                    paper_hits / paper_slots, float(r["inferred_paper_rate"]), abs_tol=1e-12
                )
                or (not complete and r["difference"] != "")
                or (
                    complete
                    and not math.isclose(
                        hits / slots - paper_hits / paper_slots, float(r["difference"]), abs_tol=1e-12
                    )
                )
            ):
                raise ValueError("Inconsistent Figure 3 rate, seed count or training length")
        fields = ("hits", "slots", "inferred_paper_hits", "paper_slots")
        overview.append(
            dict(
                weight=w,
                seeds=n,
                required=required,
                **{k: sum(int(r[k]) for r in subset) for k in fields},
                equal=sum(r["same_count"] == "True" for r in subset) if complete else None,
            )
        )
    return overview
