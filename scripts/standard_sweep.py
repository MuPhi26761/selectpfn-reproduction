"""Reconstruct Table 6 thresholds from the two individual interaction decisions."""

from __future__ import annotations

import json
import math
from itertools import product

import numpy as np

from scripts.budget_panel import selected
from scripts.toy_uncertainty import solve_likelihood
from selectpfn.data import SWEEP_N, grid, seed
from selectpfn.numerics import C_VAR, SIN_K2, t50_ci
from selectpfn.report import write_csv

TABLE = "standard_sweep.csv"
PAIRS = ("12", "34")
MODEL = "main-0"


def decisions(r):
    q, active = np.asarray(r["q"]), np.asarray(r["active"])
    if (
        q.shape != (50,)
        or not np.all((q >= 0) & (q <= 1))
        or active.shape != (6,)
        or active.dtype.kind not in "iu"
        or not np.all((active >= 0) & (active < 50))
        or len(set(active)) != 6
        or np.flatnonzero(q > 0.5).tolist() != r["indices"]
    ):
        raise ValueError("Invalid Table 6 probabilities or column permutation")
    hits = (q[active[:4]] > 0.5).reshape(2, 2).sum(1)
    if any(h / 2 != r["hit" + k] for h, k in zip(hits, PAIRS, strict=True)):
        raise ValueError("Reported interactions differ from individual decisions")
    return tuple(int(h) for h in hits)


def cells(records, *, model=MODEL, step=80000):
    """Keep x3 and x4 together and distinguish one detection from two."""
    for n, snr in product(SWEEP_N, (1, 2, 5, 10, 20)):
        group = [r for r in records if r["n"] == n and r["snr"] == snr]
        if len(group) != 100 or {r["rep"] for r in group} != set(range(100)):
            raise ValueError("Expected 100 distinct replicates of each interaction setting")
        for pair, hits in zip(PAIRS, zip(*(decisions(r) for r in group), strict=True), strict=True):
            neither, one, both = map(int, np.bincount(hits, minlength=3))
            yield dict(
                model=model,
                step=step,
                n=n,
                snr=snr,
                pair=pair,
                information=n * snr * (SIN_K2 if pair == "34" else 1.0) / C_VAR,
                cases=len(group),
                neither=neither,
                one=one,
                both=both,
                detected=sum(hits),
                proportion=sum(hits) / (2 * len(group)),
            )


def threshold(rows, pair, *, model=MODEL, step=80000):
    """Rebuild the logistic crossing and bootstrap from the grouped hit counts."""
    if pair not in PAIRS:
        raise ValueError("Unknown interaction")
    rows = [r for r in rows if str(r["pair"]) == pair]
    wanted = set(product(SWEEP_N, (1, 2, 5, 10, 20)))
    if len(rows) != len(wanted) or {(int(r["n"]), int(r["snr"])) for r in rows} != wanted:
        raise ValueError("Invalid Table 6 grid")
    x, y = [], []
    for r in rows:
        info = int(r["n"]) * int(r["snr"]) * (SIN_K2 if pair == "34" else 1.0) / C_VAR
        counts = [int(r[k]) for k in ("neither", "one", "both")]
        hits = counts[1] + 2 * counts[2]
        if (
            int(r["step"]) != step
            or r["model"] != model
            or float(r["information"]) != info
            or min(counts) < 0
            or sum(counts) != 100
            or int(r["cases"]) != 100
            or int(r["detected"]) != hits
            or float(r["proportion"]) != hits / 200
        ):
            raise ValueError("Invalid hit counts or information index")
        x.extend([info] * 100)
        y.extend(np.repeat([0.0, 0.5, 1.0], counts))
    point, lo, hi = t50_ci(x, y, seed("threshold", model, pair))
    if point == "below":
        return f"<{round(min(x))}", None, None
    if point == "not reached":
        return point, None, None
    # Independent score-equation implementation using one binomial row per configuration.
    ref = solve_likelihood(
        np.array([[int(r["detected"]) for r in rows]]),
        np.full(len(rows), 200),
        np.array([float(r["information"]) for r in rows]),
    )[0]
    if not math.isclose(point, ref, abs_tol=1e-8, rel_tol=1e-11):
        raise ValueError("Reconstructed interaction thresholds disagree")
    return point, lo, hi


def evaluate(primary, out):
    cases = {c.key: c.metadata() for c in grid("sweep")}
    header, raw = selected(primary, "sweep", MODEL, cases, strict=True)
    if len(raw) != len(cases):
        return []
    if header["step"] != 80000 or not header["full_schedule"] or header["config"]["seed"] != 0:
        raise ValueError("Expected final standard model for the interaction sweep")
    data = [json.loads(raw[k]) for k in cases]
    for key, r in zip(cases, data, strict=True):
        if (
            any(r[k] != v for k, v in cases[key].items())
            or r["step"] != 80000
            or r["method"] != MODEL
            or r["model"] != header["sha256"][:16]
            or not r["fingerprint"]
        ):
            raise ValueError("Different simulation or checkpoint in Table 6")
    output = list(cells(data))
    write_csv(out / TABLE, output)
    return [dict(panel="standard_sweep", cases=len(data), planned=3000, complete=True)]
