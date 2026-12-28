"""Replay design D AUPRCs from inclusion probabilities, without loading model weights.

The original audit regenerates covariates, response noise and assignments. Here
the audit's record hash and the paired probability vectors bind every contrast
to the exact same datasets as the standard run, including retained real columns.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from scripts import weight_draws as draws
from scripts.learning_curve import check_header
from selectpfn.report import write_csv

STEPS = (36662, 80000)
RESULTS = "design_D_by_weight.csv"
SUMMARY = "design_D_sensitivity.csv"
FILES = ("config.json", "checks.json", "draws.jsonl")


def freeze(trajectory, base=Path("output/verification/response_draws"), final=Path("runs/draws-80000")):
    """An incomplete run is never added to a frozen snapshot."""
    for k, src in zip(STEPS, (base, final), strict=True):
        if not (src / "checks.json").is_file():
            continue
        if not (trajectory / f"step-{k}/identity.json").is_file():
            raise ValueError(f"Missing primary dataset identities at {k}")
        dest = trajectory / f"draws-{k}"
        dest.mkdir()
        for name in FILES:
            shutil.copyfile(src / name, dest / name)


def sample(row, ref):
    """Use actual retained columns in the known-truth tasks."""
    p = int(ref["columns"])
    active = ref["active"]
    if (
        len(active) != 8
        or len(set(active)) != 8
        or any(type(i) is not int or i < 0 or i >= p for i in active)
        or active != row["active"]
        or p != len(ref["q"])
        or len(row["draws"]) != len(draws.SEEDS)
    ):
        raise ValueError("Inconsistent design D columns or missing draws")
    truth = np.isin(np.arange(p), active)
    fingerprints, scores = [], []
    for seed, item in zip(draws.SEEDS, row["draws"], strict=True):
        q = np.asarray(item["q"], dtype=float)
        if (
            item["seed"] != seed
            or not 0 <= item["max_error"] <= 1e-12
            or not re.fullmatch("[0-9a-f]{24}", item["fingerprint"])
            or q.shape != (p,)
            or not np.isfinite(q).all()
            or np.any((q < 0) | (q > 1))
        ):
            raise ValueError("Invalid design D sensitivity row")
        if seed == 0 and (item["fingerprint"] != ref["fingerprint"] or not np.array_equal(q, ref["q"])):
            raise ValueError("Design D anchor differs from standard predictions")
        scores.append(float(average_precision_score(truth, q)))
        fingerprints.append(item["fingerprint"])
    if abs(scores[0] - ref["auprc"]) > 1e-12 or len(set(fingerprints)) != len(draws.SEEDS):
        raise ValueError("Inconsistent D anchor or duplicate response")
    return scores, fingerprints


def read_audit(folder, anchor, k):
    identity = json.loads((anchor / "identity.json").read_text())
    meta = json.loads((folder / "config.json").read_text())
    proof = json.loads((folder / "checks.json").read_text())
    records = (folder / "draws.jsonl").read_bytes()
    if (
        k not in STEPS
        or identity["step"] != k
        or not draws.valid_model(meta["model"], identity)
        or meta["first_replicates"] != 2
        or meta["seeds"] != list(draws.SEEDS)
        or meta["studies"] != list(draws.STUDIES)
        or proof["step"] != k
        or proof["model"] != identity["weights"]
        or proof["cases"] != len(draws.plan())
        or proof["fits"] != proof["cases"] * len(draws.SEEDS)
        or proof["changed_on_same_draw"] != 0
        or not 0 <= proof["max_standardized_noise_difference"] <= 1e-12
        or hashlib.sha256(records).hexdigest() != proof["sha256"]
        or not records.endswith(b"\n")
    ):
        raise ValueError(f"Invalid design D audit at {k}")
    refs = draws.evidence(anchor, identity)
    if sum(len(r["q"]) for r in refs.values()) != proof["same_draw_probability_checks"]:
        raise ValueError("Mismatched design D probability count")
    for study in draws.STUDIES:
        settings = json.loads((anchor / study / "main-0.meta.json").read_text())
        check_header(settings, k, study, identity)
        if any(settings[key] != value for key, value in meta["model"].items()):
            raise ValueError(f"Mismatched model for {study} at {k}")
    return refs, records.splitlines()


def evaluate(trajectory, out):
    """Condition on a single response network across all cases for each seed."""
    per_seed, summary, panels = [], [], []
    prior = None
    for k in STEPS:
        folder = trajectory / f"draws-{k}"
        if not folder.is_dir():
            continue
        refs, lines = read_audit(folder, trajectory / f"step-{k}", k)
        data = {study: [] for study in draws.STUDIES}
        fingerprints = []
        for raw, (study, c) in zip(lines, draws.plan(), strict=True):
            row = json.loads(raw)
            if (row["study"], row["key"]) != (study, c.key):
                raise ValueError("Unexpected order of design D tasks")
            scores, ids = sample(row, refs[study, c.key])
            data[study].append(scores)
            fingerprints.append((ids, row["active"]))
        if prior is not None and prior != fingerprints:
            raise ValueError("Design D response draws changed between checkpoints")
        prior = fingerprints
        for study, cases in data.items():
            means = np.mean(cases, axis=0)
            for seed, value in zip(draws.SEEDS, means, strict=True):
                per_seed.append(dict(step=k, study=study, seed=seed, cases=len(cases), auprc=value))
            alt, original = means[1:], means[0]
            p05, p50, p95 = np.percentile(alt, [5, 50, 95])
            summary.append(
                dict(
                    step=k,
                    study=study,
                    cases=len(cases),
                    original=original,
                    alternatives=len(alt),
                    mean=alt.mean(),
                    sd=alt.std(ddof=1),
                    p05=p05,
                    median=p50,
                    p95=p95,
                    higher=int(np.sum(alt > original)),
                    mean_change=alt.mean() - original,
                )
            )
        panels.append(
            dict(panel=f"response_weights_{k}", cases=len(lines), planned=len(draws.plan()), complete=True)
        )
    if summary:
        write_csv(out / RESULTS, per_seed)
        write_csv(out / SUMMARY, summary)
    return panels
