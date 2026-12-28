"""Paired design D diagnostic on the saved 36,662- and 80,000-step models.

Hold every feature, active column, standardized error and model weight fixed.
Replace only the unknown response network and rescale the noise for the same SNR.
The first two replicates of every setting use all 65 networks from the OLS
diagnostic, including the original draw. This does not select a new primary seed.
The optional 800-row diagnostic uses only the additional support cases at the
final checkpoint. Its records and checks are kept in a separate directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from selectpfn import data
from selectpfn.bench import parts, recover
from selectpfn.evaluate import source_info
from selectpfn.inference import Predictor
from selectpfn.power import paused
from selectpfn.report import write_csv
from selectpfn.scoring import score

SEEDS = tuple(range(65))
STUDIES = ("main", "low", "known")
SUPPORT = ("support",)
MEASURES = ("auprc", "auroc", "tpr", "fdp", "exact", "selected")
SOURCE = Path("runs/interim/step-36662/results")
MODEL = Path("runs/colab/main-0-paper-36662/paper/checkpoints/main-0/latest.pt")
HASH = "7baf93379aba600a4cfb5cae83e0c8d06a38610ddb3a2f28a85a7751cfa125fd"
WORK = Path("runs/draws-36662")


def plan(studies=STUDIES):
    if studies not in (STUDIES, SUPPORT):
        raise ValueError("Invalid response diagnostic")
    # Keep each full repeat balanced across the three sets of designs.
    return [
        (study, c)
        for rep in range(2)
        for study in studies
        for c in data.grid(study, reps=2)
        if c.rep == rep and c.design == "D" and (study != "support" or c.n == 800)
    ]


def generate(c, seed):
    with patch.object(data, "D_WEIGHTS", data._d_weights(seed)):
        d = data.dataset(c, m=0)
        signal = data.signal("D", d.X[:, d.active])
        ratio = signal.var() / d.sigma**2
        if not np.isclose(ratio, c.snr, rtol=1e-12, atol=0):
            raise ValueError("Incorrect signal-to-noise ratio")
        return d, (d.y - signal) / d.sigma


def compare(original, other):
    a, b = original
    x, y = other
    if not np.array_equal(a.X, x.X) or not np.array_equal(a.active, x.active):
        raise ValueError("The covariates or active support changed")
    difference = float(np.max(np.abs(b - y)))
    if difference > 1e-12:
        raise ValueError("The standardized observation noise changed")
    return difference


def identity_for(step):
    if step == 36662:
        return dict(step=step, weights=HASH)
    if step != 80000:
        raise ValueError("Choose one of the two planned design D checkpoints")
    from scripts.learning_curve import verified_model

    return verified_model(step)


def valid_model(settings, identity):
    step = identity["step"]
    return (
        step in (36662, 80000)
        and (step != 36662 or identity["weights"] == HASH)
        and settings["method"] == "main-0"
        and settings["step"] == step
        and settings["sha256"] == identity["weights"]
        and settings["device"] == "mlx"
        and settings["precision"] == "bf16"
        and settings["full_schedule"] is (step == 80000)
        and all(settings[k] == identity[k] for k in ("tasks", "cells", "history") if k in identity)
    )


def evidence(source, identity=None, studies=STUDIES):
    if identity is None:
        identity = identity_for(36662)
    if studies == SUPPORT and identity["step"] != 80000:
        raise ValueError("The 800-row diagnostic requires the final network")
    refs = {}
    keys = {(s, c.key) for s, c in plan(studies)}
    for study in studies:
        path = source / study / "main-0.jsonl"
        settings = json.loads(path.with_suffix(".meta.json").read_text())
        if settings["study"] != study or not valid_model(settings, identity):
            raise ValueError("Unexpected reference checkpoint")
        for r in parts(path):
            key = (study, r["key"])
            if key in keys:
                if key in refs or r["model"] != identity["weights"][:16] or r["step"] != identity["step"]:
                    raise ValueError("Duplicate or mismatched primary result")
                refs[key] = r
    if set(refs) != keys:
        raise ValueError("Missing reference predictions")
    return refs


def anchor(d, q, ref):
    if d.fingerprint() != ref["fingerprint"] or not np.array_equal(d.active, ref["active"]):
        raise ValueError("The original dataset differs")
    if not np.array_equal(q, ref["q"]):
        raise ValueError("Original draw probabilities differ from the matching evaluation")


def run(out, source, checkpoint, step=36662, studies=STUDIES):
    identity = identity_for(step)
    refs = evidence(source, identity, studies)
    net = Predictor(checkpoint, device="mlx", precision="bf16")
    info = source_info(net)[1]
    if not valid_model(info, identity):
        raise ValueError("Unexpected weights")
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    meta = dict(model=info, first_replicates=2, seeds=list(SEEDS), studies=list(studies))
    if config.exists() and json.loads(config.read_text()) != meta:
        raise ValueError("Use a fresh run directory for different settings")
    config.write_text(json.dumps(meta, indent=2) + "\n")
    path = out / "draws.jsonl"
    recover(path)
    done = list(parts(path))
    cases = plan(studies)
    if [(r["study"], r["key"]) for r in done] != [(s, c.key) for s, c in cases[: len(done)]]:
        raise ValueError("Nonconsecutive records")
    start = time.monotonic()
    with path.open("a", buffering=1) as f:
        for i, (study, c) in enumerate(cases[len(done) :], len(done) + 1):
            if paused(out):
                raise SystemExit(75)
            initial = generate(c, 0)
            draws = []
            for seed in SEEDS:
                current = generate(c, seed) if seed else initial
                err = compare(initial, current)
                d = current[0]
                q = net.probabilities(d.X, d.y)
                if not seed:
                    anchor(d, q, refs[study, c.key])
                draws.append(dict(seed=seed, fingerprint=d.fingerprint(), max_error=err, q=q.tolist()))
            row = dict(study=study, key=c.key, active=initial[0].active.tolist(), draws=draws)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
            elapsed = time.monotonic() - start
            print(
                f"{study} {i}/{len(cases)}, {i * len(SEEDS)} fits in total, this segment {elapsed:.1f}s, ETA "
                f"{elapsed * (len(cases) - i) / (i - len(done)) / 60:.1f}min",
                flush=True,
            )


def audit(out, source, step=36662, studies=STUDIES):
    meta = json.loads((out / "config.json").read_text())
    identity = identity_for(step)
    if (
        not valid_model(meta["model"], identity)
        or meta["seeds"] != list(SEEDS)
        or meta["first_replicates"] != 2
        or meta["studies"] != list(studies)
    ):
        raise ValueError("Model or design network mismatch")
    refs = evidence(source, identity, studies)
    records = out / "draws.jsonl"
    observed = {s: [] for s in studies}
    max_diff = 0.0
    pairs = 0
    for (study, c), r in zip(plan(studies), parts(records), strict=True):
        if r["key"] != c.key or r["study"] != study:
            raise ValueError("Unexpected dataset")
        original = generate(c, 0)
        if r["active"] != original[0].active.tolist():
            raise ValueError("Unexpected support")
        scores = []
        for seed, z in zip(SEEDS, r["draws"], strict=True):
            check = original if not seed else generate(c, seed)
            d = check[0]
            err = compare(original, check)
            if (
                err > 1e-12
                or not 0 <= z["max_error"] <= 1e-12
                or z["seed"] != seed
                or z["fingerprint"] != d.fingerprint()
            ):
                raise ValueError("Inconsistent matched data")
            max_diff = max(max_diff, err, z["max_error"])
            q = np.asarray(z["q"])
            if not seed:
                anchor(d, q, refs[study, c.key])
                pairs += len(q)
            if q.shape != (d.X.shape[1],) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
                raise ValueError("Invalid probability")
            metrics = score(d, q, q > 0.5)
            scores.append([metrics[k] for k in MEASURES])
        observed[study].append(scores)
    by_seed, variation = [], []
    for domain in studies:
        all_values = np.array(observed[domain])
        means = all_values.mean(axis=0)
        for i in SEEDS:
            by_seed.append(
                dict(
                    study=domain,
                    seed=i,
                    cases=len(all_values),
                    **dict(zip(MEASURES, means[i], strict=True)),
                )
            )
        for k, name in enumerate(MEASURES):
            a = means[1:, k]
            lo, mid, hi = np.percentile(a, [5, 50, 95])
            half = len(all_values) // 2
            left, right = all_values[:half, 1:, k].mean(0), all_values[half:, 1:, k].mean(0)
            repeat = np.corrcoef(left, right)[0, 1] if left.std() and right.std() else None
            variation.append(
                dict(
                    study=domain,
                    metric=name,
                    cases=len(all_values),
                    original=means[0, k],
                    alternatives=len(a),
                    average=a.mean(),
                    sd=a.std(ddof=1),
                    min=a.min(),
                    p05=lo,
                    median=mid,
                    p95=hi,
                    max=a.max(),
                    replicate_correlation=repeat,
                )
            )
    write_csv(out / "by_seed.csv", by_seed)
    write_csv(out / "variation.csv", variation)
    proof = dict(
        scope="Paired response-network sensitivity for the intermediate checkpoint only"
        if step == 36662
        else "Paired response-network sensitivity for the final standard model",
        model=identity["weights"],
        step=step,
        cases=len(plan(studies)),
        fits=len(plan(studies)) * len(SEEDS),
        same_draw_probability_checks=pairs,
        changed_on_same_draw=0,
        max_standardized_noise_difference=max_diff,
        sha256=hashlib.sha256(records.read_bytes()).hexdigest(),
    )
    (out / "checks.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", type=int, choices=(36662, 80000), default=36662)
    p.add_argument("--out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--support-800", action="store_true")
    args = p.parse_args()
    step = args.step
    work = args.out or (WORK if step == 36662 else Path("runs/draws-80000"))
    source = args.source or (SOURCE if step == 36662 else Path("runs/trajectory/step-80000/results"))
    studies = STUDIES
    if args.support_800:
        if step != 80000:
            p.error("--support-800 requires --step 80000")
        studies = SUPPORT
        work = args.out or Path("runs/draws-support-800")
        source = args.source or Path("runs/trajectory/step-80000/main-grid")
    model = args.checkpoint or (
        MODEL if step == 36662 else Path("runs/colab/main-0-paper-80000/paper/checkpoints/main-0/latest.pt")
    )
    if args.audit:
        audit(work, source, step, studies)
    else:
        run(work, source, model, step, studies)
