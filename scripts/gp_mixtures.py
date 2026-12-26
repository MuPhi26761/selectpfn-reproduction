"""Decompose Table 7's predictive score on the fixed GP tasks. See Appendix B.3.

Compute every conditional density once. A cache entry contains only that
task's exact joint log evidences. Deletion of the cache does not alter results.
The primary score is always computed directly from the raw predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import betaln, entr, logsumexp

from scripts.gp_controls import read_tasks
from selectpfn.bench import parts, recover
from selectpfn.budget import PANELS, record_count
from selectpfn.data import seed
from selectpfn.exact import all_masks, subset_components
from selectpfn.power import paused
from selectpfn.prior import Prior, task_at
from selectpfn.report import write_csv
from selectpfn.statistics import bootstrap

COUNT = 2000
DRAWS = 64
BASE_METRICS = (
    "total_variation",
    "dependence_nats",
    "product_gap",
    "product64_gap",
    "sampling_exact_pip",
    "median_gap",
    "observed_mpm_posterior",
    "joint_gap_check",
)
MODEL_METRICS = (
    "dependence",
    "pip_error",
    "sampling",
    "prediction_head",
    "total",
    "matched_draws",
    "distinct_masks",
    "identity_error",
)


def digest(t):
    sha = hashlib.sha256()
    for a in (np.array([t.n, t.x.shape[1]], dtype="<i4"), t.x, t.info["y_raw"]):
        sha.update(np.ascontiguousarray(a).tobytes())
    return sha.hexdigest()


def components(i, ref, folder):
    t = task_at(i, prior=Prior("gp"), study="exact")
    assert str(i) == ref["key"] and (t.n, len(t.mask)) == (ref["n"], ref["p"])
    assert np.flatnonzero(t.mask).tolist() == ref["active"]
    key = digest(t)
    path = folder / f"{i:04d}-{key}.npy"
    if path.is_file():
        matrix = np.load(path, allow_pickle=False)
    else:
        matrix = subset_components(t.x, t.info["y_raw"], t.n)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.save(stream, matrix, allow_pickle=False)
        os.replace(tmp, path)
    if matrix.shape != (2 ** len(t.mask), 33) or not np.isfinite(matrix).all():
        raise ValueError(f"Unexpected GP evidence at task {i}")
    return key, matrix


def independent_weights(masks, q):
    """Probability of each binary vector under the product of the supplied marginals."""
    if not np.all(np.isfinite(q)) or np.min(q) < -1e-10 or np.max(q) > 1 + 1e-10:
        raise ValueError("Invalid inclusion probabilities")
    p = np.clip(q, 0, 1)
    w = np.prod(np.where(masks, p, 1 - p), axis=1)
    np.testing.assert_allclose(w.sum(), 1, atol=2e-14, rtol=0)
    np.testing.assert_allclose(w @ masks, p, atol=3e-14, rtol=0)
    return w


def marginals(i, ref, terms):
    masks = all_masks(ref["p"])
    k = masks.sum(axis=1)
    prior = betaln(1 + k, 2 + ref["p"] - k) - betaln(1, 2)
    joint = terms[:, 0] + prior
    logZ = logsumexp(joint)
    w = np.exp(joint - logZ)
    w /= w.sum()
    pi = w @ masks
    if not np.isclose(logZ, ref["log_evidence"], atol=2e-7, rtol=0):
        raise ValueError(f"Evidence mismatch at {i}")
    np.testing.assert_allclose(pi, ref["pip"], atol=2e-8, rtol=0)
    log_f = terms[:, 1:] - terms[:, [0]]
    # Independently recompose each exact density after conditioning on the mask.
    recon = logsumexp(log_f + joint[:, None] - logZ, axis=0)
    np.testing.assert_allclose(recon, ref["log_pred"], atol=3e-7, rtol=0)
    return masks, w, pi, log_f, recon


def sampled_masks(i, q):
    # Same threshold comparisons, ordering of features and random numbers as Predictor.infer.
    u = np.random.default_rng(seed("gp-bma", i)).random((DRAWS, len(q)))
    return (u < q) @ (1 << np.arange(len(q)))


def log_mix(log_f, weights):
    keep = weights > 0
    return logsumexp(log_f[keep] + np.log(weights[keep, None]), axis=0)


def score(i, ref, terms, fit=None):
    masks, w, pi, log_f, recon = marginals(i, ref, terms)
    original = np.asarray(ref["log_pred"])
    weights = independent_weights(masks, pi)
    product = log_mix(log_f, weights)
    idx = sampled_masks(i, pi)
    if fit is None:
        sampled = logsumexp(log_f[idx], axis=0) - np.log(DRAWS)
        median = int((pi > 0.5) @ (1 << np.arange(len(pi))))
        tv = float(0.5 * np.abs(weights - w).sum())
        mi = float(entr(weights).sum() - entr(w).sum())
        if mi < -2e-12 or 2 * tv * tv > mi + 3e-12:
            raise ValueError("Joint-to-product probability check failed")
        return dict(
            total_variation=tv,
            dependence_nats=mi,
            product_gap=float((original - product).mean()),
            product64_gap=float((original - sampled).mean()),
            sampling_exact_pip=float((product - sampled).mean()),
            median_gap=float((original - log_f[median]).mean()),
            observed_mpm_posterior=float(w[median]),
            joint_gap_check=float(np.max(abs(original - recon))),
        )
    if any(fit[k] != ref[k] for k in ("key", "p", "n", "active")) or fit["draws"] != DRAWS:
        raise ValueError("Model measurements are not paired")
    q = np.asarray(fit["pip"])
    fitted_product = log_mix(log_f, independent_weights(masks, q))
    picked = sampled_masks(i, q)
    mc = logsumexp(log_f[picked], axis=0) - np.log(DRAWS)
    network = np.asarray(fit["log_pred"])
    diff = np.stack((original - product, product - fitted_product, fitted_product - mc, mc - network))
    delta = original - network
    err = float(np.max(abs(diff.sum(axis=0) - delta)))
    if err > 3e-12:
        raise ValueError("Log-density decomposition failed")
    return dict(
        zip(
            MODEL_METRICS,
            [
                *map(float, diff.mean(axis=1)),
                float(delta.mean()),
                float(np.mean(idx == picked)),
                int(np.unique(picked).size),
                err,
            ],
            strict=True,
        )
    )


def summarize(rows, ref, out, model=None):
    output = []
    for i, r in enumerate(rows):
        if (
            r["key"] != str(i)
            or ref[i]["active"] != r["active"]
            or ref[i]["p"] != r["p"]
            or ref[i]["n"] != r["n"]
        ):
            raise ValueError("Different GP tasks or order")
        if model is not None:
            f = model[i]
            if f["model"] != r["model"] or r["step"] != f["step"]:
                raise ValueError("Unexpected checkpoint")
            gap = float(np.mean(np.asarray(ref[i]["log_pred"]) - f["log_pred"]))
            np.testing.assert_allclose(
                [r["total"], sum(r[k] for k in MODEL_METRICS[:4])], [gap, gap], atol=4e-12, rtol=0
            )
        else:
            assert r["joint_gap_check"] < 3e-7
            assert np.isclose(
                r["product64_gap"], r["product_gap"] + r["sampling_exact_pip"], atol=3e-12, rtol=0
            )
            assert (
                0 <= r["total_variation"] <= 1
                and 2 * r["total_variation"] ** 2 <= r["dependence_nats"] + 3e-12
            )
    fields = BASE_METRICS if model is None else MODEL_METRICS
    for subgroup, test in (
        ("all", lambda p: True),
        ("near", lambda p: min(abs(x - 0.5) for x in p) < 0.1),
        ("clear", lambda p: min(abs(x - 0.5) for x in p) >= 0.1),
    ):
        use = [r for r in rows if test(ref[int(r["key"])]["pip"])]
        if not use:
            continue
        for k in fields:
            z = np.array([r[k] for r in use])
            if not np.isfinite(z).all():
                raise ValueError("Missing or non-finite score")
            m = bootstrap(z, ("gp-averaging", subgroup))
            output.append(
                dict(
                    subgroup=subgroup,
                    metric=k,
                    count=len(z),
                    mean=float(z.mean()),
                    lo=m.get("lo"),
                    hi=m.get("hi"),
                    min=float(z.min()),
                    max=float(z.max()),
                )
            )
    write_csv(out, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--records", type=Path, default=Path("results/sensitivity/gp_mixtures.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("tmp/gp-conditional"))
    parser.add_argument("--model", type=Path, help="Raw GP model JSONL with metadata")
    parser.add_argument("--model-panel", choices=PANELS, default="paper")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    reg = args.records
    planned = record_count("gp", args.model_panel)
    if args.limit is None:
        args.limit = planned
    if args.model_panel != "paper" and (not args.model or args.limit > planned):
        raise ValueError("A reduced panel requires a matching model and task count")
    args.cache.mkdir(exist_ok=True, parents=True)
    reg.parent.mkdir(exist_ok=True, parents=True)
    if not 0 < args.limit <= COUNT or (args.model and reg.name == "gp_mixtures.jsonl"):
        raise ValueError("Supply a separate output for a model and a limit within the full study")
    ref = read_tasks(args.root / "numerics/gp.jsonl", COUNT)
    model = None
    meta = None
    if args.model is not None:
        model = read_tasks(args.model, planned)
        meta = json.loads(args.model.with_suffix(".meta.json").read_text())
        if meta["draws"] != DRAWS or any(
            f["model"] != meta["sha256"][:16] or f["step"] != meta["step"] for f in model.values()
        ):
            raise ValueError("Wrong checkpoint metadata")
    recover(reg)
    existing = list(parts(reg))
    if existing:
        summarize(existing, ref, reg.with_suffix(".csv"), model)
    start = time.monotonic()
    with reg.open("a", buffering=1) as sink:
        for i in range(len(existing), args.limit):
            key, terms = components(i, ref[i], args.cache)
            v = score(i, ref[i], terms, None if model is None else model[i])
            row = dict(
                key=str(i), n=ref[i]["n"], p=ref[i]["p"], active=ref[i]["active"], data_sha256=key, **v
            )
            if meta:
                row.update(
                    model_panel=args.model_panel,
                    model=meta["sha256"][:16],
                    sha256=meta["sha256"],
                    step=meta["step"],
                    full_schedule=meta["full_schedule"],
                )
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=sink)
            if i == len(existing) or (i + 1) % 25 == 0 or i + 1 == args.limit:
                elapsed = time.monotonic() - start
                remaining = elapsed * (args.limit - i - 1) / (i + 1 - len(existing)) / 60
                print(f"{i + 1}/{args.limit} in {elapsed:.1f}s, ETA {remaining:.1f}min", flush=True)
            if paused(reg.parent) or reg.with_suffix(".PAUSE").exists():
                break
    output = summarize(list(parts(reg)), ref, reg.with_suffix(".csv"), model)
    for row in output:
        if row["subgroup"] == "all":
            print(row["metric"], row["mean"], flush=True)


if __name__ == "__main__":
    main()
