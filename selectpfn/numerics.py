"""Independent exact-posterior and toy-prior experiments. Results retain every draw."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.special import expit

from .bench import parts, recover
from .data import seed
from .exact import omega0, structures, subset_posterior, toy_components, toy_predict
from .power import paused
from .prior import Prior, task_at

TOY_N = (25, 50, 100, 200, 400)
TOY_SD = (0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 2.5)
TOY_K2 = 0.272  # Index convention in Appendix B.5
OMEGAS = omega0() / 5.0 ** np.arange(7)
SIN_K2 = (1.0 - 1.0 / np.sqrt(5.0)) / 2
C_VAR = 1.0 + SIN_K2 + 0.5
NUMERIC_N = {
    "toy": 2100,
    "gp": 2000,
    "gpard": 2000,
    "dart": 2000,
    "audit": 114000,
    "meta": 10000,
    "moments": 64,
    "openml": 4,
}


def moment_block(i, size=16384):
    """Conditional-mean gaps for design C and the synthetic toy truth under independent inputs."""
    r = np.random.default_rng(seed("gaussian-moments", i))
    x = r.normal(size=(size, 6))
    a, b, c, d, e, f = x.T
    pair = np.sin(c * d)
    step = (e > 0) * f
    y = a * b + pair + step
    toy = np.sin(a * b)
    fields = {
        "sin_gap": pair**2,
        "threshold_gap": ((e > 0) - 0.5) ** 2 * f * f,
        "toy_gap": toy**2,
        "signal_variance": y * y,
        "cov_x3_y": c * y,
        "cov_x4_y": d * y,
        "cov_x5_y": e * y,
        "cov_sq_x3_sq_y": (c * c - 1) * y * y,
        "cov_sq_x4_sq_y": (d * d - 1) * y * y,
    }
    return dict(key=str(i), n=size, **{k: float(v.mean()) for k, v in fields.items()})


def openml_one(i):
    from .data import REAL, real_matrix

    name = list(REAL)[i]
    x, _, names = real_matrix(name)
    corr = np.abs(np.corrcoef(x.T) - np.eye(x.shape[1]))
    return dict(
        key=str(i),
        source=name,
        openml=REAL[name][0],
        n=len(x),
        p=x.shape[1],
        columns=names,
        median_max_abs=float(np.median(corr.max(1))),
    )


def weighted_t50(index, detected, weights=None):
    """Unpenalized logistic likelihood, returning threshold and log-index slope."""
    index = np.asarray(index, float)
    if np.any(index <= 0):
        raise ValueError("Information index must be positive")
    x = np.log(index)
    d = np.asarray(detected, float)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    mu = x.mean()
    X = np.column_stack([np.ones(len(x)), x - mu])
    b = np.zeros(2)
    if (w * d).sum() == 0:
        return math.inf, 0.0
    if (w * (1.0 - d)).sum() == 0:
        return 0.0, 0.0
    for _ in range(60):
        prob = expit(X @ b)
        g = X.T @ (w * (d - prob))
        H = (X.T * (w * prob * (1.0 - prob))) @ X
        delta = np.linalg.solve(H + np.eye(2) * 1e-10, g)
        b += delta
        if np.max(abs(delta)) < 1e-9:
            break
    if b[1] <= 0:
        return (math.inf if np.average(d, weights=w) < 0.5 else 0.0), b[1]
    return np.exp(np.clip(mu - b[0] / b[1], -700, 700)), b[1]


def t50_ci(index, detected, s=0, draws=2000):
    """Cluster bootstrap over datasets. Exact multinomial reduction for repeated pairs."""
    pairs, group = np.unique(np.column_stack([index, detected]), axis=0, return_inverse=True)
    weights = np.bincount(group.ravel())
    t, slope = weighted_t50(*pairs.T, weights)
    lo, hi = np.min(index), np.max(index)
    if t < lo or t > hi:
        return ("below" if t < lo else "not reached"), None, None
    r = np.random.default_rng(s)
    boot = r.multinomial(len(index), weights / weights.sum(), size=draws)
    samples = np.array([weighted_t50(*pairs.T, w)[0] for w in boot])
    bounds = np.quantile(samples, [0.025, 0.975])
    return float(t), *[float(v) if np.isfinite(v) else None for v in bounds]


def toy_one(params):
    n, sigma, rep = params
    r = np.random.default_rng(seed("toy", n, sigma, rep))
    x = r.normal(size=(n, 6))
    y = np.sin(x[:, 0] * x[:, 1]) + 0.8 * x[:, 2] + r.normal(0.0, sigma, n)
    ld = toy_components(x, y, sigma)
    return dict(
        key=f"{n}/{sigma:g}/{rep}",
        n=n,
        sigma=sigma,
        rep=rep,
        t=n * TOY_K2 / (sigma * sigma),
        logs=ld.tolist(),
        pip=[float(toy_predict(ld, w)[0]) for w in OMEGAS],
        log_spurious_ratio=float(ld[1] - ld[0]),
    )


def toy_results(rows):
    t = np.array([r["t"] for r in rows])
    hits = np.array([r["pip"] for r in rows]) > 0.5
    L = -np.log(OMEGAS)
    Ts = np.array([weighted_t50(t, y)[0] for y in hits.T])
    ratio = Ts / L
    fit = np.column_stack([np.sqrt(L), np.ones(len(L))])
    finite = np.isfinite(Ts).all()
    if finite:
        a, b = np.linalg.lstsq(fit, Ts - 2 * L, rcond=None)[0]

        def rmse(v):
            return float(np.mean(v**2) ** 0.5)

        heur = rmse(Ts - 2 * L - a * np.sqrt(L) - b)
        straight = rmse(Ts - np.polyval(np.polyfit(L, Ts, 1), L))
    else:
        a = b = heur = straight = None
    return dict(
        count=len(rows),
        structures=len(structures()[0]),
        omega=OMEGAS.tolist(),
        L=L.tolist(),
        threshold=[float(t) if np.isfinite(t) else None for t in Ts],
        ratio=[float(t) if np.isfinite(t) else None for t in ratio],
        heuristic_rmse=heur,
        straight_rmse=straight,
        a=a,
        b=b,
        spurious_below_half=float(np.mean([r["log_spurious_ratio"] < np.log(0.5) for r in rows])),
    )


def gp_one(i):
    task = task_at(i, prior=Prior("gp"), study="exact")
    x, y, n = task.x, task.info["y_raw"], task.n
    start = time.monotonic()
    q = subset_posterior(x, y, n)
    return dict(
        key=str(i),
        n=n,
        p=x.shape[1],
        rep=i,
        active=np.flatnonzero(task.mask).tolist(),
        pip=q["pip"].tolist(),
        log_pred=q["log_pred"].tolist(),
        log_evidence=float(q["log_evidence"]),
        seconds=time.monotonic() - start,
    )


def gp_baseline(i, method):
    from .baselines import gp_ard

    task = task_at(i, prior=Prior("gp"), study="exact")
    x, y, n = task.x, task.info["y_raw"], task.n
    q = None
    if method == "dart":
        from .rmodels import worker

        _, _, chosen, q, _, lp = worker().fit("dart", x[:n], y[:n], x[n:], y[n:], seed("gp-dart", i))
    else:
        length, mu, var = gp_ard(x[:n], y[:n], x[n:])
        chosen = length < 5.0
        lp = -0.5 * (np.log(2 * np.pi * var) + (y[n:] - mu) ** 2 / var)
    return dict(
        key=str(i),
        rep=i,
        mask=chosen.tolist(),
        pip=q.tolist() if q is not None else None,
        log_pred=lp.tolist(),
    )


def audit_task(i):
    # Draw conditional on a non-GP function. Null tasks are counted explicitly.
    k = 0
    while True:
        task = task_at(i, base=k, study="label-audit", audit=True)
        if task.family != "gp":
            break
        k += 1
    return dict(
        key=str(i),
        family=task.family,
        active=int(task.mask.sum()),
        violations=task.info.get("violations", 0),
        frozen=task.info.get("frozen", 0),
    )


def execute(job):
    study, index = job
    if study == "openml":
        return openml_one(index)
    if study == "moments":
        return moment_block(index)
    if study == "toy":
        return toy_one(index)
    if study == "gp":
        return gp_one(index)
    if study == "meta":
        t = task_at(index)
        return dict(
            key=str(index),
            n=t.n,
            p=t.x.shape[1],
            dep=t.dep,
            snr=t.snr,
            family=t.family,
            active=np.flatnonzero(t.mask).tolist(),
            frozen=t.info.get("frozen", 0),
        )
    if study == "audit":
        return audit_task(index)
    if study in ("gpard", "dart"):
        return gp_baseline(index, study)
    raise ValueError(study)


def run(study, root="results", reps=None, jobs=1, shard=0, shards=1, limit=None, minutes=0):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    folder = Path(root) / "numerics"
    folder.mkdir(exist_ok=True, parents=True)
    suffix = f".{shard}-of-{shards}" if shards > 1 else ""
    file = folder / f"{study}{suffix}.jsonl"
    recover(file)
    done = {row["key"] for row in parts(file)}
    if study == "toy":
        items = (
            (n, s, i)
            for i in range(reps or 60)
            for n, s in itertools.product(TOY_N, TOY_SD)
            if i % shards == shard
        )
        tasks = [
            (study, (n, s, i)) for n, s, i in itertools.islice(items, limit) if f"{n}/{s:g}/{i}" not in done
        ]
    else:
        if reps is not None and not 1 <= reps <= NUMERIC_N[study]:
            raise ValueError(f"Bad number of tasks for {study}")
        items = range(shard, reps or NUMERIC_N[study], shards)
        tasks = [(study, i) for i in itertools.islice(items, limit) if str(i) not in done]
    start = time.monotonic()
    with ExitStack() as stack:
        out = stack.enter_context(file.open("a"))
        pool = stack.enter_context(ProcessPoolExecutor(jobs)) if jobs > 1 else None
        chunksize = max(1, jobs * (64 if study == "audit" else 8))
        count = 0
        for offset in range(0, len(tasks), chunksize):
            batch = tasks[offset : offset + chunksize]
            for row in pool.map(execute, batch) if pool else map(execute, batch):
                count += 1
                out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                if study != "audit" or count % 100 == 0:
                    out.flush()
                if (
                    count == 1
                    or count % ({"audit": 2000, "meta": 500}.get(study, 25)) == 0
                    or count == len(tasks)
                ):
                    dt = time.monotonic() - start
                    print(
                        f"{study} {count}/{len(tasks)} in {dt:.1f}s, ETA {dt / count * (len(tasks) - count) / 60:.1f}min",
                        flush=True,
                    )
                if paused(folder) or paused(root):
                    raise SystemExit(75)
                if minutes > 0 and time.monotonic() - start >= 60 * minutes:
                    return
    if study == "toy" and shards == 1:
        records = sorted(parts(file), key=lambda d: d["key"])
        summary = toy_results(records)
        print(summary)
        (folder / "toy_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=list(NUMERIC_N))
    p.add_argument("--root", default="results")
    p.add_argument("--minutes", type=float, default=0)
    for arg, value in dict(reps=None, jobs=1, shard=0, shards=1, limit=None).items():
        p.add_argument("--" + arg, type=int, default=value)
    run(**vars(p.parse_args()))
