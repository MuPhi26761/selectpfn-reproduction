"""Generate independent predictions for one frozen checkpoint, or knockoff controls.

All CLI commands are restartable. A digest ties every score to the actual model
parameters, even when the file is replaced or moved between runtimes.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

from .bench import parts, recover
from .data import DEFAULT_TEST, Case, ar1, dataset, grid, seed, standardize
from .knockoffs import difference, interleave, knockoff, plus
from .power import paused
from .budget import PANELS, repetitions
from .prior import Prior, task_at

COMMON = (
    "main",
    "low",
    "support",
    "sweep",
    "calibration",
    "known",
    "response",
    "prediction",
    "support_predict",
)
COUNTS = dict(gp=2000, calibration=10000, sign=20)
STUDIES = (*COMMON, "gp", "knockoff", "sign")
PREDICT = {"response", "prediction", "support_predict"}


def recommended(name):
    if name.startswith("gp"):
        return ("gp",)
    if name == "knockoff":
        return ("sign", "knockoff")
    if name.startswith("omega-"):
        return ("sweep",)
    if name == "ablation":
        return ("main", "low", "support", "sweep")
    if name in ("main-1", "main-2"):
        return ("main", "support", "sweep", "calibration")
    if name in ("rf", "lasso"):
        return ("knockoff",)
    return COMMON


def state_hash(model):
    h = hashlib.sha256()
    for name, p in model.state_dict().items():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_info(net, method=None):
    if net is None:
        if method not in ("rf", "lasso"):
            raise ValueError("Provide a model or one of rf / lasso")
        return method, dict(method=method)
    cfg = net.meta["config"]
    step = net.meta["step"]
    name = cfg["name"]
    from .train import config, gp_boundary

    if name == "gp":
        # These identifiers name rows in the paper. Coverage metadata records the actual schedule.
        split = gp_boundary(cfg)
        name = "gp-25k" if split is None or step <= split else "gp-100k"
    if method and method != name:
        raise ValueError(f"{name} checkpoint cannot act as {method}")
    full = (cfg == config(cfg["name"])) and (step == cfg["steps"] or (name == "gp-25k" and step == 25000))
    return name, dict(
        method=name,
        sha256=state_hash(net.net),
        step=step,
        config=cfg,
        device=str(net.device),
        precision=net.precision,
        full_schedule=full,
        history=net.meta.get("history", []),
        tasks=net.meta["tasks"],
        cells=net.meta["cells"],
    )


def calibration_row(net, i):
    task = task_at(i)
    p = task.x.shape[1]
    q = net.probabilities(task.x[: task.n], task.y[: task.n])
    return dict(
        key=str(i),
        n=task.n,
        p=p,
        dep=task.dep,
        snr=task.snr,
        family=task.family,
        active=np.flatnonzero(task.mask).tolist(),
        q=q.tolist(),
    )


def gp_row(net, i, draws=64):
    t = task_at(i, prior=Prior("gp"), study="exact")
    n = t.n
    y = t.info["y_raw"]
    z = net.infer(t.x[:n], y[:n], t.x[n:], draws=draws, rng=np.random.default_rng(seed("gp-bma", i)))
    return dict(
        key=str(i),
        rep=i,
        n=n,
        p=len(t.mask),
        active=np.flatnonzero(t.mask).tolist(),
        pip=z["pip"].tolist(),
        mask=(z["pip"] > 0.5).tolist(),
        draws=draws,
        log_pred=z["bma"].logpdf(y[n:]).tolist(),
    )


def sign_row(net, i):
    """Same floating point inputs under a compensating permutation (Appendix B.4)."""
    rng = np.random.default_rng(seed("flip", i))
    p = int(np.linspace(10, 100, 20).round()[i])
    x = ar1(rng, 100, p, 0.5)
    z = knockoff(x, rng, 0.5)
    y = x[:, 0] * x[:, 1] + rng.normal(size=len(x))
    table = np.hstack((x, z))
    swap = rng.random(p) < 0.5
    sign = np.where(swap, -1.0, 1.0)
    # Each entry in the permutation maps an original index to its partner or itself.
    j = np.arange(2 * p)
    perm = (j + p * np.tile(swap, 2)) % (2 * p)
    order = rng.permutation(2 * p)
    compensated = perm[order]
    flipped = table[:, perm]
    assert np.array_equal(table[:, order], flipped[:, compensated])

    def pred(a):
        return net.probabilities(a, y)

    q = pred(table[:, order])
    repeat = pred(table[:, order])
    q2 = pred(flipped[:, compensated])
    w = difference(q, np.argsort(order))
    w2 = difference(q2, np.argsort(compensated))
    raw = difference(pred(table), j)
    raw2 = difference(pred(flipped), j)
    return dict(
        key=str(i),
        p=p,
        bit_equal=bool(np.array_equal(q, repeat) and np.array_equal(q, q2)),
        flip_max=float(abs(w2 - sign * w).max()),
        naive_max=float(abs(raw2 - sign * raw).max()),
    )


def knockoff_row(net, method, c, construction):
    """Use a shared, independent Gaussian draw and anonymous permutation for all three statistics."""
    start = time.monotonic()
    d = dataset(c, m=0)
    rng = np.random.default_rng(seed(c.key, construction))
    copy = knockoff(d.X, rng, c.rho if construction == "exact" else None)
    a, inv = interleave(d.X, copy, c.rep)
    s = seed(method, c.key, "statistic") % (2**31 - 1)
    if method == "knockoff":
        z = net.probabilities(a, d.y)
    elif method == "lasso":
        from .rmodels import worker

        _, z, *_ = worker().fit("lasso", standardize(a), d.y, a[:0], d.y[:0], s)
    elif method == "rf":
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=100, random_state=s, n_jobs=1)
        z = model.fit(a, d.y).feature_importances_
    else:
        raise KeyError(method)
    w = difference(z, inv)
    row = {
        **c.metadata(),
        "key": f"{c.key}/{construction}",
        "fingerprint": d.fingerprint(),
        "group": "big" if len(d.active) == 20 else "small",
        "type": construction,
        "seconds": time.monotonic() - start,
        "active": d.active.tolist(),
        "w": w.tolist(),
    }
    for level in (10, 20):
        selected = plus(w, level / 100)
        fp = int((selected & ~d.truth).sum())
        row[f"fdr_{level}"] = fp / max(1, int(selected.sum()))
        row[f"power_{level}"] = float(selected[d.active].mean())
    return row


def rows_to_run(study, reps, shard, shards, done):
    if study in COUNTS:
        count = COUNTS[study]
        if reps is not None and (reps < 1 or (study != "sign" and reps > count)):
            raise ValueError(f"Bad reps for {study}")
        for i in range(shard, min(count, reps or count), shards):
            if str(i) not in done:
                yield i
    else:
        for i, c in enumerate(grid("support" if study == "support_predict" else study, reps)):
            if i % shards != shard:
                continue
            if study == "knockoff":
                for tag in ("exact", "second"):
                    if c.key + "/" + tag not in done:
                        yield c, tag
            elif c.key not in done:
                yield c


def fit_one(study, net, method, index, draws):
    if study == "calibration":
        return calibration_row(net, index)
    if study == "gp":
        return gp_row(net, index, draws)
    if study == "sign":
        return sign_row(net, index)
    if study == "knockoff":
        return knockoff_row(net, method, *index)
    d = dataset(index, m=DEFAULT_TEST if study in PREDICT else 0)
    return net.measure(d, with_prediction=study in PREDICT, draws=draws)


def control_job(args):
    m, index = args
    return knockoff_row(None, m, *index)


def run(
    study="recommended",
    checkpoint=None,
    method=None,
    *,
    root="results",
    device="auto",
    precision="auto",
    max_cells=60000,
    reps=None,
    draws=64,
    limit=None,
    shard=0,
    shards=1,
    jobs=1,
    minutes=0,
    packed=False,
    panel="paper",
):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    if panel not in PANELS or (panel != "paper" and (reps is not None or limit is not None)):
        raise ValueError("Use one panel or explicit record limits, never both")
    if draws < 1 or jobs < 1:
        raise ValueError("Invalid draws or jobs")
    net = None
    if checkpoint:
        from .inference import Predictor

        net = Predictor(checkpoint, device, precision, max_cells, packed=packed)
        if jobs != 1:
            raise ValueError("Use sharding or one process per model instance")
    method, info = source_info(net, method)
    print(f"{method}   step {info.get('step', '—')}   {info.get('precision', '')}", flush=True)
    suffix = f".{shard}-of-{shards}" if shards > 1 else ""
    start = time.monotonic()
    studies = recommended(method) if study == "recommended" else study.split(",")
    for study in studies:
        if study not in STUDIES or (net is None and study != "knockoff"):
            raise ValueError(f"Invalid study for {method}: {study}")
        if study in ("sign", "knockoff") and method not in ("knockoff", "rf", "lasso"):
            raise ValueError("The knockoff study requires the paired model")
        folder = Path(root) / study
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{method}{suffix}.jsonl"
        spec = path.with_suffix(".meta.json")
        details = {**info, "study": study, "draws": draws if study in PREDICT or study == "gp" else None}
        if details["draws"] is not None and packed:
            details["packed"] = True
        if spec.exists():
            old = json.loads(spec.read_text())
            for key in ("sha256", "step", "method", "draws", "precision", "config", "packed"):
                if old.get(key) != details.get(key):
                    raise ValueError(f"Conflicting {key} for {path}. Use a separate result directory.")
        elif path.exists() and path.stat().st_size:
            raise ValueError(f"No provenance metadata for {path}")
        else:
            spec.write_text(json.dumps(details, indent=2) + "\n")
        recover(path)
        done = {r["key"] for r in parts(path)}

        def identity(item):
            if isinstance(item, Case):
                return item.key
            if isinstance(item, tuple):
                return item[0].key + "/" + item[1]
            return str(item)

        count = repetitions(study, panel) if panel != "paper" else reps
        eligible = rows_to_run(study, count, shard, shards, set())
        todo = [item for item in itertools.islice(eligible, limit) if identity(item) not in done]
        # A given simulated dataset can recur in several grids. Reuse an entire
        # result only if the task and model are identical. A prediction can also
        # consume the saved PIPs from selection, but must generate its own draws.
        cached = {}
        sources = {
            "support": ("main",),
            "sweep": ("main", "support"),
            "prediction": ("main", "support"),
            "support_predict": ("prediction", "support", "main"),
        }
        keys = {c.key for c in todo if isinstance(c, Case)}
        for source in sources.get(study, ()):
            if not keys:
                break
            for prev in sorted((Path(root) / source).glob(method + "*.jsonl")):
                meta = prev.with_suffix(".meta.json")
                if not meta.exists():
                    continue
                a = json.loads(meta.read_text())
                if any(a.get(k) != details.get(k) for k in ("method", "sha256", "device", "precision")):
                    continue
                selection_only = study in PREDICT and source not in PREDICT
                if not selection_only and any(a.get(k) != details.get(k) for k in ("draws", "packed")):
                    continue
                for r in parts(prev):
                    if r["key"] not in keys:
                        continue
                    original_key = r["key"]
                    if r.get("model") != details["sha256"][:16]:
                        raise ValueError(f"Model identity mismatch at {prev}")
                    if selection_only:
                        if "q" not in r:
                            continue
                        r = dict(
                            q=np.asarray(r["q"], dtype=np.float32),
                            fingerprint=r["fingerprint"],
                            seconds=r["seconds"],
                        )
                    elif study in PREDICT and not r.get("test_fingerprint"):
                        continue
                    cached[original_key] = (r, source, selection_only)
                    keys.remove(original_key)
        print(f"{study}   {len(done)} saved, {len(todo)} pending, {len(cached)} reusable", flush=True)
        t0 = time.monotonic()

        def fresh_rows():
            for idx in todo:
                if isinstance(idx, Case) and idx.key in cached:
                    r, source, selection_only = cached[idx.key]
                    data = dataset(idx, m=DEFAULT_TEST if study in PREDICT else 0)
                    if data.fingerprint() != r["fingerprint"]:
                        raise ValueError(f"Inconsistent paired data for {idx.key}")
                    if selection_only:
                        predicted = net.measure(data, with_prediction=True, draws=draws, selection=r)
                        yield {**predicted, "selection_reuse": source}
                    else:
                        if study in PREDICT and data.test_fingerprint() != r["test_fingerprint"]:
                            raise ValueError(f"Inconsistent paired test data for {idx.key}")
                        yield {**r, "reuse": source}
                else:
                    yield fit_one(study, net, method, idx, draws)

        def control_rows():
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(jobs) as pool:
                for pos in range(0, len(todo), jobs * 4):
                    yield from pool.map(control_job, [(method, t) for t in todo[pos : pos + 4 * jobs]])

        if not todo:
            continue
        output = control_rows() if jobs > 1 else fresh_rows()
        with path.open("a", buffering=1) as f:
            try:
                for k, row in enumerate(output, 1):
                    row.update(method=method)
                    if net is not None:
                        row.update(model=info["sha256"][:16], step=info["step"])
                    f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    dt = time.monotonic() - t0
                    if k == 1 or k % 100 == 0 or k == len(todo):
                        print(
                            f"{method} {study} {k}/{len(todo)} in {dt:.1f}s, ETA {(len(todo) - k) * dt / k / 60:.1f}min",
                            flush=True,
                        )
                    if paused(folder) or paused(root):
                        raise SystemExit(75)
                    if minutes > 0 and (time.monotonic() - start) >= 60 * minutes:
                        return
            finally:
                output.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="recommended", help="Comma-separated names or recommended")
    parser.add_argument("--checkpoint")
    parser.add_argument("--method", choices=("rf", "lasso"), help="Use a conventional knockoff statistic")
    parser.add_argument("--root", default="results")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--minutes", type=float, default=0)
    parser.add_argument("--panel", choices=PANELS, default="paper")
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Batch prediction subsets of similar size with masked padding.",
    )
    for k, v in dict(reps=None, draws=64, max_cells=60000, limit=None, shard=0, shards=1, jobs=1).items():
        parser.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
