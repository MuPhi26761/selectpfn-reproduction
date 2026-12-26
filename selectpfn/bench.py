"""Resumable, replicate-major runner. Each method has a separate append-only JSONL file."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .data import DEFAULT_TEST, dataset, grid
from .power import paused


def parts(path):
    if not path.exists():
        return
    with path.open() as f:
        for i, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                if line.endswith("\n"):
                    raise ValueError(f"Damaged row {path}:{i}") from exc
                # A crash while writing the final line may leave it incomplete.
                print(f"Ignoring partial last row {path}:{i}", file=sys.stderr)


def recover(path):
    if not path.exists():
        return
    with path.open("rb+") as f:
        for line in iter(f.readline, b""):
            if not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except ValueError:
                    f.truncate(f.tell() - len(line))
                else:
                    f.write(b"\n")


def evaluate(arg):
    c, methods, kwargs = arg
    data = dataset(c, m=DEFAULT_TEST if c.design == "Y" or "ols" in methods or "tab_all" in methods else 0)
    out = []
    for method in methods:
        start = time.monotonic()
        if method in ("lasso", "enet", "scad", "mcp", "dart", "bart"):
            from .rmodels import r_score

            row = r_score(data, method, **kwargs)
        elif method == "ols":
            from .scoring import score

            def oracle(x):
                return np.column_stack([np.ones(len(x)), x[:, data.active]])

            w = np.linalg.lstsq(oracle(data.X), data.y, rcond=None)[0]
            row = score(data, None, pred=oracle(data.test) @ w)
        else:
            from .baselines import fit

            row = fit(data, method, **kwargs)
        row.update(method=method)
        row.setdefault("seconds", time.monotonic() - start)
        out.append(row)
    return out


STUDIES = {
    "main": "lasso enet scad mcp dart bart dc hsic gpard group lassonet sparse tab_perm",
    "low": "lasso dart bart group sparse linear tab_shap",
    "known": "lasso scad dart bart group lassonet hsic",
    "response": "lasso scad dart bart group lassonet tab_all",
    "support": "ols",
    "prediction": "tab_all",
}


def run(
    study,
    methods=None,
    reps=None,
    root="results",
    jobs=1,
    limit=None,
    shard=0,
    shards=1,
    minutes=0,
    **kwargs,
):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    valid = STUDIES[study].split()
    if not methods:
        methods = valid
    if isinstance(methods, str):
        methods = methods.split(",")
    if len(set(methods)) != len(methods) or not set(methods) <= set(valid):
        raise ValueError((methods, valid))
    folder = Path(root) / study
    folder.mkdir(exist_ok=True, parents=True)

    def should_stop():
        return paused(folder) or paused(root) or any((folder / f"{m}.PAUSE").is_file() for m in methods)

    if should_stop():
        raise SystemExit(75)
    suffix = f".{shard}-of-{shards}" if shards > 1 else ""
    files = {m: folder / f"{m}{suffix}.jsonl" for m in methods}
    todo = {}
    for m in methods:
        recover(files[m])
        meta = files[m].with_suffix(".meta.json")
        flags = dict(method=m, study=study, options=kwargs)
        if m.startswith("tab_"):
            flags["ensemble"] = int(os.environ.get("TAB_ENSEMBLE", "8"))
        if m == "tab_shap" and os.environ.get("TAB_PACKED_SHAP") == "1":
            flags.update(packed_shap=True, chunk_cells=int(os.environ.get("TAB_CHUNK_CELLS", "60000")))
        if m.startswith("tab_") and os.environ.get("TAB_DEVICE") == "mlx":
            flags.update(device="mlx", precision=os.getenv("TAB_METAL_PRECISION", "fp32"))
        if meta.exists() and json.loads(meta.read_text()) != flags:
            raise ValueError(f"Different method settings for {files[m]}. Use a separate result directory.")
        if not meta.exists():
            meta.write_text(json.dumps(flags, indent=2) + "\n")
        done = {r["key"] for r in parts(files[m])}
        cap = {"tab_perm": 10, "tab_shap": 20}.get(m, 10**9)
        # A limit fixes the evaluation panel, including already finished cases.
        eligible = (c for ix, c in enumerate(grid(study, reps)) if ix % shards == shard and c.rep < cap)
        for c in itertools.islice(eligible, limit):
            if c.key not in done:
                todo.setdefault(c, []).append(m)
    tasks = [(c, ms, kwargs) for c, ms in todo.items()]
    start = time.monotonic()
    print(f"{study} {methods}: {len(tasks)} cases, {jobs} workers", flush=True)
    if not tasks:
        return
    with ExitStack() as stack:
        writers = {m: stack.enter_context(f.open("a", buffering=1)) for m, f in files.items()}
        if jobs == 1:
            outputs = map(evaluate, tasks)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(jobs))

            # Bound submitted work so a failure doesn't block on the whole grid.
            def batches():
                size = jobs * 8
                for pos in range(0, len(tasks), size):
                    yield from pool.map(evaluate, tasks[pos : pos + size], chunksize=1)

            outputs = batches()
        for i, rows in enumerate(outputs, 1):
            for r in rows:
                writers[r["method"]].write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
            if should_stop():
                raise SystemExit(75)
            if minutes > 0 and time.monotonic() - start >= 60 * minutes:
                return
            if i == 1 or i % 50 == 0 or i == len(tasks):
                dt = time.monotonic() - start
                print(
                    f"{study} {i}/{len(tasks)} cases, {dt:.1f}s elapsed, {(len(tasks) - i) * dt / i / 60:.1f}min estimated left",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=list(STUDIES), required=True)
    p.add_argument("--methods")
    p.add_argument("--root", default="results")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--reps", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--minutes", type=float, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(**vars(p.parse_args()))
