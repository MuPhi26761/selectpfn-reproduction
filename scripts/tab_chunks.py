"""Check the cost and numerical effect of splitting a held-out query matrix.

Use the published TabPFN package and the same training rows for every run.
Keep estimator count and precision fixed. The weights and observations are
separate from the primary comparison and nothing is fitted to any target.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from selectpfn.data import dataset, grid, seed
from selectpfn.power import paused
from selectpfn.report import dump
from selectpfn.scoring import rmse
from selectpfn.tab import predictions, regressor
from selectpfn.tab_metal import accelerated


def inputs():
    yield next(c for c in grid("response") if c.source == "topo_2_1" and c.n == 300)
    yield next(c for c in grid("prediction") if c.n == 100 and c.p == 500)


def check(case, device):
    d = dataset(case)
    random_state = seed(d.case.key, "tab_all") % (2**31 - 1)
    summary = dict(
        key=case.key,
        method_seed=random_state,
        training=d.fingerprint(),
        held=d.test_fingerprint(),
        training_rows=len(d.X),
        query_rows=len(d.test),
        p=d.X.shape[1],
        device=device,
        models=int(os.environ.get("TAB_ENSEMBLE", "8")),
        comparisons=[],
    )
    cached = None
    for cache, size in [(False, 60000), (False, 200000), (True, 60000)]:
        if paused("results"):
            raise SystemExit(75)
        with patch.dict(os.environ, TAB_CHUNK_CELLS=str(size)):
            gc.collect()
            with accelerated() if device == "mlx" else nullcontext():
                start = time.monotonic()
                model = regressor(random_state, cache).fit(d.X, d.y)
                fitted = time.monotonic()
                actual = predictions(model, d.test)
                stop = time.monotonic()
                del model
        if cached is None:
            cached = actual
        comp = dict(
            cache=cache,
            limit=size,
            fit_seconds=fitted - start,
            predict_seconds=stop - fitted,
            total_seconds=stop - start,
            max_abs=float(np.max(abs(actual - cached))),
            rmse=rmse(d.ytest, actual),
            rmse_change=rmse(d.ytest, actual) - rmse(d.ytest, cached),
            close=bool(np.allclose(actual, cached, atol=5e-4, rtol=5e-4)),
        )
        print(case.key, comp, flush=True)
        summary["comparisons"].append(comp)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ensemble", type=int, default=8)
    p.add_argument("--device", default="mlx", choices=["cpu", "mlx", "cuda"])
    a = p.parse_args()
    if a.ensemble < 1:
        p.error("Expected a positive ensemble size")
    out = Path(f"output/verification/tab_chunks_{a.device}_{a.ensemble}.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    records = []
    with patch.dict(
        os.environ,
        TAB_ENSEMBLE=str(a.ensemble),
        TAB_DEVICE=a.device,
        TAB_METAL_PRECISION="fp32",
        MLX_ENABLE_TF32="0",
    ):
        for case in inputs():
            records.append(check(case, a.device))
            dump(out, records)
