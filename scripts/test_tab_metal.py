"""Verify the opt-in TabPFN v2 Metal executor against the pinned PyTorch package."""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from selectpfn.data import Case, dataset
from selectpfn.tab import predictions, regressor
from selectpfn.tab_metal import accelerated


def main():
    os.environ["TAB_DEVICE"] = "cpu"
    os.environ["TAB_ENSEMBLE"] = "1"
    result = []
    d = dataset(Case("C", 70, 12, 0.0, 5, 32), m=19)
    for cache in [False, True]:
        ys = []
        for use in [False, True]:
            with accelerated() if use else nullcontext():
                start = time.monotonic()
                model = regressor(1001001, cache).fit(d.X, d.y)
                pred = np.r_[predictions(model, d.test[:10]), predictions(model, d.test[10:])]
                ys.append(pred)
                print(
                    "Metal",
                    use,
                    "cache",
                    cache,
                    "time",
                    time.monotonic() - start,
                    "pred",
                    pred[:3],
                    flush=True,
                )
        a, b = ys
        maximum = float(np.max(abs(a - b)))
        result.append(dict(cached=cache, max_abs_error=maximum, rmse=float(np.mean((a - b) ** 2) ** 0.5)))
        print(result[-1], flush=True)
        np.testing.assert_allclose(a, b, atol=0.0005, rtol=0.0005)
    Path("output/verification/tab_metal.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
