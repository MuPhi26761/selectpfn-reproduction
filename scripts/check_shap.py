"""Check packed permutation SHAP on the first independent low-p case with a fixed fitted ensemble."""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from selectpfn.data import dataset, grid, seed
from selectpfn.report import dump
from selectpfn.tab import permutation_shap, regressor
from selectpfn.tab_pack import packed_shap


def check(ensemble, out):
    d = dataset(next(grid("low")), m=0)
    s = seed(d.case.key, "tab_shap") % (2**31 - 1)
    fit = regressor(s, True).fit(d.X, d.y)
    metrics = {}
    vals = []
    for mode, fn in [("standard", permutation_shap), ("packed", packed_shap)]:
        rng = np.random.default_rng(s)
        ids = rng.permutation(len(d.X))
        b, ex = d.X[ids[:20]], d.X[ids[20:50]]
        start = time.monotonic()
        result = fn(fit, b, ex, rng)
        dt = time.monotonic() - start
        print(mode, round(dt, 3), result[:3], flush=True)
        metrics[mode] = dict(seconds=dt, scores=result.tolist())
        vals.append(result)
    a, z = vals
    err = abs(z - a)
    ranking = np.array_equal(np.argsort(-a), np.argsort(-z))
    res = dict(
        key=d.case.key,
        fingerprint=d.fingerprint(),
        ensemble=ensemble,
        seed=s,
        chunk_cells=int(os.environ.get("TAB_CHUNK_CELLS", "60000")),
        device=os.environ["TAB_DEVICE"],
        precision=os.getenv("TAB_METAL_PRECISION", "fp32"),
        max_error=float(err.max()),
        mean_error=float(err.mean()),
        same_order=bool(ranking),
        speedup=metrics["standard"]["seconds"] / metrics["packed"]["seconds"],
        **metrics,
    )
    dump(out, res)
    print({k: v for k, v in res.items() if k not in metrics})
    np.testing.assert_allclose(z, a, atol=2e-4, rtol=0.001)
    if not ranking:
        raise ArithmeticError("SHAP order changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--device", default="mlx")
    opts = parser.parse_args()
    os.environ["TAB_DEVICE"] = opts.device
    os.environ["TAB_ENSEMBLE"] = str(opts.ensemble)
    out = Path("output/verification") / f"tab_shap_{opts.device}_{opts.ensemble}.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    if opts.device == "mlx":
        from selectpfn.tab_metal import accelerated

        with accelerated():
            check(opts.ensemble, out)
    else:
        check(opts.ensemble, out)


if __name__ == "__main__":
    main()
