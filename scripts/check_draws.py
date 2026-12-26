"""Check the optional faster inverse CDF path, including exact boundary values."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from scripts.fast_eval import faster_draws, kernel, locate
from selectpfn.inference import Distribution
from selectpfn.model import ModelConfig


def check():
    rng = np.random.default_rng(20261218)
    checks = 0
    for shape in [(2,), (64, 3), (2, 3, 7), (15, 256), (32, 256), (256, 256)]:
        p = rng.random(shape)
        p[p < 0.2] = 0
        p[..., 0] += 0.01
        p /= p.sum(-1, keepdims=True)
        cdf = p.cumsum(-1)
        for u in (
            rng.uniform(size=shape[:-1]),
            np.zeros(shape[:-1]),
            np.ones(shape[:-1]),
            cdf[..., 0],
            cdf[..., 1],
            cdf[..., shape[-1] // 2],
            cdf[..., -1],
        ):
            expected = (cdf < u[..., None]).sum(-1).clip(max=shape[-1] - 1)
            assert np.array_equal(locate(p, u), expected)
            checks += u.size
    cfg = ModelConfig()
    timings = []
    n_outputs = 0
    for n in (32, 256):
        ps = [Distribution(rng.random((n, cfg.bins)), cfg, 0.35, 1.3) for _ in range(6)]

        def generate():
            sample_rng = np.random.default_rng(511)
            time0 = time.perf_counter()
            out = np.stack([ps[i % len(ps)].draw(sample_rng) for i in range(64)])
            elapsed = time.perf_counter() - time0
            return out, elapsed, sample_rng.bit_generator.state

        original = Distribution.draw
        reference, t0, state = generate()
        pure = [t0]
        fast = []
        for _ in range(5):
            with faster_draws():
                output, t1, next_state = generate()
            assert original is Distribution.draw
            assert np.array_equal(reference, output)
            assert state == next_state
            n_outputs += output.size
            fast.append(t1)
            pure.append(generate()[1])
        timings.append(
            dict(
                n=n,
                numpy_median=float(np.median(pure)),
                fast_median=float(np.median(fast)),
                multiple=float(np.median(pure) / np.median(fast)),
            )
        )
    return dict(
        native=kernel() is not None,
        thresholds=checks,
        identical_draws=n_outputs,
        identical_rng_state=True,
        timings=timings,
    )


if __name__ == "__main__":
    outcome = check()
    print(outcome)
    folder = Path("output/verification")
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "draws.json").write_text(json.dumps(outcome, indent=2) + "\n")
