"""Evaluate without allocating a dense cumulative distribution for every draw.

This replaces only the inverse-CDF lookup. All uniforms and Gaussian variates
are delivered by the same NumPy generator, in exactly the same order. Predictions
and their density mixtures use the original implementation.
"""

from __future__ import annotations

import ctypes as ct
import functools
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from selectpfn.inference import Distribution

CPP = r"""
#include <cstddef>
#include <cstdint>
extern "C" void locate(std::size_t n, std::size_t bins, const double* weights,
                       const double* uniforms, std::int64_t* indices) {
    for (std::size_t i = 0; i < n; ++i) {
        const double* row = weights + i*bins;
        const double u = uniforms[i];
        double cumulative = 0;
        std::size_t j = 0;
        for (; j+1 < bins; ++j) {
            cumulative += row[j];
            if (cumulative >= u) break;
        }
        indices[i] = static_cast<std::int64_t>(j);
    }
}
"""


@functools.lru_cache(maxsize=1)
def kernel():
    compiler = shutil.which("c++")
    if not compiler or sys.platform not in {"darwin", "linux"}:
        return None
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        src = directory / "sampler.cpp"
        src.write_text(CPP)
        path = directory / "sampler.so"
        kind = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(
            [compiler, "-O3", "-std=c++17", "-fno-fast-math", "-fPIC", kind, str(src), "-o", str(path)],
            check=True,
        )
        lib = ct.CDLL(str(path))
    fp = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    ip = np.ctypeslib.ndpointer(np.int64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    lib.locate.argtypes = [ct.c_size_t, ct.c_size_t, fp, fp, ip]
    lib.locate.restype = None
    return lib.locate


def locate(p, u):
    probs = np.require(p, dtype="d", requirements=["C", "A"])
    draws = np.require(u, dtype="d", requirements=["C", "A"])
    if probs.ndim < 1 or probs.shape[-1] == 0 or probs.shape[:-1] != draws.shape:
        raise ValueError("Invalid probability dimensions")
    native = kernel()
    if native is None:
        return np.minimum((np.cumsum(probs, axis=-1) < draws[..., None]).sum(-1), probs.shape[-1] - 1)
    k = np.empty(draws.shape, dtype=np.int64)
    native(draws.size, probs.shape[-1], probs, draws, k)
    return k


def draw(self, rng):
    # Keep a trailing singleton in the RNG call just as Distribution.draw does.
    k = locate(self.p, rng.random((*self.p.shape[:-1], 1))[..., 0])
    z = self.centres[k] + self.width * (rng.random(k.shape) - 0.5)
    tail = self.bound + self.tail * abs(rng.normal(size=k.shape))
    z = np.where(k == 0, -tail, np.where(k == len(self.edges), tail, z))
    return self.mu + self.sd * z


@contextmanager
def faster_draws():
    original = Distribution.draw
    try:
        if kernel() is not None:
            Distribution.draw = draw
        yield
    finally:
        Distribution.draw = original


if __name__ == "__main__":
    from selectpfn.evaluate import main

    with faster_draws():
        main()
