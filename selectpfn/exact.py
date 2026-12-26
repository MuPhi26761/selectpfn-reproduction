"""Exact finite-mixture Gaussian-process calculations from Appendices B.5 and C."""

from __future__ import annotations

import ctypes as ct
import hashlib
import itertools
import math
import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import betaln, expit, logsumexp

GRID = tuple(itertools.product((0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (0.05, 0.2, 0.5)))


@lru_cache(maxsize=1)
def native():
    src = Path(__file__).with_name("gp_kernels.cpp")
    mac = platform.system() == "Darwin"
    code = hashlib.sha256(src.read_bytes()).hexdigest()[:14]
    folder = Path("tmp/gp")
    folder.mkdir(exist_ok=True, parents=True)
    lib = (folder / (code + (".dylib" if mac else ".so"))).resolve()
    if not lib.exists():
        output = lib.with_suffix(f".{os.getpid()}.tmp")
        flags = ["-dynamiclib", "-framework", "Accelerate"] if mac else ["-shared", "-llapack", "-lblas"]
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-fPIC", str(src), *flags, "-o", str(output)], check=True
        )
        output.replace(lib)
    module = ct.CDLL(str(lib))
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    module.subset_grid.argtypes = [ct.c_int] * 3 + [fp, fp, fp]
    module.subset_grid.restype = ct.c_int
    module.toy_grid.argtypes = [ct.c_int, fp, fp, ct.c_double, ct.c_int, ip, ct.c_double, ct.c_double, fp]
    module.toy_grid.restype = ct.c_int
    return module


def all_masks(p):
    return ((np.arange(2**p)[:, None] >> np.arange(p)) & 1).astype(bool)


def dense_component(kernel, y, n):
    """Reference marginal and marginal plus pointwise predictive log densities."""
    L = cholesky(kernel[:n, :n], lower=True, check_finite=False)
    z = solve_triangular(L, y[:n], lower=True, check_finite=False)
    ld = -0.5 * (n * np.log(2 * np.pi) + z @ z) - np.log(np.diag(L)).sum()
    cross = solve_triangular(L, kernel[:n, n:], lower=True, check_finite=False)
    v = kernel.diagonal()[n:] - (cross**2).sum(0)
    pred = cross.T @ z
    return np.r_[ld, ld - 0.5 * (np.log(2 * np.pi * v) + (y[n:] - pred) ** 2 / v)]


def subset_components(x, y, n, engine="native"):
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    p = x.shape[1]
    if y.shape != (len(x),) or not 1 <= p <= 16 or not 1 <= n <= len(y):
        raise ValueError("Invalid GP task")
    rows = np.empty((2**p, 1 + len(x) - n))
    if engine == "native":
        ret = native().subset_grid(n, len(y) - n, p, x, y, rows)
        if ret:
            raise ArithmeticError(f"Cholesky failed at subset {ret - 1}")
    elif engine == "scipy":
        for i, mask in enumerate(all_masks(p)):
            z = x[:, mask]
            d = cdist(z, z, "sqeuclidean")
            logs = [
                dense_component(vf * np.exp(-0.5 * d / ell**2) + ve * np.eye(len(x)), y, n)
                for ell, vf, ve in GRID
            ]
            rows[i] = logsumexp(np.array(logs), axis=0)
    else:
        raise KeyError(engine)
    return rows - math.log(len(GRID))


def subset_posterior(x, y, n, engine="native"):
    terms = subset_components(x, y, n, engine)
    p = x.shape[1]
    masks = all_masks(p)
    size = masks.sum(1)
    # Each binary vector has its own mass. No binomial multiplicity.
    log_prior = betaln(size + 1, p - size + 2) - betaln(1, 2)
    joint = terms + log_prior[:, None]
    log_marg = logsumexp(joint, axis=0)
    weights = np.exp(joint[:, 0] - log_marg[0])
    return {
        "pip": weights @ masks,
        "log_pred": log_marg[1:] - log_marg[0],
        "log_evidence": log_marg[0],
        "mask_prob": weights,
    }


@lru_cache(maxsize=1)
def structures():
    # Bernoulli(.3) per coordinate, equal additive vs augmented mass when possible.
    items = []
    prob = []
    group = []
    for mask, sel in enumerate(all_masks(6)):
        active = np.flatnonzero(sel)
        s = len(active)
        w = 0.3**s * 0.7 ** (6 - s)
        pairs = list(itertools.combinations(active, 2))
        for a, b in [(-1, -1)] + pairs:
            items.append((mask, a, b))
            prob.append(w if not pairs else w * 0.5 if a < 0 else w * 0.5 / len(pairs))
            group.append(2 if (a, b) == (0, 1) else int(sel[0]))
    assert len(items) == 304 and np.isclose(sum(prob), 1.0)
    return np.asarray(items, np.int32), np.array(prob), np.array(group)


def toy_components(x, y, sigma, engine="native", main_var=1.0, pair_var=1.0):
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if x.shape != (len(y), 6) or y.ndim != 1 or sigma <= 0:
        raise ValueError("Expected n by six inputs")
    items, prob, group = structures()
    logs = np.empty(len(items))
    if engine == "native":
        ret = native().toy_grid(len(y), x, y, sigma**2, len(items), items, main_var, pair_var, logs)
        if ret:
            raise ArithmeticError(f"Toy GP factorization failed {ret}")
    elif engine == "scipy":
        K = np.exp(-0.5 * (x.T[:, :, None] - x.T[:, None, :]) ** 2)
        for k, (mask, a, b) in enumerate(items):
            u = (mask >> np.arange(6)) & 1
            A = main_var * K[u.astype(bool)].sum(0) + sigma**2 * np.eye(len(y))
            if a >= 0:
                A += pair_var * K[a] * K[b]
            logs[k] = dense_component(A, y, len(y))[0]
    else:
        raise KeyError(engine)
    return np.array([logsumexp((logs + np.log(prob))[group == g]) for g in range(3)])


def omega0():
    _, prob, group = structures()
    return prob[group == 2].sum()


def toy_predict(logs, omega):
    """Marginal PIP and spurious/null odds. The informative mass alone changes."""
    w0 = omega0()
    if not 0 <= omega < 1:
        raise ValueError("Expected a weight in [0,1)")
    adj = np.log((1.0 - omega) / (1.0 - w0))
    log_n, log_s, log_i = np.asarray(logs).T
    log_i = log_i + (np.log(omega / w0) if omega else -np.inf)
    log_num = np.logaddexp(log_s + adj, log_i)
    return expit(log_num - log_n - adj), log_s - log_n


def gp_regret(pi, q):
    """Variable-wise contributions to Proposition 2 and its refined bounds."""
    from scipy.special import rel_entr

    q = np.asarray(q, dtype=float)
    pi = np.clip(np.asarray(pi, dtype=float), 0.0, 1.0)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Invalid PIP")
    margin = abs(pi - 0.5)
    err = abs(q - pi)
    disagree = (pi > 0.5) != (q > 0.5)
    kl = rel_entr(pi, q) + rel_entr(1 - pi, 1 - q)
    return dict(
        regret=2 * margin * disagree,
        refined=2 * err * (margin <= err),
        twice_error=2 * err,
        kl=kl,
        disagree=disagree,
        near=margin < 0.1,
        margin=margin,
        mae=err,
    )
