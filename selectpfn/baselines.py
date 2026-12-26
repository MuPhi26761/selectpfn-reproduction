"""Independent ranking and prediction adapters. The test target never enters a fit."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .data import seed, standardize
from .scoring import score


@lru_cache(maxsize=1)
def dc_module():
    import ctypes as ct
    import hashlib
    import os
    import platform
    import subprocess
    from pathlib import Path

    src = Path(__file__).with_name("screen.cpp")
    cache = Path("tmp/native")
    cache.mkdir(exist_ok=True, parents=True)
    mac = platform.system() == "Darwin"
    lib = cache / (hashlib.sha256(src.read_bytes()).hexdigest()[:16] + (".dylib" if mac else ".so"))
    if not lib.exists():
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-fPIC",
                "-O3",
                "-dynamiclib" if mac else "-shared",
                str(src),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    mod = ct.CDLL(str(lib.resolve()))
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    mod.screen.argtypes = [ct.c_int, ct.c_int, fp, fp, fp]
    mod.screen.restype = ct.c_int
    return mod


def dc_sis(x, y, engine="auto"):
    if len(x) != len(y) or len(x) < 2 or np.ndim(y) != 1 or np.ndim(x) != 2:
        raise ValueError("Invalid dimensions")
    if engine != "numpy":
        import shutil

        if shutil.which("c++") or engine == "native":
            n, p = x.shape
            out = np.empty(p)
            code = dc_module().screen(
                n, p, np.ascontiguousarray(x.T, dtype="d"), np.ascontiguousarray(y, dtype="d"), out
            )
            if code:
                raise ArithmeticError("Distance correlation failed")
            return out
    # Squared distance correlation from centered pairwise Euclidean distances.
    # Work in small blocks; dividing by the common n^2 cancels.
    a = abs(y[:, None] - y[None, :])
    a = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    yn = np.linalg.norm(a)
    out = np.empty(x.shape[1])
    width = max(1, 1_000_000 // len(x) ** 2)
    for j in range(0, len(out), width):
        z = x[:, j : j + width].T.copy()
        d = np.abs(z[:, None, :] - z[:, :, None])
        d -= d.mean(1, keepdims=True)
        d -= d.mean(2, keepdims=True)
        out[j : j + width] = np.einsum("bij,ij->b", d, a) / (
            np.sqrt(np.einsum("bij,bij->b", d, d)) * yn + 1e-16
        )
    return out


def hsic_lasso(x, y, rng, pairs=30000):
    """Nonnegative L1 regression of a centered response kernel on one per predictor.
    Kernels normalized to unit Frobenius norm on the same sampled ordered pairs.
    """
    from sklearn.linear_model import Lasso

    n, p = x.shape
    i, j = rng.integers(n, size=(2, pairs))

    def kernels(a):
        # Median positive distance on a common subset, then empirical double centering.
        v = np.abs(a[i[:2048]] - a[j[:2048]])
        bandwidth = np.median(v, axis=0)
        bandwidth[bandwidth < 1.0e-6] = 1.0
        v = (a[i] - a[j]) / bandwidth
        np.square(v, out=v)
        v *= -0.5
        np.exp(v, out=v)
        # Exact kernel centering on training rows (including the diagonal).
        for k, t in enumerate(a.T):
            u = (t[:, None] - t[None, :]) / bandwidth[k]
            m = np.exp((-0.5 * u) * u).mean(0)
            v[:, k] += m.mean() - m[i] - m[j]
        v /= np.maximum(1.0e-12, np.sqrt((v * v).sum(0)))
        return v

    Z = np.empty((pairs, p), np.float32, order="F")
    for start in range(0, p, 32):
        Z[:, start : start + 32] = kernels(x[:, start : start + 32].astype(np.float32))
    target = kernels(y[:, None].astype(np.float32))[:, 0]
    # Scale the penalty relative to the strongest univariate HSIC.
    penalty = float(max(np.max(Z.T @ target), 1.0e-8)) * 0.01 / pairs
    model = Lasso(
        alpha=penalty, positive=True, fit_intercept=False, tol=1.0e-5, max_iter=5000, copy_X=False
    )
    return model.fit(Z, target).coef_


def rbf_distances(u):
    """Negative half squared Euclidean distances, using one BLAS matrix product."""
    square = 0.5 * np.einsum("ij,ij->i", u, u)
    k = u @ u.T
    k -= square[None, :]
    k -= square[:, None]
    np.minimum(k, 0.0, out=k)
    np.fill_diagonal(k, 0.0)
    return k


def gp_ard(x, y, test=None, maxiter=80, *, initial_length=None, diagnostics=None):
    """Type-II ML. Log parameters for ARD length-scales and signal/noise variances.
    The analytic gradient uses two matrix products and no n x n x p tensor.
    """
    n, p = x.shape
    eye = np.eye(n)

    def compute(theta, grad=True):
        u = x * np.exp(-theta[:-2])
        vf, ve = np.exp(theta[-2:])
        K = rbf_distances(u)
        np.exp(K, out=K)
        K *= vf
        K.flat[:: n + 1] += ve
        L = cholesky(K, lower=True, check_finite=False)
        alpha = cho_solve((L, True), y, check_finite=False)
        if not grad:
            return L, alpha
        obj = 0.5 * (y @ alpha) + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)
        G = cho_solve((L, True), eye, check_finite=False)
        G -= np.outer(alpha, alpha)
        dnoise = 0.5 * ve * np.trace(G)
        G *= K
        G.flat[:: n + 1] *= vf / (vf + ve)
        dsignal = 0.5 * G.sum()
        dlength = np.einsum("ij,ij->j", u, G.sum(1)[:, None] * u - G @ u)
        return obj, np.r_[dlength, dsignal, dnoise]

    bounds = [(np.log(0.05), np.log(1.0e3))] * p + [(-9.0, 4.0), (-9.0, 4.0)]
    x0 = np.r_[np.full(p, 0.5 * np.log(p)), np.log([0.8, 0.2])]
    if initial_length is not None:
        if not 0.05 <= initial_length <= 1.0e3:
            raise ValueError("Initial scale outside fitted bounds")
        x0[:-2] = np.log(initial_length)
    res = minimize(
        compute,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-8, "maxcor": 10},
    )
    length = np.exp(res.x[:-2])
    if not np.isfinite(res.fun):
        raise FloatingPointError("GP-ARD failed")
    if diagnostics is not None:
        diagnostics.update(
            nll=float(res.fun),
            converged=bool(res.success),
            iterations=int(res.nit),
            signal=float(np.exp(res.x[-2])),
            noise=float(np.exp(res.x[-1])),
        )
    if test is None:
        return length, None, None
    L, a = compute(res.x, False)
    vf, ve = np.exp(res.x[-2:])
    k = vf * np.exp(-0.5 * cdist(x / length, test / length, "sqeuclidean"))
    std = solve_triangular(L, k, lower=True, check_finite=False)
    return length, k.T @ a, np.maximum(vf + ve - np.einsum("ij,ij->j", std, std), 1.0e-12)


@lru_cache(maxsize=1)
def linear_model():
    import os

    from linearpfn import LinearPFN

    from .resources import checkpoint

    return LinearPFN.from_pretrained(checkpoint("linear"), device=os.environ.get("LINEAR_DEVICE", "cpu"))


def linear_pfn(x, y):
    result = linear_model().fit(x, y)
    p = x.shape[1]
    q = result.pip[:p].copy()
    i, j = np.asarray(result.pairs).T
    for indices in (i, j):
        np.maximum.at(q, indices, result.pip[p:])
    return q


def lassonet(x, y, test, s):
    from copy import deepcopy

    from lassonet import LassoNetRegressor

    model = LassoNetRegressor(
        hidden_dims=(64,),
        path_multiplier=1.2,
        n_iters=(500, 50),
        patience=(50, 5),
        val_size=0.2,
        verbose=0,
        random_state=s,
        torch_seed=s,
        device="cpu",
    )
    best = [np.inf, None]

    def collect(m, path):
        if path[-1].val_loss < best[0]:
            best[:] = [path[-1].val_loss, deepcopy(m.model.cpu_state_dict())]

    hist = model.path(x, y, callback=collect, return_state_dicts=False)
    active = np.ones(x.shape[1], bool)
    z = np.zeros(x.shape[1])
    for h in hist:
        now = h.selected.cpu().numpy()
        z[active & ~now] = float(h.lambda_)
        active &= now
    skip = model.model.skip.weight.detach().cpu().abs().numpy().ravel()
    z[active] = max(1.0, float(hist[-1].lambda_)) + skip[active]
    model.load(best[1])
    chosen = best[1]["skip.weight"].abs().sum(0).numpy() > 0
    return z, chosen, model.predict(test).ravel() if len(test) else None


def fit(data, method, **kwargs):
    n = data.case.n
    x = standardize(np.vstack([data.X, data.test]), n)
    x, test = x[:n], x[n:]
    y = standardize(data.y)
    s = seed(data.case.key, method) % (2**31 - 1)
    rng = np.random.default_rng(s)
    chosen = pred = z = None
    extra = {}
    if method == "dc":
        z = dc_sis(x, y)
    elif method == "hsic":
        z = hsic_lasso(x, y, rng)
    elif method == "gpard":
        z = 1.0 / gp_ard(x, y)[0]
    elif method == "linear":
        z = linear_pfn(data.X, data.y)
        chosen = z > 0.5
    elif method == "lassonet":
        z, chosen, pred = lassonet(x, y, test, s)
    elif method in ("group", "sparse"):
        from .sparse import group_mcp, spike_slab

        func = group_mcp if method == "group" else spike_slab
        z, chosen, pred = func(x, y, test, s)
    elif method in ("tab_perm", "tab_shap", "tab_all"):
        from .tab import tabular

        return tabular(data, method, s, **kwargs)
    else:
        raise KeyError(method)
    if pred is not None:
        pred = pred * data.y.std() + data.y.mean()
    return score(data, z, chosen, pred, method_seed=str(s), **extra)
