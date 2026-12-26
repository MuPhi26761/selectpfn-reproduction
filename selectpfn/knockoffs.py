"""Model-X Gaussian knockoffs, anonymous interleaving and knockoff+."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve, cholesky, eigvalsh, toeplitz


def gaussian_factors(cov):
    """Equicorrelated construction. Return conditional mean map and covariance root."""
    p = cov.shape[0]
    sd = np.sqrt(np.diag(cov))
    if (sd <= 0).any():
        raise ValueError("Nonpositive variance")
    corr = cov / sd[:, None] / sd[None, :]
    lo = eigvalsh(corr, subset_by_index=[0, 0], check_finite=False)[0]
    if lo <= 0:
        raise ValueError("Expected positive definite covariance")
    s = min(1.0, 2.0 * lo * (1.0 - 1.0e-6))
    eye = np.eye(p)
    chol = cholesky(corr, lower=True, check_finite=False)
    m = s * cho_solve((chol, True), eye, check_finite=False)
    root = cholesky(s * (2 * eye - m), lower=False, check_finite=False)
    return (eye - m) / sd[:, None] * sd[None, :], root * sd[None, :]


@lru_cache(maxsize=12)
def ar_factors(p, rho):
    return gaussian_factors(toeplitz(rho ** np.arange(p)))


def knockoff(x, rng, rho=None):
    if rho is None:
        from sklearn.covariance import LedoitWolf

        est = LedoitWolf().fit(x)
        mean = est.location_
        m, c = gaussian_factors(est.covariance_)
    else:
        mean = 0.0
        m, c = ar_factors(x.shape[1], rho)
    return mean + (x - mean) @ m + rng.normal(size=x.shape) @ c


def interleave(x, z, rep):
    pair = np.hstack([x, z])
    order = np.random.default_rng(rep).permutation(pair.shape[1])
    return pair[:, order], np.argsort(order)


def difference(scores, inverse):
    restored = np.asarray(scores)[..., inverse]
    a, b = np.split(restored, 2, axis=-1)
    return a - b


def plus(w, alpha):
    w = np.asarray(w)
    if not 0 < alpha < 1 or w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("Invalid W or level")
    s = np.sort(w)
    t = np.unique(abs(w[w != 0]))
    ok = (1 + s.searchsorted(-t, "right")) / np.maximum(1, len(w) - s.searchsorted(t, "left")) <= alpha
    return w >= t[ok][0] if ok.any() else np.zeros(len(w), dtype=bool)
