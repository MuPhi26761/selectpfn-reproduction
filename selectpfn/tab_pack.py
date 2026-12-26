"""Opt-in batching for TabPFN v2 permutation SHAP. The public predictor is unchanged.

Set TAB_PACKED_SHAP=1 for selectpfn.bench, in its own output directory.
This path only applies to tab_shap and uses the same permutation for each row.
"""

from __future__ import annotations

import numpy as np


def pack_shap(background, explain, rng):
    """Reuse the background and full-coalition rows and concatenate intermediate queries."""
    if background.ndim != 2 or explain.ndim != 2 or background.shape[1] != explain.shape[1]:
        raise ValueError("Both inputs must have the same number of columns")
    b, p = background.shape
    m = len(explain)
    if min(b, p, m) < 1:
        raise ValueError("Empty explanations or predictors")
    order = np.stack([rng.permutation(p) for _ in range(m)])
    # step 0 and 2p are the same background in all paths. At step p the
    # coalition equals the row under analysis for every background case.
    steps = np.r_[1:p, p + 1 : 2 * p][None, :, None]
    entry = np.argsort(order, axis=1)[:, None, :] + 1
    chosen = (entry <= steps) & (steps < entry + p)
    middle = np.where(chosen[:, :, None, :], explain[:, None, None, :], background[None, None, :, :])
    # Original assignment uses the dtype of the background.
    queries = np.concatenate((background, explain, middle.reshape(-1, p))).astype(
        background.dtype, copy=False
    )
    return queries, order


def unpack_shap(prediction, order, b):
    """Restore the 2p+1 means before taking the two signed paths."""
    m, p = order.shape
    z = np.asarray(prediction)
    if z.shape != (b + m + m * (2 * p - 2) * b,) or not np.isfinite(z).all():
        raise ValueError("Incomplete SHAP predictions")
    values = np.empty((m, 2 * p + 1), dtype=np.result_type(z.dtype, np.float32))
    values[:, 0] = values[:, -1] = z[:b].mean()
    # Repeat before averaging to preserve the reduction even for float32.
    values[:, p] = np.repeat(z[b : b + m, None], b, axis=1).mean(1)
    values[:, np.r_[1:p, p + 1 : 2 * p]] = z[b + m :].reshape(m, 2 * p - 2, b).mean(2)
    gains = (np.diff(values[:, : p + 1], axis=1) - np.diff(values[:, p:], axis=1)) * 0.5
    output = np.empty((m, p), float)
    np.put_along_axis(output, order, gains, axis=1)
    return output


def packed_shap(model, background, explain, rng):
    from .tab import predictions

    queries, order = pack_shap(background, explain, rng)
    expanded = unpack_shap(predictions(model, queries), order, len(background))
    return np.mean(np.abs(expanded), axis=0)
