"""Sensitivity to public network specifications, separate from the primary methods.

This module is a new implementation. The stated SelectPFN paths and validation
splits are combined with architectural choices in the referenced papers'
public experiments. No original SelectPFN source or results are used here.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from .sparse import INCLUSIONS, mcp_prox, slab_probability, split


def initialize(r, p, dims, kind="uniform"):
    params = []
    for h in (*dims, 1):
        if kind == "truncated":
            lo, hi = ndtr(-0.2), ndtr(0.2)
            w = ndtri(r.uniform(lo, hi, (p, h)))
            b = np.zeros(h)
        else:
            a = 1 / np.sqrt(p)
            w = r.uniform(-a, a, (p, h))
            b = r.uniform(-a, a, h)
        params.extend((w, b))
        p = h
    return params


def forward(x, params, nonlinearity):
    z = [x]
    for j in range(0, len(params), 2):
        a = z[-1] @ params[j] + params[j + 1]
        if j + 2 < len(params):
            a = np.tanh(a) if nonlinearity == "tanh" else np.maximum(a, 0.0)
        z.append(a)
    return z


def grad(x, y, params, nonlinearity):
    z = forward(x, params, nonlinearity)
    e = (z[-1] - y[:, None]) / len(y)
    g = [None] * len(params)
    for j in range(len(params) - 2, -1, -2):
        a = z[j // 2]
        g[j] = a.T @ e
        g[j + 1] = e.sum(0)
        if j:
            e = (e @ params[j].T) * ((1.0 - a * a) if nonlinearity == "tanh" else (a > 0))
    return g


def group_path(x, y, test, s):
    """Two-layer GCRNet-like Adam and MCP path without ridge tuning."""
    r, x, y, xv, yv = split(x, y, s)
    p = x.shape[1]
    ids = np.arange(p)
    params = initialize(r, p, (10, 5), "truncated")
    # The reference regression head has no output bias.
    best = np.inf
    scores = np.zeros(p)
    for j, lam in enumerate(np.geomspace(0.01, 0.5, 10)):
        xx = np.ascontiguousarray(x[:, ids])
        m = [0.0] * len(params)
        v = [0.0] * len(params)
        epochs = 2000 if j == 0 and p <= len(x) else 200
        for t in range(1, epochs + 1):
            grads = grad(xx, y, params, "relu")
            for k in range(len(params) - 1):
                g = 2 * grads[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                params[k] -= 0.001 * m[k] / (1.0 - 0.9**t) / (np.sqrt(v[k] / (1.0 - 0.999**t)) + 1.0e-8)
            params[0] = mcp_prox(params[0], lam, 1.0)
        norms = np.linalg.norm(params[0], axis=1)
        keep = np.sum(np.abs(params[0]), axis=1) > 1.0e-6
        scores[ids[keep]] = j + 1 + norms[keep] / (1.0 + norms[keep])
        pred = forward(xv[:, ids], params, "relu")[-1][:, 0]
        loss = np.mean((pred - yv) ** 2)
        if loss < best:
            chosen = np.zeros(p, bool)
            chosen[ids[keep]] = True
            ytest = forward(test[:, ids], params, "relu")[-1][:, 0]
            best = loss
            choice = lam
        if not keep.any():
            break
        ids = ids[keep]
        params[0] = params[0][keep]
    return scores, chosen, ytest, dict(validation=float(best), penalty=float(choice))


def sun_path(x, y, test, s, scaled=False, epochs=4000):
    """Tanh widths, SGD step and prior endpoints from the cited regression study.

    The published Sun example uses 80,001 updates at 500/10,000 rows per update.
    Use the equivalent 4,000 full-data epochs and SelectPFN's validation search.
    The second sensitivity rescales the two variances by reference N over n to
    keep the prior precision per data point unchanged in the MAP objective.
    """
    r, x, y, xv, yv = split(x, y, s)
    n, p = x.shape
    pars = initialize(r, p, (6, 4, 3))
    rate = 0.005
    scale = 10000 / n if scaled else 1.0
    slab = scale * 0.01
    final = scale * 0.0001
    best = np.inf
    for incl in INCLUSIONS:
        odds = np.log(incl) - np.log1p(-incl)
        params = [v.copy() for v in pars]
        for spike in np.geomspace(0.5 * slab, final, epochs):
            g = grad(x, y, params, "tanh")
            for k, v in enumerate(params):
                q = slab_probability(v, odds, spike, slab)
                v -= rate * (g[k] + v * (q / slab + (1.0 - q) / spike) / n)
        probs = [slab_probability(v, odds, final, slab) for v in params]
        for v, q in zip(params, probs):
            v[q <= 0.5] = 0.0
        pred = forward(xv, params, "tanh")[-1][:, 0]
        loss = np.mean((pred - yv) ** 2)
        if loss < best:
            best = loss
            choice = incl
            ytest = forward(test, params, "tanh")[-1][:, 0]
            live = np.ones(1, bool)
            prob = np.ones(1)
            for k in range(len(params) - 2, -1, -2):
                live = ((probs[k] > 0.5) & live[None]).any(1)
                prob = 1.0 - np.prod(1.0 - probs[k] * prob[None], axis=1)
            chosen = live
            scores = prob
    return scores, chosen, ytest, dict(validation=float(best), inclusion=float(choice), scaled=scaled)
