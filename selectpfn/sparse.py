"""Independent versions of the two bespoke neural competitors in Appendix C.

Full-batch fits in NumPy. Both networks use a hidden layer of 16 ReLU units and
an intercept. No validation observation is used to calculate the gradient.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def split(x, y, s):
    r = np.random.default_rng(s)
    k = max(1, int(round(0.2 * len(x))))
    valid = r.permutation(len(x))
    tr = valid[k:]
    va = valid[:k]
    return r, x[tr], y[tr], x[va], y[va]


def init(r, p, h=16):
    return [r.normal(size=(p, h)) * np.sqrt(2 / p), np.zeros(h), r.normal(size=h) / np.sqrt(h), np.zeros(1)]


def forward(x, params):
    w, b, v, a = params
    return np.maximum(x @ w + b, 0.0) @ v + a


def gradient(x, y, params):
    w, b, v, a = params
    z = np.maximum(x @ w + b, 0.0)
    e = (z @ v + a - y) / len(y)
    d = (e[:, None] * v) * (z > 0)
    return [x.T @ d, d.sum(0), z.T @ e, np.array([e.sum()])]


class Adam:
    def __init__(self):
        self.m = [0.0] * 4
        self.v = [0.0] * 4
        self.t = 0

    def step(self, params, g, eta):
        self.t += 1
        for j in range(len(params)):
            self.m[j] = 0.9 * self.m[j] + 0.1 * g[j]
            self.v[j] = 0.999 * self.v[j] + 0.001 * g[j] ** 2
            params[j] -= (
                eta
                / (1.0 - 0.9**self.t)
                * self.m[j]
                / (np.sqrt(self.v[j] / (1.0 - 0.999**self.t)) + 1.0e-8)
            )


def mcp_prox(w, penalty, step, concavity=3.0):
    """Proximal map of the MCP of each row norm."""
    if step <= 0 or step >= concavity:
        raise ValueError("Invalid MCP step")
    norms = np.maximum(np.linalg.norm(w, axis=1), 1.0e-15)
    frac = np.clip((1.0 - penalty * step / norms) / (1.0 - step / concavity), 0.0, 1.0)
    return w * frac[:, None]


def group_mcp(x, y, test, s):
    r, x, y, xv, yv = split(x, y, s)
    params = init(r, x.shape[1])
    opt = Adam()
    for _ in range(120):
        opt.step(params, gradient(x, y, params), 0.007)
    # Geometric continuation on ten penalties. Backtrack for the smooth loss.
    path = np.geomspace(0.04, 1.2, 10)
    best = np.inf
    scores = np.zeros(x.shape[1])
    for j, lam in enumerate(path):
        step = 0.12
        for _ in range(60):
            g = gradient(x, y, params)
            loss = 0.5 * ((forward(x, params) - y) ** 2).mean()
            while True:
                cand = [a - step * da for a, da in zip(params, g)]
                cand[0] = mcp_prox(cand[0], lam, step)
                dif = [a - b for a, b in zip(cand, params)]
                bound = loss + sum(np.sum(d * (v + 0.5 * d / step)) for d, v in zip(dif, g))
                if 0.5 * ((forward(x, cand) - y) ** 2).mean() <= bound + 1e-10 or step < 1.0e-6:
                    break
                step *= 0.5
            params = cand
            step = min(0.2, step * 1.1)
        size = np.linalg.norm(params[0], axis=1)
        active = size > 1.0e-8
        scores[active] = j + 1 + size[active] / (1.0 + size[active])
        err = ((forward(xv, params) - yv) ** 2).mean()
        if err < best:
            chosen = active.copy()
            best = err
            saved = [v.copy() for v in params]
        if not active.any():
            break
    return scores, chosen, forward(test, saved) if len(test) else None


INCLUSIONS = np.array([0.5, 0.1, 1e-2, 1e-4, 1e-6, 1e-8])


def slab_probability(w, log_odds, spike, slab=1.0):
    return expit(log_odds + 0.5 * np.log(spike / slab) + 0.5 * w * w * (1.0 / spike - 1.0 / slab))


def spike_slab(x, y, test, s):
    """Annealed MAP on a shared initialization with six prior inclusion weights."""
    r, x, y, xv, yv = split(x, y, s)
    n, p = x.shape
    pars = init(r, p)
    opt = Adam()
    for _ in range(100):
        opt.step(pars, gradient(x, y, pars), 0.008)
    best = np.inf
    for incl in INCLUSIONS:
        odds = np.log(incl) - np.log1p(-incl)
        params = [v.copy() for v in pars]
        opt = Adam()
        for spike in np.geomspace(0.03, 1.0e-5, 160):
            g = gradient(x, y, params)
            for k in (0, 2):
                v = params[k]
                q = slab_probability(v, odds, spike)
                # log posterior with Gaussian residual variance 0.25
                g[k] += 0.25 / n * v * (q + (1.0 - q) / spike)
            opt.step(params, g, 0.004)
        prob = slab_probability(params[0], odds, spike)
        output = slab_probability(params[2], odds, spike)
        params[0][prob <= 0.5] = 0.0
        params[2][output <= 0.5] = 0.0
        err = ((forward(xv, params) - yv) ** 2).mean()
        if err < best:
            best = err
            saved = params
            chosen = ((prob > 0.5) & (output[None, :] > 0.5)).any(1)
            # P(any active two-edge path) with a deterministic magnitude tiebreaker.
            confidence = 1.0 - np.prod(1.0 - prob * output, axis=1)
            magnitude = np.linalg.norm(params[0] * params[2], axis=1)
            scores = confidence + 1.0e-10 * magnitude / (1.0 + magnitude)
    return scores, chosen, forward(test, saved) if len(test) else None
