"""Synthetic training tasks. Table 14 fixes the distributions; unspecified choices are documented."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .data import ar1, seed, standardize

FAMILIES = ("mlp", "additive", "pairwise", "tree", "gp", "linear", "interact")
PROBS = np.array([0.30, 0.12, 0.12, 0.10, 0.10, 0.14, 0.12])
ABLATION = np.array([0.40, 0.15, 0.15, 0.10, 0.10, 0.10, 0.0])
DEPENDENCE = ("indep", "ar1", "block", "factor")
REFERENCE = 256


@dataclass(frozen=True)
class Prior:
    kind: str = "main"  # main, ablation, sweep, knockoff, gp
    omega: float = 0.12
    relabel: bool = False

    def weights(self):
        if self.kind == "ablation":
            return ABLATION.copy()
        if self.kind == "sweep":
            if not 0 <= self.omega <= 1:
                raise ValueError("Invalid weight")
            return np.r_[PROBS[:-1] * (1 - self.omega) / PROBS[:-1].sum(), self.omega]
        return PROBS.copy()


@dataclass
class Task:
    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray
    n: int
    family: str
    dep: str
    snr: float
    info: dict


def lu(rng, a, b, size=None):
    return np.exp(rng.uniform(np.log(a), np.log(b), size))


def shape(rng, prior, pmax=500, max_rows=1000):
    if prior.kind == "gp":
        n = int(rng.integers(50, 301))
        return n + 32, n, int(rng.integers(6, 13))
    total = round(lu(rng, 50, max_rows))
    n = round(total * rng.uniform(0.5, 0.9))
    return total, n, round(lu(rng, 5, pmax))


def draw_mask(r, p):
    avg = lu(r, 1, min(20, p / 3)) / p
    nu = lu(r, 2, 50)
    w = r.beta(avg * nu, (1 - avg) * nu)
    mask = r.random(p) < w
    if not mask.any() and r.random() < 0.9:
        # Redraw indicators conditional on nonemptiness at the same w. Sample
        # the first success from a truncated geometric to avoid unbounded loops.
        if w < 1.0e-14:
            j = int(r.integers(p))
        else:
            logq = np.log1p(-w)
            j = min(p - 1, int(np.log1p(r.random() * np.expm1(p * logq)) / logq))
        mask[j] = True
        mask[j + 1 :] = r.random(p - 1 - j) < w
    if mask.sum() > 40:
        mask[r.choice(np.flatnonzero(mask), int(mask.sum()) - 40, replace=False)] = False
    return mask


def gaussian(r, n, p, dependence, paired=False):
    """For block/factor laws, independent residual copies given the latent effects
    are exact exchangeable knockoffs. For AR, use a conditional Gaussian draw."""
    if dependence == "ar1":
        rho = r.uniform(0.05, 0.95)
        z = ar1(r, n, p, rho)
        if paired:
            from .knockoffs import knockoff

            return z, knockoff(z, r, rho)
        return z, None
    if dependence == "indep":
        common, sd = 0.0, 1.0
    elif dependence == "block":
        size = int(r.integers(2, min(p, 25) + 1))
        labels = r.permutation(p) // size
        rho = r.uniform(0.2, 0.95)
        common = r.normal(size=(n, labels.max() + 1))[:, labels] * np.sqrt(rho)
        sd = np.sqrt(1 - rho)
    elif dependence == "factor":
        k = int(r.integers(1, min(8, p) + 1))
        a = r.normal(size=(k, p))
        a /= np.maximum(np.linalg.norm(a, axis=0), 1e-8)
        sd = r.uniform(0.25, 0.95, p)
        common = r.normal(size=(n, k)) @ (a * np.sqrt(1 - sd**2))
    else:
        raise KeyError(dependence)

    def draw():
        return common + sd * r.normal(size=(n, p))

    return draw(), draw() if paired else None


def covariates(r, n, p, paired=False, dep=None):
    dep = dep or DEPENDENCE[r.integers(4)]
    z, copy = gaussian(r, n, p, dep, paired)
    codes = r.integers(5, size=p)
    h = r.uniform(0.1, 0.4, (codes == 3).sum())
    bins = r.integers(2, 10, (codes == 4).sum())

    def marginal(z):
        z[:, codes == 1] = ndtr(z[:, codes == 1])
        z[:, codes == 2] = np.exp(z[:, codes == 2])
        t = z[:, codes == 3]
        z[:, codes == 3] = t * np.exp(h * t**2 / 2)
        z[:, codes == 4] = np.floor(ndtr(z[:, codes == 4]) * bins)
        return standardize(z)

    return marginal(z), marginal(copy) if paired else None, dep


def gp_draw(r, u, length, var=1.0):
    if not u.shape[1]:
        return np.full(len(u), r.normal() * np.sqrt(var))
    z = u / length
    K = cdist(z, z, "sqeuclidean")
    K *= -0.5
    np.exp(K, out=K)
    K.flat[:: len(u) + 1] += 1e-8
    return cholesky(K, lower=True, check_finite=False) @ r.normal(size=len(u)) * np.sqrt(var)


def subset_task(r, total, n, p):
    """Appendix C prior. Preserve raw y for the likelihood in original units."""
    active = r.random(p) < r.beta(1, 2)
    rho = 0.0 if r.random() < 0.5 else r.uniform(0, 0.9)
    z = standardize(ar1(r, total, p, rho), n)
    ell, vf, ve = (float(r.choice(v)) for v in ((0.5, 1.0, 2.0), (0.5, 1.0, 2.0), (0.05, 0.2, 0.5)))
    f = gp_draw(r, z[:, active], ell, vf)
    y = f + r.normal(size=total) * np.sqrt(ve)
    return Task(
        z,
        standardize(y, n),
        active,
        n,
        "gp",
        "ar1" if rho else "indep",
        vf / ve,
        dict(y_raw=y, rho=rho, ell=ell, vf=vf, ve=ve),
    )


def norm_stats(z):
    return z.mean(0), np.maximum(z.std(0), 1e-8)


def normalized(func, ref):
    mu, sd = norm_stats(func(ref))
    return lambda x: (func(x) - mu) / sd


def fourier(r, ref, indices):
    k, hi = (8, 3.0) if len(indices) == 1 else (12, 2.0)
    w = lu(r, 0.5, hi) * r.normal(size=(len(indices), k))
    phase = r.uniform(0, 2 * np.pi, k)
    a = r.normal(size=k) / np.sqrt(k)

    def raw(x):
        return np.cos(x[:, indices] @ w + phase) @ a

    return normalized(raw, ref)


def mlp(r, ref):
    a = ref
    layers = []
    for _ in range(r.integers(1, 4)):
        h = int(r.integers(8, 65))
        w = r.normal(size=(a.shape[1], h)) / np.sqrt(a.shape[1])
        b = r.normal(0, 0.5, h)
        fn = [
            np.tanh,
            lambda u: np.maximum(u, 0.0),
            np.sin,
            lambda u: u * ndtr(u),
            lambda u: np.logaddexp(u, 0),
        ][r.integers(5)]
        u = a @ w + b
        mu, sd = norm_stats(u)
        a = fn((u - mu) / sd)
        layers.append((w / sd, (b - mu) / sd, fn))
    v = r.normal(size=a.shape[1]) / np.sqrt(a.shape[1])

    def f(x):
        for w, b, fn in layers:
            x = fn(x @ w + b)
        return x @ v

    return f


def tree(r, ref):
    # Oblivious splits, one variable and threshold per level, distinct leaf values.
    s = ref.shape[1]
    unused = set(range(s))
    count = r.integers(1, 6)
    trees = []
    while len(trees) < count or unused:
        depth = r.integers(1, 5)
        ids = r.integers(0, s, depth)
        if len(trees) >= count:
            ids[0] = r.choice(sorted(unused))
        unused.difference_update(ids)
        cuts = ref[r.integers(len(ref), size=depth), ids]
        leaves = r.normal(size=2**depth)
        trees.append((ids, cuts, 2 ** np.arange(depth), leaves))

    def f(x):
        y = np.zeros(len(x))
        for ids, cuts, weights, leaves in trees:
            y += leaves[(x[:, ids] > cuts) @ weights]
        return y

    return f


def interaction(r, ref, idx):
    i, j = idx[:2]
    k = r.integers(4)
    c = lu(r, 0.5, 2)

    def raw(x):
        a, b = x[:, i], x[:, j]
        if k == 0:
            z = a * b
        elif k == 1:
            z = np.sin(c * a * b)
        elif k == 2:
            z = np.tanh(c * a) * np.tanh(c * b)
        else:
            z = np.sign(a) * np.sign(b)
        return z * np.tanh(x[:, idx[2]]) if len(idx) >= 3 else z

    return normalized(raw, ref)


def random_function(r, ref, family, ablation):
    s = ref.shape[1]
    if family == "mlp":
        return mlp(r, ref)
    if family == "tree":
        return tree(r, ref)
    beta = lu(r, 0.1, 1, s) if not ablation and r.random() < 0.5 else r.uniform(0.3, 1, s)
    if family == "linear":
        w = beta * r.choice([-1, 1], size=s)
        return lambda x: x @ w
    terms = []
    if family in ("additive", "pairwise") or s == 1:
        keep = np.ones(s, dtype=bool)
        if family == "pairwise" and s > 1 and not ablation:
            keep = r.random(s) >= 0.3
        for j in np.flatnonzero(keep):
            terms.append((beta[j], fourier(r, ref, [j])))
        if family == "pairwise" and s > 1:
            pairs = [tuple(r.choice(s, 2, replace=False)) for _ in range(r.integers(1, s + 1))]
            for i in np.flatnonzero(~keep):
                if not any(i in pair for pair in pairs):
                    pairs.append((i, (i + r.integers(1, s)) % s))
            for i, j in pairs:
                g = (
                    fourier(r, ref, [i, j])
                    if r.random() < 0.5
                    else normalized(lambda t, i=i, j=j: t[:, i] * t[:, j], ref)
                )
                terms.append((lu(r, 0.5, 1.5), g))
    elif family == "interact":
        rem = r.permutation(s)
        while len(rem):
            width = 3 if len(rem) == 3 or (len(rem) >= 4 and r.random() < 0.2) else 2
            # Explicitly model the Appendix A leftover-fourth input before effect checking.
            if len(rem) == 4 and width == 3:
                width = 4
            terms.append((lu(r, 0.3, 1), interaction(r, ref, rem[:width])))
            rem = rem[width:]
        if r.random() < 0.3:
            for j in range(s):
                terms.append((lu(r, 0.05, 0.3), fourier(r, ref, [j])))
    else:
        raise ValueError(family)

    def f(x):
        return sum(a * g(x) for a, g in terms)

    return f


def effects(r, f, ref):
    a = f(ref)
    v = a.var()
    if v < 1.0e-14:
        return np.zeros(ref.shape[1])
    out = []
    z = ref.copy()
    for j in range(z.shape[1]):
        z[:, j] = r.permutation(ref[:, j])
        out.append(np.mean((a - f(z)) ** 2) / (2 * v))
        z[:, j] = ref[:, j]
    return np.array(out)


def generate(r, total, n, p, prior=Prior(), family=None, dep=None, audit=False):
    if prior.kind == "gp":
        return subset_task(r, total, n, p)
    paired = prior.kind == "knockoff"
    mask = draw_mask(r, p)
    active = np.flatnonzero(mask)
    s = len(active)
    x, copy, dep = covariates(r, total + REFERENCE, p, paired, dep)
    fam = family or r.choice(FAMILIES, p=prior.weights())
    if not s:
        fam = "null"
    meta = {"attempts": 0, "frozen": 0, "violations": 0}
    u = x[:, active]
    if fam == "gp":
        y = gp_draw(r, u[:total], lu(r, 0.3, 2.5, s))
    elif s:
        ref = u[total:]
        for attempt in range(4):
            f = random_function(r, ref, fam, prior.kind == "ablation")
            weak = effects(r, f, ref) < 0.01
            meta["attempts"] = attempt + 1
            if not weak.any():
                break
        if weak.any():
            u[:, weak] = 0.0
            mask[active[weak]] = False
            meta["frozen"] = int(weak.sum())
            if audit or prior.relabel:
                leftover = (effects(r, f, ref) <= 1e-14) & ~weak
                meta["violations"] = int(leftover.sum())
                if audit:
                    meta["frozen_columns"] = active[weak].tolist()
                    meta["leftover_columns"] = active[leftover].tolist()
                    # Check the held-out function on an independent intervention.
                    # The fixed perturbation preserves every draw in the study.
                    if leftover.any():
                        unmodified = f(u[:total])
                        checks = []
                        for k in np.flatnonzero(leftover):
                            xcheck = u[:total].copy()
                            xcheck[:, k] = np.linspace(-5.0, 5.0, total)
                            checks.append(float(np.max(abs(f(xcheck) - unmodified))))
                        meta["intervention_max"] = max(checks)
                if prior.relabel:
                    mask[active[leftover]] = False
        y = f(u[:total])
    else:
        y = np.zeros(total)
    snr = float(lu(r, 0.25, 20))
    if not mask.any() or y.std() < 1e-10:
        y = np.zeros(total)
        snr = 0.0
        fam = "null"
        sd = 1.0
    else:
        sd = float(y.std() / np.sqrt(snr))
    noise = r.random()
    if noise < 0.6:
        eps = r.normal(size=total)
        meta["noise"] = "gaussian"
    elif noise < 0.8:
        eps = r.standard_t(3, total) / np.sqrt(3)
        meta["noise"] = "t3"
    else:
        input_col = int(r.choice(active)) if s else None
        z = 0.25 + abs(x[:total, input_col]) if s else np.ones(total)
        if audit:
            meta["noise_input"] = input_col
        eps = z / np.sqrt(np.mean(z**2)) * r.normal(size=total)
        meta["noise"] = "hetero"
    obs = standardize(y + sd * eps, n)
    x = x[:total]
    if paired:
        perm = r.permutation(2 * p)
        x = np.column_stack([x, copy[:total]])[:, perm]
        mask = np.r_[mask, np.zeros(p, bool)][perm]
    return Task(x, obs, mask, n, str(fam), dep, snr, meta)


def task_at(i, base=0, prior=Prior(), study="calibration", **kwargs):
    r = np.random.default_rng(seed(study, base, i))
    return generate(r, *shape(r, prior), prior, **kwargs)


def batch_spec(step, cfg):
    prior = Prior(**cfg["prior"])
    r = np.random.default_rng(seed("shape", cfg["seed"], step))
    phase = min(2, (3 * step) // cfg["steps"])
    pmax = min(cfg["max_p"], (50, 200, 500)[phase])
    total, n, p = shape(r, prior, pmax, cfg["max_rows"])
    cells = total * p * (2 if prior.kind == "knockoff" else 1)
    bs = max(1, round(cfg["cells"] / cells))
    if cfg.get("max_tasks", 0):
        bs = min(bs, cfg["max_tasks"])
    return total, n, p, bs


def task_batch(step, cfg):
    prior = Prior(**cfg["prior"])
    total, n, p, bs = batch_spec(step, cfg)
    x = np.empty((bs, total, p * (2 if prior.kind == "knockoff" else 1)), np.float32)
    y = np.empty((bs, total), np.float32)
    lab = np.empty((bs, x.shape[-1]), bool)
    for i in range(bs):
        r = np.random.default_rng(seed("train", cfg["seed"], step, i))
        t = generate(r, total, n, p, prior)
        x[i], y[i], lab[i] = t.x, t.y, t.mask
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise FloatingPointError(f"Bad task at step {step}")
    return x, y, lab, n
