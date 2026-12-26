"""Algorithms 2 and blockwise screening. No test response enters a predictor."""

from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np
import torch
from scipy.special import erf

from .data import seed, standardize
from .model import device_for, load_model, native_bf16
from .scoring import rmse, score


class Distribution:
    """One predictive bar distribution per query, reported in the original response units."""

    def __init__(self, probabilities, cfg, mu, sd):
        self.p = np.asarray(probabilities, dtype=float)
        if (
            self.p.shape[-1] != cfg.bins
            or not np.isfinite(self.p).all()
            or (self.p < 0).any()
            or (self.p.sum(-1) <= 0).any()
        ):
            raise ValueError("Invalid bar probabilities")
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("Expected positive finite response scale")
        self.p = self.p / self.p.sum(-1, keepdims=True)
        self.mu = mu
        self.sd = sd
        self.bound = cfg.bound
        self.tail = cfg.tail
        self.edges = np.linspace(-cfg.bound, cfg.bound, cfg.bins - 1)
        self.width = self.edges[1] - self.edges[0]
        b = cfg.bound + cfg.tail * math.sqrt(2 / math.pi)
        self.centres = np.r_[-b, (self.edges[1:] + self.edges[:-1]) / 2, b]

    def mean(self):
        return self.mu + self.sd * (self.p @ self.centres)

    def logpdf(self, y):
        z = (np.asarray(y) - self.mu) / self.sd
        idx = np.searchsorted(self.edges, z, side="left")
        lp = np.log(np.maximum(1e-300, np.take_along_axis(self.p, idx[..., None], -1)[..., 0]))
        tail_logpdf = (
            -np.log(self.tail * np.sqrt(np.pi / 2)) - 0.5 * ((abs(z) - self.bound) / self.tail) ** 2
        )
        return (
            lp
            + np.where((idx == 0) | (idx == len(self.edges)), tail_logpdf, -np.log(self.width))
            - np.log(self.sd)
        )

    def crps(self, y):
        """Analytic E|X-y| - E|X-X'|/2 for the uniform and half-normal mixture."""
        z = (np.asarray(y) - self.mu) / self.sd
        d = abs(self.centres - z[..., None])
        v = d[..., 1:-1]
        d[..., 1:-1] = np.where(v <= self.width / 2, self.width / 4 + v * v / self.width, v)
        for k, sign in [(0, -1), (-1, 1)]:
            t = sign * z - self.bound
            a = np.maximum(0.0, t) / self.tail
            inside = t * (2 * erf(a / np.sqrt(2)) - 1) + self.tail * np.sqrt(2 / np.pi) * (
                2 * np.exp(-a * a / 2) - 1
            )
            d[..., k] = np.where(t > 0, inside, d[..., k])
        diag = np.full_like(self.centres, self.width / 3)
        diag[[0, -1]] = self.tail * 2 * (2 - np.sqrt(2)) / np.sqrt(np.pi)
        # Ordered supports give E|X_i-X_j| = mean_i - mean_j for i > j.
        half = (
            self.p * self.centres * (2 * np.cumsum(self.p, axis=-1) - 1 - self.p) + 0.5 * self.p**2 * diag
        ).sum(-1)
        return self.sd * ((self.p * d).sum(-1) - half)

    def draw(self, rng):
        k = (
            (np.cumsum(self.p, axis=-1) < rng.random((*self.p.shape[:-1], 1)))
            .sum(-1)
            .clip(max=len(self.centres) - 1)
        )
        z = self.centres[k] + self.width * (rng.random(k.shape) - 0.5)
        tail = self.bound + self.tail * abs(rng.normal(size=k.shape))
        z = np.where(k == 0, -tail, np.where(k == len(self.edges), tail, z))
        return self.mu + self.sd * z


def subset_groups(keys, n, max_cells, packed):
    """Partition distinct supports, with a bound on table size and padding overhead."""
    if max_cells <= 0 or n <= 0:
        raise ValueError("Invalid prediction budget")
    ordered = sorted(dict.fromkeys(keys), key=len)
    start = 0
    while start < len(ordered):
        used = 0
        end = start
        while end < len(ordered):
            p = len(ordered[end])
            width = max(1, p) if packed else p
            needed = (width + 1) * (end + 1 - start)
            tokens = (max(1, p) if packed else p) + 1
            if end > start and (
                needed * n > max_cells
                or (not packed and p != len(ordered[start]))
                or (packed and needed > 1.25 * (used + tokens))
            ):
                break
            used += tokens
            end += 1
        yield ordered[start:end]
        start = end


class Predictor:
    def __init__(self, path, device="auto", precision="auto", max_cells=60000, packed=False):
        self.device = device if device == "mlx" else device_for(device)
        self.net, self.meta = load_model(path, "cpu" if device == "mlx" else self.device)
        self.cfg = self.net.cfg
        self.max_cells = max_cells
        self.packed = packed
        if precision == "auto":
            precision = "bf16" if device == "mlx" or native_bf16(self.device) else "fp32"
        self.precision = precision
        if device == "mlx":
            from . import apple

            self.apple = apple
            mx = apple.mx
            mx.set_cache_limit(512 * 1024**2)
            self.dtype = mx.bfloat16 if precision == "bf16" else mx.float32
            self.w = apple.cast(apple.weights(self.net), self.dtype)
            mx.eval(self.w)
        else:
            self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32

    @torch.inference_mode()
    def apply(self, x, y, predict=False, valid=None):
        """Inputs are batched and already standardized."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float32)
        if self.device == "mlx":
            mx = self.apple.mx
            if x.shape[-1] == 0:
                x = np.zeros((*x.shape[:2], 1), dtype=np.float32)
                valid = np.zeros((len(x), 1), dtype=bool)
            fn = self.apple.prediction if predict else self.apple.selection
            z = fn(
                self.w,
                self.cfg,
                mx.array(x).astype(self.dtype),
                mx.array(y).astype(self.dtype),
                None if valid is None else mx.array(valid),
            )
            return np.array(mx.softmax(z, axis=-1, precise=True) if predict else mx.sigmoid(z))
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.precision == "bf16"):
            args = torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)
            valid = None if valid is None else torch.as_tensor(valid, device=self.device)
            if predict:
                z = self.net.prediction(*args, valid=valid).softmax(-1)
            else:
                z = self.net.selection(*args, valid=valid).sigmoid()
        return z.float().cpu().numpy()

    def probabilities(self, x, y):
        return self.apply(standardize(x)[None], standardize(y)[None])[0]

    def screen(self, x, y, k=500, block=500, rounds=5, rng=None):
        """Section 3.9. Return both screening scores and the refined probabilities on retained columns."""
        if k < 1 or k > block or rounds < 1:
            raise ValueError("Invalid screening configuration")
        p = x.shape[1]
        if p <= block:
            q = self.probabilities(x, y)
            return q, np.arange(p), q
        r = rng or np.random.default_rng(0)
        q = np.zeros(p)
        for _ in range(rounds):
            for ids in np.array_split(r.permutation(p), math.ceil(p / block)):
                q[ids] += self.probabilities(x[:, ids], y) / rounds
        use = np.sort(np.argsort(-q, kind="stable")[:k])
        return q, use, self.probabilities(x[:, use], y)

    def predict_subsets(self, x, y, test, keys):
        # Slice before prediction. With packing, only zeros can occupy padded cells.
        cache = {}
        mu, sd = y.mean(), max(float(y.std()), 1.0e-10)
        yn = (y - mu) / sd
        rows = len(x) + len(test)
        for group in subset_groups(keys, rows, self.max_cells, self.packed):
            width = len(group[-1])
            valid = None
            if len(group[0]) == width:
                X = np.stack([standardize(np.vstack([x[:, key], test[:, key]]), len(x)) for key in group])
            else:
                X = np.zeros((len(group), rows, width), np.float32)
                valid = np.zeros((len(group), width), bool)
                for j, key in enumerate(group):
                    if key:
                        X[j, :, : len(key)] = standardize(np.vstack([x[:, key], test[:, key]]), len(x))
                        valid[j, : len(key)] = True
            Y = np.repeat(yn[None], len(group), axis=0)
            prob = self.apply(X, Y, predict=True, valid=valid)
            for key, pr in zip(group, prob):
                cache[key] = Distribution(pr, self.cfg, mu, sd)
        return cache

    def infer(self, x, y, test, draws=64, rng=None, q=None, oracle=None):
        """One subset draw is shared across all query rows and retains its predictive draw."""
        r = rng or np.random.default_rng(0)
        if draws < 1:
            raise ValueError("BMA requires at least one subset")
        if q is None:
            q = self.probabilities(x, y)
        q = np.asarray(q)
        if q.shape != (x.shape[1],) or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("Expected one finite probability per predictor")
        start = time.perf_counter()
        masks = r.random((draws, len(q))) < q
        keys = [tuple(np.flatnonzero(m)) for m in masks]
        counts = Counter(keys)
        mpm = tuple(np.flatnonzero(q > 0.5))
        true = tuple(sorted(oracle)) if oracle is not None else None
        cache = self.predict_subsets(x, y, test, counts)
        if len(cache) == 1:
            dist = cache[keys[0]]
        else:
            mixture = sum(cache[k].p * (count / draws) for k, count in counts.items())
            dist = Distribution(mixture, self.cfg, cache[keys[0]].mu, cache[keys[0]].sd)
        samples = np.stack([cache[k].draw(r) for k in keys])
        seconds = time.perf_counter() - start
        # Report Algorithm 2 latency on its own. Additional oracle or MPM predictions
        # are used for diagnostics, outside the timed interval.
        extras = [k for k in (mpm, true) if k is not None and k not in cache]
        if extras:
            cache.update(self.predict_subsets(x, y, test, extras))
        return dict(
            pip=q,
            mpm=cache[mpm],
            oracle=cache.get(true),
            bma=dist,
            subsets=masks,
            draws=samples,
            unique=len(counts),
            seconds=seconds,
        )

    def measure(self, data, with_prediction=False, draws=64, selection=None):
        if selection is None:
            t = time.perf_counter()
            q = self.probabilities(data.X, data.y)
            selection_time = time.perf_counter() - t
        else:
            if not with_prediction or data.fingerprint() != selection["fingerprint"]:
                raise ValueError("Invalid cached selection")
            q = np.asarray(selection["q"], dtype=np.float32)
            selection_time = selection["seconds"]
        info = {"seconds": selection_time, "q": q.tolist()}
        if with_prediction:
            start = time.perf_counter()
            oracle = data.active if data.null_start is None else None
            result = self.infer(
                data.X,
                data.y,
                data.test,
                draws=draws,
                q=q,
                rng=np.random.default_rng(seed(data.case.key, "bma")),
                oracle=oracle,
            )
            info["prediction_seconds"] = result["seconds"]
            info["with_controls_seconds"] = time.perf_counter() - start
            bma = result["bma"]
            info.update(
                crps=float(np.mean(bma.crps(data.ytest))),
                unique=result["unique"],
                draws=draws,
                bma_rmse=rmse(data.ytest, bma.mean()),
                mpm_rmse=rmse(data.ytest, result["mpm"].mean()),
            )
            if oracle is not None:
                info["oracle_rmse"] = rmse(data.ytest, result["oracle"].mean())
                info["oracle_noise"] = info["oracle_rmse"] / data.sigma
            pred = bma.mean()
        else:
            pred = None
        return score(data, q, q > 0.5, pred=pred, **info)
