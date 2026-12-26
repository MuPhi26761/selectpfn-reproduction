"""Independent, paired benchmark designs from Sections 5.1 and 6.1.

The paper discloses the fields of the seed hash, but not the hash or D's weights.
All choices below are fixed independently of observed performance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtr
from scipy.stats import rankdata

REAL = {
    # OpenML ID, target, number of retained predictors, parquet checksum
    "superconduct": (
        43174,
        "critical_temp",
        77,
        "4b49f014079c0a7d9aa8d26cc1d483b788d82efdfc31e5532f5333c6a6c34058",
    ),
    "us_crime": (
        315,
        "ViolentCrimesPerPop",
        98,
        "11228dcf15b59431276ef6fa62c8fa4ed815b8df0e392736ddb21fefdbdc7b50",
    ),
    "tecator": (505, "fat", 25, "ff28e1ace12b5b7c4457c5a47b90c0414c09c0b6059df67b97081f3a8d6282fc"),
    "topo_2_1": (422, "oz267", 189, "dbfd717e9eb8dbda900654b212624cf8e07b88c46f6e52bd17598fa82915d8c3"),
}
SIZES = dict(A=5, B=5, C=6, D=8, L=5, L10=10, L20=20, B20=20)
D_SEED = 0
SWEEP_N = (100, 200, 300, 500, 800, 1000)  # 6 x 5 x 100. Interior values not all stated.
DEFAULT_TEST = 256


def seed(*parts) -> int:
    text = json.dumps(parts, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return int.from_bytes(sha256(text.encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Case:
    design: str
    n: int
    p: int
    rho: float
    snr: int
    rep: int
    source: str = "simulation"

    @property
    def key(self):
        return f"{self.source}/{self.design}/{self.n}/{self.p}/{self.rho:g}/{self.snr}/{self.rep}"

    @property
    def rng_seed(self):
        bits = (self.design, self.n, self.p, float(self.rho), self.snr, self.rep)
        return seed(*bits) if self.source == "simulation" else seed(self.source, *bits)

    def metadata(self):
        return {**asdict(self), "key": self.key, "data_seed": str(self.rng_seed)}


def grid(study, reps=None):
    """Replicate-major ordering: even an interrupted sweep is balanced by cell."""
    ns = (100, 300)
    ps = (50, 200, 500)
    rho = (0.0, 0.5, 0.8)
    snr = (1, 5)
    ds = list("ABCD")
    r = {
        "main": 50,
        "low": 50,
        "support": 30,
        "sweep": 100,
        "known": 25,
        "response": 50,
        "knockoff": 200,
        "prediction": 50,
    }[study]
    if reps is not None:
        if not 1 <= reps <= r:
            raise ValueError(f"{study} requires 1..{r} replicates")
        r = reps
    if study == "support":
        ns = (100, 300, 800)
        ds += ["L", "L10"]
    elif study == "low":
        ps = (20,)
    elif study == "knockoff":
        ps = (100, 200)
        ns = (300,)
        rho = (0.5,)
        ds += ["L20", "B20"]
    elif study == "sweep":
        ns, ps, rho, snr, ds = SWEEP_N, (50,), (0.0,), (1, 2, 5, 10, 20), ["C"]
    for i in range(r):
        if study in ("known", "response"):
            for name, (_, _, p, _) in REAL.items():
                for n in ns:
                    if name == "tecator" and n == 300:
                        continue
                    if study == "response":
                        yield Case("Y", n, p, -1.0, 0, i, name)
                    else:
                        for d, s in product(ds, snr):
                            yield Case(d, n, p, -1.0, s, i, name)
        else:
            for d, n, p, c, s in product(ds, ns, ps, rho, snr):
                yield Case(d, n, p, c, s, i, "knockoff" if study == "knockoff" else "simulation")


def standardize(x, context=None):
    ref = x if context is None else x[:context]
    return (x - ref.mean(0)) / np.maximum(ref.std(0), 1e-10)


def ar1(rng, n, p, rho):
    z = rng.standard_normal((n, p))
    if rho:
        z[:, 1:] *= np.sqrt(1.0 - rho**2)
        z = lfilter([1.0], [1.0, -rho], z, axis=1)
    return z


def _d_weights(seed_value=D_SEED):
    r = np.random.default_rng(seed_value)

    def layer(a, b):
        return r.normal(0, 1 / np.sqrt(a), (a, b)), r.normal(0, 0.5, b)

    return layer(8, 16), layer(16, 8), layer(8, 1)


D_WEIGHTS = _d_weights()


def signal(design, u):
    x = u.T
    if design == "A":
        return 10 * np.sin(np.pi * x[0] * x[1]) + 20 * (x[2] - 0.5) ** 2 + 10 * x[3] + 5 * x[4]
    if design == "B":
        return 2 * np.sin(2 * x[0]) + x[1] ** 2 + x[2] + np.exp(-x[3]) + np.abs(x[4])
    if design == "C":
        return x[0] * x[1] + np.sin(x[2] * x[3]) + (x[4] > 0) * x[5]
    if design == "D":
        z = u
        for w, b in D_WEIGHTS[:2]:
            z = np.tanh(z @ w + b)
        w, b = D_WEIGHTS[2]
        return (z @ w + b)[:, 0]
    if design.startswith("L"):
        beta = np.ones(5) if design == "L" else np.linspace(1.0, 0.3, x.shape[0])
        beta[1::2] *= -1
        return u @ beta
    if design == "B20":
        # Formula in Section 5.1 uses one-indexed k mod 5.
        return (
            2 * np.sin(2 * x[4::5])
            + x[0::5] ** 2
            - 1
            + x[1::5]
            + np.exp(-x[2::5])
            - np.exp(0.5)
            + np.abs(x[3::5])
            - np.sqrt(2 / np.pi)
        ).sum(0)
    raise ValueError(design)


def fetch_file(url, path, sha):
    import shutil
    import time
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for attempt in range(3):
            try:
                # Multiple evaluation workers can ask for the same matrix on
                # a fresh VM. Publish only verified files, using distinct staging
                # areas on the same filesystem for atomic replacement.
                with TemporaryDirectory(dir=path.parent, prefix=".fetch-") as work:
                    tmp = Path(work) / path.name
                    with urlopen(url, timeout=180) as r, tmp.open("wb") as w:
                        shutil.copyfileobj(r, w)
                    if sha256(tmp.read_bytes()).hexdigest() != sha:
                        raise ValueError(f"Bad checksum {url}")
                    tmp.replace(path)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Bad checksum {path}")
    return path


@lru_cache(maxsize=4)
def real_matrix(name, data_dir="data"):
    import pandas as pd

    i, target, expected, digest = REAL[name]
    url = f"https://data.openml.org/datasets/{i // 10000:04d}/{i:04d}/dataset_{i}.pq"
    path = fetch_file(url, Path(data_dir) / f"{i}.parquet", digest)
    frame = pd.read_parquet(path).dropna(subset=[target])
    y = frame.pop(target).to_numpy(float)
    cols = frame.select_dtypes(include=np.number).dropna(axis=1)
    cols = cols.loc[:, cols.std() > 0]
    cor = abs(cols.corr().to_numpy())
    keep = []
    for j in range(len(cor)):
        if (cor[j, keep] <= 0.99).all():
            keep.append(j)
    if len(keep) != expected:
        raise ValueError(f"{name}: retained {len(keep)} instead of {expected}")
    return cols.iloc[:, keep].to_numpy(float), y, list(cols.columns[keep])


@dataclass
class Dataset:
    case: Case
    X: np.ndarray
    y: np.ndarray
    test: np.ndarray
    ytest: np.ndarray
    active: np.ndarray
    sigma: float
    null_start: int | None = None

    @property
    def truth(self):
        return np.isin(np.arange(self.X.shape[1]), self.active)

    def fingerprint(self):
        # Quantization only for comparing data across numerical libraries.
        h = sha256(self.case.key.encode())
        for a in [self.X, self.y, self.active]:
            h.update(np.round(a, 10).astype("<f8").tobytes())
        return h.hexdigest()[:24]

    def test_fingerprint(self):
        h = sha256(self.case.key.encode())
        for a in (self.test, self.ytest):
            h.update(np.round(a, 10).astype("<f8").tobytes())
        return h.hexdigest()[:24]


def dataset(c: Case, m=DEFAULT_TEST, data_dir="data"):
    rng = np.random.default_rng(c.rng_seed)
    test_rng = np.random.default_rng(seed(c.key, "test"))
    n = c.n
    real = c.source in REAL
    if real:
        full, y, _ = real_matrix(c.source, data_dir)
        idx = rng.permutation(len(full))
        tr, te = idx[:n], idx[n : n + m]
        x = full[tr]
        valid = x.std(0) > 1e-10
        x = standardize(np.vstack([x, full[te]])[:, valid], n)
        if c.design == "Y":
            p = x.shape[1]
            k = min(p, 500 - p)
            # Shuffle separately within each split to avoid leakage.
            null = np.empty((len(x), k))
            for j in range(k):
                null[:n, j] = rng.permutation(x[:n, j])
                null[n:, j] = test_rng.permutation(x[n:, j])
            x = np.column_stack([x, null])
            obs = standardize(np.r_[y[tr], y[te]], n)
            return Dataset(c, x[:n], obs[:n], x[n:], obs[n:], np.empty(0, int), np.nan, p)
        x = np.clip(x, -4.0, 4.0)
        if c.design == "A":
            # Training ranks stay identical if a caller requests held-out rows.
            z = x[:n]
            ranks = (rankdata(z, axis=0) - 0.5) / n
            if len(x) > n:
                # Out-of-sample mid-CDF with half-count endpoint smoothing.
                new = np.empty_like(x[n:])
                for j, v in enumerate(z.T):
                    u = np.sort(v)
                    a = np.searchsorted(u, x[n:, j], "left")
                    b = np.searchsorted(u, x[n:, j], "right")
                    new[:, j] = np.clip(0.5 * (a + b), 0.5, n - 0.5) / n
                ranks = np.vstack([ranks, new])
            x = ranks
    else:
        x = ar1(rng, n, c.p, c.rho)
        if m:
            x = np.vstack((x, ar1(test_rng, m, c.p, c.rho)))
        if c.design == "A" and c.source != "knockoff":
            x = ndtr(x)
    active = rng.choice(x.shape[1], size=SIZES[c.design], replace=False)
    f = signal(c.design, x[:, active])
    sigma = float(f[:n].std() / np.sqrt(c.snr))
    if sigma <= 1e-12:
        raise ValueError(f"Degenerate signal {c.key}")
    y = f[:n] + sigma * rng.standard_normal(n)
    ytest = f[n:] + sigma * test_rng.standard_normal(len(f) - n)
    return Dataset(c, x[:n], y, x[n:], ytest, active, sigma)


if __name__ == "__main__":
    for name in REAL:
        x, y, _ = real_matrix(name)
        c = abs(np.corrcoef(x.T) - np.eye(x.shape[1]))
        print(name, x.shape, np.median(c.max(1)))
