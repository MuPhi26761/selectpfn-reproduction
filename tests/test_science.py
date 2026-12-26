"""Reference calculations that do not require a trained network or downloaded data."""

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import toeplitz
from scipy.special import betaln

from selectpfn.baselines import dc_sis, gp_ard
from selectpfn.data import REAL, Case, dataset, grid, signal
from selectpfn.exact import (
    all_masks,
    gp_regret,
    omega0,
    structures,
    subset_posterior,
    toy_components,
    toy_predict,
)
from selectpfn.knockoffs import difference, gaussian_factors, interleave, plus
from selectpfn.numerics import t50_ci, weighted_t50
from selectpfn.prior import DEPENDENCE, FAMILIES, Prior, generate
from selectpfn.scoring import score
from selectpfn.sparse import forward, gradient, init, mcp_prox
from selectpfn.statistics import bootstrap, equal_mass, holm, paired


@pytest.mark.parametrize(
    "name,count",
    dict(
        main=7200,
        low=2400,
        support=9720,
        sweep=3000,
        knockoff=4800,
        known=1400,
        response=350,
        prediction=7200,
    ).items(),
)
def test_grid_sizes(name, count):
    cases = list(grid(name))
    assert len({c.key for c in cases}) == len(cases) == count
    assert len({c.rng_seed for c in cases}) == count


@pytest.mark.parametrize("design", ["A", "B", "C", "D", "L", "L10", "L20", "B20"])
def test_training_does_not_depend_on_test_data(design):
    case = Case(design, 100, 50, 0.5, 5, 0)
    d = dataset(case, m=256)
    e = dataset(case, m=0)
    assert d.fingerprint() == e.fingerprint()
    np.testing.assert_array_equal(d.X, e.X)
    np.testing.assert_allclose(d.y, e.y, atol=1.0e-12)
    z = signal(design, d.X[:, d.active])
    np.testing.assert_allclose(z.var() / d.sigma**2, 5.0)
    metrics = score(d, d.truth.astype(float), d.truth)
    assert metrics["exact"] == metrics["tpr"] == metrics["auprc"] == 1.0
    assert metrics["fdp"] == metrics["fpr"] == 0.0


@pytest.mark.parametrize("name", list(REAL))
def test_public_matrices_when_cached(name):
    if not Path("data", f"{REAL[name][0]}.parquet").exists():
        pytest.skip("OpenML matrix not cached")
    from selectpfn.data import real_matrix

    x, y, _ = real_matrix(name)
    assert x.shape == (len(y), REAL[name][2])
    for c in [c for c in grid("known", reps=1) if c.source == name]:
        with_query = dataset(c, m=31)
        assert with_query.fingerprint() == dataset(c, m=0).fingerprint()
    for c in [c for c in grid("response", reps=1) if c.source == name]:
        d = dataset(c, m=256)
        p = d.null_start
        np.testing.assert_allclose(np.sort(d.X[:, :p], axis=0), np.sort(d.X[:, p:], axis=0))
        assert np.isclose(d.y.mean(), 0.0) and np.isclose(d.y.std(), 1.0)
        assert len(d.test) == min(256, len(y) - c.n)


@pytest.mark.parametrize("family", FAMILIES)
def test_prior_families(family):
    rng = np.random.default_rng(42)
    for dep in DEPENDENCE:
        for i in range(20):
            t = generate(rng, 80, 54, 18, Prior(), family=family, dep=dep)
            if t.family == family:
                break
        assert t.family == family and t.dep == dep
        assert t.x.shape == (80, 18) and t.mask.shape == (18,)
        assert np.isfinite(t.x).all() and np.isfinite(t.y).all()
        assert np.isclose(t.y[:54].mean(), 0.0) and np.isclose(t.y[:54].std(), 1.0)
        assert 0 < t.mask.sum() <= 40


def test_probability_masses():
    assert np.isclose(Prior().weights().sum(), 1)
    assert np.isclose(Prior("ablation").weights().sum(), 1)
    assert Prior("ablation").weights()[-1] == 0
    for w in [0, 0.01, 0.03, 0.12, 0.3]:
        z = Prior("sweep", w).weights()
        assert np.isclose(z.sum(), 1.0) and z[-1] == w
    np.testing.assert_allclose(Prior().weights(), Prior("sweep", 0.12).weights())
    t = generate(np.random.default_rng(7), 65, 40, 9, Prior("knockoff"), dep="ar1")
    assert t.x.shape == (65, 18) and t.mask.shape == (18,) and t.mask.sum() <= 9


def test_exact_gp_integration():
    x = np.random.default_rng(1).normal(size=(14, 4))
    y = np.random.default_rng(2).normal(size=14)
    scipy = subset_posterior(x, y, 10, "scipy")
    native = subset_posterior(x, y, 10, "native")
    for k in scipy:
        np.testing.assert_allclose(native[k], scipy[k], rtol=1e-10, atol=5e-12)
    assert np.isclose(sum(native["mask_prob"]), 1.0)
    for p in (1, 5, 12):
        s = all_masks(p).sum(1)
        prob = np.exp(betaln(s + 1, p - s + 2) - betaln(1, 2))
        np.testing.assert_allclose(prob.sum(), 1.0)
        np.testing.assert_allclose(prob @ all_masks(p), np.full(p, 1 / 3))


def test_toy_prior_and_independent_enumerator():
    x = np.random.default_rng(5).normal(size=(17, 6))
    y = np.sin(x[:, 0] * x[:, 1]) + 0.8 * x[:, 2]
    all_structures, masses, group = structures()
    assert len(all_structures) == 304 and np.isclose(masses.sum(), 1)
    assert np.isclose(omega0(), 0.0193275)
    native = toy_components(x, y, 0.75)
    ref = toy_components(x, y, 0.75, "scipy")
    np.testing.assert_allclose(native, ref, rtol=1e-11, atol=1e-11)
    vals = [toy_predict(native, omega0() / 5**i) for i in range(7)]
    assert np.ptp([r[1] for r in vals]) == 0.0
    assert np.all(np.diff([r[0] for r in vals]) < 0)


def test_gp_regret_and_near_ties():
    q = np.array([0.5, 0.51, 0.5, 0.1])
    pi = np.array([0.5, 0.5, 0.8, 0.2])
    r = gp_regret(pi, q)
    np.testing.assert_allclose(r["regret"], [0, 0, 0.6, 0])
    assert np.all(r["regret"] <= r["refined"]) and np.all(r["refined"] <= r["twice_error"])
    assert np.mean(r["twice_error"]) <= np.sqrt(2 * np.mean(r["kl"]))


def test_joint_knockoff_covariance():
    p = 8
    sd = np.linspace(0.5, 3, p)
    c = toeplitz(0.5 ** np.arange(p)) * np.outer(sd, sd)
    m, root = gaussian_factors(c)
    np.testing.assert_allclose(m.T @ c @ m + root.T @ root, c, atol=1.0e-12)
    a = c - c @ m
    np.testing.assert_allclose(a, np.diag(np.diag(a)), atol=1.0e-12)
    joint = np.block([[c, c @ m], [m.T @ c, c]])
    swap = np.arange(2 * p)
    swap[[2, 3, p + 2, p + 3]] = swap[[p + 2, p + 3, 2, 3]]
    np.testing.assert_allclose(joint, joint[swap][:, swap], atol=1.0e-12)


def test_interleaving_and_plus():
    x = np.random.default_rng(6).normal(size=(8, 10))
    z = x + 1.0
    a, inv = interleave(x, z, 3)
    np.testing.assert_allclose(difference(a, inv), -np.ones_like(x))
    assert plus(np.array([1.0] * 10), 0.1).sum() == 10
    assert plus(np.array([1.0] * 9), 0.1).sum() == 0
    assert plus(np.array([1.0] * 10 + [-1.0]), 0.1).sum() == 0
    assert plus(np.zeros(25), 0.2).sum() == 0
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0, -0.5])
    np.testing.assert_array_equal(plus(w, 0.2), [1, 1, 1, 1, 1, 0])


def test_distance_correlation_fast_vs_dense():
    rng = np.random.default_rng(16)
    for n in (10, 30, 100, 300):
        x = rng.normal(size=(n, 26))
        x[:, 2] = 0
        y = x[:, 0] ** 2 + rng.normal(size=n)
        for f in (lambda a: a, np.round):
            a = dc_sis(f(x), f(y), "native")
            b = dc_sis(f(x), f(y), "numpy")
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-10)


def test_ard_shapes():
    r = np.random.default_rng(5)
    x = r.normal(size=(60, 5))
    y = x[:, 1] + 0.1 * r.normal(size=len(x))
    length, mu, var = gp_ard(x, y, x[:11])
    assert len(mu) == len(var) == 11 and (var > 0).all() and np.argmin(length) == 1


def test_gradient_and_prox():
    r = np.random.default_rng(1)
    x = r.normal(size=(18, 4))
    y = r.normal(size=18)
    b = init(r, 4)
    gr = gradient(x, y, b)
    delta = [r.normal(size=z.shape) for z in b]

    def objective(t):
        return 0.5 * np.mean((y - forward(x, [v + t * d for v, d in zip(b, delta)])) ** 2)

    assert np.isclose(
        sum((g * d).sum() for g, d in zip(gr, delta)), (objective(1e-6) - objective(-1e-6)) / 2e-6
    )
    w = np.array([[0.01], [0.4], [2.0]])
    z = mcp_prox(w, 0.5, 0.2)
    assert z[0] == 0 and 0 < z[1] < w[1] and z[2] == w[2]


def test_statistics():
    z = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([z["a"], z["b"], z["c"]], [0.03, 0.06, 0.06])
    assert bootstrap([1, 4, 16], "test", 20, True)["estimate"] == 4.0
    assert bootstrap([1, 2, 3], "test") == bootstrap([1, 2, 3], "test")
    assert equal_mass([0, 0, 1, 1], [0, 0, 1, 1], 2) == {"ece": 0.0, "deviation": 0.0}
    with pytest.raises(ValueError):
        list(paired([dict(key="x", fingerprint="aa")], [dict(key="x", fingerprint="bb")]))
    x = np.exp(np.linspace(-4, 4, 100))
    y = x / (1 + x)
    t, b = weighted_t50(x, y)
    assert abs(t - 1) < 1e-10 and abs(b - 1) < 1e-10
    assert t50_ci(x, np.zeros_like(x), draws=25)[0] == "not reached"
    assert t50_ci(x, np.ones_like(x), draws=25)[0] == "below"
