"""Independent spectral cross-checks and pairing failures."""

import numpy as np
import pytest

from scripts.gp_eigencheck import spectral
from selectpfn.exact import subset_posterior
from selectpfn.statistics import gp_comparison


@pytest.mark.parametrize("n,p", [(17, 1), (10, 3), (12, 5)])
def test_spectral_mixture(n, p):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n + 4, p))
    x[:4, 0] = 0
    y = rng.normal(size=len(x))
    a = spectral(x, y, n)
    b = subset_posterior(x, y, n, engine="scipy")
    for key in a:
        np.testing.assert_allclose(a[key], b[key], atol=5e-11, rtol=0)


def test_paired_gp_rejects_repeated_and_inconsistent_tasks():
    t = dict(key="1", pip=[0.03, 0.86], log_pred=[-1.0], n=50, p=2, active=[1], rep=1)
    r = dict(t, mask=[False, True])
    for key, err in dict(n=51, p=3, active=[0], rep=0, pip=[np.nan, 0.86]).items():
        with pytest.raises(ValueError):
            gp_comparison([t], [{**r, key: err}], "gp-25k")
    for a, b in [([t, t], [r]), ([t], [r, r])]:
        with pytest.raises(ValueError):
            gp_comparison(a, b, "gp-25k")


def test_task_weighted_calibration_resampling():
    from scripts.gp_reliability import summarize

    pairs = [
        (np.array([0.25, 0.75]), np.array([True, True])),
        (np.array([0.0, 0.5, 1.0, 1.0]), np.array([False, False, False, True])),
    ]
    r, bins = summarize("latent", "synthetic", pairs, resamples=200)
    assert r["tasks"] == 2 and r["pairs"] == 6
    assert r["gap"] == pytest.approx(-0.5 / 6)
    assert r["lo"] == pytest.approx(-1.5 / 4)
    assert r["hi"] == pytest.approx(0.5)
    assert r["brier"] == pytest.approx((0.75**2 + 0.25**2 + 0.25 + 1) / 6)
    assert len(bins) == 6
    assert r["near_ties"] == 1
    assert bins[-1]["bin"] == 6


def test_ard_kernel_gradient_and_predictive_distribution():
    from scripts.gp_ard_check import check_task

    r = check_task(162)
    assert r["n"] == 67 and r["p"] == 6
    assert [entry["point"] for entry in r["checkpoints"]] == ["initial", "interior", "fit"]
    assert max(a["grad_abs"] for a in r["checkpoints"]) < 1e-7
    assert r["log_density_abs"] < 1e-7


def test_reliability_rejects_bad_target_and_duplicate(tmp_path):
    from scripts.gp_reliability import run
    from selectpfn.prior import Prior, task_at

    t = task_at(0, prior=Prior("gp"), study="exact")
    row = dict(
        key="0",
        p=len(t.mask),
        n=t.n,
        active=np.flatnonzero(t.mask).tolist(),
        pip=t.mask.astype(float).tolist(),
    )
    output = run([row], tmp_path, expect=1)
    assert output[0]["ece"] == 0
    assert output[0]["expected_brier"] == output[0]["brier"] == 0
    with pytest.raises(ValueError, match="Repeated"):
        run([row, row], tmp_path, expect=2)
    with pytest.raises(ValueError, match="not paired"):
        run([dict(row, n=t.n + 1)], tmp_path, expect=1)
    with pytest.raises(ValueError, match="Invalid posterior"):
        run([dict(row, pip=[1.5] * len(t.mask))], tmp_path, expect=1)


def test_gp_set_direction_and_near_tie():
    from scripts.gp_controls import one

    base = dict(p=3, pip=[0.1, 0.5, 0.8], log_pred=[-0.7] * 32)
    fit = dict(mask=[True, False, False], pip=[0.51, 0.5, 0.4], log_pred=[-0.8] * 32)
    r = one(base, fit)
    assert r["agreement"] == 0 and "unambiguous" not in r
    assert (r["selected"], r["spurious"], r["missed"]) == (1, 1, 1)
    assert r["nll_gap"] == pytest.approx(0.1)
    assert r["regret"] == pytest.approx((0.8 + 0.6) / 3)
    assert r["mae"] == pytest.approx((0.41 + 0.4) / 3)
    with pytest.raises(ValueError):
        one(base, dict(fit, log_pred=[-0.8] * 31))
    with pytest.raises(ValueError):
        one(base, dict(fit, pip=[0.51, 0.51, 0.4]))
    assert one(dict(base, pip=[0.1, 0.8, 0.9]), fit)["unambiguous"] == 0
