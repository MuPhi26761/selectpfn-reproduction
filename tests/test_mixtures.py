"""Independent finite checks of the Gaussian process mixture accounting."""

import math

import numpy as np
import pytest
from scipy.special import betaln

from scripts.gp_mixtures import independent_weights, sampled_masks, score
from selectpfn.exact import all_masks


def example(w):
    masks = all_masks(2)
    k = masks.sum(axis=1)
    prior = betaln(k + 1, 4 - k) - betaln(1, 2)
    ctx = np.log(w) - prior
    log_f = -np.abs(np.linspace(-1, 1, 32)[None] - np.arange(4)[:, None])
    matrix = np.column_stack((ctx, ctx[:, None] + log_f))
    predictive = np.log(np.dot(w, np.exp(log_f)))
    ref = dict(key="3", n=17, p=2, active=[0], log_evidence=0.0, pip=w @ masks, log_pred=predictive)
    return ref, matrix, log_f


def test_product_posterior_fixed_point():
    w = independent_weights(all_masks(2), np.array([0.3, 0.65]))
    np.testing.assert_allclose(w, [0.245, 0.105, 0.455, 0.195])
    ref, matrix, _ = example(w)
    metrics = score(3, ref, matrix)
    assert abs(metrics["product_gap"]) < 1e-14
    assert abs(metrics["dependence_nats"]) < 1e-13
    assert metrics["total_variation"] < 1e-14
    assert np.isclose(metrics["observed_mpm_posterior"], 0.455)


def test_dependence_and_matched_sampling():
    w = np.array([0.4, 0.15, 0.1, 0.35])
    ref, matrix, log_f = example(w)
    prod = independent_weights(all_masks(2), ref["pip"])
    metrics = score(3, ref, matrix)
    assert np.isclose(metrics["total_variation"], 0.25)
    assert np.isclose(metrics["dependence_nats"], np.dot(w, np.log(w / prod)))
    q = np.array([0.7, 0.1])
    ids = sampled_masks(3, q)
    chosen = np.log(np.mean(np.exp(log_f[ids]), axis=0))
    fit = {**ref, "pip": q, "draws": 64, "log_pred": chosen - 0.2}
    d = score(3, ref, matrix, fit)
    assert np.isclose(d["prediction_head"], 0.2)
    assert np.isclose(d["dependence"], metrics["product_gap"])
    assert np.isclose(d["total"], np.mean(ref["log_pred"] - fit["log_pred"]))
    assert d["identity_error"] < 1e-14
    with pytest.raises(ValueError, match="not paired"):
        score(3, ref, matrix, {**fit, "draws": 63})


def test_zero_probability_masks_and_sampling():
    q = np.array([1.0, 0.0])
    assert np.array_equal(independent_weights(all_masks(2), q), [0, 1, 0, 0])
    assert np.array_equal(sampled_masks(2, q), np.ones(64))
    with pytest.raises(ValueError, match="Invalid inclusion"):
        independent_weights(all_masks(2), np.array([-0.02, 0.5]))
    with pytest.raises(ValueError, match="Invalid inclusion"):
        independent_weights(all_masks(2), np.array([math.nan, 0.5]))
