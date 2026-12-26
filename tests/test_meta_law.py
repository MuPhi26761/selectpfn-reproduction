"""Shape and concentration checks for the auxiliary calibration-law analysis."""

from collections import Counter

import numpy as np
import pytest

from scripts.meta_law import analyze, known_shapes, prior_null, rounded_log_uniform
from selectpfn.statistics import strata


def test_shape_quadrature():
    vals, pmf = rounded_log_uniform(5, 500)
    assert (vals[0], vals[-1]) == (5, 500)
    assert np.all(pmf > 0)
    assert np.isclose(pmf.sum(), 1)
    shares = known_shapes()
    for k in ("p", "n", "dependence"):
        assert np.isclose(sum(v for key, v in shares.items() if key.startswith(k + "=")), 1)
    a = prior_null(12)
    b = prior_null(24)
    assert abs(a["initial_pair_null"] - b["initial_pair_null"]) < 1e-10
    assert b["post_redraw_pair_null"] == 0.1 * b["initial_pair_null"]
    assert 0.03 < b["post_redraw_task_null"] < 0.04


def test_clustered_ratios_identical_panel():
    # Keep varying labels in every returned stratum for a nonzero variance estimate.
    a = dict(n=60, p=11, active=[], snr=0, family="null", dep="indep")
    b = dict(n=201, p=170, active=[12], snr=5, family="linear", dep="ar1")
    rows = [dict([a, b][i % 2], key=str(i)) for i in range(10000)]
    ref = Counter()
    for r in rows:
        for k in strata(r):
            ref[k] += r["p"]
    ans, stats = analyze(rows, ref)
    assert not stats["discrepancy_labels"]
    assert all(r["gap"] == 0 and r["p_holm"] == 1 for r in ans)
    with pytest.raises(ValueError):
        analyze(rows[:-1], ref)
