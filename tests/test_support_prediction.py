import json

import numpy as np
import pytest

from scripts import support_prediction as sp
from selectpfn.data import grid

CASE = next(grid("support", 1))
HASH = "f" * 64


def rows():
    ref = dict(
        **CASE.metadata(),
        method="ols",
        seconds=0.1,
        fingerprint="train",
        test_fingerprint="held",
        ratio_noise=1.5,
        rmse=3.0,
    )
    model = dict(
        ref,
        method="main-0",
        step=4000,
        model=HASH[:16],
        draws=64,
        bma_rmse=2.0,
        rmse=2.0,
        ratio_noise=1.0,
        oracle_rmse=1.5,
        oracle_noise=0.75,
    )
    return model, ref


def test_new_ols_digest_requires_the_same_errors():
    _, fuller = rows()
    old = dict(fuller, seconds=1.9)
    old.pop("test_fingerprint")
    assert sp.check_ols(json.dumps(old), json.dumps(fuller)) == "held"
    for changed in [
        dict(fuller, rmse=3.00001),
        dict(fuller, fingerprint="another"),
        dict(fuller, test_fingerprint=""),
        dict(fuller, method="data"),
    ]:
        with pytest.raises(ValueError):
            sp.check_ols(json.dumps(old), json.dumps(changed))
    with pytest.raises(ValueError):
        sp.check_ols(json.dumps(dict(old, test_fingerprint="conflict")), json.dumps(fuller))


@pytest.mark.parametrize(
    "bad",
    [
        dict(oracle_noise=1.0),
        dict(rmse=1.0),
        dict(ratio_noise=0.0),
        dict(fingerprint="different"),
        dict(test_fingerprint="different"),
        dict(draws=1),
        dict(model="wrong"),
        dict(rep=1),
        dict(data_seed="123"),
        dict(oracle_rmse=float("nan")),
    ],
)
def test_prediction_requires_matched_noise_cases_inference_and_splits(bad):
    model, ref = rows()
    assert sp.matched(model, ref, CASE, "main-0", 4000, HASH) == (1.0, 0.75, 1.5)
    with pytest.raises(ValueError):
        sp.matched(dict(model, **bad), ref, CASE, "main-0", 4000, HASH)


def test_support_grid_sizes_and_incomplete_replicates():
    assert sp.complete_size(323) == 0 and sp.complete_size(324) == 324
    for k in sp.REPEATS:
        n = len(sp.keys(k))
        assert n == 324 * k and sp.complete_size(n) == sp.complete_size(n + 26) == n
        assert sp.complete_size(n - 1) < n


def test_table_19_strata_share_the_paired_ratio():
    cases = list(grid("support", 1))
    v = np.arange(len(cases)) + 1
    matrix = np.column_stack([v, 3 * v, 2 * v])
    summary = list(sp.summarize(matrix, cases, ("large", 6000, 1), 50))
    assert len(summary) == 19 and summary[0]["cases"] == 324
    assert {row["cases"] for row in summary[1:]} == {18}
    for r in summary:
        assert r["bma_vs_ols"] == pytest.approx(0.5)
        assert r["bma"] == pytest.approx(r["ols"] / 2)
        assert r["lo"] == pytest.approx(r["hi"])
    with pytest.raises(ValueError):
        list(sp.summarize(matrix[:-1], cases[:-1], "x", 50))


def test_french_table_uses_the_largest_completed_prefix_and_one_rep():
    from scripts.bilan import support_guide

    common = dict(
        model="main-0", step="4000", group="all", bma=1.5, ols=1.25, bma_vs_ols=1.2, lo=1.1, hi=1.3
    )
    sample = [dict(common, cases=324 * k, replicates=k) for k in (1, 5, 10)]
    text = "\n".join(support_guide(sample))
    assert "324 | 1,2000" in text and "3 240 | 1,2000" in text and "1 620" not in text
    with pytest.raises(ValueError):
        support_guide([dict(sample[-1], cases=1000)])
    with pytest.raises(ValueError):
        support_guide([dict(sample[-1], bma_vs_ols=0.95)])
