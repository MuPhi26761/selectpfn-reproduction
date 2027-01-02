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


def test_markdown_table_uses_the_largest_completed_prefix_and_one_rep():
    from scripts.bilan import support_guide

    common = dict(
        model="main-0", step="4000", group="all", bma=1.5, ols=1.25, bma_vs_ols=1.2, lo=1.1, hi=1.3
    )
    sample = [dict(common, cases=324 * k, replicates=k) for k in (1, 5, 10)]
    text = "\n".join(support_guide(sample))
    assert "324 | 1.2000" in text and "3,240 | 1.2000" in text and "1,620" not in text
    with pytest.raises(ValueError):
        support_guide([dict(sample[-1], cases=1000)])
    with pytest.raises(ValueError):
        support_guide([dict(sample[-1], bma_vs_ols=0.95)])


def paired_inputs():
    cases = list(grid("support", 5))
    n = len(cases)
    weights = np.arange(n) + 1.0
    before = np.column_stack([weights * 3, weights * 2, weights])
    after = before * [0.6, 0.8, 1]
    return cases, {4000: (HASH, before, [(0, 5)] * n), 80000: ("a" * 64, after, [(0, 5)] * n)}


def test_paired_training_compares_the_same_cases_and_reconciles_both_reports():
    from scripts.bilan import support_training

    cases, profiles = paired_inputs()
    comparisons = list(sp.training_pairs(profiles, cases, 60))
    assert len(comparisons) == 19
    for row in comparisons:
        assert row["bma"] == pytest.approx(0.6)
        assert row["known"] == pytest.approx(0.8)
        assert row["relative"] == pytest.approx(0.75)
        assert row["relative_lo"] == pytest.approx(row["relative_hi"])
    rows = [
        dict(model="main-0", step=str(k), sha256=sha, replicates=5, **r)
        for k, (sha, values, _) in profiles.items()
        for r in sp.summarize(values, cases, str(k), 60)
    ]
    text = "\n".join(support_training(rows, comparisons))
    assert "1,620" in text and "0.6000" in text and "0.8000" in text
    for bad in [dict(standard=HASH), dict(known=0.7), dict(relative=1.0), dict(cases=323)]:
        with pytest.raises(ValueError):
            support_training(rows, [dict(comparisons[0], **bad), *comparisons[1:]])
    with pytest.raises(ValueError):
        support_training(rows, comparisons[:-1])


def test_training_contrast_excludes_pilots_and_mismatched_cases():
    cases, profiles = paired_inputs()
    assert not list(sp.training_pairs({4000: profiles[4000]}, cases, 10))
    sha, after, truth = profiles[80000]
    assert not list(sp.training_pairs({**profiles, 80000: (sha, after[:324], truth[:324])}, cases, 10))
    for wrong in [
        (HASH, after, truth),
        (sha, after[:-1], truth[:-1]),
        (sha, after, [(1, 5), *truth[1:]]),
        (sha, after, truth[1:]),
        (sha, after * [1, 1, 1.1], truth),
    ]:
        with pytest.raises(ValueError):
            list(sp.training_pairs({**profiles, 80000: wrong}, cases, 10))


def test_training_contrast_uses_common_prefix_and_keeps_correlation_within_a_case():
    cases, profiles = paired_inputs()
    old, before, masks = profiles[4000]
    new, after, truth = profiles[80000]
    profiles[4000] = old, np.vstack([before, 7 * before]), masks + masks
    after[:, :2] *= np.linspace(0.7, 1.3, len(cases))[:, None]
    profiles[80000] = new, after, truth
    overall, *groups = sp.training_pairs(profiles, list(grid("support", 10)), 100)
    assert overall["replicates"] == 5 and overall["cases"] == 1620
    assert len(groups) == 18 and overall["bma_lo"] < overall["bma_hi"]
    assert overall["relative_lo"] == pytest.approx(0.75)
    assert overall["relative_hi"] == pytest.approx(0.75)
