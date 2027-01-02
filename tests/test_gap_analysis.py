"""Independent identities for the explanatory analysis, using no accelerators."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from scripts import gap_analysis as gaps
from scripts.gap_extract import interactions, ranking_blocks
from selectpfn import data


@pytest.fixture(scope="module")
def observed():
    return gaps.checked_inputs()


@pytest.fixture(scope="module")
def ranking(observed):
    return gaps.integration(observed["rank_blocks"], gaps.read(gaps.REPORT))


@pytest.mark.parametrize("seed", [13, 4182])
def test_rank_blocks_reproduce_both_sklearn_rules(seed):
    rand = np.random.default_rng(seed)
    for count in (5, 20, 500):
        for choices in (1, 4, 100):
            for size in (1, count // 2, count - 1):
                q = rand.integers(choices, size=count).astype(float)
                active = rand.choice(count, size=size, replace=False)
                truth = np.isin(np.arange(count), active)
                ap, line, positives = gaps.rank_areas(ranking_blocks(q, active), count)
                precision, recall, _ = precision_recall_curve(truth, q)
                assert abs(average_precision_score(truth, q) - ap) < 1e-12
                assert abs(auc(recall, precision) - line) < 1e-12
                assert positives == size


@pytest.mark.parametrize("blocks", [[], [(1, 1, 1), (0, 1, 1)], [(0, 1, 2)], [(1, 3, 1)], [(0, 3, 3)]])
def test_fail_closed_on_invalid_rank_counts(blocks):
    with pytest.raises(ValueError):
        gaps.rank_areas(blocks, 3)


def test_integrals_and_decisions(ranking):
    for row in ranking.itertuples():
        assert row.missed_only + row.added_only + row.mixed + row.exact_cases == row.cases
        assert row.perfect_with_omissions + row.perfect_with_additions + row.exact_cases == row.perfect_rank
    main = gaps.one(ranking, study="main", designs="ABCD")
    assert main.perfect_rank == 2453 and main.exact_cases == 1762
    assert main.trapezoid == pytest.approx(0.790897272626)
    compact = gaps.one(ranking, study="prototype", designs="ABCD")
    assert compact.cases == main.cases == 7200
    assert (compact.perfect_rank, compact.exact_cases, compact["empty"]) == (444, 60, 1057)


def test_contributions_are_outer_bounds_not_point_estimates(ranking):
    bounds = gaps.contributions(ranking)
    main_d = gaps.one(bounds, study="main", designs="D")
    assert 0.71 < main_d.share_lo < 0.72 and 0.77 < main_d.share_hi < 0.78
    assert 0.031 < main_d.contribution_lo < main_d.contribution_hi < 0.034
    assert gaps.one(bounds, study="main", designs="ABC").contribution_lo > 0
    assert gaps.one(bounds, study="low", designs="A").contribution_hi < 0
    ref = gaps.read(gaps.PANELS / "main_designs.csv").query("step==80000")
    ratio = (
        gaps.one(ref, designs="D").contribution_figure / gaps.one(ref, designs="ABCD").contribution_figure
    )
    assert main_d.share_lo < ratio < main_d.share_hi


def test_reweighting_pools_tied_scores_before_precision():
    data_set = pd.DataFrame({"score": [0.1, 0.2, 0.1, 0.4], "active": [1, 2, 2, 1], "count": [2, 2, 3, 3]})
    w = np.array([0.5, 4, 8, 2])
    truth = np.concatenate([[1] * r.active + [0] * (r.count - r.active) for r in data_set.itertuples()])
    values = np.repeat(data_set.score.values, data_set["count"])
    weights = np.repeat(w, data_set["count"])
    ap, rate = gaps.weighted_ap(data_set, w)
    assert ap == pytest.approx(average_precision_score(truth, values, sample_weight=weights))
    assert rate == pytest.approx(np.average(truth, weights=weights))
    with pytest.raises(ValueError):
        gaps.weighted_ap(data_set, [0, 1, 1, 1])


def test_fixed_predictions_sensitivity(observed):
    df = gaps.mix_check(observed["calibration_scores"]).set_index("group")
    assert df.loc["as_observed", "ap"] == pytest.approx(0.68694964148)
    assert df.loc["p", "ap"] == pytest.approx(0.6913417, abs=1e-6)
    assert df.loc["active_share_only", "active_share"] == pytest.approx(46517 / 1060307)
    assert df.loc["n", "ap"] != df.loc["p", "ap"]


def test_boundary_tie_is_neither_a_miss_outside_nor_a_guaranteed_top_six():
    # Five strictly higher scores, two equal to 0.5. Both are excluded.
    q = [0.6, 0.7, 0.5, 0.5, 0.8, 0.9, 1, 0]
    v = interactions(q, list(range(6)))
    assert v["top6_min"] == 0 and v["top6_max"] == 2
    assert v["ties"] == v["missed_boundary"] == 2 and v["hits"] == 0
    assert v["missed_inside"] == v["missed_outside"] == 0
    assert v["false_positives"] == 1


def test_interactions_keep_the_standard_separate(observed):
    z = gaps.sweep(observed["sweep_cases"])
    assert len(z) == 124
    result = gaps.one(z, model="omega-30-0", n=1000, snr=20)
    assert (result.detected, result.missed_inside, result.missed_boundary, result.missed_outside) == (
        42,
        130,
        3,
        25,
    )
    assert result.neither == 64 and result.both == 6
    assert result.top6_min == 172 and result.top6_max == 175
    assert gaps.one(z, model="omega-30-0", n=800, snr=5).detected == 20
    assert gaps.one(z, model="main-0", n=800, snr=5).detected == 191
    assert gaps.one(z, model="omega-01-0", n=0).auprc == pytest.approx(0.743197, abs=1e-6)
    with pytest.raises(ValueError):
        gaps.sweep(observed["sweep_cases"].iloc[1:])


def test_gp_exact_reference_and_uncertain_cases(observed):
    out = gaps.gp_check(observed["gp_tasks"]).set_index("group")
    assert out.loc["all", "variable_errors"] == 2830
    assert out.loc["all", "near_errors"] == 466
    assert out.loc["clear", "correct_tasks"] == 1161
    assert (out.loc["near"] + out.loc["clear"]).correct_tasks == out.loc["all"].correct_tasks == 1177


def test_generator_probe_leaves_the_simulator_untouched():
    original = data.D_WEIGHTS
    x = gaps.design_probe(11, 4151, power=8)
    assert data.D_WEIGHTS is original
    assert x.shape == (2, 8)
    assert np.isfinite(x).all()
    assert np.array_equal(x, gaps.design_probe(11, 4151, power=8))
    assert not np.array_equal(x, gaps.design_probe(12, 4151, power=8))


def test_generator_contrasts_use_the_64_alternatives():
    draws = gaps.read(gaps.BASE / "generator_summary.csv")
    comparison = gaps.response_strength(draws)
    r = gaps.one(comparison, group="all")
    assert r.weakest == pytest.approx(1217 / (64 * 72 * 2))
    assert r.strongest == pytest.approx(8281 / (64 * 72 * 2))
    assert r.higher == 64 and r.lo < r.difference < r.hi
    assert gaps.one(comparison, group="independent").cases_per_draw == 24
    assert (draws.min_r2 > draws.iloc[0].min_r2).sum() == 1


def test_held_out_design_and_source_deletions():
    gains, controls = gaps.training_grid()
    assert (
        len(controls) == 12
        and controls.abc_advantage.min() > 0
        and controls.prototype_abc_advantage.min() > 0
    )
    assert gains.loc[gains.group.str.len() == 1, "contribution"].sum() == pytest.approx(
        gaps.one(gains, group="all").gain
    )
    om = gaps.one(gaps.real_response(), model="main-0", step=80000, source="tecator")
    assert om.without_source == pytest.approx(1.06830515)
    assert np.log(om.all_sources) == pytest.approx(
        om.log_contribution + (300 / 350) * np.log(om.without_source)
    )


def test_exact_support_and_prediction_cells_are_distinct():
    ledger = gaps.read(gaps.REPORT)
    df, total = gaps.support_errors(ledger)
    assert len(df) == 54
    assert ((df.difference_lo <= df.difference) & (df.difference <= df.difference_hi)).all()
    assert gaps.one(total, metric="exact", designs="ABCD", sizes="100+300").cases == 4320
    pred = gaps.error_components(ledger)
    np.testing.assert_allclose(pred.ratio_bma, pred.ratio_given * pred.ratio_extra)
    assert pred.loc[pred.design == "D", "difference_ols"].max() < -0.12


def test_knockoff_and_publication_counts():
    d = gaps.knockoffs()
    assert len(d) == 24
    np.testing.assert_allclose(d.frequency * d.conditional_power, d.power)
    assert (
        gaps.one(d, method="knockoff", group="big", nominal=0.1, construction="exact").discoveries_in == 227
    )
    counts = gaps.coverage()
    assert list(counts.table) == list(range(1, 21))
    assert counts.sum().tolist()[1:] == [848, 436, 49, 230, 205, 34, 13]
