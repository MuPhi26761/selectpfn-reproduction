"""Ensure an empty-set GP predictor never receives credit for recovering nonempty reference models."""

import numpy as np
import pytest

from scripts.gp_stages import describe, differences


def example():
    truth = [
        dict(key=str(i), rep=i, p=2, n=50, pip=values, active=[], log_pred=[0.0, 0.0])
        for i, values in enumerate(([0.05, 0.1], [0.9, 0.1], [0.9, 0.99], [0.91, 0.5]))
    ]
    model = [dict(r, pip=[0.34, 0.34], mask=[False, False]) for r in truth]
    return truth, model


def test_empty_subsets_only():
    truth, model = example()
    row, scores = describe(truth, model, "gp-25k")
    assert row["agreement"] == row["empty_baseline"] == 0.25
    assert row["empty"] == 4 and row["nonempty_correct"] == 0
    assert row["reference_nonempty_agreement"] == 0
    assert row["unambiguous_cases"] == 3
    assert row["missed_only"] == 3 and row["exact_cases"] == 1
    assert row["extra_only"] == row["both_errors"] == 0
    assert row["within_sd"] == pytest.approx(0)
    np.testing.assert_array_equal(scores["gain_over_empty"], np.zeros(4))


def test_recover_nonempty_and_compare():
    truth, model = example()
    a = describe(truth, model, "gp-25k")[1]
    model[1].update(pip=[0.9, 0.1], mask=[True, False])
    row, b = describe(truth, model, "gp-25k")
    assert row["nonempty_correct"] == 1 and row["agreement"] == 0.5
    paired = list(differences({("budget", "gp-25k"): b, ("short", "gp-25k"): a}, 4, 50))
    assert len(paired) == 4
    assert next(t["estimate"] for t in paired if t["metric"] == "agreement") == 0.25
    model[1]["active"] = [1]
    with pytest.raises(ValueError, match="Unpaired GP task"):
        describe(truth, model, "gp-25k")


def test_set_errors_are_task_counts_and_reordered_by_the_reference():
    truth, model = example()
    model[0].update(pip=[0.6, 0.55], mask=[True, True])
    model[1].update(pip=[0.1, 0.8], mask=[False, True])
    model[3].update(pip=[0.9, 0.5], mask=[True, False])
    row, values = describe(truth, model[::-1], "gp-25k")
    assert row["missed_only"] == row["extra_only"] == row["both_errors"] == row["exact_cases"] == 1
    assert row["reference_nonempty_agreement"] == pytest.approx(1 / 3)
    np.testing.assert_array_equal(values["agreement"], [0, 0, 0, 1])
    np.testing.assert_array_equal(values["gain_over_empty"], [-1, 0, 0, 1])
    for wrong in (model[:-1] + [model[0]], model[:-1] + [dict(model[3], key="other")]):
        with pytest.raises(ValueError, match="Missing or repeated GP task"):
            describe(truth, wrong, "gp-25k")
