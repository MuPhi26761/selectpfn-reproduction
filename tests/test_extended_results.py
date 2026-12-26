"""Test that sensitivity to sample size cannot be mistaken for a different fitted model."""

import json

import pytest

from scripts.extend_panel import GROUPS, descriptor
from scripts.extended_results import split_metrics


def test_panel_extension_recombines_disjoint_data():
    first = {"x": json.dumps(dict(auprc=0.4, exact=0, tpr=0.4, fdp=0.2))}
    all_rows = {**first, "y": json.dumps(dict(auprc=0.8, exact=1, tpr=0.8, fdp=0.1))}
    metrics = list(split_metrics("main", "main-0", first, all_rows, None))
    score = metrics[0]
    assert score["full"] == pytest.approx(0.6)
    assert score["initial_cases"] == score["additional_cases"] == 1
    assert score["change"] == pytest.approx(0.2)
    for bad in (first, dict(all_rows, x=all_rows["y"])):
        with pytest.raises(ValueError, match="identical"):
            list(split_metrics("main", "main-0", first, bad, None))


def test_extension_schedule_only_expands_evaluation():
    chosen = set()
    for group in GROUPS.values():
        for pair in group:
            job = descriptor(*pair)
            assert pair not in chosen
            assert job["balanced"] < job["paper"]
            assert (job["study"], job["method"]) == pair
            chosen.add(pair)
    assert len(chosen) == sum(map(len, GROUPS.values()))
