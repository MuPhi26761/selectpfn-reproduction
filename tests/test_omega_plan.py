import math

import pytest

from scripts import omega_plan as plan


@pytest.mark.parametrize(
    "model,expected",
    [
        ("omega-00-0", (241294, 1073835634, 5164533, 13998312207)),
        ("omega-30-1", (238793, 1092233687, 5105154, 13999426374)),
    ],
)
def test_pair_complete_streams_across_batch_sizes(model, expected):
    stats = plan.counts(model)
    phases = plan.volumes(model)
    assert [(p["first"], p["last"], p["max_p"]) for p in phases] == [
        (1, 13334, 50),
        (13335, 26667, 200),
        (26668, 40000, 500),
    ]
    assert stats["updates"] == 40000
    assert tuple(stats[k] for k in ("tasks", "cells", "paper_tasks", "paper_cells")) == expected
    assert 0 < stats["identical_batches"] <= stats["oversized_tasks"] < stats["single_task_updates"]
    assert stats["weight_interact"] == int(model[6:8]) / 100
    assert math.isclose(sum(v for k, v in stats.items() if k.startswith("weight_")), 1)
    assert 0.07 < stats["cell_fraction"] < 0.08 and 0.04 < stats["task_fraction"] < 0.05


def test_each_prior_and_dimension_stream_is_comparable():
    for model in plan.ORDER:
        small, reference = plan.design(model)
        fixed, _ = plan.design(f"omega-30-{small['seed']}")
        for step in (0, 1, 13333, 13334, 26666, 26667, 39999):
            assert plan.matched(small, reference, step) == plan.matched(fixed, reference, step)
    with pytest.raises(ValueError):
        plan.design("main-0")
    with pytest.raises(ValueError):
        plan.matched(reference, small, 0)
