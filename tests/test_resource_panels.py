"""A smaller experiment must preserve the designs and use a nested set of paired cases."""

from collections import Counter
import math
import pytest
from selectpfn.budget import Allowance, PLAN, PANELS, repetitions
from selectpfn.evaluate import STUDIES, COUNTS, rows_to_run
from selectpfn.plan import configs
from selectpfn.train import milestones, phase
from scripts.budget_plan import keys, schedule
from selectpfn.aggregate import N


def test_three_nested_panels():
    assert set(PLAN) == set(STUDIES) == set(N)
    for study in STUDIES:
        small, middle, full = [list(keys(study, tier)) for tier in PANELS]
        assert len(set(full)) == len(full) == N[study]
        assert full[: len(middle)] == middle
        assert middle[: len(small)] == small
        for tier in PANELS:
            count = repetitions(study, tier)
            if study in COUNTS:
                assert list(keys(study, tier)) == list(map(str, range(count)))
                continue
            design = Counter()
            for item in rows_to_run(study, count, 0, 1, set()):
                if isinstance(item, tuple):
                    case, tag = item
                else:
                    case, tag = item, None
                design[case.key.rsplit("/", 1)[0], tag] += 1
            assert len(design) == PLAN[study][0]
            assert set(design.values()) == {count}
    jobs = list(schedule("budget"))
    assert len(jobs) == 44
    assert {k: sum(row[k] for row in jobs) for k in PANELS} == {
        "paper": 226760,
        "balanced": 28936,
        "core": 7020,
    }
    assert all(
        job["draws"] == 64
        for job in jobs
        if job["study"] in {"response", "prediction", "support_predict", "gp"}
    )


def test_design_preserves_seed_prior_architecture_and_curriculum():
    budget = configs("budget")
    assert len(budget) == 17
    for original, small in zip(configs("paper"), budget, strict=True):
        assert original == {**small, "steps": 20 * small["steps"], "cells": 350000}
        assert small["cells"] == 16000
        if original["name"] == "gp":
            assert milestones(small) == [1250, 5000]
            assert phase(small, 1250) == (0, 3750)


def test_runtime_arithmetic():
    budget = Allowance(cap=150, used=51.42, balance=149.53, rate=1.32)
    assert budget.minutes(60) == 60
    assert budget.estimate(60) == pytest.approx(1.32)
    assert budget.minutes(9999) == math.floor((150 - 51.42 - 8) * 60 / 1.32 - 6)
    assert budget.minutes(9999, 120) == budget.minutes(9999) - 2
    assert Allowance(150, 0, 8, 1.32).minutes(30) == 0
    assert Allowance(150, 140, 140, 10).minutes(30) == 6
    assert Allowance(150, 140, 140, 10).minutes(30, 400) == 0
    assert Allowance(150, 150, 200, 1.32).minutes(30) == 0
    with pytest.raises(ValueError):
        Allowance(150, 0, 90, 0)
    with pytest.raises(ValueError):
        Allowance(150, -1, 90, 1.32)
    with pytest.raises(ValueError):
        Allowance(150, 0, math.nan, 1.32)
    with pytest.raises(ValueError):
        budget.minutes(10, -1)
