"""The expanded sample shares the 720 source rows. Only later replicates are added."""

import json

import numpy as np
import pytest

from scripts.budget_plan import schedule
from scripts.checkpoint_grid import ablation_by_design, contrasts, estimates, vectorize
from scripts.extend_panel import GROUPS
from scripts.extended_results import split_metrics


def test_complete_coverage_with_only_sign_already_at_size():
    expanded = [k for jobs in GROUPS.values() for k in jobs]
    expected = [(j["study"], j["method"]) for j in schedule("budget") if j["balanced"] < j["paper"]]
    assert sorted(expanded) == sorted(expected)
    assert len(expanded) == 43


def test_same_numbers_do_not_override_a_bad_fingerprint():
    row = dict(key="id", method="test", fingerprint="abc", p=2, n=100, data_seed="h", auprc=0.5, auroc=0.9)
    scores = vectorize({"id": json.dumps(row)}, {"id": row}, "test", control=True)
    assert list(scores) == ["auprc", "auroc"]
    for k in ("data_seed", "fingerprint", "p", "n", "key", "method"):
        with pytest.raises(ValueError):
            vectorize({"id": json.dumps(dict(row, **{k: "wrong"}))}, {"id": row}, "test", control=True)


def test_recovery_and_paired_draw():
    a = np.array([0.1, 0.3, 0.5, 0.65])
    x = np.r_[a, a + 0.2]
    initials = np.array([True] * 4 + [False] * 4)
    designs = np.array(list("ABCD" * 2))
    result = list(estimates({"auprc": x}, initials, designs))
    assert len(result) == 5
    for r in result:
        assert r["change"] == pytest.approx(0.1)
        assert r["initial_cases"] * 2 == r["full_cases"]
    m = {"a": {"auprc": x + 0.05}, "b": {"auprc": x}}
    (r,) = contrasts(m, [("a", "b")], 200)
    assert r["estimate"] == pytest.approx(0.05)
    assert r["lo"] == pytest.approx(r["hi"])


def test_ablation_uses_the_same_cases_in_each_design():
    group = np.array(list("ABCD" * 3))
    baseline = np.linspace(0.2, 0.7, len(group))
    delta = np.tile([-0.1, -0.1, 0.2, 0.0], 3)
    models = {"main-0": {"auprc": baseline + delta}, "ablation": {"auprc": baseline}}
    rows = list(ablation_by_design(models, group, 200))
    assert [r["group"] for r in rows] == ["all", "A", "B", "C", "D"]
    assert [r["cases"] for r in rows] == [12, 3, 3, 3, 3]
    assert [r["estimate"] for r in rows] == pytest.approx([0, -0.1, -0.1, 0.2, 0])
    assert rows[3]["lo"] == pytest.approx(rows[3]["hi"])
    assert list(ablation_by_design({"main-0": models["main-0"]}, group, 10)) == []
    with pytest.raises(ValueError, match="Unbalanced"):
        list(ablation_by_design(models, group[:-1], 10))


def test_knockoff_denominators_and_no_mixing():
    def samples(rep):
        return {
            f"{k}_{size}_{rep}": json.dumps(
                dict(type=k, group=size, fdr_10=v, fdr_20=0, power_10=0, power_20=0)
            )
            for k, v in [("exact", 0.1), ("second", 0.2)]
            for size in ("small", "big")
        }

    first = samples(0)
    stats = list(split_metrics("knockoff", "knockoff", first, {**first, **samples(1)}, None))
    assert len(stats) == 16
    for row in stats:
        assert (row["initial_cases"], row["full_cases"]) == (1, 2)
        if row["metric"].endswith("fdr_10"):
            assert row["full"] == (0.1 if row["metric"].startswith("exact") else 0.2)


def test_predictive_error_uses_geometric_mean():
    first = {"a": json.dumps(dict(ratio_noise=2, oracle_noise=1))}
    both = {**first, "b": json.dumps(dict(ratio_noise=8, oracle_noise=1))}
    rows = list(split_metrics("support_predict", "main-0", first, both, None))
    assert rows[0]["full"] == pytest.approx(4.0)


def test_every_block_has_five_replicates_from_all_settings():
    from scripts.checkpoint_grid import replicate_blocks

    ref = {
        (j, k): dict(design="ABCD"[j % 4], n=100, p=j // 4 + 1, rho=0, snr=1, rep=k)
        for j in range(144)
        for k in range(50)
    }
    reps = np.array([k for _, k in ref])
    models = {"a": {"auprc": (reps // 5) / 10}, "b": {"auprc": np.full(7200, 0.45)}}
    rows = list(replicate_blocks(ref, reps < 5, models, [("a", "b")]))
    assert len(rows) == 3
    assert rows[0]["rep_00_04"] == 0 and rows[0]["rep_45_49"] == pytest.approx(0.9)
    assert rows[0]["full"] == pytest.approx(0.45)
    assert rows[-1]["positive"] == rows[-1]["negative"] == 5 and rows[-1]["tied"] == 0
    assert rows[-1]["full"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="initial replicate"):
        list(replicate_blocks(ref, reps < 4, models, []))
    ref[1, 0]["rep"] = 1
    with pytest.raises(ValueError, match="initial replicate"):
        list(replicate_blocks(ref, reps < 5, models, []))
