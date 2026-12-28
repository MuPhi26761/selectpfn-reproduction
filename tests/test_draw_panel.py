"""The fixed design D generator and SelectPFN model are two distinct sources of variation."""

import copy

import pytest

from scripts import draw_panel, weight_draws
from scripts.bilan import response_networks


def test_draw_anchor_requires_actual_active_columns_and_all_fixed_generators():
    ref = dict(columns=10, q=[1.0] * 8 + [0.0] * 2, active=list(range(8)), fingerprint="0" * 24, auprc=1)
    row = dict(
        active=ref["active"],
        draws=[dict(seed=i, q=ref["q"], fingerprint=f"{i:024x}", max_error=0) for i in weight_draws.SEEDS],
    )
    scores, ids = draw_panel.sample(row, ref)
    assert scores == [1] * 65 and len(set(ids)) == 65
    for i, patch in [
        (0, dict(fingerprint="b" * 24)),
        (0, dict(q=[0.99] * 10)),
        (6, dict(fingerprint="0" * 24)),
        (10, dict(q=[float("nan")] * 10)),
        (64, dict(seed=63)),
        (64, dict(max_error=2e-8)),
    ]:
        invalid = copy.deepcopy(row)
        invalid["draws"][i].update(patch)
        with pytest.raises(ValueError):
            draw_panel.sample(invalid, ref)
    with pytest.raises(ValueError):
        draw_panel.sample(row, dict(ref, columns=11))
    with pytest.raises(ValueError):
        draw_panel.sample(dict(row, draws=row["draws"][:-1]), ref)


def test_paired_model_identity_rejects_mixed_weights_and_short_training():
    for step in (36662, 80000):
        identity = dict(step=step, weights=weight_draws.HASH if step == 36662 else "a" * 64, cells=12)
        cfg = dict(
            method="main-0",
            step=step,
            device="mlx",
            precision="bf16",
            sha256=identity["weights"],
            full_schedule=step == 80000,
            cells=12,
        )
        assert weight_draws.valid_model(cfg, identity)
        for override in [
            dict(precision="fp32"),
            dict(cells=13),
            dict(sha256="b" * 64),
            dict(full_schedule=step != 80000),
        ]:
            assert not weight_draws.valid_model(dict(cfg, **override), identity)
    with pytest.raises(ValueError):
        weight_draws.identity_for(48067)


def test_d_sensitivity_is_a_complete_separate_comparison():
    summary, raw = [], []
    for study, n in {"main": 72, "low": 24, "known": 28}.items():
        summary.append(
            dict(step=36662, study=study, cases=n, alternatives=64, original=0.9, mean=0.7, higher=0)
        )
        raw.extend(
            dict(step=36662, study=study, cases=n, seed=k, auprc=0.7 if k else 0.9) for k in range(65)
        )
    text = "\n".join(response_networks(summary, raw))
    assert "36 662 | Principale | 72 | 0,9000 | 0,7000 | 0 / 64" in text
    for broken in (raw[1:], [*raw, raw[0]], raw[:130]):
        with pytest.raises(ValueError):
            response_networks(summary, broken)
    with pytest.raises(ValueError):
        response_networks([dict(summary[0], mean=0.71), *summary[1:]], raw)
