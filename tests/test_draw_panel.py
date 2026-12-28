"""The fixed design D generator and SelectPFN model are two distinct sources of variation."""

import copy

import pytest

from scripts import draw_panel, weight_draws
from scripts.bilan import response_change, response_networks
from selectpfn.data import grid


def test_recovery_draws_pair_exact_support_and_exclude_ties():
    q = [0.6] * 8 + [0.5]
    ref = dict(active=list(range(8)), key="d", design="D", n=300, p=9, q=q, fingerprint="a", exact=1)
    draws = [dict(seed=i, q=q.copy(), fingerprint="a") for i in weight_draws.SEEDS]
    draws[1]["q"][2] = 0.5
    draws[2]["q"][8] = 0.501
    row = dict(key="d", active=ref["active"], draws=draws)
    result = draw_panel.exact_draws(row, ref)
    assert result[:3].tolist() == [True, False, False] and result.sum() == 63
    for bad in [
        dict(n=800),
        dict(exact=0),
        dict(fingerprint="b"),
        dict(q=q[:8]),
        dict(active=list(range(7))),
    ]:
        with pytest.raises(ValueError):
            draw_panel.exact_draws(row, dict(ref, **bad))
    draws[1]["q"][3] = float("nan")
    with pytest.raises(ValueError):
        draw_panel.exact_draws(row, ref)


def test_recovery_guide_counts_each_response_network_once():
    from scripts.bilan import recovery_draws

    raw = [
        dict(n=n, seed=i, cases=36, exact=int(i == 0), rate=int(i == 0) / 36)
        for n in (100, 300)
        for i in range(65)
    ]
    text = "\n".join(recovery_draws(raw))
    assert "300 | 1 / 36 | 0,0278 | 0,0000" in text
    for bad in [raw[:-1], [*raw, *raw], [dict(raw[0], exact=4), *raw[1:]]]:
        with pytest.raises(ValueError):
            recovery_draws(bad)
    extra = [dict(r, n=800) for r in raw[:65]]
    assert "800 | 1 / 36" in "\n".join(recovery_draws(raw + extra))
    with pytest.raises(ValueError):
        recovery_draws(raw + extra[:-1])


def test_extra_design_d_cases_use_the_same_two_replicates_without_recounting_main():
    cases = weight_draws.plan(weight_draws.SUPPORT)
    assert len(cases) == 36
    assert {s for s, _ in cases} == {"support"}
    assert all(c.design == "D" and c.n == 800 for _, c in cases)
    assert {c.rep for _, c in cases} == {0, 1}
    old = {c.key for _, c in weight_draws.plan()}
    assert not old.intersection(c.key for _, c in cases)
    with pytest.raises(ValueError):
        weight_draws.plan(("main", "support"))
    with pytest.raises(ValueError):
        weight_draws.evidence(None, studies=weight_draws.SUPPORT)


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


@pytest.mark.parametrize(("study", "size"), [("main", 288), ("low", 96), ("known", 112)])
def test_response_panel_replaces_only_the_fourth_design(study, size):
    rows = [dict(**c.metadata(), auprc=0.5 if c.design == "D" else 0.8) for c in grid(study, 3)]
    assert len(rows) == size * 3 // 2
    means = {i: 0.1 if i else 0.5 for i in weight_draws.SEEDS}
    out = draw_panel.four_designs(study, rows, means)
    assert out[0] == pytest.approx(0.725) and out[64] == pytest.approx(0.625)
    for bad in (rows[1:], [rows[0], *rows], [dict(rows[0], rep=1), *rows[1:]]):
        with pytest.raises(ValueError):
            draw_panel.four_designs(study, bad, means)
    with pytest.raises(ValueError):
        draw_panel.four_designs(study, rows, {**means, 0: 0.6})


def test_response_change_is_paired_by_seed_and_checkpoints():
    rows, raw = [], []
    for study, size in (("main", 288), ("low", 96), ("known", 112)):
        for seed in range(65):
            a, b = (0.5, 0.7) if seed == 0 else (0.3, 0.2)
            x, y = (0.6 * 3 + a) / 4, (0.62 * 3 + b) / 4
            for k, value in ((36662, a), (80000, b)):
                raw.append(dict(study=study, step=k, seed=seed, auprc=value))
            rows.append(
                dict(
                    study=study,
                    seed=seed,
                    cases=size,
                    baseline=36662,
                    step=80000,
                    d_before=a,
                    d_after=b,
                    d_change=b - a,
                    all_before=x,
                    all_after=y,
                    all_change=y - x,
                )
            )
    text = " ".join(response_change(rows, raw))
    assert "Principale | 288 | 0,6400 | 0,5150 | -0,0100 | 0 / 64" in text
    for change in (
        dict(cases=720),
        dict(seed=64),
        dict(all_change=0),
        dict(all_before=0.5, all_after=0.6, all_change=0.1),
        dict(step=48067),
    ):
        with pytest.raises(ValueError):
            response_change([dict(rows[0], **change), *rows[1:]], raw)
    with pytest.raises(ValueError):
        response_change(rows[:-1], raw)
    with pytest.raises(ValueError):
        response_change(rows, [dict(raw[0], auprc=0.3), *raw[1:]])
