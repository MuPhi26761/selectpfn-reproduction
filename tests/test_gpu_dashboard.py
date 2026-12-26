"""Use synthetic measurements strictly as UI fixtures."""

import pytest

from scripts.gpu_dashboard import render


def sample():
    records = [
        dict(option="auto", status="checked", rate=100, eligible=True, speedup=1.0),
        dict(option="cache", status="checked", rate=125, eligible=True, speedup=1.25),
        dict(option="flash", status="checked", rate=135, eligible=False, speedup=1.35),
        dict(option="native_ln", status="incomplete"),
    ]
    return dict(gpu=dict(name="NVIDIA L4"), candidate="cache", rows=records)


def fixture_flow():
    selection = dict(variant="cache", workers=3, prefetch=2, speedup=1.2)
    trials = [
        dict(
            selection,
            stop=n,
            **{"pass": True},
            measured_steps=n - 48080,
            steady_s=(n - 48080) * 0.9,
            wait_s=0.01,
            peak_gb=13,
            delta_ratio=0.01,
            max_loss_diff={"selection_bce": 0, "prediction_nll": 0},
        )
        for n in (48128, 48144)
    ]
    return dict(selected=selection, trials=trials)


@pytest.mark.parametrize("stage", [48067, 55622, 80000])
def test_times_only_for_validated_partial_models(stage):
    audit = sample()
    saved = dict(last=dict(step=stage, tasks=7174052))
    pending = render(audit, saved, None, 2.73)
    assert 'id="scenario"' not in pending and "validation-48067.json" not in pending
    assert "Hors tolérance" in pending and "essai incomplet" in pending
    audit["flow"] = fixture_flow()
    forecast = dict(
        step=stage,
        rate=2.73,
        from_flow=True,
        third_extrapolated=True,
        training_hours=2,
        remaining=80000 - stage,
        phase2_s=0.9,
        phase3_s=1.1,
        buffered_units=6.5,
        buffered_hours=2.4,
    )
    text = render(audit, saved, forecast, 2.73)
    assert ('id="scenario"' in text) == (stage != 80000)
    assert "SelectPFN-L4-validation-48067.json" in text and "20,0 %" in text
    assert "Retenu" in text and "A100" not in text
    assert "199.31" not in text and "https://" not in text
