import json

import pytest

from scripts.checkpoint_delta import AFTER, BEFORE, MEASURES, paired, validated_panel
from scripts.learning_curve import STEPS, cfg_at


def panel(step, score):
    return {
        f"{design}/{i}": json.dumps(
            dict(
                key=f"{design}/{i}",
                method="main-0",
                step=step,
                n=100,
                p=50,
                active=[1, 2],
                fingerprint=f"data-{design}-{i}",
                data_seed=str(i),
                design=design,
                **dict.fromkeys(MEASURES, score),
            )
        )
        for design in "ABCD"
        for i in (1, 2)
    }


def test_secondary_interval_uses_paired_differences_and_dataset_ids():
    first = panel(BEFORE, 0.5)
    last = dict(reversed(list(panel(AFTER, 0.75).items())))
    rows = paired(first, last, draws=100)
    assert len(rows) == 5 * len(MEASURES)
    assert [r["metric"] for r in rows if r["primary"]] == ["auprc"]
    for r in rows:
        assert r["lo"] == r["estimate"] == r["hi"] == 0.25
        assert r["cases"] == (8 if r["design"] == "all" else 2)


@pytest.mark.parametrize("field", ["data_seed", "fingerprint", "active", "p", "n", "method"])
def test_secondary_grid_rejects_different_inputs(field):
    first = panel(BEFORE, 0.5)
    last = panel(AFTER, 0.75)
    last["A/1"] = json.dumps({**json.loads(last["A/1"]), field: "other"})
    with pytest.raises(ValueError):
        paired(first, last, draws=0)


def test_no_partial_grid_or_change_to_predeclared_steps(tmp_path):
    assert AFTER not in STEPS
    with pytest.raises(ValueError):
        cfg_at(AFTER)
    with pytest.raises(ValueError, match="Complete both"):
        validated_panel(tmp_path, AFTER)
    first = panel(BEFORE, 0.5)
    del first["A/1"]
    with pytest.raises(ValueError, match="equal numbers"):
        paired(first, first, draws=0)
