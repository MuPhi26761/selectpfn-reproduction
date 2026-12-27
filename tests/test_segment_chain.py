"""Small fixtures for consecutive main-model exports, separate from measured runs."""

import copy
import json

import pytest
import torch

from scripts.segment_chain import FINAL, NAMES, continuation, match_milestone, suffix


def logs(steps):
    training = b""
    performance = b""
    previous = steps[0] - 1
    for k in steps:
        training += (json.dumps({"step": k}) + "\n").encode()
        performance += (
            json.dumps(dict(step=k, updates=k - previous, wait_s=0.0, compute_s=1.1, peak_gb=12.0)) + "\n"
        ).encode()
        previous = k
    return dict(zip(NAMES, (training, performance), strict=True))


@pytest.mark.parametrize(
    "a,b", [(51039, 51123), (51049, 51050), (79999, 80000), (79950, 80000), (79901, 79902)]
)
def test_complete_windows(a, b):
    steps = sorted({a, a + 1, b, *[k for k in range(a + 1, b) if k % 50 == 0]})
    assert suffix(logs([a]), logs(steps), a + 1, b) == len(steps) - 1


@pytest.mark.parametrize(
    "defect", ["changed", "missing", "repeat", "bad_profile", "wrong_time", "interrupted", "wrong_start"]
)
def test_rejects_wrong_boundary(defect):
    steps = [51039, 51040, 51050, 51100, 51113]
    before = logs([51039])
    after = logs(steps)
    if defect == "changed":
        after[NAMES[0]] = b" " + after[NAMES[0]]
    if defect == "missing":
        after = logs([51039, 51040, 51100, 51113])
    if defect == "repeat":
        after = logs([51039, 51040, 51050, 51050, 51100, 51113])
    if defect == "bad_profile":
        after[NAMES[1]] = after[NAMES[1]].replace(b'"updates": 10,', b'"updates": 11,')
    if defect == "wrong_time":
        after[NAMES[1]] = after[NAMES[1]].replace(b'"compute_s": 1.1', b'"compute_s": -1.0', 2)
        before[NAMES[1]] = after[NAMES[1]].splitlines(keepends=True)[0]
    if defect == "interrupted":
        after[NAMES[0]] = after[NAMES[0]][:-1]
    if defect == "wrong_start":
        before = logs([51038])
    with pytest.raises(ValueError):
        suffix(before, after, 51040, 51113)


def test_check_does_not_accept_wrong_training_history():
    old = dict(
        schedule_verified=True,
        profile="paper",
        name="main-0",
        config={"seed": 0},
        last=dict(step=51039, tasks=100000, cells=10000000, seconds=34000),
        history=[{"first_step": 1}],
    )
    new = copy.deepcopy(old)
    new["last"] = {k: v + 1 for k, v in old["last"].items()}
    new["history"].append(dict(first_step=51040))
    assert continuation(old, new) == {"first_step": 51040}
    for field, value in (
        ("last", old["last"]),
        ("config", {"seed": 1}),
        ("history", [dict(first_step=1), dict(first_step=51041)]),
        ("history", [dict(first_step=3), dict(first_step=51040)]),
        ("history", new["history"] + [dict(first_step=51041)]),
        ("profile", "budget"),
        ("schedule_verified", False),
    ):
        with pytest.raises(ValueError):
            continuation(old, {**new, field: value})


def test_final_inference_weights_checked():
    base = dict(
        step=FINAL,
        tasks=100000,
        cells=9000000,
        history=[],
        config={},
        model_config={},
        train_seconds=1,
        model={"w": torch.tensor([1.0, 2.0])},
    )
    match_milestone(base, copy.deepcopy(base))
    for attrs in (
        dict(model={"w": torch.tensor([3.0, 2.0])}),
        dict(model={"w": base["model"]["w"].half()}),
        dict(step=FINAL - 1),
        dict(train_seconds=2),
    ):
        with pytest.raises(ValueError):
            match_milestone(base, {**base, **attrs})
