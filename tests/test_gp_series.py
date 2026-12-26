"""GP transfer checks use a frozen input or synthetic metadata, with no training."""

import copy
import json

import pytest

from scripts.gp_colab_bridge import REL
from scripts.gp_series import BOUNDARY, KIT, check_change, verify
from selectpfn.train import config, phase


def snap(step, previous=None):
    history, fn = [], {REL + "config.json": "cfg", REL + "training.jsonl": "log", REL + "latest.pt": "new"}
    if previous:
        old = previous["runs"]["gp"]
        history = copy.deepcopy(old["states"]["latest.pt"]["history"])
        start = old["last"]["step"] + 1
    else:
        start = 1
    history.append(
        dict(device="cuda", precision="bf16", hardware="A100", first_step=start, micro_cells=30000)
    )
    if step >= BOUNDARY:
        fn[REL + "model-25000.pt"] = "frozen"
    if step >= 100000:
        fn[REL + "model-100000.pt"] = "end"
    state = dict(
        step=step, optimizer_verified=True, train_seconds=step / 2, history=history, sha256="state"
    )
    run = dict(
        steps=100000,
        last=dict(step=step, seconds=step / 2, cells=step * 16000, tasks=step * 10),
        states={"latest.pt": state},
        schedule_verified=True,
    )
    return dict(profile="compact", runs={"gp": run}, files=fn, sha256="archive")


def log(*steps):
    return b"".join((json.dumps(dict(step=i)) + "\n").encode() for i in steps)


def test_gp_stops_before_restart():
    old = snap(24980)
    at = snap(25000, old)
    next_segment = snap(25121, at)
    first = log(24980)
    second = first + log(24981, 25000)
    result = check_change(old, at, first, second)
    assert result["cells"] == 320000 and result["first_step"] == 24981
    after = check_change(at, next_segment, second, second + log(25001, 25100, 25121))
    assert after["tasks"] == 1210 and after["last_step"] == 25121
    cfg = config("gp", cells=16000)
    assert phase(cfg, 24999) == (24999, 25000)
    assert phase(cfg, 25000) == (0, 75000)
    with pytest.raises(ValueError, match="separate export"):
        check_change(old, snap(25001, old), first, second + log(25001))
    with pytest.raises(ValueError, match="increasing"):
        check_change(old, old, first, first)


@pytest.mark.parametrize(
    "key", ["prefix", "missing", "history", "device", "weights", "optimizer", "config"]
)
def test_gp_chain_rejects_incompatible_results(key):
    old = snap(25000)
    new = snap(25140, old)
    prior = log(25000)
    current = prior + log(25001, 25100, 25140)
    state = new["runs"]["gp"]["states"]["latest.pt"]
    if key == "prefix":
        current = log(24999, 25001, 25100, 25140)
    if key == "missing":
        current = prior + log(25001, 25140)
    if key == "history":
        state["history"][0]["first_step"] += 1
    if key == "device":
        state["history"][-1]["hardware"] = "T4"
    if key == "weights":
        new["files"][REL + "model-25000.pt"] = "modified"
    if key == "optimizer":
        state["optimizer_verified"] = False
    if key == "config":
        new["files"][REL + "config.json"] = "other"
    with pytest.raises(ValueError):
        check_change(old, new, prior, current)


def test_gp_archive_digest_checked_before_extraction(tmp_path):
    other = tmp_path / "unverified.zip"
    other.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="initial GP kit"):
        verify([], tmp_path / "absent", other)
    assert not (tmp_path / "absent").exists()


@pytest.mark.skipif(not KIT.is_file(), reason="Local release kit required")
def test_original_checkpoint_has_no_colab_steps():
    case = verify([])
    assert case["last"]["step"] == 4738 and not case["complete"]
    assert case["milestones"] == {} and case["segments"] == []


@pytest.mark.skipif(not KIT.is_file(), reason="Local release kit required")
def test_avoid_installing_without_new_data(tmp_path):
    with pytest.raises(ValueError, match="No new export"):
        verify([], tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "name,precision",
    [("NVIDIA L4", "bf16"), ("Tesla T4", "fp16"), ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "bf16")],
)
def test_alternative_gpu_continuity(name, precision):
    before = snap(24980)
    after = snap(25000, before)
    step = after["runs"]["gp"]["states"]["latest.pt"]["history"][-1]
    step.update(hardware=name, precision=precision)
    x = log(24980)
    y = x + log(24981, 25000)
    proof = check_change(before, after, x, y)
    assert (proof["hardware"], proof["precision"]) == (name, precision)
    step["precision"] = "fp32"
    with pytest.raises(ValueError):
        check_change(before, after, x, y)
