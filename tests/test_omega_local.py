from copy import deepcopy

import pytest

from scripts.omega_local import apple_history, inspect, proof_file
from scripts.omega_plan import design
from scripts.omega_records import evaluation_source, validate_metadata


def settings():
    name = "omega-00-0"
    a = dict(
        hardware="Apple M5 Pro",
        first_step=1,
        device="mlx",
        precision="bf16",
        library="mlx 0.32.5",
        micro_cells=30000,
        checkpoint_cells=50000,
    )
    history = [a, dict(a, first_step=101)]
    state = dict(model="a" * 64, history=history, step=40000, train_seconds=5000)
    counters = dict(step=40000, tasks=435000, cells=652000000)
    run = dict(
        complete=True,
        schedule_verified=True,
        steps=40000,
        last=dict(counters, seconds=5000),
        states={"model-40000.pt": state, "latest.pt": dict(state, optimizer_verified=True)},
    )
    proof = dict(profile="compact", runs={name: run}, local_training="Apple M5 Pro")
    meta = dict(
        config=design(name)[0],
        method=name,
        study="sweep",
        full_schedule=False,
        device="mlx",
        precision="bf16",
        history=history,
        sha256="a" * 64,
        **counters,
    )
    return name, proof, meta


def test_local_source_is_explicit_and_never_accepted_as_cuda(tmp_path):
    name, proof, meta = settings()
    assert inspect(proof, name, 40000) == "Apple M5 Pro"
    validate_metadata(meta, name, proof, local=True)
    with pytest.raises(ValueError):
        validate_metadata(meta, name, proof)
    with pytest.raises(ValueError):
        validate_metadata(meta, name, dict(proof, local_training="NVIDIA L4"), local=True)
    with pytest.raises(ValueError):
        validate_metadata(dict(meta, config=dict(meta["config"], max_rows=42)), name, proof, local=True)
    local, cloud = tmp_path / "mac", tmp_path / "colab"
    assert evaluation_source(name, cloud, local) == (cloud, False)
    for folder in (cloud, local / "compact/results"):
        (folder / "sweep").mkdir(parents=True)
    (local / "compact/results/sweep" / f"{name}.jsonl").touch()
    assert evaluation_source(name, cloud, local) == (local / "compact/results", True)
    (cloud / "sweep" / f"{name}.jsonl").touch()
    with pytest.raises(ValueError, match="Two test sources"):
        evaluation_source(name, cloud, local)


@pytest.mark.parametrize(
    "change",
    [
        dict(hardware="Apple M4"),
        dict(device="cuda"),
        dict(precision="fp32"),
        dict(first_step=1),
        dict(first_step=40001),
        dict(micro_cells=380000),
        dict(checkpoint_cells=1000),
        dict(library="torch"),
    ],
)
def test_local_history_rejects_mixed_training(change):
    _, _, meta = settings()
    head, tail = meta["history"]
    with pytest.raises(ValueError):
        apple_history([head, dict(tail, **change)], 40000)


def test_local_proof_has_optimizer_and_matches_inference_state():
    name, proof, _ = settings()
    assert proof_file(name, 100) == "studies-compact-mlx-omega-00-0-100.json"
    for step in (0, 40001, 2.5):
        with pytest.raises(ValueError):
            proof_file(name, step)
    for update in (dict(optimizer_verified=False), dict(model="b" * 64), dict(train_seconds=5001)):
        other = deepcopy(proof)
        other["runs"][name]["states"]["latest.pt"].update(update)
        with pytest.raises(ValueError):
            inspect(other, name, 40000)
