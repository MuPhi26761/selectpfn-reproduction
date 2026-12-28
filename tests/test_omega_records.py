from copy import deepcopy

import pytest

from scripts import omega_records as records


def test_receipt_identity_and_progress_are_bound_to_the_download():
    receipt = dict(
        profile="compact",
        model="omega-00-0",
        previous=0,
        previous_sha256=None,
        last=33000,
        sha256="a" * 64,
        updates=33000,
        final_weights_verified=False,
    )
    assert records.incoming(receipt, "a" * 64) == ("omega-00-0", "omega-00-0-compact-33000", 0)
    for change in (
        dict(model="../other"),
        dict(last=40001),
        dict(last=0),
        dict(profile="paper"),
        dict(previous=True),
        dict(updates=20),
        dict(sha256="b" * 64),
        dict(previous_sha256="b" * 64),
        dict(final_weights_verified=True),
        dict(previous=1000, updates=32000),
    ):
        with pytest.raises(ValueError):
            records.incoming(dict(receipt, **change), "a" * 64)
    final = dict(
        receipt,
        previous=33000,
        previous_sha256="a" * 64,
        last=40000,
        sha256="b" * 64,
        updates=7000,
        final_weights_verified=True,
    )
    assert records.incoming(final, "b" * 64)[-1] == 33000


def test_eval_rejects_mixed_weights_batches_and_hardware():
    name = "omega-30-1"
    hist = [dict(hardware="NVIDIA L4", precision="bf16")]
    cfg = dict(
        name=name, seed=1, prior=dict(kind="sweep", omega=0.3, relabel=False), steps=40000, cells=16000
    )
    counts = dict(step=40000, cells=1000000000, tasks=200000)
    head = dict(model="a" * 64, history=hist)
    result = dict(
        complete=True,
        schedule_verified=True,
        last=counts,
        states={"model-40000.pt": head, "latest.pt": dict(head, optimizer_verified=True)},
    )
    proof = dict(profile="compact", runs={name: result})
    meta = dict(
        config=cfg,
        method=name,
        study="sweep",
        full_schedule=False,
        precision="bf16",
        device="mlx",
        sha256="a" * 64,
        history=hist,
        **counts,
    )
    records.validate_metadata(meta, name, proof)
    for change in (
        dict(sha256="b" * 64),
        dict(history=[]),
        dict(full_schedule=True),
        dict(method="omega-30-0"),
        dict(config=dict(cfg, cells=350000)),
        dict(step=2000),
        dict(tasks=0),
        dict(config=dict(cfg, seed=0)),
        dict(config=dict(cfg, prior=dict(cfg["prior"], omega=0.03))),
    ):
        with pytest.raises(ValueError):
            records.validate_metadata(dict(meta, **change), name, proof)
    other = deepcopy(proof)
    other["runs"][name]["states"]["latest.pt"]["model"] = "b" * 64
    with pytest.raises(ValueError):
        records.validate_metadata(meta, name, other)


def test_partial_evaluation_does_not_enter_the_comparison(tmp_path):
    source = tmp_path / "active" / "sweep"
    source.mkdir(parents=True)
    (source / "omega-30-0.jsonl").write_bytes(b'{"step":40000}\n{"unfinished')
    dest = tmp_path / "immutable"
    assert records.freeze(dest, tmp_path / "other", src=source.parent) == {}
    assert not dest.exists()
