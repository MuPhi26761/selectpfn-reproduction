"""The objects below are test fixtures, never observations or GPU measurements."""

import copy
import io
import json
import math
import zipfile

import pytest

from scripts import a100_audit as audit
from scripts import a100_recovery as resume
from scripts.a100_run import choose_flow


def test_fresh_restore_has_no_default_spend(tmp_path):
    source = resume.launcher("example.zip", "1" * 64, 48067)
    env = {}
    exec(source, env)
    assert env["a100_mode"] == "idle"
    assert env["a100_minutes"] == 0
    assert env["a100_allowance"] == 0 and env["a100_step"] == 48067
    for rate, allowance in [(9.58, 1), (10, 0), (10, 77), (math.inf, 1), (10, math.nan)]:
        with pytest.raises(ValueError):
            resume.dispatch(tmp_path, "restore", 0, 48067, None, rate, allowance)
    resume.limits(9.59, 76)
    with pytest.raises(ValueError):
        resume.dispatch(tmp_path, "bench", 0, 48067, None, 9.59, 1)
    target = tmp_path / "file"
    resume.same_file(target, b"v1")
    resume.same_file(target, b"v1")
    with pytest.raises(FileExistsError):
        resume.same_file(target, b"v2")
    assert target.read_bytes() == b"v1"


def test_history_checks_optimizations_and_prefix():
    old = dict(
        schedule_verified=True,
        history=[{"first_step": 1}],
        config={"seed": 0},
        last={"step": 48067},
        checkpoint_sha256=resume.ORIGINAL,
    )
    pick = dict(variant="wide", workers=6, prefetch=8)
    machine = dict(name="fixture", torch="example")
    resume.verify_history(old, old, pick, machine)
    new = copy.deepcopy(old)
    new["last"]["step"] = 48750
    new["checkpoint_sha256"] = "test"
    new["history"].append(
        dict(
            precision="bf16",
            device="cuda",
            hardware="fixture",
            library="torch example",
            micro_cells=520000,
            benchmark_option="wide",
            paired_source=resume.ORIGINAL,
            loader_workers=6,
            loader_prefetch=8,
            first_step=48068,
            benchmark_version=1,
        )
    )
    resume.verify_history(old, new, pick, machine)
    for k, v in dict(
        loader_workers=3, first_step=48069, precision="fp16", micro_cells=16000, benchmark_option="auto"
    ).items():
        broken = copy.deepcopy(new)
        broken["history"][-1][k] = v
        with pytest.raises(ValueError):
            resume.verify_history(old, broken, pick, machine)
    changed = copy.deepcopy(new)
    changed["history"][0]["first_step"] = 2
    with pytest.raises(ValueError):
        resume.verify_history(old, changed, pick, machine)


def test_commit_coverage():
    def archive(rows):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for n in ("training.jsonl", "performance.jsonl"):
                z.writestr(
                    resume.REL + n, "".join(json.dumps({"step": s, "updates": b}) + "\n" for s, b in rows)
                )
        return buf.getvalue()

    old = archive([(48067, 17)])
    new = archive([(48067, 17), (48068, 1), (48100, 32)])
    resume.verify_prefix(old, old, 48067)
    resume.verify_prefix(old, new, 48100)
    for bad in [[(48067, 16), (48100, 33)], [(48067, 17), (48100, 31)], [(48067, 17), (48090, 23)]]:
        with pytest.raises(ValueError):
            resume.verify_prefix(old, archive(bad), 48100)


def test_audit_pair_integrity():
    assert audit.same_lr(0.0001, math.nextafter(0.0001, 1.0))
    assert not audit.same_lr(0.0001, 0.00010001)
    x = [{"step": 1, "seconds": 0.1}]
    for bad in ([], [dict(step=2, seconds=0.1)], x + x, [dict(step=1, seconds=-0.1)]):
        with pytest.raises(ValueError):
            audit.paired_ci(x, bad)


def test_validate_ordered_stream_and_corruption(tmp_path):
    from scripts.a100_benchmark import file_sha
    from selectpfn.prior import batch_spec
    from selectpfn.train import config, schedule

    cfg = config("main-0")
    lines = []
    t, c = 7174052, 16823762160
    for i in range(48067, 48144):
        total, n, p, b = batch_spec(i, cfg)
        t += b
        c += b * total * p
        if i == 48067 or (i + 1) % 8 == 0:
            lines.append(
                dict(
                    step=i + 1,
                    lr=schedule(cfg, i),
                    tasks=t,
                    cells=c,
                    selection_bce=0.2,
                    prediction_nll=1.0,
                    seconds=float(i - 48067),
                )
            )
    gpu = {"name": "fixture", "memory_gb": 40}
    raw = tmp_path / "trial.json"
    raw.write_text(json.dumps(dict(candidate="auto", gpu=gpu)))
    v = dict(
        benchmark_sha256=file_sha(raw),
        source=resume.ORIGINAL,
        anchor_verified=True,
        gpu=gpu,
        capacity=8,
        tests=[],
    )
    for stop in (48128, 48144):
        logs = [copy.deepcopy(r) for r in lines if r["step"] <= stop]
        n = stop - 48080
        v["tests"].append(
            dict(
                variant="auto",
                workers=5,
                prefetch=2,
                stop=stop,
                measured_steps=n,
                steady_s=n,
                wall_s=n + 14,
                log=logs,
                speed=3600.0,
                max_loss_diff=dict(selection_bce=0.0, prediction_nll=0.0),
                peak_gb=1.0,
                delta_ratio=0.0,
                **{"pass": True},
            )
        )
    v["selected"] = choose_flow(v["tests"])
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps(v))
    assert audit.end_to_end(validation, raw)["selected"]["workers"] == 5
    for corruption in ["step", "lr", "cells", "pass", "missing", "duplicate"]:
        bad = copy.deepcopy(v)
        if corruption == "pass":
            bad["tests"][0]["pass"] = False
        elif corruption == "missing":
            bad["tests"][0]["log"].pop(3)
        elif corruption == "duplicate":
            bad["tests"].append(bad["tests"][0])
        else:
            bad["tests"][0]["log"][1][corruption] += 1
        validation.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            audit.end_to_end(validation, raw)
