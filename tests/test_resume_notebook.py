"""Exercise the Colab controls offline without importing google.colab."""

import math

import nbformat
import pytest

from scripts.resume_notebook import render


def book(gpu="L4", limit=30, step=51039):
    meta = dict(
        step=51039, target=gpu, selected=dict(variant="cache", workers=5, prefetch=2), checkpoint="a" * 64
    )
    last = dict(step=step, tasks=7516359, cells=17864511375)
    raw = render(f"SelectPFN-{gpu}-reprise-51039.zip", "b" * 64, meta, last, limit)
    return nbformat.reads(raw.decode(), as_version=4)


@pytest.mark.parametrize("gpu", ["L4", "T4", "A100", "G4"])
def test_offline_and_idle_defaults(gpu):
    result = book(gpu)
    nbformat.validate(result)
    assert result.metadata.colab.gpuType == gpu
    assert len(result.cells) == 2
    assert result == book(gpu)
    assert "51 040" in result.cells[0].source
    assert "48 067" not in result.cells[0].source
    prefix = "a100" if gpu == "A100" else "gpu"
    env = {}
    exec(result.cells[1].source, env)
    assert env[prefix + "_mode"] == "idle"
    assert env[prefix + "_step"] == 51039
    assert not result.cells[1].outputs
    assert all(env[prefix + "_" + k] == 0 for k in ("minutes", "rate", "allowance"))


@pytest.mark.parametrize("limit", [0, 77, -3, math.inf, math.nan])
def test_invalid_limit(limit):
    with pytest.raises(ValueError):
        book(limit=limit)


def test_different_checkpoint():
    with pytest.raises(ValueError):
        book(step=48067)


@pytest.mark.parametrize(
    "mode,minutes,step,budget",
    [
        ("train", 61, 51039, 30),
        ("train", 0, 51039, 30),
        ("train", 3.5, 51039, 30),
        ("train", 30, 48067, 30),
        ("train", 30, 51039, 31),
        ("train", 30, 51039, 0),
        ("export", 1, 51039, 30),
        ("restore", 0, 51400, 30),
        ("bench", 0, 51039, 30),
    ],
)
def test_guard_blocks_before_colab(mode, minutes, step, budget):
    form = book().cells[1].source
    form = (
        form.replace('"idle" #@param', f'"{mode}" #@param')
        .replace("gpu_allowance = 0.0", f"gpu_allowance = {budget}")
        .replace("gpu_minutes = 0", f"gpu_minutes = {minutes}")
        .replace("gpu_step = 51039", f"gpu_step = {step}")
    )
    with pytest.raises(ValueError):
        exec(form, {})
