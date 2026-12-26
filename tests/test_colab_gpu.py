"""Hardware and replay safeguards. No throughput is inferred on CPU."""

import json
import math
import zipfile

import pytest

from scripts import a100_benchmark as bench
from scripts import a100_session as session
from scripts import build_gpu
from scripts.build_a100 import BASE, CHECK, KIT, digest


def test_supported_devices_and_memories():
    device = dict(name="NVIDIA L4", capability=[8, 9], memory_gb=24.1)
    bench.require_gpu("L4", device)
    for diff in [dict(capability=[7, 5]), dict(name="Tesla T4"), dict(memory_gb=14), dict(name="A100")]:
        with pytest.raises(RuntimeError):
            bench.require_gpu("L4", {**device, **diff})
    with pytest.raises(RuntimeError):
        bench.require_gpu("A100", device)
    assert bench.activation_limits("cache", (254000, 510000)) == (388000, 510000)
    assert bench.activation_limits("cache+no_slice", (254000, 361000)) == (361000, 361000)
    assert bench.activation_limits("auto", (254000, 510000)) == (254000, 510000)
    assert bench.micro_limit("cache") == bench.micro_limit("auto") == 380000


@pytest.mark.parametrize(("rate", "cap"), [(2.72, 50), (math.nan, 4), (2.73, 77), (2.73, 0), (math.inf, 5)])
def test_invalid_allowance_precedes_allocation(tmp_path, rate, cap):
    with pytest.raises(ValueError, match="limit"):
        session.execute(tmp_path, "bench", 0, 48067, None, rate, cap, "L4")
    assert not any(tmp_path.iterdir())


def test_reproducible_gpu_kit(tmp_path):
    sha = build_gpu.build(tmp_path)
    path = tmp_path / build_gpu.FILENAME
    with zipfile.ZipFile(BASE / "output/colab/a100" / KIT) as original, zipfile.ZipFile(path) as new:
        assert set(original.namelist()) == set(new.namelist())
        assert {n for n in new.namelist() if new.read(n) != original.read(n)} <= {
            "a100_run.py",
            "a100_session.py",
            "a100_benchmark.py",
        }
        assert digest(new.read("segment.zip")) == CHECK
    cell = (tmp_path / "gpu_cell.py").read_text()
    env = {}
    exec(cell, env)
    assert env["gpu_mode"] == "idle" and env["gpu_allowance"] == env["gpu_minutes"] == 0
    assert sha in cell and env["gpu_step"] == 48067
    doc = json.loads((tmp_path / "SelectPFN_GPU.ipynb").read_text())
    assert "".join(doc["cells"][1]["source"]).strip() == cell.strip()
    assert doc["metadata"]["colab"]["gpuType"] == "G4"


@pytest.mark.parametrize(
    "gpu,name,cc,mem,rate",
    [
        ("T4", "Tesla T4", [7, 5], 15.8, 1.32),
        ("L4", "NVIDIA L4", [8, 9], 24.1, 2.73),
        ("G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition", [12, 0], 96, 4.0),
        ("A100", "NVIDIA A100-SXM4-40GB", [8, 0], 40.6, 9.59),
    ],
)
def test_device_guards(gpu, name, cc, mem, rate):
    info = dict(name=name, capability=cc, memory_gb=mem)
    assert bench.accelerator(name) == gpu
    bench.require_gpu(gpu, info)
    session.check_rate(gpu, rate, 40)
    with pytest.raises(ValueError):
        session.check_rate(gpu, 0, 40)
    with pytest.raises(RuntimeError):
        bench.require_gpu(gpu, dict(info, capability=[5, 0]))
    assert bench.micro_limit("auto", gpu) == (147000 if gpu == "T4" else 380000)
    assert bench.micro_limit("wide+no_slice", gpu) == (225000 if gpu == "T4" else 520000)
    assert bench.activation_limits("cache", (168500, 340000), gpu)[0] == (226000 if gpu == "T4" else 340000)


def test_unavailable_device_and_bad_reference():
    from scripts.a100_run import choose_flow

    with pytest.raises(RuntimeError):
        bench.accelerator("Other 4")
    with pytest.raises(ValueError, match="Control"):
        choose_flow([dict(variant="auto", workers=5, steady_s=50, **{"pass": False})] * 2)


@pytest.mark.parametrize("model,rate", [("L4", 2.73), ("G4", 6.0), ("T4", 1.32)])
def test_recovery_bundle_on_selected_hardware(tmp_path, model, rate):
    from scripts import a100_recovery as restore

    code = restore.launcher("SelectPFN-" + model + "-reprise-52000.zip", "c" * 64, 52000, model)
    env = {}
    exec(code, env)
    assert env["gpu_mode"] == "idle" and env["gpu_step"] == 52000
    assert env["gpu_minutes"] == env["gpu_rate"] == env["gpu_allowance"] == 0
    assert "a100_recovery.py" in code
    names = restore.filenames(model)
    assert names == (f"SelectPFN-{model}-paired-48067.json", f"SelectPFN-{model}-validation-48067.json")
    restore.limits(rate, 20, model)
    with pytest.raises(ValueError):
        restore.limits(0.1, 20, model)
    (tmp_path / "recovery.json").write_text(json.dumps(dict(target=model, step=52000)))
    with pytest.raises(ValueError):
        restore.dispatch(tmp_path, "restore", 4, 52000, None, rate, 20)
    with pytest.raises(ValueError):
        restore.dispatch(tmp_path, "restore", 0, 51000, None, rate, 20)
    (tmp_path / "a100_session.py").write_text("def execute(*args): args[4](args[-1])")
    observed = []
    restore.dispatch(tmp_path, "status", 0, 52000, observed.append, rate, 20)
    assert observed == [model]


def test_immutable_replay_matches_committed_cell_and_digest(tmp_path):
    base = BASE / "output/colab/gpu"
    sha = build_gpu.build(tmp_path)
    assert sha == (base / (build_gpu.FILENAME + ".sha256")).read_text().split()[0]
    for f in ("gpu_cell.py", "SelectPFN_GPU.ipynb"):
        assert (tmp_path / f).read_bytes() == (base / f).read_bytes()
