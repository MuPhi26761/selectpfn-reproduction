"""Independent arithmetic, recovery, numerical equivalence and optimizer transport."""

import zipfile

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from scripts.toy_uncertainty import solve_likelihood
from selectpfn.baselines import rbf_distances
from selectpfn.bench import parts
from selectpfn.neural_controls import forward, grad, initialize
from selectpfn.numerics import C_VAR, SIN_K2, moment_block, weighted_t50
from selectpfn.plan import PROFILES
from selectpfn.prior import Prior, task_at
from selectpfn.train import config, train
from selectpfn.transfer import digest, pack, restore


def test_probability_moments():
    values = [moment_block(i, 16384) for i in range(32)]
    for k, target in dict(
        sin_gap=SIN_K2,
        toy_gap=SIN_K2,
        threshold_gap=0.25,
        signal_variance=C_VAR,
        cov_sq_x3_sq_y=2 / 5**1.5,
        cov_sq_x4_sq_y=2 / 5**1.5,
        cov_x3_y=0.0,
        cov_x4_y=0.0,
        cov_x5_y=0.0,
    ).items():
        v = [r[k] for r in values]
        assert abs(np.mean(v) - target) < 5.0 * np.std(v, ddof=1) / np.sqrt(len(v))


def test_rbf_blas():
    x = np.random.default_rng(99).normal(size=(41, 500))
    z = rbf_distances(x)
    np.testing.assert_allclose(z, -0.5 * cdist(x, x, "sqeuclidean"), rtol=1.0e-12, atol=1e-12)
    assert np.all(z <= 0) and np.all(z.diagonal() == 0)


@pytest.mark.parametrize("kind", ["relu", "tanh"])
def test_dense_network_gradients(kind):
    r = np.random.default_rng(123)
    x = r.normal(size=(11, 4))
    y = r.normal(size=len(x))
    params = initialize(r, 4, (3, 6, 2))
    g = grad(x, y, params, kind)

    def loss():
        return 0.5 * np.mean((forward(x, params, kind)[-1][:, 0] - y) ** 2)

    for arr, expected in zip(params, g):
        for j in np.ndindex(arr.shape):
            prev = arr[j]
            arr[j] = prev + 1.0e-6
            up = loss()
            arr[j] = prev - 1.0e-6
            down = loss()
            arr[j] = prev
            np.testing.assert_allclose((up - down) / 2.0e-6, expected[j], atol=1.0e-8, rtol=1.0e-6)


def test_threshold_solver():
    r = np.random.default_rng(944)
    x = np.geomspace(0.1, 400, 21)
    prob = x / (x + 30.0)
    count = r.binomial(30, prob, (51, len(x)))
    actual = solve_likelihood(count, 30, x)
    expected = [weighted_t50(x, row / 30)[0] for row in count]
    np.testing.assert_allclose(expected, actual, atol=1.0e-9, rtol=1.0e-10)


def test_transfer(tmp_path):
    from selectpfn.transfer import validate

    cfg = config("main-0", **PROFILES["check"])
    src = tmp_path / "original"
    train(cfg, src, device="cpu", stop_after=5)
    latest = src / "latest.pt"
    raw = bytearray(latest.read_bytes())
    with zipfile.ZipFile(latest) as z:
        block = max(z.infolist(), key=lambda item: item.file_size)
        i = raw.find(z.read(block))
        assert i > 0
    raw[i + block.file_size // 2] ^= 1
    with pytest.raises(ValueError, match="CRC"):
        validate(raw, "check", "main-0")
    file = tmp_path / "resume.zip"
    meta = pack(src, file, "check", "main-0")
    assert meta["step"] == 5
    with pytest.raises(ValueError, match="SHA-256"):
        restore(file, tmp_path / "copy", "check", "main-0", "0" * 64)
    with pytest.raises(ValueError, match="profile"):
        restore(file, tmp_path / "copy", "compact", "main-0")
    duplicate = restore(file, tmp_path / "copy", "check", "main-0", digest(file.read_bytes()))
    assert duplicate == restore(file, tmp_path / "copy", "check", "main-0")
    train(cfg, duplicate, device="cpu")
    with pytest.raises(FileExistsError):
        restore(file, tmp_path / "copy", "check", "main-0")
    train(cfg, src, device="cpu")
    for p in (src, duplicate):
        assert (p / "model-12.pt").is_file()

    def state(p):
        return torch.load(p / "latest.pt", map_location="cpu", weights_only=True)

    s1, s2 = state(src), state(duplicate)
    for k, v in s1["model"].items():
        assert torch.equal(v, s2["model"][k])
    pack(src, file, "check", "main-0")
    final = restore(file, tmp_path / "complete", "check", "main-0")
    assert state(final)["step"] == 12
    with zipfile.ZipFile(file, "a") as archive:
        archive.writestr("../unexpected", b"123")
    with pytest.raises(ValueError, match="Unexpected"):
        restore(file, tmp_path / "extra", "check", "main-0")
    assert not (tmp_path / "unexpected").exists()


def test_detect_frozen_partner():
    rep = 3612
    for base in range(100):
        t = task_at(rep, base=base, study="label-audit", audit=True)
        if t.family != "gp":
            break
    fixed = task_at(rep, base=base, study="label-audit", audit=True, prior=Prior(relabel=True))
    assert t.info["intervention_max"] < 1.0e-8
    assert np.array_equal(t.y, fixed.y)
    assert np.flatnonzero(t.mask & ~fixed.mask).tolist() == t.info["leftover_columns"]


def test_pause_only_selected_method(tmp_path):
    from selectpfn.bench import run

    d = tmp_path / "main"
    d.mkdir()
    (d / "lassonet.PAUSE").touch()
    with pytest.raises(SystemExit) as exc:
        run("main", "lassonet", root=tmp_path, limit=1)
    assert exc.value.code == 75
    assert not (d / "lassonet.jsonl").exists()
    run("main", "dc", root=tmp_path, limit=1)
    assert len(list(parts(d / "dc.jsonl"))) == 1


def test_short_schedule_and_gp_restart(tmp_path):
    from selectpfn.evaluate import source_info
    from selectpfn.inference import Predictor
    from selectpfn.plan import configs, profile_options
    from selectpfn.train import milestones, phase

    short = configs("short")
    paper = configs("paper")
    assert len(short) == len(paper) == 17
    assert sum(c["steps"] for c in short) == 52000
    for a, b in zip(short, paper):
        assert a["steps"] * 20 == b["steps"] and a["model"] == b["model"]
    cfg = config("gp", **profile_options("short", "gp"))
    assert milestones(cfg) == [1250, 5000] and phase(cfg, 1250) == (0, 3750)
    assert milestones(config("gp")) == [25000, 100000]
    tiny = config("gp", steps=16, cells=600, max_tasks=1, layers=1, heads=2, width=16)
    train(tiny, tmp_path, device="cpu", save_every=20, log_every=4, stop_after=4)
    state = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert int(state["optimizer"]["state"][0]["step"]) == 4
    train(tiny, tmp_path, device="cpu", save_every=20, log_every=4)
    state = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert int(state["optimizer"]["state"][0]["step"]) == 12
    for step, expected in [(4, "gp-25k"), (16, "gp-100k")]:
        seen, metadata = source_info(Predictor(tmp_path / f"model-{step}.pt", device="cpu"))
        assert seen == expected and not metadata["full_schedule"] and metadata["step"] == step


def test_metal_pacing_is_opt_in(monkeypatch):
    from selectpfn.power import Duty, next_duty

    monkeypatch.delenv("SELECTPFN_PACE", raising=False)
    assert Duty().finish_step() is False
    assert next_duty(0.5, None, None) == 1.0
    assert next_duty(0.5, (80, 5000, -8.0), -3) == 1.0
    assert next_duty(0.9, (23, 1400, -10.0), -11) < 0.9
    assert next_duty(0.7, (23, 1400, 12.0), 12) > 0.7
    assert next_duty(0.8, (20, 1200, -9.0), -5) <= 0.25
    assert next_duty(0.1, (20, 1200, -9.0), -50) >= 0.1


def test_share_only_baselines(tmp_path):
    from selectpfn.aggregate import Ledger
    from selectpfn.bench import run

    controls, models = tmp_path / "controls", tmp_path / "models"
    run("support", "ols", root=controls, limit=1)
    # A model result in the controls directory must never join another schedule.
    (controls / "support" / "main-0.jsonl").write_text('{"key":"0","method":"main-0"}\n')
    ledger = Ledger(models, controls_root=controls)
    assert ledger.get("support", "main-0") == []
    assert len(ledger.get("support", "ols")) == 1
    assert ledger.status["support", "ols"]["source"] == "controls"
    run("support", "ols", root=models, limit=1)
    with pytest.raises(ValueError, match="Two sources"):
        Ledger(models, controls_root=controls)
