"""No GPU, GPU clocks or experimental updates are involved in the transfer tests."""

import math

import pytest

from scripts.gp_colab_bridge import budget, cell, keep


def test_the_gp_cell_cannot_run_by_default():
    text = cell("demo.zip", "1" * 64, 4738)
    env = {}
    exec(text, env)
    assert env["gp_mode"] == "idle"
    assert env["gp_step"] == 4738 and env["gp_minutes"] == 0 and env["gp_allowance"] == 0


def test_both_transfer_and_billing_time_count():
    assert budget(54, 10, 10, 0) == 3600
    assert budget(10, 10, 10, 2400) == 1200
    for attempt in [
        (54, 10, 10, 1),
        (56, 10, 20, 0),
        (10, 10, 40, 0),
        (1, 9.58, 5, 0),
        (1, 9.59, 1, -1),
        (5, 10, math.nan, 0),
        (20, math.inf, 22, 0),
        (2, 10, 8, math.inf),
        (1.1, 10, 5, 0),
    ]:
        with pytest.raises(ValueError):
            budget(*attempt)


def test_keep_the_original_checkpoint(tmp_path):
    file = tmp_path / "checkpoints/gp/latest.pt"
    keep(file, b"saved")
    keep(file, b"saved")
    with pytest.raises(FileExistsError):
        keep(file, b"other")
    assert file.read_bytes() == b"saved"


@pytest.mark.parametrize(
    "name,gpu,rate",
    [
        ("Tesla T4", "T4", 1.32),
        ("NVIDIA L4", "L4", 2.73),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "G4", 4.0),
    ],
)
def test_compact_rates_and_allocation(name, gpu, rate):
    from scripts.gp_colab_bridge import gpu_family

    assert gpu_family(name) == gpu
    assert budget(54, rate, rate, 0, gpu) == pytest.approx(3600)
    with pytest.raises(ValueError):
        budget(54, rate, rate, 10, gpu)
    with pytest.raises(ValueError):
        budget(30, 0, rate, 0, gpu)
    with pytest.raises(ValueError):
        gpu_family("unknown")
