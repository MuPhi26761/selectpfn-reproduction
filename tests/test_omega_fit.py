import base64
import hashlib
import io
import json
import math
import zipfile

import nbformat
import pytest

from scripts import build_omega as builder
from scripts import omega_fit as fit


def test_bounded_manual_form_has_no_idle_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "form"
    file = builder.build(dest)
    book = nbformat.read(file, as_version=4)
    code = book.cells[1].source
    assert code == builder.cell()[1]
    assert not book.cells[1].outputs and "omega_blocks = 0 " in code
    exec(compile(code, "omega.py", "exec"), {})
    assert "Aucun entraînement" in capsys.readouterr().out
    assert sorted(tmp_path.iterdir()) == [dest]
    sha, data = builder.payload()
    assert sha in code and data in code
    payload = base64.b64decode(data, validate=True)
    assert hashlib.sha256(payload).hexdigest() == sha and len(payload) < 128 * 1024
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert all(n.endswith(".py") for n in archive.namelist())
        assert (
            archive.read("scripts/colab_segment.py")
            == (builder.SOURCE / "scripts/colab_segment.py").read_bytes()
        )
        for key in ["train", "model", "prior", "data", "transfer", "plan", "power"]:
            assert (
                archive.read("selectpfn/" + key + ".py")
                == (builder.SOURCE / ("selectpfn/" + key + ".py")).read_bytes()
            )


def test_billing_margin_and_fixed_physical_configuration(tmp_path):
    assert fit.minutes(0, 0, 2.73, 40) == 60
    assert fit.minutes(0, 3600, 2.73, 5.46) == 30
    assert fit.minutes(0, 7200, 2.73, 5.46) == 0
    for args in [
        (0, 0, 2.73, 41),
        (0, 0, 3.0, 12),
        (0, 0, 2.73, 0),
        (0, math.nan, 2.73, 3),
        (20, 10, 2.73, 4),
    ]:
        with pytest.raises(ValueError):
            fit.minutes(*args)
    for profile in fit.PROFILES:
        cmd = fit.command(tmp_path, profile, "omega-30-0", 60)
        assert [
            cmd[cmd.index(x) + 1]
            for x in ["--profile", "--workers", "--log-every", "--micro-cells", "--checkpoint-cells"]
        ] == [profile, "5", "50", "380000", "388000"]
    for arguments in [("budget", "omega-30-0", 60), ("paper", "main-0", 20), ("paper", "omega-30-1", 61)]:
        with pytest.raises(ValueError):
            fit.command(tmp_path, *arguments)


@pytest.mark.parametrize(
    "start,sha,blocks,rate,cap",
    [
        (1, "", 1, 2.73, 3),
        (0, "a" * 64, 1, 2.73, 3),
        (40000, "", 1, 2.73, 3),
        (0, "", 0, 2.73, 3),
        (0, "", 15, 2.73, 3),
        (0, "", 2, 3.0, 4),
        (0, "", 2, 2.73, 1),
    ],
)
def test_bad_manual_request_never_starts_or_mutates(tmp_path, start, sha, blocks, rate, cap):
    with pytest.raises(ValueError):
        fit.run(
            tmp_path,
            tmp_path,
            "paper",
            "omega-30-0",
            start,
            sha,
            blocks,
            rate,
            cap,
            lambda p: pytest.fail(str(p)),
        )
    assert not list(tmp_path.iterdir())


def make_logs(pairs):
    return {
        f: b"".join(
            (
                json.dumps(
                    dict(step=k, updates=n, checkpoint_cells=388000, wait_s=0, compute_s=1, peak_gb=12)
                )
                + "\n"
            ).encode()
            for k, n in pairs
        )
        for f in fit.LOGS
    }


def test_validate_past_and_new_windows():
    first = [(1, 1), (50, 49), (67, 17)]
    previous = make_logs(first)
    assert fit.inspect_logs({}, previous, 1, 67) == 3
    more = [(68, 1), (100, 32), (143, 43)]
    after = make_logs(first + more)
    assert fit.inspect_logs(previous, after, 68, 143) == 3
    with pytest.raises(ValueError):
        fit.inspect_logs(previous, make_logs(first + more[:-1] + [(143, 42)]), 68, 143)
    with pytest.raises(ValueError):
        fit.inspect_logs(previous, make_logs(first + more[1:]), 68, 143)
    with pytest.raises(ValueError):
        fit.inspect_logs(previous, make_logs([(1, 2), *first[1:], *more]), 68, 143)
    with pytest.raises(ValueError):
        fit.inspect_logs(previous, {k: v[:-1] for k, v in after.items()}, 68, 143)


def test_comparison_never_mixes_models_or_restarts():
    begin = dict(
        name="omega-30-0",
        config={"omega": 0.30},
        profile="paper",
        history=[dict(first_step=1)],
        archive_sha256="a" * 64,
        checkpoint_sha256="b" * 64,
        last=dict(step=11, tasks=70, cells=1200, seconds=5),
    )
    end = dict(
        begin,
        history=begin["history"] + [dict(first_step=12)],
        last=dict(step=13, tasks=80, cells=2000, seconds=7),
    )
    a = [(1, 1), (11, 10)]
    old = (begin, make_logs(a))
    logs = make_logs(a + [(12, 1), (13, 1)])
    assert fit.compare(old)["updates"] == 11
    assert fit.compare((end, logs), old)["updates"] == 2
    with pytest.raises(ValueError):
        fit.compare((dict(end, profile="compact"), logs), old)
    with pytest.raises(ValueError):
        fit.compare((dict(end, history=[dict(first_step=1), dict(first_step=13)]), logs), old)


def test_compact_sequence_has_one_predeclared_order():
    assert fit.lineup("compact", "omega-00-0", 9) == (
        "omega-00-0",
        "omega-30-0",
        "omega-12-0",
        "omega-03-0",
        "omega-01-0",
        "omega-30-1",
        "omega-12-1",
        "omega-03-1",
        "omega-01-1",
    )
    assert set(fit.ORDER) == set(fit.NAMES)
    assert fit.lineup("paper", "omega-01-1", 1) == ("omega-01-1",)
    for profile, model, number in [
        ("paper", "omega-00-0", 2),
        ("compact", "omega-00-0", 0),
        ("compact", "omega-00-0", True),
        ("compact", "omega-12-0", 8),
        ("compact", "other", 1),
    ]:
        with pytest.raises(ValueError):
            fit.lineup(profile, model, number)


@pytest.mark.parametrize("reason", ["incomplete", "pause", "done"])
def test_series_shares_meter_and_never_continues_an_incomplete_fit(tmp_path, monkeypatch, reason):
    calls = []
    sha = "1" * 64

    def trial(root, home, profile, name, start, checksum, blocks, rate, allowance, send):
        assert root == home == tmp_path
        assert profile == "compact" and (blocks, rate, allowance) == (3, 2.73, 33.25)
        calls.append((name, start, checksum))
        folder = home / "SelectPFN-omega-runs" / fit.validate_run(profile, name)
        folder.mkdir(parents=True)
        if len(calls) == 2:
            if reason == "pause":
                (folder / "PAUSE").touch()
            if reason == "incomplete":
                return 39990
        send(name)
        return 40000

    monkeypatch.setattr(fit, "run", trial)
    args = (tmp_path, tmp_path, "compact", "omega-00-0", 3, 23100, sha, 3, 2.73, 33.25)
    finished = fit.run_series(*args)
    length = {"incomplete": 1, "pause": 2, "done": 3}[reason]
    assert finished == fit.ORDER[:length]
    assert calls == [("omega-00-0", 23100, sha), ("omega-30-0", 0, "")] + (
        [("omega-12-0", 0, "")] if reason == "done" else []
    )
    with pytest.raises(FileExistsError):
        fit.run_series(*args)


def test_global_pause_blocks_new_series(tmp_path):
    work = tmp_path / "SelectPFN-omega-runs"
    work.mkdir()
    (work / "PAUSE").touch()
    assert fit.run_series(tmp_path, tmp_path, "compact", "omega-00-0", 9, 0, "", 3, 2.73, 33) == ()
    assert list(work.iterdir()) == [work / "PAUSE"]
