"""The optional Colab training loop is tested without requesting any runtime."""

import json
import runpy
import shutil
import time
import zipfile
from pathlib import Path

import pytest

from scripts import l4_fit as fit

FOLDER = Path("output/colab/a100/recovery")
SOURCE = Path("output/colab/main-0-paper-48067.zip")
METER = dict(rate=2.73, allowance=30, start=1200.0)


def test_full_session_time_charged():
    end = METER["start"] + 30 * 3600 / 2.73
    for mins, expected in [(0, 0), (15, 0), (15.99, 0), (25.5, 10), (75.5, 60), (600, 60)]:
        assert fit.next_minutes(METER, end - mins * 60, 2.73, 30) == expected


@pytest.mark.parametrize(
    "delta,rate,units",
    [(-1, 2.73, 30), (float("nan"), 2.73, 30), (0, 1.32, 30), (0, 2.73, 31), (0, 2.73, 10)],
)
def test_rejects_changed_session(delta, rate, units):
    with pytest.raises(ValueError):
        fit.next_minutes(METER, METER["start"] + delta, rate, units)


@pytest.mark.parametrize("step,n", [(0, 2), (48067, 1), (80000, 2), (51039, 9), (51039, True), (51039, 0)])
def test_bad_start_never_launches(step, n, tmp_path):
    with pytest.raises(ValueError, match="Confirm"):
        fit.run_fit(None, step, "", n, 2.73, 30, None, home=tmp_path)


def test_stale_zip_or_changed_log_rejected(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("latest.pt", "training.jsonl", "performance.jsonl", "config.json"):
            (tmp_path / name).write_text('{"step": 55000}\n')
            z.write(tmp_path / name, fit.FOLDER + name)
    sha = fit.digest(archive)
    fit.live_match(archive, sha, 55000, tmp_path)
    with pytest.raises(ValueError, match="Wrong update"):
        fit.live_match(archive, sha, 55005, tmp_path)
    with pytest.raises(ValueError, match="starting archive"):
        fit.live_match(archive, "0" * 64, 55000, tmp_path)
    (tmp_path / "performance.jsonl").write_bytes(b"other")
    with pytest.raises(ValueError, match="performance.jsonl"):
        fit.live_match(archive, sha, 55000, tmp_path)


@pytest.mark.parametrize("action", ["paused", "final", "transfer_failed", "bad_link", "end", "limit"])
def test_only_verified_progress_can_start_next_block(monkeypatch, tmp_path, action):
    work = tmp_path / "SelectPFN-runs" / fit.FOLDER
    work.mkdir(parents=True)
    meter = {**METER, "start": time.monotonic()}
    (tmp_path / "SelectPFN-L4-start.json").write_text(json.dumps(meter))
    monkeypatch.setattr(fit, "check_kit", lambda home: home)
    monkeypatch.setattr(fit, "live_match", lambda *args: None)
    steps, sent = [], []

    def dispatch(root, mode, minutes, prior, callback, rate, credit):
        assert (mode, minutes, rate, credit) == ("train", 60, 2.73, 30)
        steps.append(prior)
        end = 80000 if action == "final" else prior + 1
        path = tmp_path / f"SelectPFN-paper-main-0-{end}.zip"
        path.write_bytes(str(end).encode())
        callback(str(path))
        if action == "end":
            (work / "PAUSE").touch()

    def check(bundle, root, source, old_sha, path, sha):
        return dict(
            previous=steps[-1],
            previous_sha256="wrong" if action == "bad_link" else old_sha,
            last=int(path.read_text()),
            sha256=sha,
        )

    def send(filename):
        path = Path(filename)
        name, sha = path.stem.rsplit("-", 1)
        receipt = json.loads(path.with_name(name + ".receipt.json").read_text())
        assert receipt["sha256"] == sha == fit.digest(path)
        if action == "transfer_failed":
            raise IOError("no transfer")
        sent.append(filename)

    monkeypatch.setattr(runpy, "run_path", lambda path: {"dispatch": dispatch})
    monkeypatch.setattr(fit, "check_in_process", check)
    if action == "paused":
        (work / "PAUSE").touch()

    def launch():
        return fit.run_fit(None, 52000, "a" * 64, 2, 2.73, 30, send, home=tmp_path)

    if action in ("bad_link", "transfer_failed"):
        with pytest.raises((ValueError, IOError)):
            launch()
        assert len(steps) == 1 and not sent
    else:
        assert launch() == dict(paused=52000, final=80000, end=52001, limit=52002)[action]
        assert len(steps) == len(sent) == dict(paused=0, final=1, end=1, limit=2)[action]


def test_download_name_is_bound_to_contents(tmp_path):
    path = tmp_path / "sample.zip"
    path.write_bytes(b"a")
    sha = fit.digest(path)
    result = fit.export_name(path, sha)
    assert result == fit.export_name(path, sha)
    assert result.name == f"sample-{sha}.zip"
    result.write_bytes(b"bad")
    with pytest.raises(ValueError, match="mismatch"):
        fit.export_name(path, sha)
    with pytest.raises(ValueError, match="changed"):
        fit.export_name(path, "0" * 64)


@pytest.mark.skipif(not (FOLDER / fit.KIT).exists() or not SOURCE.exists(), reason="Local artifacts")
def test_actual_vm_verifier_with_original_l4_export(tmp_path):
    shutil.copyfile(FOLDER / fit.KIT, tmp_path / fit.KIT)
    helper = fit.build(tmp_path)
    assert fit.build(tmp_path) == helper
    exec(helper.with_suffix(".py").read_text(), {})  # inactive cell has no Colab dependency
    with zipfile.ZipFile(helper) as z:
        assert all(name.endswith(".py") for name in z.namelist())
    root = tmp_path / ("a100-" + fit.KIT_SHA[:14])
    with zipfile.ZipFile(tmp_path / fit.KIT) as z:
        z.extractall(root)
    assert fit.check_kit(tmp_path) == root
    snapshot = root / "continuation.zip"
    actual = fit.check_in_process(
        helper, root, SOURCE.resolve(), fit.digest(SOURCE), snapshot, fit.digest(snapshot)
    )
    from scripts.segment_chain import audit

    reference = audit(snapshot, 48067, fit.digest(snapshot))
    assert actual == reference
    # Loading the entry point in the same way as Colab should leave the runtime idle.
    assert callable(runpy.run_path(str(helper))["run_fit"])
    (root / "a100_session.py").write_bytes(b"different")
    with pytest.raises(ValueError, match="recovery file"):
        fit.check_kit(tmp_path)


@pytest.mark.parametrize("failure", ["sha", "short", "duplicate", "unrelated", "pause", "long", "none"])
def test_first_full_hour_needs_complete_verified_export(tmp_path, monkeypatch, failure):
    root, work = tmp_path / "source", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    previous = root / "continuation.zip"
    previous.write_bytes(b"first")
    sha = fit.digest(previous)
    (work / "training.jsonl").write_bytes(b'{"step": 54100}\n')
    path = tmp_path / "SelectPFN-paper-main-0-54100.zip"
    path.write_bytes(b"export")
    current = fit.digest(path)
    proof = dict(previous=51039, previous_sha256=sha, last=54100, sha256=current, seconds=3601.2)
    if failure == "sha":
        sha = "0" * 64
    elif failure == "short":
        proof["seconds"] = 3000
    elif failure == "long":
        proof["seconds"] = 3850
    elif failure == "duplicate":
        path.with_suffix(".receipt.json").write_text("{}")
    elif failure == "unrelated":
        proof["previous"] = 51040
    elif failure == "pause":
        (work / "PAUSE").touch()
    monkeypatch.setattr(fit, "live_match", lambda *args: None)
    monkeypatch.setattr(fit, "check_in_process", lambda *args: proof)
    args = (None, root, work, previous, sha, tmp_path)
    if failure == "none":
        assert fit.first_export(*args) == (54100, current, path)
        assert fit.first_export(*args) == (54100, current, path)
        assert json.loads(path.with_suffix(".receipt.json").read_text()) == proof
    else:
        with pytest.raises(ValueError):
            fit.first_export(*args)
