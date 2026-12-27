"""Local GP snapshots must preserve optimizer state and the verified segment chain."""

import io
import json
import zipfile
from pathlib import Path

import pytest

from scripts import local_gp_snapshot as gp
from scripts.gp_colab_bridge import build, digest


def test_final_snapshot_includes_optimizer(monkeypatch, tmp_path):
    files = {
        "model-100000.pt": b"weights",
        "model-25000.pt": b"earlier",
        "training.jsonl": b"log",
        "config.json": b"config",
    }
    monkeypatch.setattr(gp, "capture", lambda work, profile, model: dict(files))
    dest = tmp_path / gp.REL
    dest.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        gp.make_archive(tmp_path)
    (dest / "latest.pt").write_bytes(b"moments")
    data = gp.make_archive(tmp_path)
    assert gp.make_archive(tmp_path) == data
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert {p: z.read(p) for p in z.namelist()} == {
            gp.REL + k: v for k, v in {**files, "latest.pt": b"moments"}.items()
        }


@pytest.fixture()
def snapshot(monkeypatch):
    calls = []

    def verify(segments, *, kit, local_segments, evaluation=None):
        assert kit == gp.GPU_KIT and not segments
        archive, sha = local_segments[-1]
        assert digest(archive.read_bytes()) == sha
        calls.append((local_segments, evaluation))
        return {"last": {"step": 25000}, "segments": [{"archive": sha}]}

    monkeypatch.setattr(gp, "verify", verify)
    monkeypatch.setattr(gp, "make_archive", lambda work: b"zip")
    return calls


def test_archive_is_saved_before_evaluation(snapshot, tmp_path):
    past = [(Path("first.zip"), "a" * 64)]
    dest = tmp_path / "out"
    evaluation = tmp_path / "eval"
    path, report = gp.save(tmp_path, dest, iter(past), required_step=25000, evaluation=evaluation)
    assert path.read_bytes() == b"zip"
    assert json.loads(path.with_suffix(".json").read_bytes()) == report
    assert path.with_suffix(".zip.sha256").read_text() == f"{digest(b'zip')}  {path.name}\n"
    assert len(snapshot) == 2
    assert snapshot[0][0][:-1] == past and snapshot[0][1] is None
    assert snapshot[1] == ([*past, (path, digest(b"zip"))], evaluation)
    assert gp.save(tmp_path, dest, past) == (path, report)
    path.write_bytes(b"conflict")
    with pytest.raises(FileExistsError):
        gp.save(tmp_path, dest, past, evaluation=evaluation)
    assert snapshot[-1][1] is None
    assert path.read_bytes() == b"conflict"


def test_only_milestones_can_be_installed(snapshot, tmp_path, monkeypatch):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="requested"):
        gp.save(tmp_path, out, required_step=100000)
    monkeypatch.setattr(gp, "verify", lambda *args, **kwargs: {"last": {"step": 5000}})
    with pytest.raises(ValueError, match="Only install"):
        gp.save(tmp_path, out, evaluation=tmp_path / "eval")
    assert not out.exists()


ORIGINAL = Path("output/checkpoints/compact-local/SelectPFN-compact-gp-4800.zip")
SHA = "01712fb62301d3e2ae8407e3190bce4cb4fe268f2ff417131c5d6199b4fa7c64"


@pytest.mark.skipif(not (gp.GPU_KIT.exists() and ORIGINAL.exists()), reason="Local GP run required")
def test_actual_local_export_can_move_to_colab(tmp_path):
    assert digest(ORIGINAL.read_bytes()) == SHA
    proof = gp.verify([], kit=gp.GPU_KIT, local_segments=[(ORIGINAL, SHA)], destination=tmp_path)
    assert proof["segments"][0]["first_step"] == 4739
    assert proof["segments"][0]["device"] == "mlx"
    out, repeated = gp.save(tmp_path / "compact-gp-4800/run", tmp_path, required_step=4800)
    assert proof == repeated
    assert digest(out.read_bytes()) == SHA
    with pytest.raises(ValueError):
        gp.verify([], kit=gp.GPU_KIT, local_segments=[(out, "0" * 64)])
    with pytest.raises(ValueError, match="increasing"):
        gp.verify([], kit=gp.GPU_KIT, local_segments=[(out, SHA), (out, SHA)])
    kit = build(out, SHA, tmp_path / "colab")
    with zipfile.ZipFile(kit) as archive:
        assert digest(archive.read("base.zip")) == SHA
        assert json.loads(archive.read("lineage.json"))["step"] == 4800
    assert kit.with_suffix(".ipynb").is_file()
