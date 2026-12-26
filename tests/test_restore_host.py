"""The active Colab model and its companion studies should survive a VM replacement."""

from zipfile import ZipFile

import pytest

from scripts.restore_host import digest, restore
from selectpfn.plan import profile_options
from selectpfn.train import config, train


def test_resume_training_host(tmp_path):
    src = tmp_path / "source"
    cfg = config("main-0", **profile_options("short", "main-0"))
    train(cfg, src, device="cpu", stop_after=1)
    archive = tmp_path / "download.zip"
    data = b'{"method":"lasso","key":"A/0"}\n'
    key = "short/checkpoints/main-0"
    with ZipFile(archive, "w") as z:
        for f in ("config.json", "training.jsonl", "latest.pt"):
            z.write(src / f, key + "/" + f)
        z.writestr(key + "/performance.jsonl", b'{"step":1}\n')
        z.writestr("short/results/low/lasso.jsonl", data)
        z.writestr("cloud-controls/results/known/lasso.jsonl", data)
    work = tmp_path / "new"
    with pytest.raises(ValueError, match="checksum"):
        restore(archive, work, "a" * 64, "short")
    assert not work.exists()
    for _ in range(2):
        output = restore(archive, work, digest(archive), "short")
        assert output["step"] == 1
        assert output["controls"] == {"low/lasso.jsonl": 1, "known/lasso.jsonl": 1}
        assert digest(work / key / "latest.pt") == digest(src / "latest.pt")
        assert (work / key / "performance.jsonl").read_bytes() == b'{"step":1}\n'
        assert (work / "cloud-controls/results/known/lasso.jsonl").read_bytes() == data
    more = work / "cloud-controls/results/low/lasso.jsonl"
    more.write_bytes(data + b'{"method":"lasso","key":"A/1"}\n')
    with pytest.raises(FileExistsError):
        restore(archive, work, digest(archive), "short")
    assert more.read_bytes().count(b"\n") == 2

    with ZipFile(archive, "a") as z:
        z.writestr("short/results/low/lasso.py", b"")
    with pytest.raises(ValueError, match="Unknown control"):
        restore(archive, tmp_path / "empty", digest(archive), "short")
    assert not list((tmp_path / "empty").iterdir())
