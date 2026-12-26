from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from threading import Barrier

import pytest

from selectpfn.data import fetch_file


def test_parallel_fresh_downloads_are_atomic(tmp_path, monkeypatch):
    meet = Barrier(4, timeout=10)
    payload = bytes(range(256)) * 1024

    def open_together(url, timeout):
        meet.wait()
        return BytesIO(payload)

    monkeypatch.setattr("urllib.request.urlopen", open_together)
    target = tmp_path / "shared" / "case.parquet"
    args = ("https://example.invalid/data", target, sha256(payload).hexdigest())
    with ThreadPoolExecutor(4) as executor:
        futures = [executor.submit(fetch_file, *args) for _ in range(4)]
        assert all(f.result().read_bytes() == payload for f in futures)
    assert list(target.parent.iterdir()) == [target]
    assert fetch_file(*args) == target


def test_mismatched_download_never_published(tmp_path, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: BytesIO(b"incomplete"))
    with pytest.raises(ValueError, match="Bad checksum"):
        fetch_file("https://example.invalid/data", tmp_path / "asset.ckpt", sha256(b"complete").hexdigest())
    assert not list(tmp_path.iterdir())
