"""The small-batch continuation cannot be counted as either primary schedule."""

import pytest

from scripts.main_continuation import NAME, PREFIX, SPLIT, counts, initial, specification
from selectpfn.plan import profile_options
from selectpfn.prior import batch_spec
from selectpfn.train import config, schedule


def test_main_batch_change_preserves_curriculum_and_rate():
    scheduled = config(NAME)
    cfg = specification()
    assert cfg != config(NAME, **profile_options("compact", NAME))
    assert cfg != config(NAME, **profile_options("budget", NAME))
    prefix = cfg.pop("full_batch_prefix")
    assert prefix["target_cells"] == scheduled["cells"] == 350000
    assert prefix["step"] == SPLIT
    assert cfg == dict(scheduled, cells=16000)
    for k in (SPLIT, 53333, 53334, 79999):
        before = batch_spec(k, scheduled)
        after = batch_spec(k, cfg)
        assert before[:3] == after[:3]
        assert 1 <= after[3] <= before[3]
        assert schedule(cfg, k) == schedule(scheduled, k)


def test_mixed_stream_counters_start_at_real_export():
    assert counts(SPLIT) == PREFIX
    assert counts(48200) == {"step": 48200, "tasks": 7174956, "cells": 16827017805}
    for k in (-1, SPLIT - 1, 80001):
        with pytest.raises(ValueError):
            counts(k)


def test_reject_different_recovery_kit(tmp_path):
    fake = tmp_path / "recovery.zip"
    fake.write_bytes(b"other snapshot")
    with pytest.raises(ValueError, match="48,067"):
        initial(fake)


def test_reject_unexpected_continuation_archive_members(tmp_path):
    import zipfile

    from scripts.continuation_bundle import REQUIRED, restore
    from scripts.main_continuation import digest

    archive = tmp_path / "bad.zip"
    out = tmp_path / "out"
    with zipfile.ZipFile(archive, "w") as z:
        for n in sorted(REQUIRED):
            z.writestr(n, "")
        z.writestr("../unsafe.py", "")
    with pytest.raises(ValueError, match="archive layout"):
        restore(archive, digest(archive.read_bytes()), out)
    assert not out.exists()
    with pytest.raises(ValueError, match="digest"):
        restore(archive, "0" * 64, out)
    out.mkdir()
    with pytest.raises(FileExistsError):
        restore(archive, digest(archive.read_bytes()), out)
