"""Cross-host checks must reject unexplained discrepancies, including on held-out rows."""

import hashlib

import numpy as np
import pytest

from selectpfn.comparability import collect_witnesses, decode, equivalent, evidence_list
from selectpfn.data import dataset
from selectpfn.statistics import paired


def test_replay_one_decimal_boundary():
    key = "simulation/A/300/20/0.5/1/24"
    x = dict(key=key, fingerprint="244215f7adbe9cbf5c04e6da")
    y = dict(key=key, fingerprint="f43fea5a2ba39f582e1c4198")
    with pytest.raises(ValueError):
        list(paired([x], [y]))
    with collect_witnesses(True) as proofs:
        assert list(paired([x], [y])) == [(x, y)]
        assert list(paired([y], [x])) == [(y, x)]
        (proof,) = evidence_list(proofs)
        assert proof["entries"] == 6305 and proof["split"] == "train"
        assert proof["changes"][0]["position"] == [92]
        assert proof["changes"][0]["field"] == "y"
        with pytest.raises(ValueError):
            list(paired([x], [dict(y, fingerprint="0" * 24)]))
    with pytest.raises(ValueError):
        list(paired([x], [y]))


def test_changed_column_rejected():
    key = "simulation/B/100/20/0/1/0"
    d = dataset(decode(key))
    h = hashlib.sha256(key.encode())
    for item in (d.X, d.y, d.active[::-1]):
        h.update(np.round(item, 10).astype("<f8").tobytes())
    assert not equivalent(key, h.hexdigest()[:24], d.fingerprint(), {})
    assert not equivalent(key, None, None, {})
    with pytest.raises(ValueError, match="Test rows differ"), collect_witnesses(True):
        a = dict(key=key, fingerprint=d.fingerprint(), test_fingerprint=d.test_fingerprint())
        list(paired([a], [dict(a, test_fingerprint="e" * 24)]))


def test_excluded_inputs_are_counted_separately():
    from scripts.compare_hosts import audit_excluded

    d = dict(
        case="simulation/A/300/20/0.5/1/24",
        issue="fingerprint",
        local="244215f7adbe9cbf5c04e6da",
        colab="f43fea5a2ba39f582e1c4198",
    )
    a = audit_excluded([d, dict(d), dict(d, colab="0" * 24), dict(d, issue="design_or_seed")])
    assert (a["excluded"], a["explained"], len(a["distinct"])) == (4, 2, 1)
    assert len(a["unresolved"]) == 2
