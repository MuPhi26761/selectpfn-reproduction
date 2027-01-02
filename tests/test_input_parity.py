"""Small, deterministic tests for host-to-host synthetic input comparisons."""

import hashlib
import json

import numpy as np
import pytest

from scripts.input_parity import COMPONENTS, batch_digest, combine, expect, measure


def test_batch_digest_includes_component_order_dimensions_and_step():
    fields = {"features": np.arange(12, dtype=np.float32).reshape(2, 3, 2)}
    for i, key in enumerate(COMPONENTS[1:]):
        fields[key] = np.full((2, 2), i, dtype=np.float32)
    h = hashlib.sha256(json.dumps([1, (3, 2, 2, 2)]).encode())
    for v in fields.values():
        h.update(v.tobytes())
    assert batch_digest(1, 2, dict(reversed(list(fields.items())))) == h.hexdigest()
    assert batch_digest(1, 1, fields) != h.hexdigest()
    assert batch_digest(2, 2, fields) != h.hexdigest()
    fields["uniform_1"][0, 1] += 1
    assert batch_digest(1, 2, fields) != h.hexdigest()


def test_differences_distinguish_signed_zero_roundoff_and_changed_labels():
    a = np.zeros((3, 2), dtype=np.float32)
    b = a.copy()
    b[0, 1] = -0.0
    b[1, 0] = 1e-8
    b[1, 1] = 1e-5
    r = measure(a, b)
    assert r["bits_differ"] == 3 and r["values_differ"] == 2 and r["tasks_affected"] == 2
    assert r["above_1e_6"] == 1 and not r["above_1e_4"]
    assert np.isclose(r["max_abs"], 1e-5)
    assert measure(a.astype(bool), b.astype(bool))["max_abs"] == 1
    assert measure(np.array([False, True]), np.array([False, True]))["tasks_affected"] == 0
    p = combine([{"parts": {k: r for k in COMPONENTS}}] * 2)
    assert p["features"]["size"] == 12
    assert p["uniform_2"]["rms"] == pytest.approx(np.sqrt(np.mean(b**2)))


def test_reject_incompatible_inputs():
    a = np.zeros((2, 2), np.float32)
    for b in (a.reshape(-1), a.astype(float), a + np.nan):
        with pytest.raises(ValueError):
            measure(a, b)
    with pytest.raises(ValueError):
        expect("unknown", "registered")


def test_summary_retains_count_of_exact_batches_and_rejects_substitution():
    from scripts.a100_benchmark import PHASE2, PHASE3, STRESS
    from scripts.a100_report import input_note, report_input_note

    unit = measure(np.zeros((1, 2), dtype=bool), np.zeros((1, 2), dtype=bool))
    rows = [
        dict(step=i + 1, tasks=1, identical=True, parts={k: unit for k in COMPONENTS})
        for i in PHASE2 + PHASE3 + STRESS
    ]
    evidence = dict(benchmark_sha256="fixed", paired_input_hashes=len(rows), local_byte_matches=len(rows))
    data = dict(benchmark_sha256="fixed", tasks=len(rows), batches_detail=rows, summary=combine(rows))
    note = input_note(data, evidence)
    assert "40 tâches" in note and "coïncident pour les 80 variables" in note
    report = report_input_note(data, evidence)
    assert "40 simulated tasks" in report and "agree for all 80 variables" in report
    rows[-1]["step"] += 320
    with pytest.raises(ValueError, match="another schedule"):
        input_note(data, evidence)
    rows[-1]["step"] -= 320
    data["summary"]["labels"]["values_differ"] = 1
    with pytest.raises(ValueError, match="differs"):
        input_note(data, evidence)
