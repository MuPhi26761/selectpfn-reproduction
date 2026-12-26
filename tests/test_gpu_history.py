"""The production comparison can only use windows covered by verified exports."""

import pytest

from scripts.gpu_history import compare, phase, section


def raw_rows():
    def log(k):
        return dict(step=k, tasks=3 * k, cells=350000 * k, seconds=k / 2)

    def seg(a, b, gpu):
        return dict(
            start=a,
            step=b,
            updates=b + 1 - a,
            precision="bf16",
            device=gpu,
            segment_seconds=(b + 1 - a) / 2,
            cumulative_tasks=3 * b,
            cumulative_cells=350000 * b,
        )

    return [seg(1, 30000, "NVIDIA A100-SXM4-40GB"), seg(30001, 60000, "NVIDIA L4")], [
        log(k) for k in (1, 26600, 26700, 30000, 53300, 53400, 60000)
    ]


def test_exact_phase_limits_and_separate_crossings():
    assert [phase(k) for k in (1, 26667, 26668, 53334, 53335, 80000)] == [1, 1, 2, 2, 3, 3]
    rows = compare(*raw_rows(), 60000)
    assert sum(r["updates"] for r in rows if not r["phase"]) == 200
    assert sum(r["updates"] for r in rows) == 60000
    assert sum(r["seconds"] for r in rows) == 30000
    current = next(r for r in rows if r["phase"] == 2 and r["device"] == "NVIDIA L4")
    assert current["updates"] == 23300
    assert current["steps_per_hour"] == 7200
    assert current["continuous_units_per_1000"] == pytest.approx(2.73 / 7.2)
    markup = section(rows)
    assert "200 étapes" in markup and "NVIDIA L4" in markup
    assert "<td>None" not in markup


@pytest.mark.parametrize("bad", ["segment", "log", "clock", "cost", "truncated", "endpoint", "tasks"])
def test_incomplete_or_mismatched_observations_rejected(bad):
    src, log = raw_rows()
    end = 60000
    prices = None
    if bad == "segment":
        src[1]["start"] += 1
    if bad == "log":
        log[2]["step"] = 30001
    if bad == "clock":
        log[1]["seconds"] = float("inf")
    if bad == "cost":
        prices = {"A100": 9.59}
    if bad == "truncated":
        log.pop()
    if bad == "endpoint":
        end = 59000
    if bad == "tasks":
        src[-1]["cumulative_tasks"] -= 5
    with pytest.raises(ValueError):
        compare(src, log, end, prices)
