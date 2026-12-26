"""Test the separate validation stream without using experiment weights."""

import json

import pytest

from scripts.budget_cloud import pairs, throughput


def test_device_prediction_pairs():
    row = dict(key="a", fingerprint="f", data_seed="23", draws=64, test_fingerprint="held", active=[1])
    other = dict(row, key="b")
    matches = list(pairs("prediction", [row, other], [other, row]))
    assert sorted((a["key"], b["key"]) for a, b in matches) == [("a", "a"), ("b", "b")]
    for change in (
        dict(active=[]),
        dict(key="x"),
        dict(fingerprint="g"),
        dict(draws=32),
        dict(test_fingerprint=None),
        dict(test_fingerprint="other"),
    ):
        with pytest.raises(ValueError):
            list(pairs("prediction", [row], [dict(row, **change)]))
    with pytest.raises(ValueError):
        list(pairs("prediction", [row, row], [row, row]))


def test_calibration_numbered_tasks():
    row = dict(key="0", n=30, p=10, dep=0.2, snr=1, family="main", active=[1, 4])
    assert list(pairs("calibration", [row], [row])) == [(row, row)]
    assert len(list(pairs("calibration", [row], [dict(row, snr=1 + 2**-52)]))) == 1
    for wrong in (0, 1.01, 1 + 1e-10):
        with pytest.raises(ValueError):
            list(pairs("calibration", [row], [dict(row, snr=wrong)]))
    with pytest.raises(ValueError):
        list(pairs("calibration", [row], [dict(row, active=[2, 4])]))


def test_window_counters(tmp_path):
    f = tmp_path / "training.jsonl"

    def line(step, n, t):
        return json.dumps(dict(step=step, cells=step * 100, tasks=n, seconds=t)) + "\n"

    f.write_text(line(1000, 8000, 100) + line(2000, 15000, 240) + line(4000, 21000, 630))
    result = throughput(f)
    assert len(result) == 3 and result[-1]["first"] == 2001
    assert result[-1]["seconds"] == 390 and result[-1]["tasks"] == 6000
    assert sum(a["seconds"] for a in result) == 630
    f.write_text(line(1000, 8000, 100) + line(2000, 8000, 110))
    with pytest.raises(ValueError):
        throughput(f)


def test_same_session_reused_for_validation(tmp_path):
    from scripts.runtime_budget import recorded

    (tmp_path / "colab_allocations.csv").write_text(
        "notebook,start_utc,opening_display,estimated_units_h\nmain,2026-12-24T13:00:00Z,200,1.32\n"
    )
    (tmp_path / "colab_usage.csv").write_text("start_utc,release_utc,last_display_before_release\n")
    (tmp_path / "colab_observations.csv").write_text(
        "observed_utc,available_display\n2026-12-24T14:00:00Z,199\n"
    )
    (tmp_path / "colab_budget_observations.csv").write_text(
        "observed_utc,available_units\n2026-12-24T15:00:00Z,198\n"
    )
    result = recorded(tmp_path, 150, 8)
    assert result["active_at_observation"] and result["released_sessions"] == 0
    assert result["connected_time_units"] == 2.64 and result["display_change"] == 2
    assert result["available_after_reserve"] == 139.36
    with (tmp_path / "colab_budget_observations.csv").open("a") as f:
        print("2026-12-24T15:01:00Z,197", file=f)
    assert recorded(tmp_path, 150, 8)["available_after_reserve"] == 139.0


def test_missing_subscription_is_not_a_debit(tmp_path):
    from scripts.runtime_budget import recorded

    (tmp_path / "colab_allocations.csv").write_text(
        "notebook,start_utc,opening_display,estimated_units_h\nmain,2026-12-24T13:00:00Z,200,1.32\n"
    )
    (tmp_path / "colab_usage.csv").write_text(
        "start_utc,release_utc,last_display_before_release,estimated_units_h,estimated_units\n"
        "2026-12-24T13:00:00Z,2026-12-24T14:00:00Z,198.7,1.32,1.32\n"
    )
    log = tmp_path / "colab_availability.csv"
    log.write_text(
        "utc,observed_state,available_units\n"
        "2026-12-24T15:00:00Z,disconnected,198.68\n"
        "2026-12-24T15:15:00Z,disconnected_unreconciled,0\n"
    )
    offline = recorded(tmp_path, 150, 8)
    assert offline["unreconciled_display"] and offline["display_change"] is None
    assert offline["last_positive_display"] == 198.68 and offline["connected_time_units"] == 1.32
    assert offline["available_after_reserve"] == offline["remaining_before_reserve"] == 0
    assert offline["released_sessions"] == 1 and not offline["active_at_observation"]
    with log.open("a") as f:
        print("2026-12-24T15:30:00Z,disconnected,198.5", file=f)
    restored = recorded(tmp_path, 150, 8)
    assert not restored["unreconciled_display"] and restored["display_change"] == 1.5
    assert restored["last_positive_display"] == 198.5 and restored["available_after_reserve"] == 140.5


def test_balance_change_does_not_reset_project_limit(tmp_path):
    from scripts.compute_usage import balance_updates
    from scripts.runtime_budget import recorded

    (tmp_path / "colab_allocations.csv").write_text(
        "notebook,start_utc,opening_display,estimated_units_h\nmain,2026-12-24T13:00:00Z,200,10\n"
    )
    (tmp_path / "colab_usage.csv").write_text(
        "start_utc,release_utc,last_display_before_release,estimated_units_h,estimated_units\n"
        "2026-12-24T13:00:00Z,2026-12-24T15:00:00Z,180,10,20\n"
    )
    readings = tmp_path / "colab_availability.csv"
    readings.write_text(
        "utc,observed_state,available_units,active_sessions\n"
        "2026-12-24T15:01:00Z,disconnected,180,0\n"
        "2026-12-24T15:15:00Z,disconnected_unreconciled,0,0\n"
        "2026-12-24T15:30:00Z,disconnected_new_balance,680,0\n"
        "2026-12-24T15:45:00Z,disconnected,679,0\n"
    )
    result = recorded(tmp_path, 150, 8)
    assert result["connected_time_units"] == 20
    assert result["balance_adjustment"] == 500 and result["display_change"] == 21
    assert result["available_after_reserve"] == 121
    readings.write_text(readings.read_text().replace("680,0", "680,1"))
    with pytest.raises(ValueError):
        balance_updates(tmp_path)
