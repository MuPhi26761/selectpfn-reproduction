"""Offline checks using synthetic session times. Never access a live service."""

from scripts.compute_usage import when, usage_at_checks, reconcile
from scripts.runtime_budget import estimate


def sample(hour, name, rate):
    return dict(
        start_utc=f"2026-12-01T{hour:02}:00:00Z", notebook=name, estimated_units_h=rate, opening_display=200
    )


def run():
    left = sample(9, "main", 2)
    right = sample(10, "studies", 8)
    both = [left, right]
    point = when("2026-12-01T11:00:00Z")
    combined = estimate(both, [], point, 190, 150, 8)
    assert combined["time_estimate"] == 12 and combined["rate"] == 10
    assert combined["whole_minutes"] == 780
    observed = dict(
        observed_utc=point.isoformat(),
        run="gp",
        step=1,
        active_sessions=2,
        rate_display=10,
        notebook="studies",
        available_display=190,
    )
    assert usage_at_checks([], [observed], both)[0]["connected_time_units"] == 12
    after = when("2026-12-01T12:00:00Z")
    closed = [dict(**right, release_utc="2026-12-01T11:30:00Z", estimated_units=12)]
    later = estimate(both, closed, after, 180, 150, 8)
    assert later["time_estimate"] == 18 and later["balance_change"] == 20
    assert later["remaining_before_reserve"] == 130 and later["rate"] == 2
    assert estimate(both, closed, after, 57, 150, 8)["whole_minutes"] == 0
    event2 = dict(
        observed,
        observed_utc=after.isoformat(),
        run="main-0",
        notebook="main",
        active_sessions=1,
        rate_display=2,
        available_display=180,
    )
    assert usage_at_checks(closed, [observed, event2], both)[1]["connected_time_units"] == 18
    released = closed + [dict(**left, release_utc="2026-12-01T13:00:00Z", estimated_units=8)]
    assert reconcile(released, [], [])[0]["estimated_units_for_released_sessions"] == 20
    assert not estimate(both, released, when("2026-12-01T14:00:00Z"), 180, 150, 8)["active"]
    invalid = [left, dict(right, notebook="main")]
    for fail in (
        lambda: estimate(invalid, [], point, 190, 150, 8),
        lambda: estimate(both, [], point, 190, 150, 8, rate=2),
        lambda: estimate(both, [dict(closed[0], notebook="main")], after, 190, 150, 8),
        lambda: usage_at_checks([], [dict(observed, active_sessions=1)], both),
        lambda: usage_at_checks([], [dict(observed, rate_display=2)], both),
        lambda: usage_at_checks([], [observed], invalid),
        lambda: usage_at_checks(closed, [dict(event2, notebook="studies")], both),
    ):
        try:
            fail()
        except ValueError:
            continue
        raise AssertionError("Unsafe accounting input accepted")
    print("Validated concurrent rates, display lag, reserve, releases and invalid inputs.")


if __name__ == "__main__":
    run()
