"""Conservatively budget a Colab window using observed rates and session times.

This is an offline estimate. It never requests a runtime, starts a job, or
disconnects a session. Supply a fresh screen balance to account for delayed
adjustments. The billable duration includes time between training cells.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.compute_usage import balance_updates, rows, when


def estimate(allocations, released, now, balance, cap, reserve, rate=None, updates=()):
    if not allocations or not math.isfinite(cap) or not 0 <= reserve < cap:
        raise ValueError("Check the budget and session history")
    if not math.isfinite(balance) or balance < 0:
        raise ValueError("Invalid displayed balance")
    ends = {s["start_utc"]: s for s in released}
    if len(ends) != len(released):
        raise ValueError("Duplicate runtime release")
    previous = {}
    latest = None
    connected = 0.0
    ongoing = {}
    opening = float(allocations[0]["opening_display"])
    changes = [delta for stamp, delta in updates if now >= stamp >= when(allocations[0]["start_utc"])]
    opening += sum(changes)
    for a in allocations:
        notebook = a.get("notebook") or "main"
        start = when(a["start_utc"])
        hourly = float(a["estimated_units_h"])
        close = ends.pop(a["start_utc"], None)
        if not math.isfinite(hourly) or hourly <= 0:
            raise ValueError("Invalid observed rate")
        if latest and start <= latest:
            raise ValueError("Check allocation order and duplicate timestamps")
        latest = start
        if notebook in ongoing or (notebook in previous and start < previous[notebook]):
            raise ValueError("Overlapping sessions for one notebook")
        if close is None:
            ongoing[notebook] = hourly
            stop = now
        else:
            if (close.get("notebook") or "main") != notebook:
                raise ValueError("Incorrect notebook release")
            stop = when(close["release_utc"])
        if start > stop or stop > now:
            raise ValueError("Inconsistent runtime times")
        cost = (stop - start).total_seconds() * hourly / 3600
        if close:
            if abs(hourly - float(close["estimated_units_h"])) > 0.001:
                raise ValueError("Rate mismatch")
            cost = max(cost, float(close["estimated_units"]))
        connected += cost
        previous[notebook] = stop
    if ends:
        raise ValueError("Release without corresponding allocation")
    active = bool(ongoing)
    combined = sum(ongoing.values())
    if rate is not None and active and abs(rate - combined) > 0.001:
        raise ValueError("Confirm the live rate before making an estimate")
    if rate is None:
        rate = combined if active else hourly
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid requested rate")
    debit = max(connected, opening - balance)
    left = max(0.0, min(balance, cap - debit))
    duration = max(0, math.floor(3600 * (left - reserve) / rate))
    return {
        "active": active,
        "live_rates": ongoing,
        "through": now.isoformat(timespec="seconds"),
        "time_estimate": round(connected, 4),
        "balance_change": round(opening - balance, 4),
        "balance_adjustment": round(sum(changes), 4),
        "remaining_before_reserve": round(left, 4),
        "reserve": reserve,
        "rate": rate,
        "whole_minutes": duration // 60,
        "release_by": (now + timedelta(seconds=duration)).isoformat(timespec="seconds") if active else None,
    }


def recorded(root, cap, reserve):
    """Reconcile different notebook jobs against a single allocation timeline."""
    allocations = rows(root / "colab_allocations.csv")
    released = rows(root / "colab_usage.csv")
    marks = []
    for filename, timestamp, balance in (
        ("colab_availability.csv", "utc", "available_units"),
        ("colab_usage.csv", "release_utc", "last_display_before_release"),
        ("colab_observations.csv", "observed_utc", "available_display"),
        ("colab_budget_observations.csv", "observed_utc", "available_units"),
    ):
        path = root / filename
        if path.is_file():
            marks.extend((when(r[timestamp]), float(r[balance])) for r in rows(path) if r[balance])
    if not marks:
        raise ValueError("No recorded account observations")
    at, display = max(marks, key=lambda point: (point[0], -point[1]))
    total = estimate(allocations, released, at, display, cap, reserve, updates=balance_updates(root))
    recent = root / "colab_availability.csv"
    unresolved = recent.exists() and any(
        when(item["utc"]) == at and item.get("observed_state") == "disconnected_unreconciled"
        for item in rows(recent)
    )
    positive = [(stamp, units) for stamp, units in marks if units > 0]
    # A panel reporting no subscription cannot be treated as evidence of a debit.
    # Leave paid work at zero until a numeric balance can be reconciled.
    return {
        "through": total["through"],
        "cap": cap,
        "reserve": reserve,
        "released_sessions": len(released),
        "active_at_observation": total["active"],
        "connected_time_units": total["time_estimate"],
        "display_change": None if unresolved else total["balance_change"],
        "balance_adjustment": total["balance_adjustment"],
        "unreconciled_display": unresolved,
        "latest_available": display,
        "last_positive_display": max(positive)[1] if positive else None,
        "remaining_before_reserve": total["remaining_before_reserve"],
        "available_after_reserve": round(max(0, total["remaining_before_reserve"] - reserve), 4),
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--balance", type=float)
    source.add_argument("--recorded", action="store_true")
    parser.add_argument("--cap", required=True, type=float)
    parser.add_argument("--reserve", required=True, type=float)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--root", type=Path, default=Path("output/verification"))
    args = parser.parse_args()
    if args.recorded:
        print(json.dumps(recorded(args.root, args.cap, args.reserve), indent=2))
        raise SystemExit(0)
    usage = estimate(
        rows(args.root / "colab_allocations.csv"),
        rows(args.root / "colab_usage.csv"),
        datetime.now(timezone.utc),
        args.balance,
        args.cap,
        args.reserve,
        args.rate,
        balance_updates(args.root),
    )
    print(json.dumps(usage, indent=2))
