"""Reconcile sampled Colab counters, verified CUDA logs and connected runtime usage.

A displayed unit balance can lag a busy GPU. The connected-time estimate
includes setup and the intervals between segments. It is not a bill.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

from scripts.cloud_metrics import dump


def rows(p):
    with p.open(newline="") as src:
        return list(csv.DictReader(src))


def when(s):
    v = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if v.tzinfo is None:
        raise ValueError(f"Unzoned timestamp {s}")
    return v


def reconcile(sessions, observations, logs):
    total = 0.0
    prev = {}
    for s in sorted(sessions, key=lambda r: when(r["start_utc"])):
        notebook = s.get("notebook") or "main"
        a, b = when(s["start_utc"]), when(s["release_utc"])
        rate = float(s["estimated_units_h"])
        if a >= b or rate <= 0 or (notebook in prev and a < prev[notebook]):
            raise ValueError("Check timestamps and overlapping sessions on one notebook")
        expected = (b - a).total_seconds() / 3600 * rate
        if abs(expected - float(s["estimated_units"])) > 0.011:
            raise ValueError("Inconsistent runtime cost estimate")
        total += expected
        prev[notebook] = b
    trajectories = {}
    for x in logs:
        track = trajectories.setdefault((x["profile"], x["run"]), {})
        step = int(x["step"])
        if step in track:
            raise ValueError("Duplicate training checkpoint")
        track[step] = int(x["tasks"])
    events = []
    seen = None
    for o in observations:
        t = when(o["observed_utc"])
        if seen and seen >= t:
            raise ValueError("Observation order")
        seen = t
        key = (o.get("profile", "paper"), o["run"])
        track = trajectories.get(key, {})
        step = int(o["step"])
        saved = track.get(step)
        state = "pending"
        if saved is not None:
            state = "same" if saved == int(o["tasks"]) else "different"
        elif track and max(track) > step:
            state = "not_logged"
        recovered = any(
            s.get("status", "").startswith("runtime_ended_between_checks")
            and (s.get("notebook") or "main") == (o.get("notebook") or "main")
            and when(s["start_utc"]) <= t <= when(s["release_utc"])
            and step > int(s["last_step"])
            for s in sessions
        )
        events.append(dict(**o, logged_tasks=saved, check=state, lost_before_export=recovered))
    report = dict(
        released_sessions=len(sessions),
        estimated_units_for_released_sessions=round(total, 4),
        observed_training_counters=len(events),
        confirmed=sum(e["check"] == "same" for e in events),
        pending=sum(e["check"] == "pending" for e in events),
        different=sum(e["check"] == "different" for e in events),
        not_logged=sum(e["check"] == "not_logged" for e in events),
        counters_before_interruption=sum(e["lost_before_export"] for e in events),
        counters_reconstructed_after_interruption=sum(
            e["lost_before_export"] and e["check"] == "same" for e in events
        ),
        multiple_sessions_observed=any(int(e["active_sessions"]) > 1 for e in events),
    )
    return report, events


def balance_updates(root):
    """Handle confirmed changes of displayed balance between disconnected sessions.

    These are differences of two readings, never estimates of purchase amounts.
    Only explicit, time-stamped changes are used. A zero reading from an
    unavailable subscription does not establish a new numeric baseline.
    """
    path = root / "colab_availability.csv"
    last = None
    updates = []
    if path.exists():
        for row in sorted(rows(path), key=lambda r: when(r["utc"])):
            if not row["available_units"] or row.get("observed_state") == "disconnected_unreconciled":
                continue
            now = float(row["available_units"])
            if not math.isfinite(now) or now < 0:
                raise ValueError("Bad balance reading")
            if row.get("observed_state") == "disconnected_new_balance":
                if row.get("active_sessions") != "0" or not last or now <= 0:
                    raise ValueError("A fresh balance requires disconnected, positive readings")
                updates.append((when(row["utc"]), now - last))
            last = now
    return updates


def usage_at_checks(sessions, events, allocations, updates=()):
    """Cost through observed times, including the wait between segments.

    An allocation start can precede the first positive connection indicator
    when the runtime was assigned between checks. Preserve that margin.
    """
    history = []
    closed = {s["start_utc"]: when(s["release_utc"]) for s in sessions}
    starts = [when(a["start_utc"]) for a in allocations]
    if not starts or starts != sorted(set(starts)):
        raise ValueError("Invalid runtime allocation order")
    if not set(closed).issubset({a["start_utc"] for a in allocations}):
        raise ValueError("Missing released session in allocation history")
    if len(closed) != len(sessions):
        raise ValueError("Duplicate allocation closure")
    by_start = {s["start_utc"]: s for s in sessions}
    prior = {}
    for k, a in enumerate(allocations):
        stop = closed.get(a["start_utc"])
        book = a.get("notebook") or "main"
        if book in prior and (prior[book] is None or prior[book] > starts[k]):
            raise ValueError("Review overlapping allocations on the same notebook")
        prior[book] = stop
        if stop:
            release = by_start[a["start_utc"]]
            if (
                (release.get("notebook") or "main") != book
                or abs(float(release["estimated_units_h"]) - float(a["estimated_units_h"])) > 0.001
                or stop <= starts[k]
            ):
                raise ValueError("Allocation and release do not correspond")
        if float(a["estimated_units_h"]) <= 0:
            raise ValueError("Invalid allocation rate")
    opening = float(allocations[0]["opening_display"])
    for o in events:
        t = when(o["observed_utc"])
        spent = 0.0
        rates = {}
        for i, a in enumerate(allocations):
            start = starts[i]
            if t < start:
                continue
            stop = closed.get(a["start_utc"], t)
            rate = float(a["estimated_units_h"])
            spent += (min(t, stop) - start).total_seconds() * rate / 3600
            if a["start_utc"] not in closed or t < stop:
                rates[a.get("notebook") or "main"] = rate
        if len(rates) != int(o["active_sessions"]) or (o.get("notebook") or "main") not in rates:
            raise ValueError("Observation does not describe the identified sessions")
        if abs(sum(rates.values()) - float(o["rate_display"])) > 0.001:
            raise ValueError("Displayed total differs from observed runtime rates")
        observed = (
            opening + sum(delta for stamp, delta in updates if stamp <= t) - float(o["available_display"])
        )
        history.append(
            dict(
                observed_utc=o["observed_utc"],
                active_run=o["run"],
                step=o["step"],
                connected_time_units=round(spent, 4),
                display_decrease=round(observed, 4),
                estimate_minus_display=round(spent - observed, 4),
            )
        )
    return history


def main():
    loc = Path("output/verification")
    released = rows(loc / "colab_usage.csv")
    data, events = reconcile(released, rows(loc / "colab_observations.csv"), rows(loc / "cuda_log.csv"))
    alloc = loc / "colab_allocations.csv"
    if alloc.exists() and events:
        estimates = usage_at_checks(released, events, rows(alloc), balance_updates(loc))
        dump(loc / "colab_estimates.csv", estimates)
        data["last_time_estimate"] = estimates[-1]
    dump(loc / "colab_counters.csv", events)
    (loc / "colab_counters.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)
    if data["different"]:
        raise ValueError("Review observed and exported task counts")


if __name__ == "__main__":
    main()
