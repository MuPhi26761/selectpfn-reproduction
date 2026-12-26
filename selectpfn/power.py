"""Conserve battery on laptops during unattended local experiments."""

import platform
import re
import subprocess
import time
from pathlib import Path

_last = -1e9
_low = False


def low_battery():
    global _last, _low
    if platform.system() != "Darwin":
        return False
    if time.monotonic() - _last < 55:
        return _low
    _last = time.monotonic()
    try:
        text = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True, timeout=4)
        match = re.search(r"(\d+)%;", text)
        _low = bool(
            match and ("'Battery Power'" in text or "discharging" in text) and int(match.group(1)) <= 19
        )
    except (OSError, subprocess.SubprocessError):
        pass
    if _low:
        print("Low battery, saving work before pausing.", flush=True)
    return _low


def paused(path):
    return (Path(path) / "PAUSE").exists() or low_battery()


def battery_sample():
    """Only keep the charging and capacity counters used by the local trainer."""
    if platform.system() != "Darwin":
        return None
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "AppleSmartBattery", "-l"], text=True, timeout=4
        )
        d = {
            k: int(v)
            for k, v in re.findall(
                r'"(CurrentCapacity|AppleRawCurrentCapacity|BatteryPower)"\s*=\s*(\d+)', raw
            )
        }
        mw = d.get("BatteryPower", 0)
        if mw > 2**63:
            mw -= 2**64
        return d["CurrentCapacity"], d["AppleRawCurrentCapacity"], mw / 1000.0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def next_duty(previous, sample, delta):
    """Adjust compute duty without altering the optimizer, tasks or random streams."""
    if not sample:
        return 1.0
    pct, _, watts = sample
    if pct >= 30:
        return 1.0
    if previous is None:
        return 0.5 if pct <= 22 else 0.75 if pct < 25 else 1.0
    # Average energy movement over the interval takes precedence over a single
    # bursty reading. At the lower reserve, aim for a net charge.
    if delta is not None and delta < -4:
        rate = previous - (0.2 if delta < -12 else 0.12)
    elif delta is not None and delta > 5:
        rate = previous + (0.16 if delta > 15 else 0.07)
    elif pct <= 22 and watts < -4:
        rate = previous - 0.08
    elif pct >= 25 and watts > 0:
        rate = previous + 0.04
    else:
        rate = previous
    if pct <= 20:
        rate = min(rate, 0.25)
    return max(0.10, min(1.0, rate))


def should_save(sample, delta):
    """Distinguish a brief AC load spike from actual low-battery drain."""
    if sample is None:
        return False
    percent, _, watts = sample
    if percent > 19:
        return False
    # The independent low_battery() check still stops on battery power or
    # reported discharging. On AC, a single meter reading can be negative
    # even with positive charge over the preceding minute.
    return (
        percent <= 6
        or watts < -9
        or (delta is not None and delta < -6)
        or (watts < -4 and (delta is None or delta < 0))
    )


class Duty:
    """Optional local-only pacing, checked between complete model updates."""

    def __init__(self):
        import os

        self.enabled = platform.system() == "Darwin" and os.getenv("SELECTPFN_PACE") == "1"
        self.last = time.monotonic()
        self.checked = -1e9
        self.sample = None
        self.rate = None
        self.balance = 0.0

    def finish_step(self):
        if not self.enabled:
            return False
        now = time.monotonic()
        if now - self.checked >= 65:
            new = battery_sample()
            delta = None if new is None or self.sample is None else new[1] - self.sample[1]
            self.rate = next_duty(self.rate, new, delta)
            self.sample = new
            self.checked = now
            if new is not None:
                print(
                    f"Battery {new[0]}%, {new[2]:+.1f} W, training duty {100 * self.rate:.0f}%", flush=True
                )
                if should_save(new, delta):
                    return True
        self.balance += min(now - self.last, 6.0) * (1.0 / self.rate - 1.0)
        if self.balance >= 0.10:
            idle = min(2.0, self.balance)
            time.sleep(idle)
            self.balance -= idle
        self.last = time.monotonic()
        return False
