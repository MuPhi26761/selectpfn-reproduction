"""Fixed, nested evaluation panels. The case keys are independent of the scores."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Values are repetitions per design cell, or numbered tasks for the three
# unstratified studies. A knockoff repetition contributes BOTH constructions.
PLAN = {
    # study                   settings   core   balanced   paper
    "main": (144, 1, 5, 50),
    "low": (48, 1, 5, 50),
    "support": (324, 1, 5, 30),
    "sweep": (30, 5, 20, 100),
    "known": (56, 1, 5, 25),
    "response": (7, 2, 10, 50),
    "prediction": (144, 1, 1, 50),
    "support_predict": (324, 1, 1, 30),
    "calibration": (1, 200, 1000, 10000),
    "gp": (1, 100, 500, 2000),
    "sign": (1, 20, 20, 20),
    "knockoff": (48, 5, 20, 200),
}
PANELS = ("core", "balanced", "paper")


def repetitions(study, panel):
    return PLAN[study][1 + PANELS.index(panel)]


def record_count(study, panel):
    return PLAN[study][0] * repetitions(study, panel)


def control_panel(study, method, panel):
    """The assignment is made by method before looking at its output."""
    if study == "numerics":
        task = {"gp": "gp", "gpard": "gp", "dart": "gp", "meta": "calibration"}.get(method)
        return task, panel
    if method in ("tab_perm", "tab_shap") and panel != "paper":
        return study, "core"
    return study, panel


@dataclass(frozen=True)
class Allowance:
    """Session planning using a user-visible rate. No implicit Colab billing API."""

    cap: float
    used: float
    balance: float
    rate: float
    reserve: float = 8.0
    transfer_minutes: float = 6.0

    def __post_init__(self):
        values = (self.cap, self.used, self.balance, self.rate, self.reserve, self.transfer_minutes)
        if not all(math.isfinite(x) and x >= 0 for x in values) or not self.rate or not self.cap:
            raise ValueError(
                "The allocation and hourly rate must be positive, all entries finite and nonnegative."
            )

    @property
    def available(self):
        return max(0.0, min(self.balance, self.cap - self.used) - self.reserve)

    def minutes(self, requested, elapsed_seconds=0.0):
        if (
            not math.isfinite(requested)
            or requested < 1
            or not math.isfinite(elapsed_seconds)
            or elapsed_seconds < 0
        ):
            raise ValueError("Check the requested duration and elapsed time")
        remaining = self.available * 60 / self.rate - self.transfer_minutes - elapsed_seconds / 60
        return max(0, math.floor(min(requested, remaining)))

    def estimate(self, minutes):
        if not math.isfinite(minutes) or minutes < 0:
            raise ValueError("Use a nonnegative duration")
        return self.rate * minutes / 60
