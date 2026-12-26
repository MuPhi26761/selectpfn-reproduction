"""Inventory the estimates available from an adapted run, separately from precision matches."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from selectpfn.report import write_csv

FILENAME = "adapted_coverage.csv"


def rows(root, name):
    with (root / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def count(prefix, records, field="measured"):
    return {
        f"{prefix}_requested": len(records),
        f"{prefix}_observed": sum(r[field] != "" for r in records),
    }


def by_section(report, reference=Path("reference")):
    """Count a stated lower or upper limit as an outcome. Never impute its interval."""
    entries = rows(report, "comparison.csv")
    for description in json.loads((reference / "tables.json").read_text()):
        i = description["table"]
        group = [r for r in entries if int(r["table"]) == i]
        metrics = [r for r in group if r["kind"] == "performance"]
        main = [r for r in metrics if r["statistic"] == "estimate"]
        extra = [r for r in metrics if r["statistic"] != "estimate"]
        censored = {
            (r["row"], r["metric"])
            for r in main
            if i == 6
            and r["metric"].startswith("t50_")
            and (r["measured"] == "not reached" or r["measured"].startswith("<"))
        }
        yield dict(
            section="table",
            number=i,
            label=description["label"],
            **count("points", main),
            **count("uncertainty", extra),
            **count("counts", [r for r in group if r["kind"] == "count"]),
            thresholds_outside_grid=len(censored),
            unavailable_bounds=sum(
                not r["measured"] and (r["row"], r["metric"]) in censored for r in extra
            ),
        )
    markers = rows(report, "markers.csv")
    for i, title in enumerate(
        (
            "AUPRC by design",
            "Interaction detection",
            "Prior weights",
            "Calibration",
            "Knockoffs",
            "Toy prior",
        ),
        1,
    ):
        group = [r for r in markers if int(r["figure"]) == i]
        limits = [
            dict(measured=r[f"measured_{kind}"])
            for r in group
            for kind in ("lo", "hi")
            if r[f"paper_{kind}"]
        ]
        yield dict(
            section="figure",
            number=i,
            label=title,
            **count("points", group, "measured_y"),
            **count("uncertainty", limits),
            **count("counts", []),
            thresholds_outside_grid=0,
            unavailable_bounds=0,
        )
    yield dict(
        section="text",
        number="",
        label="Additional text and appendix claims",
        **count("points", rows(report, "prose.csv")),
        **count("uncertainty", []),
        **count("counts", []),
        thresholds_outside_grid=0,
        unavailable_bounds=0,
    )


def evaluate(report):
    measured = list(by_section(report))
    tables = [r for r in measured if r["section"] == "table"]
    if len(tables) != 20 or sum(r["points_requested"] for r in tables) != 848:
        raise ValueError("Paper table inventory changed")
    if sum(r["points_requested"] for r in measured if r["section"] == "figure") != 190:
        raise ValueError("Paper marker inventory changed")
    write_csv(report / FILENAME, measured)
    return measured
