"""Verify Colab's displayed batch counts from the dimension stream alone.

Replays do not create training examples, model parameters, or loss values.
In particular, a matching task counter cannot recover a lost optimizer state.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from scripts.compute_usage import rows
from selectpfn.prior import batch_spec


def checkpoints(config, wanted):
    if not wanted or min(wanted) < 1 or max(wanted) > config["steps"]:
        raise ValueError("Counter outside training schedule")
    tasks = cells = 0
    initial = 0
    digest = hashlib.sha256()
    for i in range(max(wanted)):
        t, n, p, batch = batch_spec(i, config)
        columns = p * (2 if config["prior"]["kind"] == "knockoff" else 1)
        tasks += batch
        cells += batch * t * columns
        digest.update(f"{i},{t},{n},{columns},{batch}\n".encode("ascii"))
        if i + 1 in wanted:
            yield dict(
                step=i + 1,
                since_last=i + 1 - initial,
                predicted_tasks=tasks,
                predicted_cells=cells,
                shape_stream_sha256=digest.hexdigest(),
            )
            initial = i + 1


def verify(proof):
    reference = json.loads((proof / "colab-main-0-paper-36662.json").read_text())
    if not reference["schedule_verified"] or reference["last"]["step"] != 36662:
        raise ValueError("Expected the verified 36,662-step export")
    config = reference["config"]
    actual = {}
    for row in rows(proof / "cuda_log.csv"):
        if row["run"] == "main-0" and row["profile"] == "paper":
            actual[int(row["step"])] = (int(row["tasks"]), int(row["cells"]))
    displays = {}
    for r in rows(proof / "colab_observations.csv"):
        if r["run"] == "main-0" and r.get("profile", "paper") == "paper":
            displays.setdefault(int(r["step"]), set()).add(int(r["tasks"]))
    for r in rows(proof / "colab_interruptions.csv"):
        if r["last_saved"] == "36662" and r["last_displayed_step"]:
            displays.setdefault(int(r["last_displayed_step"]), set()).add(int(r["last_displayed_tasks"]))
    wanted = set(displays) | {36662, config["steps"], max(actual)}
    for k in (1, 2):
        wanted.add(math.ceil(k * config["steps"] / 3))
    audit = []
    for z in checkpoints(config, wanted):
        step = z["step"]
        if step in displays and displays[step] != {z["predicted_tasks"]}:
            raise ValueError(f"Displayed task count mismatch at {step}")
        if step in actual and actual[step] != (z["predicted_tasks"], z["predicted_cells"]):
            raise ValueError(f"Training log mismatch at {step}")
        audit.append(
            dict(
                **z,
                observed_tasks=next(iter(displays.get(step, set())), None),
                logged_tasks=actual[step][0] if step in actual else None,
                logged_cells=actual[step][1] if step in actual else None,
                evidence="log and display"
                if step in displays and step in actual
                else "display only"
                if step in displays
                else "log only"
                if step in actual
                else "schedule only",
            )
        )
    dest = proof / "stream_check.csv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", type=Path, default=Path("output/verification"))
    data = verify(p.parse_args().proof)
    print("Distinct displayed steps checked", sum(r["observed_tasks"] is not None for r in data))
    for row in data:
        if row["step"] in {36662, 43900, 80000}:
            print(row["step"], row["predicted_tasks"], row["predicted_cells"], row["evidence"])
