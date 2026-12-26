"""Reconcile production throughput by accelerator and curriculum phase.

Only completed exports count. A log interval crossing a curriculum boundary stays
in the totals but outside within-phase comparisons. The workload, precision and
software can change across sessions, so this is descriptive, not a hardware trial.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from html import escape

from scripts.a100_benchmark import accelerator
from scripts.a100_report import num

# Rates observed during this reproduction. They are not a price list.
PRICES = {"A100": 9.59, "T4": 1.32, "L4": 2.73}
COLUMNS = {1: 50, 2: 200, 3: 500}


def phase(k):
    if not 1 <= k <= 80000:
        raise ValueError("Not an original-schedule update")
    return 1 + 3 * (k - 1) // 80000


def data(path):
    with path.open(newline="") as f:
        return [row for row in csv.DictReader(f) if row["profile"] == "paper" and row["run"] == "main-0"]


def compare(exports, logs, endpoint, prices=None):
    rates = PRICES if prices is None else prices
    previous = tasks = cells = index = 0
    elapsed = 0.0
    totals = defaultdict(lambda: dict(updates=0, tasks=0, cells=0, seconds=0.0))
    for export in exports:
        start, end = int(export["start"]), int(export["step"])
        if not start == previous + 1 <= end or int(export["updates"]) != end - previous:
            raise ValueError("Gap or duplicate in production record")
        device, precision = export["device"], export["precision"]
        t0 = elapsed
        while previous < end:
            if index == len(logs):
                raise ValueError("Missing training log")
            r = logs[index]
            index += 1
            step, n, c, t = int(r["step"]), int(r["tasks"]), int(r["cells"]), float(r["seconds"])
            if not (
                previous < step <= end and n > tasks and c > cells and math.isfinite(t) and t > elapsed
            ):
                raise ValueError("Non-monotonic log or missing segment boundary")
            label = phase(step) if phase(previous + 1) == phase(step) else 0
            group = totals[label, device, precision]
            group["updates"] += step - previous
            group["seconds"] += t - elapsed
            group["cells"] += c - cells
            group["tasks"] += n - tasks
            previous, tasks, cells, elapsed = step, n, c, t
        if (tasks, cells) != (
            int(export["cumulative_tasks"]),
            int(export["cumulative_cells"]),
        ) or not math.isclose(elapsed - t0, float(export["segment_seconds"]), abs_tol=1e-6):
            raise ValueError("Export and cumulative log disagree")
    if index != len(logs) or not endpoint or previous != endpoint:
        raise ValueError("Wrong verified endpoint")
    result = []
    for (p, device, precision), values in sorted(totals.items()):
        updates = values["updates"]
        speed = updates * 3600 / values["seconds"]
        rate = rates.get(accelerator(device))
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise ValueError("A verified rate for this device is required")
        result.append(
            dict(
                phase=p,
                max_features=COLUMNS.get(p),
                device=device,
                precision=precision,
                **values,
                seconds_per_step=3600 / speed,
                steps_per_hour=speed,
                observed_rate=rate,
                continuous_units_per_1000=1000 * rate / speed,
            )
        )
    return result


def save(root, endpoint, current_gpu, rate):
    rates = {**PRICES, current_gpu: rate}
    rows = compare(data(root / "cuda_segments.csv"), data(root / "cuda_log.csv"), endpoint, rates)
    with (root / "a100/production.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def section(rows):
    text = [
        """</section><section id="production"><h2>Temps mesuré et coût estimé pendant l’entraînement</h2>
    <p>Les valeurs proviennent des sauvegardes du modèle principal. Une phase regroupe les tables ayant le même plafond de colonnes. Les lots, la précision et les réglages peuvent varier entre machines.</p>
    <div class="scroll"><table><thead><tr><th>Colonnes max.</th><th>GPU</th><th>Précision</th>
    <th>Étapes vérifiées</th><th>Secondes / étape</th><th>Étapes / h</th><th>Unités / 1 000 étapes</th></tr></thead><tbody>"""
    ]
    excluded = 0
    for row in rows:
        if not row["phase"]:
            excluded += row["updates"]
            continue
        text.append(
            f"<tr><td>{row['max_features']}</td><td>{escape(row['device'])}</td>"
            f"<td>{escape(row['precision'].upper())}</td><td>{num(row['updates'])}</td>"
            f"<td>{num(row['seconds_per_step'], 3)}</td><td>{num(row['steps_per_hour'])}</td>"
            f"<td>{num(row['continuous_units_per_1000'], 3)}</td></tr>"
        )
    text.append("</tbody></table></div>")
    boundary = (
        f" Les intervalles à cheval sur deux phases regroupent {num(excluded)} étapes. Ils sont comptés dans le total et exclus de cette comparaison."
        if excluded
        else ""
    )
    text.append(
        '<p class="note">Le coût pour 1 000 étapes suppose un calcul continu au tarif observé. '
        "La consommation totale comprend aussi les essais, les pauses et les transferts."
        + boundary
        + ' <a href="production.csv">Données de production</a>.</p>'
    )
    return "".join(text)
