"""Cross-check the Table 6 duration contrasts used in both reading guides."""

from __future__ import annotations

import math

from scripts.omega_diagnostic import CONDITIONS, PAIRED_FILE, SWEEP_FILE
from scripts.omega_fit import ORDER
from scripts.release_status import filehash, read

METRICS = {"auprc": 3000, "det_800": 100, "det_1000": 100}
LONG = "omega-compact"
SHORT = "extended"


def verified(out, manifest, label, file):
    (report,) = (r for r in manifest["secondary"] if r["report"] == "output/" + label)
    path = out / label / file
    if filehash(path) != report["report_sha256"][file]:
        raise ValueError(f"Unverified Table 6 file at {label}/{file}")
    return read(path)


def interaction_totals(rows, scores, names, n, steps):
    """Check both conditions and reconcile detections against the permuted active columns."""
    data = {(r["model"], int(r["n"]), int(r["snr"])): r for r in rows}
    if len(rows) != len(data) or set(data) != {(name, a, b) for name in names for a, b in CONDITIONS}:
        raise ValueError("Missing or repeated interaction condition")
    total_hits = 0
    maximum = 0.0
    for (name, size, _), row in data.items():
        hits = int(row["hits"])
        slots = int(row["slots"])
        none, one, both = [int(row[k]) for k in ("none", "one", "both")]
        score = scores["6", name, f"det_{size}"]
        peak = float(row["max_probability"])
        if (
            int(row["cases"]) != n
            or int(row["steps"]) != steps
            or row["full_schedule"] != "False"
            or min(none, one, both) < 0
            or none + one + both != n
            or one + 2 * both != hits
            or slots != 2 * n
            or not 0 <= float(row["mean_probability"]) <= peak <= 1
            or (hits > 0) != (peak > 0.5)
            or int(score["available"]) != n
            or int(score["expected"]) != 100
            or not math.isclose(hits / slots, float(score["measured"]), abs_tol=1e-12)
            or not math.isclose(hits / slots, float(row["detection"]), abs_tol=1e-12)
        ):
            raise ValueError(f"Inconsistent interaction counts for {name} at {size}")
        maximum = max(maximum, peak)
        total_hits += hits
    return total_hits, maximum


def duration_result(out, manifest):
    """Return no result until a complete long trial is registered in this snapshot."""
    evidence = manifest["panels"]["files"]
    if PAIRED_FILE not in evidence:
        if any(s["report"] == "output/" + LONG for s in manifest["secondary"]):
            raise ValueError("Missing paired results for the compact Table 6 trials")
        return None
    path = out / "verification/panels" / PAIRED_FILE
    if filehash(path) != evidence[PAIRED_FILE]:
        raise ValueError("Unverified comparison of training durations")
    data = read(path)
    pairs = {(r["model"], r["metric"]): r for r in data}
    names = [name for name in ORDER if (name, "auprc") in pairs]
    if not names or len(data) != len(pairs) or set(pairs) != {(n, m) for n in names for m in METRICS}:
        raise ValueError("Missing or repeated compact results")
    scores = {}
    conditions = {}
    for folder, step in [(SHORT, 2000), (LONG, 40000)]:
        records = [
            r
            for r in verified(out, manifest, folder, "comparison.csv")
            if r["table"] == "6" and r["statistic"] == "estimate" and r["row"] in names
        ]
        rows = {("6", r["row"], r["metric"]): r for r in records}
        scores[step] = rows
        if len(rows) != len(records):
            raise ValueError("Repeated compact table entry")
        cells = verified(out, manifest, folder, "omega_conditions.csv")
        if folder == SHORT:
            cells = [r for r in cells if r["model"] in names]
        conditions[step] = cells
        interaction_totals(cells, rows, names, 100, step)
        if any(
            r["model_sha256"] != pairs[r["model"], m][f"weights_{step}"] for r in cells for m in METRICS
        ):
            raise ValueError("Training weights and interaction counts refer to different models")
    for (name, metric), trial in pairs.items():
        old, new = (scores[s]["6", name, metric] for s in (2000, 40000))
        a, b = float(trial["initial"]), float(trial["extended"])
        if (
            trial["weights_2000"] == trial["weights_40000"]
            or int(trial["cases"]) != METRICS[metric]
            or any(int(r["available"]) != METRICS[metric] or r["reduced"] != "True" for r in (old, new))
            or new["published"] != old["published"]
            or not (0 <= a <= 1 and 0 <= b <= 1)
            or not -1 <= float(trial["lo"]) <= float(trial["hi"]) <= 1
            or not math.isclose(a, float(old["measured"]), abs_tol=1e-12)
            or not math.isclose(b, float(new["measured"]), abs_tol=1e-12)
            or not math.isclose(b - a, float(trial["estimate"]), abs_tol=1e-12)
        ):
            raise ValueError("Inconsistent paired Table 6 estimates")
    return names, pairs, scores[40000], conditions[40000]


def paired_results(out, manifest, names, pairs, scores):
    """Reconcile the paired changes with independent single-fit results and article rows."""
    file = "omega_contrasts.csv"
    (spec,) = (s for s in manifest["secondary"] if s["report"] == "output/" + LONG)
    if file not in spec["report_sha256"]:
        return []
    records = verified(out, manifest, LONG, file)
    wanted = [
        (name, ref, metric)
        for name in names
        for ref in ["omega-00-0" if name.endswith("-0") else name[:-1] + "0"]
        if ref != name and ref in names
        for metric in METRICS
    ]
    selected = [r for r in records if r["metric"] in METRICS]
    data = {(r["model"], r["comparison"], r["metric"]): r for r in selected}
    if set(data) != set(wanted) or len(data) != len(selected):
        raise ValueError("Incomplete or repeated Table 6 contrasts")
    results = []
    for name, ref, metric in wanted:
        row = data[name, ref, metric]
        a, b = [pairs[m, metric] for m in (name, ref)]
        counts = [int(row[k]) for k in ("higher", "equal", "lower")]
        delta = float(a["extended"]) - float(b["extended"])
        if (
            a["weights_40000"] == b["weights_40000"]
            or min(counts) < 0
            or int(row["cases"]) != METRICS[metric]
            or sum(counts) != METRICS[metric]
            or not math.isclose(delta, float(row["estimate"]), abs_tol=1e-12)
            or not -1 <= float(row["lo"]) <= float(row["hi"]) <= 1
            or not -counts[2] - 1e-9 <= delta * sum(counts) <= counts[0] + 1e-9
        ):
            raise ValueError("Inconsistent paired Table 6 contrast")
        x, y = [float(scores["6", m, metric]["published"]) for m in (name, ref)]
        same = bool(a.get("training_40000")) and a["training_40000"] == b["training_40000"]
        results.append(dict(row, article=x - y, same_hardware=same))
    return results


def threshold_results(out, manifest, names, pairs=None):
    """Reconstruct both crossings from counts and keep censored estimates as limits."""
    from scripts.standard_sweep import PAIRS, threshold

    schedules = [(SHORT, 2000)] + ([(LONG, 40000)] if pairs is not None else [])
    reports = {s["report"]: s["report_sha256"] for s in manifest["secondary"]}
    ready = [SWEEP_FILE in reports["output/" + folder] for folder, _ in schedules]
    if not any(ready):
        return {}
    if not all(ready):
        raise ValueError("Missing counts for one Table 6 schedule")
    results = {}
    for folder, step in schedules:
        counts = verified(out, manifest, folder, SWEEP_FILE)
        conditions = verified(out, manifest, folder, "omega_conditions.csv")
        known = {r["model"] for r in conditions}
        if (
            not set(names) <= known
            or len(counts) != 60 * len(known)
            or {r["model"] for r in counts} != known
        ):
            raise ValueError("Expected 30 settings for each interaction and network")
        metrics = [
            r
            for r in verified(out, manifest, folder, "comparison.csv")
            if r["table"] == "6" and r["row"] in names
        ]
        scores = {(r["row"], r["metric"], r["statistic"]): r for r in metrics}
        if len(scores) != len(metrics):
            raise ValueError("Repeated Table 6 score")
        for name in names:
            data = [r for r in counts if r["model"] == name and int(r["step"]) == step]
            weights = {r["model_sha256"] for r in conditions if r["model"] == name}
            if pairs is not None:
                weights.add(pairs[name, "auprc"][f"weights_{step}"])
            if len(data) != 60 or len(weights) != 1 or any(r["sha256"] not in weights for r in data):
                raise ValueError("Wrong weights or count in Table 6 sweep")
            for n, snr in CONDITIONS:
                (row,) = [
                    r for r in data if r["pair"] == "34" and int(r["n"]) == n and int(r["snr"]) == snr
                ]
                trial = scores[name, f"det_{n}", "estimate"]
                if float(row["proportion"]) != float(trial["measured"]):
                    raise ValueError("Sweep and paired detection rates differ")
            for pair in PAIRS:
                key = "t50_" + pair
                estimate = threshold(data, pair, model=name, step=step)
                for field, value in zip(("estimate", "lo", "hi"), estimate, strict=True):
                    r = scores.get((name, key, field))
                    if field != "estimate" and (r is None or not r["measured"]):
                        if r and value is not None:
                            raise ValueError("Missing reported interval endpoint")
                        continue
                    if (
                        not r
                        or value is None
                        or int(r["available"]) != 3000
                        or r["reduced"] != "True"
                        or not (
                            r["measured"] == str(value)
                            or (
                                not isinstance(value, str)
                                and math.isclose(float(r["measured"]), value, rel_tol=1e-11)
                            )
                        )
                    ):
                        raise ValueError("Reconstructed interaction threshold differs from Table 6")
                results[name, step, pair] = estimate
                published = scores[name, key, "estimate"]["published"]
                if results.setdefault((name, "paper", pair), published) != published:
                    raise ValueError("The two schedules have different paper references")
    return results
