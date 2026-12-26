"""Recalculate speed and selection from the individual GPU measurements."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

from scripts import a100_benchmark as bench
from scripts import a100_run as run
from scripts.colab_segment import memory_gates
from selectpfn import train
from selectpfn.prior import batch_spec


def match_sha(path, expected):
    if not re.fullmatch("[0-9a-f]{64}", expected or "") or bench.file_sha(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def save_evidence(path, sha, key, directory):
    match_sha(path, sha)
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / key
    if not dest.is_file():
        shutil.copyfile(path, dest)
    match_sha(dest, sha)
    return dest


def paired_ci(ref, alt, n_boot=5000):
    """Uncertainty over distinct fixed shapes. Repeated timings of a shape stay paired."""

    def matrix(rows):
        pairs = {}
        for r in rows:
            if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
                raise ValueError("Invalid timing")
            pairs.setdefault(r["step"], []).append(r["seconds"])
        return {k: len(v) for k, v in pairs.items()}, np.array(
            [sum(pairs[k]) for k in sorted(pairs)], float
        )

    left, base = matrix(ref)
    right, changed = matrix(alt)
    if not left or left != right:
        raise ValueError("Comparison needs matching observations")
    rng = np.random.default_rng(48067)
    resampled = rng.integers(len(base), size=(n_boot, len(base)))
    ratios = base[resampled].sum(1) / changed[resampled].sum(1)
    return np.quantile(ratios, [0.025, 0.975]).tolist()


def same_lr(value, expected):
    """Cross-platform libm may round the cosine schedule differently on the last bit."""
    return math.isclose(value, expected, rel_tol=1e-12, abs_tol=0.0)


def proof(artifact, kit, local):
    report = json.loads(artifact.read_text())
    if report["config"] != train.config("main-0") or report["verified_source_checkpoint"] != run.SOURCE:
        raise ValueError("Unverified source or configuration")
    target = bench.accelerator(report["gpu"]["name"])
    if kit.name not in (f"SelectPFN-{target}-48067.zip", "SelectPFN-GPU-48067.zip"):
        raise ValueError("Unexpected GPU kit")
    bench.require_gpu(target, report["gpu"])
    gates = memory_gates(128, 6, report["gpu"]["memory_gb"])
    if (
        report["base_step"] != 48067
        or report["gpu"]["precision"] != ("fp16" if target == "T4" else "bf16")
        or report["checkpoint_gates"] != list(gates)
    ):
        raise ValueError("Unexpected starting step, precision or activation policy")
    with zipfile.ZipFile(kit) as z:
        for k, v in (("a100_benchmark.py", "source_sha256"), ("selectpfn/train.py", "train_sha256")):
            if hashlib.sha256(z.read(k)).hexdigest() != report[v]:
                raise ValueError(k)
    if report["limits"] != bench.THRESHOLDS or not report.get("benchmark_complete"):
        raise ValueError("Threshold change or unfinished measurements")
    expected = {i + 1 for i in bench.PHASE2 + bench.PHASE3}
    expected_probes = {
        i + 1 for i in [48067, 48072, 48073, 53337, 53341, 53342, 69504, 69506, *bench.STRESS]
    }
    expected_all = expected | {i + 1 for i in bench.STRESS}
    if set(map(int, report["input_hashes"])) != expected_all:
        raise ValueError("Missing inputs")
    matched = sum(local["inputs"][k]["sha256"] == v for k, v in report["input_hashes"].items())
    reference = report["variants"]["auto"]["records"]
    repeat = report["variants"]["auto"]["repeat"]
    if (
        bench.summary(repeat["checks"]) != repeat
        or len(repeat["checks"]) != len(expected_probes)
        or {r["step"] for r in repeat["checks"]} != expected_probes
    ):
        raise ValueError("Missing reference repeatability results")
    rows = []
    for name, record in report["variants"].items():
        if (target != "A100" or "activation_limits" in record) and record.get("activation_limits") != list(
            bench.activation_limits(name, gates, target)
        ):
            raise ValueError("Mismatched variant activation policy")
        if "error" in record or "timing" not in record:
            rows.append(
                dict(option=name, status="incomplete", error=record.get("error", "missing observations"))
            )
            continue
        check = bench.summary(record["fidelity"]["checks"])
        if (
            check != record["fidelity"]
            or {r["step"] for r in check["checks"]} != expected_probes
            or len(check["checks"]) != len(expected_probes)
            or len(record["isolated"]) != len(expected_probes)
            or {r["step"] for r in record["isolated"]} != expected_probes
            or record["micro_cells"] != bench.micro_limit(name, target)
        ):
            raise ValueError("Inconsistent numerical comparison")
        timing = record["records"]
        for round_id in (0, 1):
            if {r["step"] for r in timing if r["round"] == round_id} != expected:
                raise ValueError("Incomplete timing block")
        if len(timing) != len(expected) * 2:
            raise ValueError("Repeated steps")
        for row in timing + record["isolated"]:
            i = row["step"] - 1
            total, n, p, b = batch_spec(i, report["config"])
            if (row["rows"], row["context"], row["p"], row["b"], row["cells"]) != (
                total,
                n,
                p,
                b,
                total * p * b,
            ):
                raise ValueError("Wrong shape or task count")
            if row["case_sha256"] != report["input_hashes"][str(i + 1)] or not same_lr(
                row["lr"], train.schedule(report["config"], i)
            ):
                raise ValueError("Wrong input fingerprint or learning rate")
            micro = min(b, max(1, record["micro_cells"] // (total * p)))
            if row["partitions"] != math.ceil(b / micro):
                raise ValueError("Wrong number of partitions")
            if not (
                row["seconds"] > 0
                and all(math.isfinite(row[k]) for k in ("seconds", "selection", "prediction"))
            ):
                raise ValueError("Nonfinite observation")
        speed = bench.scored(reference, timing)
        if record["timing"] != speed:
            raise ValueError("Inconsistent speedup")
        lo, hi = paired_ci(reference, timing)
        rows.append(
            dict(
                option=name,
                status="checked",
                eligible=check["accepted"],
                speedup=speed["speedup"],
                rate=speed["updates_hour"],
                low=lo,
                high=hi,
                peak_gb=record["peak_gb"],
                round1=speed["per_round"][0],
                round2=speed["per_round"][1],
                phase2=speed["phase2"],
                phase3=speed["phase3"],
                **check["maxima"],
            )
        )
    if report["candidate"] != bench.select(report):
        raise ValueError("Incorrect preliminary choice")
    return dict(
        gpu=report["gpu"],
        paired_input_hashes=len(expected_all),
        local_byte_matches=matched,
        rows=rows,
        candidate=report["candidate"],
        reference_repeat={k: repeat[k] for k in ("accepted", "maxima")},
        benchmark_sha256=bench.file_sha(artifact),
        kit_sha256=bench.file_sha(kit),
        duration_s=report["duration_s"],
        operators=report["variants"]["auto"].get("default_ops", {}),
    )


def end_to_end(validation, measurement):
    v = json.loads(validation.read_text())
    original = json.loads(measurement.read_text())
    if (
        v["benchmark_sha256"] != bench.file_sha(measurement)
        or v["source"] != run.SOURCE
        or not v["anchor_verified"]
        or v["gpu"] != original["gpu"]
    ):
        raise ValueError("Validation refers to another test")
    cfg = train.config("main-0")
    totals = {}
    t, c = 7174052, 16823762160
    for i in range(48067, 48144):
        total, n, p, b = batch_spec(i, cfg)
        t += b
        c += b * total * p
        totals[i + 1] = (t, c, train.schedule(cfg, i))
    controls = {
        r["stop"]: r for r in v["tests"] if (r["variant"], r["workers"], r["prefetch"]) == ("auto", 5, 2)
    }
    if set(controls) != {48128, 48144}:
        raise ValueError("Missing comparison runs")
    seen = set()
    for trial in v["tests"]:
        key = tuple(trial[k] for k in ("variant", "workers", "prefetch", "stop"))
        if (
            key in seen
            or key[0] not in ("auto", original["candidate"])
            or key[2] not in (2, 8)
            or key[3] not in controls
            or not 3 <= key[1] <= 8
            or trial["measured_steps"] != trial["stop"] - 48080
        ):
            raise ValueError("Incorrect, unpaired or duplicate condition")
        seen.add(key)
        if [r["step"] for r in trial["log"]] != [48068, *range(48072, trial["stop"] + 1, 8)]:
            raise ValueError("Incomplete training log")
        for r in trial["log"]:
            t, c, lr = totals[r["step"]]
            if (t, c) != (r["tasks"], r["cells"]) or not same_lr(r["lr"], lr):
                raise ValueError("Wrong stream")
            if not all(math.isfinite(r[k]) for k in ("seconds", "prediction_nll", "selection_bce")):
                raise ValueError("Nonfinite validation result")
        logs = {r["step"]: r for r in trial["log"]}
        if (
            not 0 < trial["steady_s"] <= trial["wall_s"]
            or trial["steady_s"] != logs[trial["stop"]]["seconds"] - logs[48080]["seconds"]
            or trial["speed"] != (trial["stop"] - 48080) * 3600 / trial["steady_s"]
        ):
            raise ValueError("Incorrect throughput")
        baseline = {r["step"]: r for r in controls[trial["stop"]]["log"]}
        losses = {
            k: max(abs(x[k] - baseline[i][k]) for i, x in logs.items())
            for k in ("selection_bce", "prediction_nll")
        }
        if losses != trial["max_loss_diff"]:
            raise ValueError("Loss difference changed")
        valid = (
            losses["selection_bce"] <= 0.002
            and losses["prediction_nll"] <= 0.01
            and trial["delta_ratio"] <= 0.08
            and trial["peak_gb"] < v["gpu"]["memory_gb"] * 0.9
        )
        if valid != trial["pass"]:
            raise ValueError("Incorrect tolerance result")
    if run.choose_flow(v["tests"]) != v["selected"]:
        raise ValueError("Selection inconsistent with measurements")
    return dict(
        selected=v["selected"],
        validation_sha256=bench.file_sha(validation),
        capacity=v["capacity"],
        trials=[{k: x for k, x in r.items() if k != "log"} for r in v["tests"]],
    )


def process(directory, kit, paired, expected, flow=None, fsha=None):
    match_sha(paired, expected)
    results = proof(paired, kit, json.loads((directory.parent / "a100-local-inputs.json").read_text()))
    gpu = bench.accelerator(results["gpu"]["name"])
    probe = f"SelectPFN-{gpu}-paired-48067.json"
    final = f"SelectPFN-{gpu}-validation-48067.json"
    if flow is not None:
        match_sha(flow, fsha)
        results["flow"] = end_to_end(flow, paired)
    elif (directory / final).exists():
        results["flow"] = end_to_end(directory / final, paired)
    save_evidence(paired, expected, probe, directory)
    if flow is not None:
        save_evidence(flow, fsha, final, directory)
    bench.write_json(directory / "audit.json", results)
    for name, rows in [
        ("measures", results["rows"]),
        ("pipeline", results.get("flow", {}).get("trials", [])),
    ]:
        if not rows:
            continue
        with (directory / f"{name}.csv").open("w", newline="") as f:
            keys = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        results["gpu"]["name"],
        "paired measurement fingerprints",
        results["paired_input_hashes"],
        "strict local byte matches",
        results["local_byte_matches"],
        "candidate",
        results["candidate"],
    )
    for row in results["rows"]:
        print(
            row["option"],
            row["status"],
            row.get("eligible"),
            round(row.get("rate", 0)),
            round(row.get("speedup", 0), 4),
            row.get("error", "")[:100],
        )
    if "flow" in results:
        print(results["flow"]["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directory", type=Path, default=Path("output/verification/a100"))
    p.add_argument("--kit", type=Path, default=Path("output/colab/a100/SelectPFN-A100-48067.zip"))
    p.add_argument("--paired", type=Path, required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--flow", type=Path)
    p.add_argument("--fsha")
    process(**vars(p.parse_args()))
