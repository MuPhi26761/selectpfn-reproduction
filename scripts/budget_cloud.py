"""Register a separate, verified Colab run and replay the paired device comparison.

The original Mac observations always remain the primary budget experiment.
Only full exports of the preselected 4,998-case main-0 validation are accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

from scripts.budget_panel import eligible, selected, specifications, validate_model
from scripts.package import checksum
from selectpfn.comparability import collect_witnesses, evidence_list
from selectpfn.report import dump
from selectpfn.statistics import calibration, paired

PROOF = Path("output/verification")
POINTER = PROOF / "budget_cloud.json"


def jobs():
    for role, job, task, use in specifications("balanced"):
        if role == "model" and job["method"] == "main-0":
            yield job, eligible(task, use, job["method"])


def verify_side(folder, gpu):
    """Check the imported training summary against the actual records and log."""
    summary = json.loads((folder / "validation.json").read_text())
    log = folder / "checkpoints/main-0/training.jsonl"
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    if rows[-1] != summary["last"] or checksum(log) != summary["training_sha256"]:
        raise ValueError("Training trace is inconsistent with the imported model")
    for key, h in summary["results"].items():
        path = Path(key)
        if path.is_absolute() or ".." in path.parts or checksum(folder / key) != h:
            raise ValueError(f"Different result file {key}")
    if summary["device"] != gpu or summary["last"]["step"] != 4000:
        raise ValueError("Unexpected validation device or step")
    return summary


def pairs(study, first, second):
    """Match simulated data by hash, or numbered calibration tasks by their metadata."""
    if {r["key"] for r in first} != {r["key"] for r in second} or len(first) != len(second):
        raise ValueError("Unequal device panels")
    if len(first) != len({r["key"] for r in first}):
        raise ValueError("Repeated case")
    if study == "calibration":
        lookup = {r["key"]: r for r in second}
        for x in first:
            y = lookup[x["key"]]
            if any(x[k] != y[k] for k in ("n", "p", "family", "dep", "active")):
                raise ValueError("Different calibration metadata")
            # The generator exponentiates a uniform variate on [log(.25),log(20)].
            # Test in log space, recording every non-identical SNR separately.
            a, b = x["snr"], y["snr"]
            if a != b and not (
                0.25 <= min(a, b) <= max(a, b) <= 20
                and abs(math.log(a) - math.log(b)) <= math.ulp(1.0) * math.log(20 / 0.25)
            ):
                raise ValueError("Different calibration signal-to-noise ratio")
            yield x, y
        return
    for x, y in paired(first, second):
        if not x.get("fingerprint") or not y.get("fingerprint"):
            raise ValueError("No training fingerprint")
        if any(x.get(k) != y.get(k) for k in ("data_seed", "active", "draws")):
            raise ValueError("Different evaluation seeds, active variables or draws")
        if study in ("response", "prediction", "support_predict"):
            if x.get("draws") != 64 or not all(r.get("test_fingerprint") for r in (x, y)):
                raise ValueError("Missing paired prediction evidence")
        yield x, y


def throughput(log):
    """Measure the work in four fixed windows from the archived training trace."""
    points = {r["step"]: r for r in map(json.loads, log.read_bytes().splitlines())}
    out = []
    last = dict(step=0, tasks=0, cells=0, seconds=0)
    for step in (1000, 2000, 3000, 4000):
        if step not in points:
            continue
        cur = points[step]
        delta = {k: cur[k] - last[k] for k in ("tasks", "cells", "seconds")}
        if min(delta.values()) <= 0:
            raise ValueError("Invalid training trace")
        out.append(dict(first=last["step"] + 1, last=step, **delta))
        last = cur
    return out


def summarize(local, remote):
    """Return descriptive scores across all nine studies. Never pool independent fits."""
    reference = verify_side(remote.parent, "cuda")
    result = dict(
        export_sha256=reference["archive_sha256"],
        hardware=reference["hardware"],
        training_precision=reference["train_precision"],
        inference_precision=reference["precision"],
        training_seconds=reference["last"]["seconds"],
        updates=reference["last"]["step"],
        tasks=reference["last"]["tasks"],
        cells=reference["last"]["cells"],
        cloud_model=reference["model"],
        windows=throughput(remote.parent / "checkpoints/main-0/training.jsonl"),
        studies={},
    )
    local_hash = None
    for job, keys in jobs():
        name = job["study"]
        data = []
        for folder, expected, device in (
            (local, local_hash, "mlx"),
            (remote, result["cloud_model"], "cuda"),
        ):
            meta, recs = selected(folder, name, "main-0", keys, strict=True)
            if len(recs) != len(keys) or not meta or meta["device"] != device:
                raise ValueError(f"Incomplete or incorrect {device} panel for {name}")
            h = validate_model(job, meta, expected)
            if device == "mlx":
                local_hash = h
            # Ledger.get uses lexical keys. Stable rank ties at equal-mass bin
            # boundaries make this order material for the reported ECE.
            rows = [json.loads(recs[key]) for key in sorted(recs)]
            if not all(x["model"] == h[:16] and x["step"] == job["step"] for x in rows):
                raise ValueError("Wrong evaluation checkpoint")
            data.append(rows)
        with collect_witnesses(True) as evidence:
            matched = list(pairs(name, *data))
        if len(matched) != len(keys):
            raise ValueError("Missing paired cases")
        if name == "calibration":
            exact = [(a, b) for a, b in matched if a["snr"] == b["snr"]]
            result["calibration_metadata"] = dict(
                exact=len(exact),
                snr_differences=len(matched) - len(exact),
                max_absolute_snr_delta=max(abs(a["snr"] - b["snr"]) for a, b in matched),
                max_log_snr_delta=max(
                    abs(math.log(a["snr"]) - math.log(b["snr"])) if a["snr"] else 0 for a, b in matched
                ),
                limit_log_snr=math.log(20 / 0.25) * math.ulp(1.0),
                exact_subset_ece=[
                    float(calibration(list(rows), 10)["summary"]["ece"]) for rows in zip(*exact)
                ],
                numeric_task_order_ece=[
                    float(calibration(sorted(rows, key=lambda r: int(r["key"])), 10)["summary"]["ece"])
                    for rows in data
                ],
            )
            scores = [float(calibration(rows, 10)["summary"]["ece"]) for rows in data]
            field = "ece"
        else:
            field = dict(
                support="exact", response="rmse", prediction="bma_rmse", support_predict="ratio_noise"
            ).get(name, "auprc")
            scores = []
            for rows in data:
                z = np.array([r[field] for r in rows])
                scores.append(
                    float(np.mean(z) if field in ("exact", "auprc") else np.exp(np.mean(np.log(z))))
                )
        n = sum(len(a["q"]) for a, b in matched)
        absolute = sum(np.abs(np.subtract(a["q"], b["q"])).sum() for a, b in matched)
        result["studies"][name] = dict(
            matched=len(matched),
            evidence="task ID and metadata" if name == "calibration" else "data fingerprints",
            rounding_checks=evidence_list(evidence),
            outcome=field,
            local=scores[0],
            colab=scores[1],
            probabilities=n,
            mean_probability_change=float(absolute / n),
            unchanged_selection=sum(
                np.array_equal(np.asarray(a["q"]) > 0.5, np.asarray(b["q"]) > 0.5) for a, b in matched
            ),
        )
    result["local_model"] = local_hash
    result["total"] = sum(t["matched"] for t in result["studies"].values())
    return result


def freeze(dest, reference=None):
    """Copy only hash-checked measurement and trace files into the report archive."""
    if reference is None:
        reference = json.loads(POINTER.read_text())
    prefix = reference["archive_sha256"]
    if len(prefix) != 64 or set(prefix) - set("abcdef0123456789"):
        raise ValueError("Invalid source digest")
    source = Path("runs/colab") / ("studies-budget-" + prefix[:12]) / "budget"
    for name, expected in {
        **reference["results"],
        "checkpoints/main-0/training.jsonl": reference["training_sha256"],
    }.items():
        key = Path(name)
        if (
            key.is_absolute()
            or ".." in key.parts
            or key.suffix not in (".json", ".jsonl")
            or checksum(source / key) != expected
        ):
            raise ValueError("Changed validation input")
        path = dest / key
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / key, path)
    dump(dest / "validation.json", reference)


def register(archive, local):
    """Validate model and evaluation provenance before making a snapshot available to refresh."""
    import tempfile

    digest = checksum(archive)
    tag = "studies-budget-" + digest[:12]
    proof = json.loads((PROOF / (tag + ".json")).read_text())
    if proof["sha256"] != digest or proof["profile"] != "budget" or set(proof["runs"]) != {"main-0"}:
        raise ValueError("Wrong Colab export")
    run = proof["runs"]["main-0"]
    if not run["complete"] or not run["schedule_verified"]:
        raise ValueError("Incomplete validation run")
    state = run["states"]["model-4000.pt"]
    if {h["device"] for h in state["history"]} != {"cuda"}:
        raise ValueError("Expected CUDA training only")
    root = Path("runs/colab") / tag
    if any(checksum(root / k) != h for k, h in proof["files"].items()):
        raise ValueError("The restored files changed")
    meta = json.loads((root / "budget/results/main/main-0.meta.json").read_text())
    record = dict(
        archive_sha256=digest,
        model=state["model"],
        device="cuda",
        hardware=state["history"][0]["hardware"],
        train_precision="/".join(dict.fromkeys(h["precision"] for h in state["history"])),
        precision=meta["precision"],
        last=run["last"],
        results={
            k.removeprefix("budget/"): h
            for k, h in proof["files"].items()
            if k.startswith("budget/results/")
        },
        training_sha256=proof["files"]["budget/checkpoints/main-0/training.jsonl"],
    )
    with tempfile.TemporaryDirectory() as temp:
        freeze(Path(temp), record)
        with collect_witnesses(True):
            result = summarize(local, Path(temp) / "results")
    if result["total"] != 4998:
        raise ValueError("Incomplete nine-study panel")
    target = Path("output/checkpoints/SelectPFN-budget-T4.zip")
    if target.exists() and checksum(target) != digest:
        raise ValueError("Preserve the preceding Colab archive separately")
    shutil.copyfile(archive, target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    dump(POINTER, record)
    dump(PROOF / "budget_cloud_comparison.json", result)
    print("Verified", result["total"], "paired cases", result["hardware"], result["training_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--local", type=Path, default=Path("runs/budget/results"))
    args = parser.parse_args()
    register(args.archive, args.local)
