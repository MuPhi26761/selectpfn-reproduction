"""Verify Colab Table 6 exports and freeze complete small-batch test grids separately.

Usage: python -m scripts.omega_records archive.zip receipt.json --sha256 <remote digest>
The model and step are read from the receipt, then checked against the archive,
the prescribed simulation schedule, the previous receipt and the saved tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from scripts import omega_fit as fit

PROFILE = "compact"
PROOF = Path("output/verification")
WORK = Path("runs/colab")
BACKUP = Path("output/colab")
SOURCE = Path("runs/omega-compact/results")


def document(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def identity(model, step):
    if model not in fit.NAMES or type(step) is not int or not 1 <= step <= fit.TARGET:
        raise ValueError("Invalid compact run")
    return f"{model}-{PROFILE}-{step}"


def incoming(receipt, sha256):
    if not re.fullmatch("[a-f0-9]{64}", sha256) or receipt["sha256"] != sha256:
        raise ValueError("Receipt and remote SHA-256 differ")
    model, step = receipt["model"], receipt["last"]
    before = receipt["previous"]
    title = identity(model, step)
    if (
        receipt["profile"] != PROFILE
        or type(before) is not int
        or not 0 <= before < step
        or receipt["updates"] != step - before
        or receipt["final_weights_verified"] is not (step == fit.TARGET)
    ):
        raise ValueError("Unexpected compact segment")
    old = receipt["previous_sha256"]
    if (before == 0 and old is not None) or (before and not re.fullmatch("[a-f0-9]{64}", old or "")):
        raise ValueError("Check the previous archive")
    return model, title, before


def ingest(archive, sidecar, sha256, *, proof=PROOF, work=WORK, backup=BACKUP):
    from scripts.check_studies import restore

    if sidecar.stat().st_size > 8192:
        raise ValueError("Oversized training receipt")
    receipt = read(sidecar)
    model, title, before = incoming(receipt, sha256)
    current = fit.verify(archive, sha256, PROFILE, model)
    previous = None
    if before:
        prior = identity(model, before)
        earlier = read(proof / f"colab-{prior}.json")
        if earlier["archive_sha256"] != receipt["previous_sha256"]:
            raise ValueError("Different predecessor")
        previous = fit.verify(backup / f"{prior}.zip", receipt["previous_sha256"], PROFILE, model)
        if previous[0] != earlier:
            raise ValueError("Previous verification no longer agrees with the archive")
    computed = fit.compare(current, previous)
    if computed != receipt or document(computed) != document(receipt):
        raise ValueError("Local and remote segment checks disagree")
    # Independent validation replays the shape stream and validates the optimizer.
    result = restore(archive, PROFILE, sha256, work / title)
    model_proof = result["runs"][model]
    if (
        model_proof["last"] != current[0]["last"]
        or model_proof["complete"] != computed["final_weights_verified"]
        or model_proof["states"]["latest.pt"]["sha256"] != computed["checkpoint_sha256"]
    ):
        raise ValueError("The study and checkpoint do not agree")
    backup.mkdir(parents=True, exist_ok=True)
    (proof / "segments").mkdir(parents=True, exist_ok=True)
    fit.store(backup / f"{title}.zip", archive.read_bytes())
    fit.store(proof / "segments" / f"{title}.json", document(receipt))
    fit.store(proof / f"studies-compact-{model}-{receipt['last']}.json", document(result))
    fit.store(proof / f"colab-{title}.json", document(current[0]))
    return computed


def validate_metadata(meta, model, records, *, local=False):
    """Tie an evaluation to the final inference state rather than a training log alone."""
    cfg = meta["config"]
    if (
        meta["method"] != model
        or meta["study"] != "sweep"
        or meta["step"] != fit.TARGET
        or meta["full_schedule"] is not False
        or (meta["device"], meta["precision"]) != ("mlx", "bf16")
        or cfg["name"] != model
        or cfg["steps"] != fit.TARGET
        or cfg["cells"] != 16000
        or cfg["prior"] != {"kind": "sweep", "omega": int(model[6:8]) / 100, "relabel": False}
        or cfg["seed"] != int(model[-1])
    ):
        raise ValueError("Different training plan or evaluation environment")
    if records["profile"] != PROFILE or set(records["runs"]) != {model}:
        raise ValueError("Different model proof")
    trained = records["runs"][model]
    state = trained["states"][f"model-{fit.TARGET}.pt"]
    saved = trained["states"]["latest.pt"]
    if (
        not trained["complete"]
        or not trained["schedule_verified"]
        or any(trained["last"][k] != meta[k] for k in ("step", "tasks", "cells"))
        or not saved["optimizer_verified"]
        or state["model"] != saved["model"]
        or meta["sha256"] != state["model"]
        or meta["history"] != state["history"]
        or not state["history"]
    ):
        raise ValueError("Evaluation and verified training tensors differ")
    if local:
        from scripts.omega_local import inspect
        from scripts.omega_plan import design

        device = inspect(records, model, fit.TARGET)
        if records.get("local_training") != device or cfg != design(model)[0]:
            raise ValueError("Unexpected local provenance or schedule")
    elif "local_training" in records or any(
        h["hardware"] != "NVIDIA L4" or h["precision"] != "bf16" or h.get("device", "cuda") != "cuda"
        for h in state["history"]
    ):
        raise ValueError("Evaluation and verified training tensors differ")


def evaluation_source(model, src, local):
    """Require one unambiguous training source for each weight and seed."""
    relative = Path("sweep") / f"{model}.jsonl"
    if local is not None and (local / "compact/results" / relative).is_file():
        if (src / relative).exists():
            raise ValueError(f"Two test sources for {model}. Keep both networks separate.")
        return local / "compact/results", True
    return src, False


def freeze(dest, references, *, src=SOURCE, proof=PROOF, work=WORK, local=None):
    """Copy only complete 3,000-case sweeps with the same cases as the 2,000-step fits."""
    from scripts.budget_panel import put, selected
    from scripts.check_runs import audit
    from selectpfn.data import grid

    keys = [c.key for c in grid("sweep", 100)]
    if len(set(keys)) != 3000:
        raise ValueError("Expected 30 cells and 100 repetitions")
    summary = {}
    for model in fit.ORDER:
        origin, apple = evaluation_source(model, src, local)
        if not (origin / "sweep" / f"{model}.jsonl").is_file():
            continue
        # A concurrent evaluation can be in the middle of appending one case.
        with (origin / "sweep" / f"{model}.jsonl").open("rb") as f:
            if sum(line.endswith(b"\n") for line in f) < len(keys):
                continue
        meta, rows = selected(origin, "sweep", model, keys, strict=True)
        if list(rows) != keys[: len(rows)]:
            raise ValueError("Unexpected compact grid order")
        if len(rows) < len(keys):
            continue
        title = identity(model, fit.TARGET)
        if apple:
            from scripts.omega_local import proof_file

            state = read(proof / proof_file(model, fit.TARGET))
            logroot = local
            logs = ("training.jsonl",)
        else:
            state = read(proof / f"studies-compact-{model}-{fit.TARGET}.json")
            logroot = work / title
            logs = fit.LOGS
        validate_metadata(meta, model, state, local=apple)
        other, reference = selected(references, "sweep", model, keys, strict=True)
        if other["step"] != 2000 or list(reference) != keys:
            raise ValueError("Expected the complete, separately trained 2,000-step reference")
        digest = hashlib.sha256()
        for key in keys:
            a, b = json.loads(rows[key]), json.loads(reference[key])
            if (
                a["fingerprint"] != b["fingerprint"]
                or a["active"] != b["active"]
                or a["model"] != meta["sha256"][:16]
                or a["step"] != fit.TARGET
            ):
                raise ValueError("Different test data or inference weights")
            digest.update(document([key, a["fingerprint"], a["active"]]))
        folder = Path(PROFILE) / "checkpoints" / model
        config = read(logroot / folder / "config.json")
        if config != meta["config"]:
            raise ValueError("Evaluation configuration differs from the checked run")
        for filename in ("config.json", *logs):
            path = folder / filename
            source = logroot / path
            if fit.digest(source) != state["files"][path.as_posix()]:
                raise ValueError("A training log changed")
            output = dest.parent / "omega-training" / path
            output.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, output)
        put(dest, "sweep", model, meta, rows)
        summary[model] = dict(
            hardware=meta["history"][0]["hardware"],
            cases=len(rows),
            model_sha256=meta["sha256"],
            grid_sha256=digest.hexdigest(),
            archive_sha256=state["sha256"],
        )
    if summary:
        if len({s["grid_sha256"] for s in summary.values()}) != 1:
            raise ValueError("The test grids differ across models")
        result = audit(dest, verify_rounding=True)
        if result["counters"]["records"] != 3000 * len(summary):
            raise ValueError("Changed compact records")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(ingest(args.archive, args.receipt, args.sha256), allow_nan=False))
