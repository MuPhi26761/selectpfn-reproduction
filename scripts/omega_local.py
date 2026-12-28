"""Verify an Apple GPU fallback for the 40,000-update interaction experiment.

Colab receipts remain exclusive to the corresponding L4 training runs. The
local branch has its own archives, metadata, evaluation directory and logs.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path

from scripts.omega_fit import ORDER, TARGET, digest, store
from scripts.omega_plan import design

WORK = Path("runs/omega-mlx")
DATA = WORK / "compact/results"
BACKUP = Path("output/checkpoints/omega-mlx")
PROOF = Path("output/verification")


def apple_history(history, step):
    """Keep local BF16 training distinct from CUDA and mixed-device runs."""
    starts = [s.get("first_step") for s in history]
    if (
        not starts
        or any(type(n) is not int or not 1 <= n <= step for n in starts)
        or starts[0] != 1
        or starts != sorted(set(starts))
        or len({s.get("hardware") for s in history}) != 1
        or any(
            s.get("device") != "mlx"
            or not str(s.get("hardware")).startswith("Apple M")
            or not str(s.get("library")).startswith("mlx ")
            or s.get("precision") != "bf16"
            or s.get("micro_cells") != 30000
            or s.get("checkpoint_cells") != 50000
            for s in history
        )
    ):
        raise ValueError("Check the Apple GPU settings and resume points")
    return history[0]["hardware"]


def proof_file(model, step):
    if model not in ORDER or type(step) is not int or not 1 <= step <= TARGET:
        raise ValueError("Invalid local Table 6 run")
    return f"studies-compact-mlx-{model}-{step}.json"


def archive(work, model, step):
    from scripts.bundle_models import capture

    proof_file(model, step)
    prefix = Path("compact/checkpoints") / model
    files = capture(work, "compact", model)
    if step == TARGET:
        files["latest.pt"] = (work / prefix / "latest.pt").read_bytes()
    if json.loads(files["config.json"]) != design(model)[0]:
        raise ValueError("Unexpected Table 6 schedule")
    if json.loads(files["training.jsonl"].splitlines()[-1])["step"] != step:
        raise ValueError("Requested revision is not the saved checkpoint")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, value in sorted(files.items()):
            member = zipfile.ZipInfo((prefix / name).as_posix(), (2026, 10, 21, 0, 0, 0))
            z.writestr(member, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
    return buf.getvalue()


def inspect(proof, model, step):
    proof_file(model, step)
    if proof["profile"] != "compact" or set(proof["runs"]) != {model}:
        raise ValueError("An archive must contain one compact Table 6 run")
    run = proof["runs"][model]
    state = run["states"]["latest.pt"]
    if (
        not run["schedule_verified"]
        or not state["optimizer_verified"]
        or run["steps"] != TARGET
        or run["last"]["step"] != step
        or state["step"] != step
        or run["last"]["seconds"] != state["train_seconds"]
        or run["complete"] is not (step == TARGET)
    ):
        raise ValueError("Inconsistent local training journal")
    device = apple_history(state["history"], step)
    if step == TARGET:
        final = run["states"][f"model-{step}.pt"]
        if any(final[k] != state[k] for k in ("model", "history", "step", "train_seconds")):
            raise ValueError("Local training and inference tensors differ")
    return device


def save(model, step, *, work=WORK, backup=BACKUP, proof=PROOF):
    from scripts.check_studies import restore
    from scripts.omega_records import document

    filename = proof_file(model, step)
    content = archive(work, model, step)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / filename.replace(".json", ".zip")
        path.write_bytes(content)
        sha = digest(path)
        result = restore(path, "compact", sha, root / "verify")
        device = inspect(result, model, step)
    result.update(archive=path.name, local_training=device)
    backup.mkdir(parents=True, exist_ok=True)
    proof.mkdir(parents=True, exist_ok=True)
    store(backup / path.name, content)
    store(backup / (path.name + ".sha256"), f"{sha}  {path.name}\n".encode())
    store(proof / filename, document(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ORDER)
    parser.add_argument("--step", type=int, default=TARGET)
    args = parser.parse_args()
    result = save(args.model, args.step)
    print(result["archive"], result["sha256"], result["local_training"])


if __name__ == "__main__":
    main()
