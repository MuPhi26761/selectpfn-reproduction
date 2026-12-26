"""Make a resumable SelectPFN_Studies ZIP from one or more local training directories.

Only parameters, optimizer tensors, configurations and training logs are
included. Results remain separate to avoid mixing inference devices.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

from scripts.check_studies import checksum, restore
from selectpfn.plan import PROFILES, profile_options
from selectpfn.report import dump
from selectpfn.train import REGISTRY, config, milestones
from selectpfn.transfer import validate


def capture(directory, profile, name):
    """Freeze a single model at an atomic training checkpoint."""
    folder = directory / profile / "checkpoints" / name
    cfg = config(name, **profile_options(profile, name))
    if json.loads((folder / "config.json").read_text()) != cfg:
        raise ValueError(f"Different configuration for {name}")
    final = folder / f"model-{cfg['steps']}.pt"
    training = not final.is_file()
    chosen = folder / "latest.pt" if training else final
    raw = chosen.read_bytes()
    state = validate(raw, profile, name, training=training)
    step = state["step"]
    if not training and step != cfg["steps"]:
        raise ValueError(f"Incorrect final step at {chosen}")
    files = {chosen.name: raw, "config.json": (folder / "config.json").read_bytes()}
    for k in milestones(cfg):
        checkpoint = folder / f"model-{k}.pt"
        if k <= step and checkpoint.name not in files:
            files[checkpoint.name] = checkpoint.read_bytes()
    lines = []
    with (folder / "training.jsonl").open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["step"] > step:
                break
            lines.append(line)
    if not lines or json.loads(lines[-1])["step"] != step:
        raise ValueError(f"Missing log at {step} for {name}. Wait for the next save and retry.")
    files["training.jsonl"] = b"".join(lines)
    return files


def bundle(work, profile, names, dest, proof):
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= set(REGISTRY)
        or profile not in PROFILES
    ):
        raise ValueError("Invalid run list or profile")
    work = Path(work)
    dest = Path(dest)
    if dest.suffix != ".zip":
        raise ValueError("Use a .zip extension")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        f = Path(tmp) / "models.zip"
        with zipfile.ZipFile(
            f, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True
        ) as z:
            for name in sorted(names):
                for member, data in sorted(capture(work, profile, name).items()):
                    entry = zipfile.ZipInfo(
                        f"{profile}/checkpoints/{name}/{member}", (2026, 10, 21, 0, 0, 0)
                    )
                    z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
        digest = checksum(f)
        summary = restore(f, profile, digest, Path(tmp) / "restore")
        if set(summary["runs"]) != set(names):
            raise ValueError("Model list changed during assembly")
        os.replace(f, dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n")
    summary.update(archive=dest.name, sha256=digest)
    if proof:
        Path(proof).parent.mkdir(exist_ok=True, parents=True)
        dump(proof, summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("runs"))
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--proof", type=Path)
    args = p.parse_args()
    choice = args.models.split(",")
    if choice == ["all"]:
        choice = sorted(
            f.name for f in (args.work / args.profile / "checkpoints").glob("*") if f.name in REGISTRY
        )
    v = bundle(args.work, args.profile, choice, args.out, args.proof)
    print(v["archive"], v["sha256"])
    for key, run in v["runs"].items():
        print(key, run["last"]["step"], run["last"]["tasks"], "completed" if run["complete"] else "partial")
