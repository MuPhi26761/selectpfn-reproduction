"""Restore a SHA-256 verified Colab segment including parallel controls into a fresh host.

Use only the original export from a trusted training session. The compact single-model
resume ZIP uses selectpfn.transfer instead. This utility never modifies old trials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

if __package__:
    from .check_colab import verify
else:
    from check_colab import verify

CONTROL = re.compile(
    r"(?P<group>knockoff|numerics|known|low|response|main)/"
    r"(?P<method>rf|gp|lasso|enet|scad|mcp|bart|dart|lassonet|group|sparse|gpard)"
    r"(?:\.meta\.json|\.jsonl)"
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore(archive, work, sha256, profile="paper", name="main-0"):
    if not re.fullmatch(r"[a-z0-9-]+", name) or profile not in ("short", "compact", "paper"):
        raise ValueError("Unexpected run name or profile")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256) or digest(archive) != sha256:
        raise ValueError("The export checksum is different")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as path:
        stage = Path(path)
        # Reconstruct the sampling schedule from scratch and verify the full optimizer state.
        result = verify(archive, profile, name, work=stage)
        if result["archive_sha256"] != sha256:
            raise ValueError("The export changed")
        run = Path(profile) / "checkpoints" / name
        controls = Path("cloud-controls/results")
        restored = {}
        with zipfile.ZipFile(archive) as z:
            for src in z.namelist():
                if src == f"{run}/performance.jsonl":
                    (stage / src).write_bytes(z.read(src))
                    continue
                if not src.startswith((f"{profile}/results/", "cloud-controls/results/")):
                    continue
                suffix = src.split("/", 2)[2]
                match = CONTROL.fullmatch(suffix)
                if not match:
                    raise ValueError(f"Unknown control {src}. Use a training export with controls only.")
                dst = stage / controls / suffix
                dst.parent.mkdir(parents=True, exist_ok=True)
                payload = z.read(src)
                if dst.exists():
                    raise ValueError(f"Duplicate control {src}")
                if dst.suffix == ".jsonl":
                    if payload and not payload.endswith(b"\n"):
                        raise ValueError("Interrupted control log")
                    keys = set()
                    for line in payload.splitlines():
                        row = json.loads(line)
                        if row["key"] in keys or row.get("method", match["method"]) != match["method"]:
                            raise ValueError(f"Conflicting record in {src}")
                        keys.add(row["key"])
                    restored[suffix] = len(keys)
                else:
                    json.loads(payload)
                dst.write_bytes(payload)
        pending = []
        for rel in (run, controls):
            old, new = work / rel, stage / rel
            if not new.is_dir():
                continue
            if old.exists() or old.is_symlink():
                files = list(old.rglob("*"))
                destinations = {f.relative_to(old) for f in files if f.is_file()}
                if (
                    old.is_symlink()
                    or any(f.is_symlink() or f.name == "PAUSE" for f in files)
                    or destinations != {f.relative_to(new) for f in new.rglob("*") if f.is_file()}
                    or any(digest(new / f) != digest(old / f) for f in destinations)
                ):
                    raise FileExistsError(f"Use a fresh session. Refusing to replace {old}.")
            else:
                pending.append(rel)
        for rel in pending:
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            os.rename(stage / rel, work / rel)
    return dict(model=name, **result["last"], controls=restored, checkpoint=result["checkpoint_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--profile", default="paper")
    parser.add_argument("--name", default="main-0")
    print(json.dumps(restore(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
