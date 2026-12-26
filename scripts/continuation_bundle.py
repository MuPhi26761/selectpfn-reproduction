"""Portable small-batch continuation checkpoints, distinct from ordinary training bundles."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

import torch

from scripts.main_continuation import DEST, audit, digest
from selectpfn.budget import record_count
from selectpfn.evaluate import COMMON, PREDICT, state_hash
from selectpfn.train import init_net

BASE = "checkpoints/main-0"
REQUIRED = {BASE + "/" + n for n in ("latest.pt", "training.jsonl", "config.json")}
ALLOWED = REQUIRED | {f"results/{s}/main-0.{ext}" for s in COMMON for ext in ("meta.json", "jsonl")}
MAX = 285_000_000


def inspect(root):
    state = torch.load(root / BASE / "latest.pt", map_location="cpu", weights_only=True)
    proof = audit(root / BASE, state)
    net = init_net(state["config"])
    net.load_state_dict(state["model"], strict=True)
    proof.update(weights=state_hash(net), evaluated={})
    for study in COMMON:
        rows = root / "results" / study / "main-0.jsonl"
        meta = rows.with_suffix(".meta.json")
        if not meta.is_file() and not rows.is_file():
            continue
        if not proof["complete"] or not meta.is_file():
            raise ValueError("Only final model evaluations can be transferred")
        header = json.loads(meta.read_text())
        wanted = dict(
            study=study,
            method="main-0",
            sha256=proof["weights"],
            step=state["step"],
            config=state["config"],
            cells=state["cells"],
            tasks=state["tasks"],
            full_schedule=False,
            draws=64 if study in PREDICT else None,
        )
        if any(header.get(k) != v for k, v in wanted.items()) or header["history"] != state["history"]:
            raise ValueError("The result file and checkpoint do not correspond")
        seen = set()
        if rows.exists():
            with rows.open() as f:
                for line in f:
                    r = json.loads(line)
                    if (
                        r["key"] in seen
                        or not line.endswith("\n")
                        or r["model"] != proof["weights"][:16]
                        or r["step"] != state["step"]
                        or r["method"] != "main-0"
                    ):
                        raise ValueError("Duplicate, incomplete or mismatched result")
                    seen.add(r["key"])
        if len(seen) > record_count(study, "paper"):
            raise ValueError("Too many cases")
        proof["evaluated"][study] = len(seen)
    return proof


def restore(archive, sha, target):
    if target.exists() or target.is_symlink():
        raise FileExistsError("Restore to a new folder")
    if archive.stat().st_size > MAX or digest(archive.read_bytes()) != sha:
        raise ValueError("Wrong archive or digest")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp) / "restored"
        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
            if (
                len(names) != len(z.infolist())
                or not REQUIRED <= names <= ALLOWED
                or sum(p.file_size for p in z.infolist()) > MAX
            ):
                raise ValueError("Unexpected archive layout")
            for name in sorted(names):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(z.read(name))
        proof = inspect(root)
        if target.exists():
            raise FileExistsError(target)
        root.rename(target)
    return proof


def snapshot(source, target):
    """Read the atomic state once, then take the log up to that same step."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp)
        frozen = tmp / "frozen"
        folder = frozen / BASE
        folder.mkdir(parents=True)
        for name in ["latest.pt", "config.json"]:
            (folder / name).write_bytes((source / BASE / name).read_bytes())
        state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        with (
            (source / BASE / "training.jsonl").open("rb") as f,
            (folder / "training.jsonl").open("wb") as out,
        ):
            for line in f:
                if not line.endswith(b"\n") or json.loads(line)["step"] > state["step"]:
                    break
                out.write(line)
        if state["step"] == state["config"]["steps"]:
            for name in sorted(ALLOWED - REQUIRED):
                src = source / name
                if src.is_file():
                    dest = frozen / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(src.read_bytes())
        path = tmp / "snapshot.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name in sorted(ALLOWED):
                if (frozen / name).exists():
                    entry = zipfile.ZipInfo(name, date_time=(2026, 10, 21, 0, 0, 0))
                    z.writestr(entry, (frozen / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        sha = digest(path.read_bytes())
        checked = restore(path, sha, tmp / "roundtrip")
        os.replace(path, target)
    target.with_suffix(".zip.sha256").write_text(f"{sha}  {target.name}\n")
    return dict(archive=target.name, sha256=sha, **checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEST.parent.parent)
    parser.add_argument("--out", type=Path, default=Path("output/checkpoints/SelectPFN-continuation.zip"))
    parser.add_argument(
        "--proof", type=Path, default=Path("output/verification/continuation-transfer.json")
    )
    opt = parser.parse_args()
    torch.set_num_threads(1)
    summary = snapshot(opt.root, opt.out)
    opt.proof.parent.mkdir(parents=True, exist_ok=True)
    opt.proof.write_text(json.dumps(summary, indent=2) + "\n")
    print("Restored", summary["step"], "of 80000", summary["sha256"], summary["evaluated"])
