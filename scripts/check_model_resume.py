"""Verify an exported multi-run bundle with an actual, disposable CPU training step."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from scripts.check_studies import restore, verify_run
from selectpfn.plan import PROFILES
from selectpfn.report import dump
from selectpfn.train import train
from selectpfn.transfer import validate


def exercise(archive, digest, profile, names=None):
    info = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "test"
        check = restore(archive, profile, digest, root)
        for name, run in check["runs"].items():
            if names and name not in names:
                continue
            folder = root / profile / "checkpoints" / name
            if run["complete"]:
                info[name] = dict(step=run["last"]["step"], complete=True, original_verified=True)
                continue
            file = folder / "latest.pt"
            base = validate(file.read_bytes(), profile, name)
            start = base["step"]
            train(
                base["config"],
                folder,
                device="cpu",
                precision="fp32",
                workers=0,
                micro_cells=30000,
                stop_after=start + 1,
            )
            final = validate(file.read_bytes(), profile, name)
            verified, _ = verify_run(folder, profile)
            if final["history"][:-1] != base["history"] or final["step"] != start + 1:
                raise ValueError(f"Bad continuation for {name}")
            changed = sum(not torch.equal(p, final["model"][k]) for k, p in base["model"].items())
            if not changed:
                raise ValueError(f"No parameter change on continuation for {name}")
            info[name] = dict(
                step=start,
                complete=False,
                source_device=base["history"][-1]["device"],
                test_device=final["history"][-1]["device"],
                changed_tensors=changed,
                parameters=len(base["model"]),
                test_step=final["step"],
                tasks_added=final["tasks"] - base["tasks"],
                cells_added=final["cells"] - base["cells"],
                schedule_verified=verified["schedule_verified"],
            )
    if not info or (names and set(info) != set(names)):
        raise ValueError("Selected runs are unavailable")
    return dict(
        archive_sha256=digest,
        profile=profile,
        results=info,
        temporary_updates_discarded=True,
        original_runs_unchanged=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--models")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    results = exercise(
        args.archive, args.sha256, args.profile, args.models.split(",") if args.models else None
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    dump(args.out, results)
    print(results, flush=True)
