"""Time-limited multi-model training and evaluation. No persistent background processes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from selectpfn.evaluate import PREDICT, STUDIES, recommended
from selectpfn.budget import PANELS
from selectpfn.plan import PROFILES, REGISTRY, profile_options
from selectpfn.train import config, milestones

if __package__:
    from .colab_segment import available_cpus, start_cpu
else:
    from colab_segment import available_cpus, start_cpu


def ordering():
    priority = ["main-0", "large", "gp", "knockoff", "ablation", "main-1", "main-2", "gp-large"]
    return priority + [m for m in REGISTRY if m not in priority]


def options_for(record, slot):
    if slot in ("evaluate", "all"):
        return record
    if slot == "ranking":
        return tuple(st for st in record if st not in PREDICT and st != "gp")
    if slot == "prediction":
        return tuple(st for st in record if st in PREDICT or st == "gp")
    return ()


def pipeline(a):
    """Evaluate every checkpoint as it becomes available, including both GP phases."""
    plan = argparse.Namespace(**{**vars(a), "stage": "all", "dry_run": True})
    commands = dict(jobs(plan))
    runs = ordering() if a.models == "all" else a.models.split(",")
    for name in runs:
        cfg = config(name, **profile_options(a.profile, name))
        dest = a.work / a.profile / "checkpoints" / name
        train = commands.get("train/" + name)
        if any(dest.glob("*.pt")) and not (dest / "config.json").exists():
            raise ValueError(f"Missing configuration for {name}")
        if (dest / "config.json").exists() and json.loads((dest / "config.json").read_text()) != cfg:
            raise ValueError(f"Different configuration for {name}")
        targets = milestones(cfg)
        if train and any((dest / f"model-{k}.pt").exists() for k in targets):
            if not (dest / "latest.pt").is_file():
                raise ValueError(f"Missing optimizer checkpoint for {name}")
        for pos in targets:
            ckpt = dest / f"model-{pos}.pt"
            if not ckpt.is_file():
                if not train:
                    raise ValueError(f"Missing milestone {ckpt}")
                yield f"train/{name}/{pos}", [*train, "--stop-after", pos]
                if not a.dry_run and not ckpt.is_file():
                    # The time limit can arrive in the middle of any phase.
                    print(f"Resume training from {dest} before evaluation", flush=True)
                    return
            key = f"evaluate/{name}/{pos}"
            if key in commands:
                yield key, commands[key]


def jobs(a):
    if a.stage == "pipeline":
        yield from pipeline(a)
        return
    base = a.work / a.profile
    runs = ordering() if a.models == "all" else a.models.split(",")
    if len(set(runs)) != len(runs) or not set(runs) <= set(REGISTRY):
        raise ValueError(f"Unknown or repeated models {runs}")
    if a.studies != "auto":
        requested = a.studies.split(",")
        if not set(requested) <= set(STUDIES) or len(requested) != len(set(requested)):
            raise ValueError("Unknown or repeated studies")
        compatible = {s for name in runs for s in options_for(recommended(name), a.stage)}
        if a.stage != "train" and not set(requested) <= compatible:
            raise ValueError(f"No compatible run at this stage for {set(requested) - compatible}")
    if a.stage in ("train", "all"):
        for name in runs:
            opts = profile_options(a.profile, name)
            cfg = config(name, **opts)
            dest = base / "checkpoints" / name
            if (dest / f"model-{cfg['steps']}.pt").is_file() and (dest / "config.json").is_file():
                if json.loads((dest / "config.json").read_text()) != cfg:
                    raise ValueError("Mismatched config")
                continue
            if a.auto_memory and a.device == "cuda":
                command = [
                    Path(__file__).with_name("colab_segment.py"),
                    "--work",
                    a.work,
                    "--profile",
                    a.profile,
                    "--run",
                    name,
                    "--workers",
                    a.workers,
                    "--log-every",
                    100,
                    "--save-every",
                    a.save_every,
                    "--micro-cells",
                    a.micro_cells,
                    "--memory",
                ]
                yield "train/" + name, command
                continue
            command = [
                "-m",
                "selectpfn.train",
                name,
                "--folder",
                dest,
                "--device",
                a.device,
                "--workers",
                a.workers,
                "--save-every",
                a.save_every,
                "--log-every",
                100,
                "--micro-cells",
                a.micro_cells,
                "--checkpoint-cells",
                a.checkpoint_cells,
            ]
            for k, v in opts.items():
                command += ["--" + k.replace("_", "-"), v]
            yield "train/" + name, command
    if a.stage in ("all", "evaluate", "ranking", "prediction"):
        for name in runs:
            opts = profile_options(a.profile, name)
            dest = base / "checkpoints" / name
            for pos in milestones(config(name, **opts)):
                ckpt = dest / f"model-{pos}.pt"
                studies = options_for(recommended(name), a.stage)
                if a.studies != "auto":
                    studies = tuple(x for x in a.studies.split(",") if x in studies)
                if not studies:
                    continue
                if not ckpt.is_file() and not a.dry_run:
                    print("Waiting for completed checkpoint", ckpt, flush=True)
                    continue
                evaluator = (
                    [Path(__file__).with_name("fast_eval.py")]
                    if a.fast_draws and any(s in PREDICT or s == "gp" for s in studies)
                    else ["-m", "selectpfn.evaluate"]
                )
                command = [
                    *evaluator,
                    "--checkpoint",
                    ckpt,
                    "--root",
                    base / "results",
                    "--study",
                    ",".join(studies),
                    "--device",
                    a.device,
                    "--draws",
                    64,
                    "--precision",
                    a.precision,
                    "--max-cells",
                    a.max_cells,
                    "--packed",
                ]
                if a.limit:
                    command += ["--limit", a.limit]
                if getattr(a, "panel", "paper") != "paper":
                    command += ["--panel", a.panel]
                yield f"evaluate/{name}/{pos}", command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "--stage",
        choices=["all", "pipeline", "train", "evaluate", "ranking", "prediction"],
        default="train",
    )
    p.add_argument("--profile", choices=list(PROFILES), default="short")
    p.add_argument("--panel", choices=PANELS, default="paper")
    p.add_argument("--models", default="all")
    p.add_argument("--studies", default="auto")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--max-cells", type=int, default=240000)
    p.add_argument(
        "--fast-draws",
        action="store_true",
        help="Use the CPU inverse CDF kernel when a C++17 compiler is available.",
    )
    p.add_argument(
        "--auto-memory",
        action="store_true",
        help="Scale CUDA activation checkpointing with model depth, width and VRAM.",
    )
    p.add_argument("--micro-cells", type=int, default=60000)
    p.add_argument("--checkpoint-cells", type=int, default=80000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--controls", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.limit and a.panel != "paper":
        p.error("Use either --panel or --limit")
    if (
        a.minutes <= 0
        or a.workers < 0
        or min(a.save_every, a.max_cells, a.micro_cells, a.checkpoint_cells) <= 0
    ):
        p.error("Invalid resource limits")
    groups = {k: int(v) for k, v in (s.split("=") for s in a.controls.split(",") if s)}
    if not groups.keys() <= {"lassonet", "rf", "linear", "trees", "native", "exact"} or any(
        v < 1 for v in groups.values()
    ):
        p.error("Unrecognized CPU control")
    if "trees" in groups and "linear" in groups:
        p.error("Use a single R group to prepare R packages")
    cap = available_cpus()
    if groups and sum(groups.values()) + a.workers + 1 > cap:
        print(
            "Reserving CPUs for training on this smaller host. Extra CPU comparison groups skipped.",
            flush=True,
        )
        groups = {}
    print(f"CPU capacity {cap}, data workers {a.workers}, CPU controls {groups}", flush=True)
    end = time.monotonic() + a.minutes * 60
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    with ThreadPoolExecutor(max(1, len(groups))) as cpu:
        futures = (
            []
            if a.dry_run
            else [cpu.submit(start_cpu, k, n, a.work / "cloud-controls", end) for k, n in groups.items()]
        )
        for key, cmd in jobs(a):
            remaining = (end - time.monotonic()) / 60
            if remaining <= 0.12:
                print("Reached segment time limit", flush=True)
                break
            print(f"Starting {key} | {remaining:.1f} minutes remaining", flush=True)
            command = [sys.executable, "-u", *map(str, cmd), "--minutes", str(remaining)]
            if a.dry_run:
                print(" ".join(command), flush=True)
            else:
                subprocess.run(command, check=True)
        for job in futures:
            job.result()
    print("Segment complete", flush=True)


if __name__ == "__main__":
    main()
