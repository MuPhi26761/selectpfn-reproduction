"""Run one stage or the complete study across interruptible Colab sessions."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .bench import STUDIES
from .budget import PANELS, control_panel, repetitions
from .train import REGISTRY, config, milestones

PROFILES = {
    "paper": dict(cells=350000),
    "compact": dict(cells=16000),
    # Match paper shapes and architecture. Only batch target and update count change.
    "budget": dict(cells=16000),
    "short": dict(cells=4096, max_p=100, max_rows=400),
    "check": dict(cells=1600, steps=12, max_p=20, max_rows=100, width=32, layers=2, heads=2, max_tasks=3),
}
NUMERICS = ("moments", "openml", "toy", "meta", "gp", "gpard", "dart", "audit")
STAGES = ("train", "evaluate", "controls", "baselines", "numerics", "report", "all")


def profile_options(profile, name):
    opts = PROFILES[profile].copy()
    if profile in ("short", "budget"):
        opts["steps"] = REGISTRY[name][3] // 20
    return opts


def configs(profile):
    return [config(name, **profile_options(profile, name)) for name in REGISTRY]


@dataclass
class Job:
    module: str
    args: list
    timed: bool = True

    def command(self):
        return [sys.executable, "-u", "-m", "selectpfn." + self.module, *[str(x) for x in self.args]]


def make_jobs(args):
    profile = args.profile
    checking = profile == "check"
    panel = getattr(args, "panel", None) or ("balanced" if profile == "budget" else "paper")
    if checking and panel != "paper":
        raise ValueError("The check profile uses fixed smoke test limits")
    requested = ["--panel", panel] if panel != "paper" else []

    def sample(study, method):
        task, use = control_panel(study, method, panel)
        return ["--reps", repetitions(task, use)] if task and use != "paper" else []

    if args.run != "all" and args.run not in REGISTRY:
        raise ValueError(args.run)
    path = Path(args.work) / profile
    weights = path / "checkpoints"
    output = path / "results"
    base = ["--root", output]
    shard = base + ["--shard", args.shard, "--shards", args.shards]
    draws = 4 if checking else 64
    runs = list(REGISTRY) if args.run == "all" else [args.run]
    stage = args.stage
    if stage == "all" and checking:
        # Keep the no-install quick check useful and self-contained on a fresh CPU.
        runs = [args.run] if args.run != "all" else ["main-0"]
    for name in runs:
        directory = weights / name
        opts = profile_options(profile, name)
        if stage in ("all", "train"):
            p = [
                name,
                "--folder",
                directory,
                "--device",
                args.device,
                "--workers",
                0 if checking else args.workers,
                "--save-every",
                4 if checking else args.save_every,
                "--log-every",
                4 if checking else args.log_every,
                "--precision",
                args.precision,
                "--micro-cells",
                args.micro_cells,
                "--checkpoint-cells",
                args.checkpoint_cells,
            ]
            for k, v in opts.items():
                p.extend(["--" + k.replace("_", "-"), v])
            if args.stop_after:
                p += ["--stop-after", args.stop_after]
            yield Job("train", p)
        if stage in ("all", "evaluate"):
            snapshots = milestones(config(name, **opts))
            for step in snapshots:
                ckpt = directory / f"model-{step}.pt"
                chosen = args.study if stage == "evaluate" and args.study != "auto" else "recommended"
                if checking and chosen == "recommended":
                    chosen = {"knockoff": "sign,knockoff", "gp": "gp", "gp-large": "gp"}.get(
                        name, "main,low,prediction"
                    )
                    if name.startswith("omega-"):
                        chosen = "sweep"
                extra = ["--limit", 2] if checking else []
                yield Job(
                    "evaluate",
                    [
                        *shard,
                        "--checkpoint",
                        ckpt,
                        "--device",
                        args.device,
                        "--study",
                        chosen,
                        "--draws",
                        draws,
                        *requested,
                        *extra,
                    ],
                )
    if stage == "controls" or (stage == "all" and not checking):
        for m in ["rf", "lasso"] if args.methods == "auto" else args.methods.split(","):
            yield Job(
                "evaluate", [*shard, "--method", m, "--study", "knockoff", "--jobs", args.jobs, *requested]
            )
    if stage in ("all", "baselines"):
        studies = (
            ["support"]
            if checking and stage == "all"
            else (list(STUDIES) if args.study == "auto" or stage == "all" else args.study.split(","))
        )
        for study in studies:
            methods = (
                STUDIES[study].split()
                if args.methods == "auto" or stage == "all"
                else args.methods.split(",")
            )
            for method in methods:
                if method not in STUDIES[study].split():
                    raise ValueError(f"{method} is not in {study}")
                count = 1 if method.startswith("tab_") or method == "linear" else args.jobs
                extra = ["--limit", 3] if checking else sample(study, method)
                yield Job("bench", [*shard, "--study", study, "--methods", method, "--jobs", count, *extra])
    if stage == "numerics" or (stage == "all" and not checking):
        for study in NUMERICS if args.study == "auto" or stage == "all" else args.study.split(","):
            if study not in NUMERICS:
                raise ValueError(study)
            extra = ["--limit", 2] if checking else sample("numerics", study)
            yield Job("numerics", [study, *shard, "--jobs", args.jobs, *extra])
    if stage in ("all", "report"):
        yield Job("report", [*base, "--out", path / "report", "--draws", 100 if checking else 2000], False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", default="runs", type=Path)
    p.add_argument("--profile", default="check", choices=list(PROFILES))
    p.add_argument("--panel", choices=PANELS, default=None)
    p.add_argument("--stage", default="all", choices=STAGES)
    p.add_argument("--run", default="main-0", choices=["all", *REGISTRY])
    p.add_argument("--study", default="auto")
    p.add_argument("--methods", default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--minutes", default=0.0, type=float)
    p.add_argument("--dry-run", action="store_true")
    for k, v in dict(
        workers=2,
        jobs=1,
        shard=0,
        shards=1,
        save_every=250,
        log_every=50,
        micro_cells=30000,
        checkpoint_cells=50000,
        stop_after=0,
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    a = p.parse_args(argv)
    if a.shards < 1 or a.shard < 0 or a.shard >= a.shards:
        p.error("Require 0 <= shard < shards.")
    if a.stage == "all" and a.stop_after:
        p.error("--stop-after is for train only. Evaluation needs a completed checkpoint.")
    if a.jobs < 1 or a.workers < 0 or min(a.save_every, a.log_every, a.micro_cells) < 1:
        p.error("Invalid execution settings")
    start = time.monotonic()
    work = a.work / a.profile
    jobs = list(make_jobs(a))
    for k, job in enumerate(jobs, 1):
        command = job.command()
        label = f"[{k}/{len(jobs)}]"
        remaining = a.minutes - (time.monotonic() - start) / 60
        if a.minutes > 0:
            if remaining <= 0:
                print("Session time budget reached. Rerun the same stage to continue.")
                return
            if job.timed:
                command += ["--minutes", str(remaining)]
        print(label, shlex.join(command), flush=True)
        if a.dry_run:
            continue
        if job.module == "evaluate" and "--checkpoint" in command:
            ckpt = Path(command[command.index("--checkpoint") + 1])
            if not ckpt.exists():
                raise FileNotFoundError(f"{ckpt} missing. Resume train using the same profile and model.")
        env = None
        if job.module == "bench" and "--methods" in command:
            method = command[command.index("--methods") + 1]
            if method in ("tab_perm", "tab_shap"):
                override = os.getenv(method.upper() + "_ENSEMBLE")
                if override:
                    if not override.isdigit() or int(override) < 1:
                        raise ValueError("Use a positive integer ensemble size")
                    env = dict(os.environ, TAB_ENSEMBLE=override)
        code = subprocess.call(command, env=env)
        if code == 75:
            print("Experiment paused. Resume once power is restored or the PAUSE file is removed.")
            return
        if code:
            raise subprocess.CalledProcessError(code, command)
        if job.module == "train":
            directory = Path(command[command.index("--folder") + 1])
            cfg = json.loads((directory / "config.json").read_text())
            if not (directory / f"model-{cfg['steps']}.pt").exists():
                print("Intermediate checkpoint saved. Resume the same command to continue.", flush=True)
                return
    if not a.dry_run:
        print("Stage finished.", work.resolve())


if __name__ == "__main__":
    main()
