"""The complete inventory of evaluation and numerical jobs, including absent files."""

from __future__ import annotations

import shlex
from collections import Counter

from .aggregate import expected
from .bench import STUDIES
from .evaluate import recommended
from .numerics import NUMERIC_N
from .train import REGISTRY, config, milestones


def benchmark_plan():
    # The GP pretraining result and the long continuation are snapshots of the same optimizer run.
    # Each tuple is a separate evaluation file. Some benchmark datasets can be shared across files.
    for model in REGISTRY:
        for step in milestones(config(model)):
            name = model
            if model == "gp":
                name = "gp-25k" if step == 25000 else "gp-100k"
            for study in recommended(name):
                yield study, name, "evaluate", model, step
    for study, names in STUDIES.items():
        for method in names.split():
            yield study, method, "baselines", "", None
    for method in ["rf", "lasso"]:
        yield "knockoff", method, "controls", "", None
    for method in NUMERIC_N:
        yield "numerics", method, "numerics", "", None


def command(study, method, stage, model, step):
    if stage == "evaluate":
        return shlex.join(
            [
                "python",
                "-m",
                "selectpfn.evaluate",
                "--root",
                "runs/paper/results",
                "--checkpoint",
                f"runs/paper/checkpoints/{model}/model-{step}.pt",
                "--study",
                study,
                "--draws",
                "64",
                "--packed",
                "--max-cells",
                "320000",
            ]
        )
    args = ["python", "-m", "selectpfn.plan", "--work", "runs", "--profile", "paper", "--stage", stage]
    if stage == "numerics":
        args += ["--study", method]
    else:
        args += ["--study", study, "--methods", method]
    return shlex.join(args)


def job_inventory(status):
    seen = set()
    for study, method, stage, model, step in benchmark_plan():
        key = study, method
        if key in seen:
            raise RuntimeError(f"Duplicated job {key}")
        seen.add(key)
        info = status.get(key, {})
        n = info.get("records", 0)
        goal = expected(*key)
        if goal != info.get("expected", goal) or n > goal:
            raise ValueError(f"Unexpected grid size at {key}")
        full = not info.get("reduced", False)
        if model:
            full = full and info.get("full_schedule") is True and info.get("step") == step
        if n == 0:
            progress = "missing"
        elif not full:
            progress = "reduced"
        elif n < goal:
            progress = "partial"
        else:
            progress = "complete"
        yield dict(
            study=study,
            method=method,
            stage=stage,
            model_run=model,
            required_step=step,
            observed_step=info.get("step"),
            records=n,
            expected=goal,
            remaining_at_paper_scale=goal - int(full) * n,
            status=progress,
            cli_for_fresh_paper_run=command(study, method, stage, model, step),
        )


def job_summary(rows):
    return dict(
        grids=len(rows),
        grids_by_status=dict(Counter(r["status"] for r in rows)),
        required_records=sum(r["expected"] for r in rows),
        remaining_at_paper_scale=sum(r["remaining_at_paper_scale"] for r in rows),
    )


def training_plan():
    for name in REGISTRY:
        cfg = config(name)
        train_args = [
            "python",
            "-m",
            "scripts.colab_segment",
            "--profile",
            "paper",
            "--work",
            "runs",
            "--run",
            name,
            "--device",
            "cuda",
            "--workers",
            "3",
            "--micro-cells",
            "380000",
            "--memory",
            "--minutes",
            "60",
        ]
        yield dict(
            model_run=name,
            steps=cfg["steps"],
            seed=cfg["seed"],
            prior=cfg["prior"]["kind"],
            interaction_mass=cfg["prior"]["omega"] if cfg["prior"]["kind"] == "sweep" else None,
            width=cfg["model"]["width"],
            layers=cfg["model"]["layers"],
            heads=cfg["model"]["heads"],
            cells_per_step=cfg["cells"],
            milestones=" ".join(map(str, milestones(cfg))),
            cli_for_one_hour_segment=shlex.join(train_args),
        )
