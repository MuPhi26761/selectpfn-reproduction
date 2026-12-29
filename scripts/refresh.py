"""Freeze a checked Colab export, local comparisons and reduced runs for replay.

Run at project root with PYTHONPATH=. and a unique label, for example
python -m scripts.refresh 36662-review --export main-0-paper-36662
Use --resume for a frozen set of inputs whose downstream reports need rebuilding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts.package import BASE, RECORDS, checksum

OUTPUT = Path("output")
PROOF = OUTPUT / "verification"


def run(module, *args, dest=None):
    command = [sys.executable, "-u", "-m", module, *map(str, args)]
    print("Running", *command[3:], flush=True)
    if dest is None:
        subprocess.run(command, check=True)
    else:
        with dest.open("w") as f:
            subprocess.run(command, stdout=f, check=True)


def copy_finished(source, dest):
    """Ignore only a trailing unfinished record while a producer is appending."""
    if not source.is_dir():
        raise FileNotFoundError(source)
    dest.mkdir(parents=True)
    for file in sorted(source.rglob("*")):
        if file.suffix not in RECORDS or not file.is_file():
            continue
        if file.is_symlink() or not file.resolve().is_relative_to(source.resolve()):
            raise ValueError(file)
        data = file.read_bytes()
        if file.suffix == ".jsonl" and not data.endswith(b"\n"):
            data = data[: data.rfind(b"\n") + 1]
        if not data:
            continue
        target = dest / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def model_metadata(hold, profile):
    manifest = json.loads((PROOF / f"models-{profile}.json").read_text())
    archive = OUTPUT / "checkpoints" / f"SelectPFN-{profile}.zip"
    if manifest["profile"] != profile or manifest["sha256"] != checksum(archive):
        raise ValueError(f"{profile} model snapshot digest mismatch")
    with zipfile.ZipFile(archive) as z:
        for name, expected in manifest["files"].items():
            key = Path(name)
            if key.parts[:2] != (profile, "checkpoints") or ".." in key.parts:
                raise ValueError(name)
            if key.suffix in (".json", ".jsonl"):
                raw = z.read(name)
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError(name)
                path = hold / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
    return manifest["sha256"]


def control_source(source, has_models):
    """Accept both layouts used by the single-model notebook over time."""
    primary = source / "paper/results"
    separate = source / "cloud-controls/results"
    if has_models:
        if any(separate.glob("*/*.jsonl")):
            return separate
        # The model-only notebook does not carry earlier CPU baselines. Retain
        # the last complete control export and compare every method with local
        # data as usual. No neural output from this older export is used.
        return Path("runs/colab/main-0-paper-40388/paper/results")
    if any(separate.glob("*/*.jsonl")):
        if any(primary.glob("*/*.jsonl")):
            raise ValueError("An imported training export has two sets of comparison records")
        return separate
    return primary


def freeze(label, export, resume):
    root = Path("runs/combined") / label
    control = root / "results"
    small = root / "short-results"
    budget = root / "budget-results"
    hold = root / "supplements"
    host = PROOF / "hosts" / label
    source = Path("runs/colab") / export
    primary = source / "paper/results"
    has_models = export.startswith("studies-")
    marker = root / "frozen.json"
    if resume:
        saved = json.loads(marker.read_text())
        if saved["export"] != export or saved["short"] != checksum(
            OUTPUT / "checkpoints/SelectPFN-short.zip"
        ):
            raise ValueError("Choose a new label for changed exports")
        if saved.get("budget") and saved["budget"] != checksum(OUTPUT / "checkpoints/SelectPFN-budget.zip"):
            raise ValueError("Choose a new label for changed budget checkpoints")
    else:
        remote = control_source(source, has_models)
        root.mkdir(parents=True, exist_ok=False)
        tab_live = Path("runs/tab-prediction-5/results")
        tab_extension = (
            ["--prediction-extension", tab_live] if (tab_live / "prediction/tab_all.jsonl").exists() else []
        )
        from scripts import shap_panel

        if (shap_panel.ROOT / shap_panel.RELATIVE).is_file():
            tab_extension += ["--shap-extension", shap_panel.ROOT]
        run(
            "scripts.compare_hosts",
            remote,
            "--verify-rounding",
            "--snapshot",
            control,
            "--out",
            host,
            *tab_extension,
        )
        copy_finished(Path("runs/short/results"), small)
        copy_finished(Path("results/sensitivity"), hold / "sensitivity")
        trial = Path("runs/tree-replay/results")
        if trial.is_dir():
            copy_finished(trial, hold / "tree-replay")
        repeated = Path("runs/tab-replay/results")
        if repeated.is_dir():
            copy_finished(repeated, hold / "tab-replay")
        interim = Path("runs/interim/step-36662/results")
        if any(f.stat().st_size for f in interim.glob("*/main-0.jsonl")):
            copy_finished(interim, root / "interim-results")
        info = dict(export=export, controls=str(remote), short=model_metadata(hold, "short"))
        if (PROOF / "models-budget.json").is_file():
            if (PROOF / "budget_cloud.json").exists():
                from scripts.budget_cloud import freeze as freeze_cloud

                freeze_cloud(hold / "budget-colab")
                info["budget_colab"] = checksum(PROOF / "budget_cloud.json")
            info["budget"] = model_metadata(hold, "budget")
            run(
                "scripts.budget_panel",
                "--controls",
                control,
                "--response-replay",
                hold / "tab-replay",
                "--dest",
                budget,
                "--audit",
                host / "budget_audit.json",
            )
            if Path("runs/extended/results").is_dir():
                from scripts.extended_results import freeze as extend

                extended = extend(budget, Path("runs/extended/results"), hold / "extended")
                if extended:
                    (host / "extended_audit.json").write_text(json.dumps(extended, indent=2) + "\n")
                if (
                    (hold / "extended/response/main-0.jsonl").is_file()
                    and (hold / "tab-replay/response/tab_all.jsonl").is_file()
                    and (hold / "sensitivity/response_ranges.csv").is_file()
                ):
                    from scripts.response_identity import PLAN

                    (hold / "response-pairs.json").write_text(json.dumps(PLAN, indent=2) + "\n")
            if (
                Path("runs/omega-compact/results/sweep").is_dir()
                or Path("runs/omega-mlx/compact/results/sweep").is_dir()
            ):
                from scripts.omega_records import freeze as freeze_omega

                omega = freeze_omega(
                    hold / "omega-compact", hold / "extended", local=Path("runs/omega-mlx")
                )
                if omega:
                    (host / "compact_omega_audit.json").write_text(json.dumps(omega, indent=2) + "\n")
            if Path("runs/compact/checkpoints/gp/config.json").is_file():
                from scripts.gp_stages import freeze_compact

                (hold / "gp-study.json").write_text(
                    json.dumps(
                        dict(
                            task="gp",
                            panels=[500, 2000],
                            compact_milestones=[25000, 100000],
                            purpose="exploratory comparison of training length and batch size",
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                gp_results = Path("runs/compact/results")
                gp_colab = Path("runs/compact-eval/results")
                if any((gp_colab / "gp").glob("gp-*.jsonl")):
                    if any((gp_results / "gp").glob("gp-*.jsonl")):
                        raise ValueError("Separate local and Colab GP evaluations before freezing")
                    gp_results = gp_colab
                small_gp = freeze_compact(gp_results, hold / "gp-compact")
                if small_gp:
                    # The standalone Table 7 report needs only the enumerated posterior.
                    exact = control / "numerics/gp.jsonl"
                    copy = hold / "gp-compact/numerics/gp.jsonl"
                    copy.parent.mkdir(parents=True)
                    shutil.copyfile(exact, copy)
                    if checksum(exact) != checksum(copy):
                        raise ValueError("The exact posterior data changed during the copy")
                    info["gp_reference"] = checksum(copy)
                    (host / "compact_gp_audit.json").write_text(json.dumps(small_gp, indent=2) + "\n")
            if Path("runs/trajectory").is_dir():
                from scripts.checkpoint_grid import freeze as freeze_grid
                from scripts.draw_panel import freeze as freeze_draws
                from scripts.learning_curve import freeze as freeze_steps

                stages = freeze_steps(Path("runs/trajectory"), hold / "trajectory")
                extra_grid = freeze_grid(Path("runs/trajectory"), hold / "trajectory")
                if stages:
                    freeze_draws(hold / "trajectory")
                if extra_grid:
                    (host / "full_grid_audit.json").write_text(json.dumps(extra_grid, indent=2) + "\n")
                if stages:
                    (host / "trajectory_audit.json").write_text(json.dumps(stages, indent=2) + "\n")
                from scripts.tab_prediction import freeze as freeze_tab

                prediction = freeze_tab(
                    budget,
                    hold / "trajectory",
                    hold / "tab-prediction",
                    control,
                    Path("runs/extended/results"),
                    Path("runs/trajectory/step-80000/main-grid"),
                )
                if prediction:
                    (host / "tab_prediction_audit.json").write_text(json.dumps(prediction, indent=2) + "\n")
                from scripts.support_prediction import freeze as freeze_support_prediction

                support = freeze_support_prediction(
                    control,
                    Path("runs/ols-replay/results"),
                    budget,
                    hold / "trajectory",
                    hold / "support-prediction",
                    Path("runs/extended/results"),
                    Path("runs/trajectory/step-80000/main-grid"),
                )
                if support:
                    (host / "support_prediction_audit.json").write_text(
                        json.dumps(support, indent=2) + "\n"
                    )
        if has_models:
            from scripts.standard_pairs import eligible_final, plan

            if eligible_final(primary):
                (hold / "standard-pairs.json").write_text(json.dumps(plan(), indent=2) + "\n")
                from scripts import importance_pairs, prediction_training

                if (primary / "prediction/main-0.jsonl").is_file():
                    prediction_training.freeze(
                        budget, hold / "extended", Path("runs/extended/results"), hold / prediction_training.PLAN
                    )

                if all(
                    (budget / study / (spec["method"] + ".jsonl")).is_file()
                    for study, spec in importance_pairs.plan().items()
                ):
                    (hold / "importance-pairs.json").write_text(
                        json.dumps(importance_pairs.plan(), indent=2) + "\n"
                    )
                    from scripts import permutation_panel

                    permutation_panel.freeze(permutation_panel.ROOT, control, hold / "permutation-eight")
        marker.write_text(json.dumps(info, indent=2) + "\n")
    shutil.copyfile(host / "snapshot_audit.json", PROOF / "records.json")
    run("scripts.check_runs", "--root", small, "--verify-rounding", "--out", host / "short_audit.json")
    main = ["--root", primary, "--controls-root", control] if has_models else ["--root", control]
    return main, control, small, hold


def rebuild(label, export, resume, package):
    if Path.cwd() != BASE or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", label):
        raise ValueError("Run at the project root with a single alphanumeric label")
    if not re.fullmatch(r"main-0-paper-[0-9]+|studies-paper-[a-f0-9]{12}", export):
        raise ValueError("Use an imported paper training or study directory name")
    main, control, small, hold = freeze(label, export, resume)
    run("scripts.cloud_metrics")
    run("scripts.compute_usage")
    run(
        "scripts.runtime_budget",
        "--recorded",
        "--cap",
        150,
        "--reserve",
        8,
        dest=PROOF / "budget_usage.json",
    )
    run("scripts.stream_check")
    if (PROOF / "a100-local-inputs.json").exists():
        run("scripts.a100_report")
    run("selectpfn.report", *main, "--verify-rounding", "--out", OUTPUT / "report")
    if (hold / "standard-pairs.json").exists():
        from scripts import shap_panel

        if (control / shap_panel.RELATIVE).is_file() and (hold / "importance-pairs.json").exists():
            trial = shap_panel.compare(main[1], control)
            shap_panel.verify_report(trial, OUTPUT / "report/comparison.csv")
            print("Checked Table 3 and Table 20 SHAP controls", trial, flush=True)
        run(
            "scripts.calibration_panel",
            "--root",
            main[1],
            "--controls",
            control,
            "--report",
            OUTPUT / "report",
            "--tables",
            PROOF / "panels",
            "--optional",
            "--final",
        )
    run("scripts.knockoff_audit", "--root", control)
    run("scripts.design_contributions")
    with (PROOF / "report_ui.json").open("w") as f:
        subprocess.run(["node", "scripts/test_report.cjs"], stdout=f, check=True)
    run(
        "selectpfn.report",
        "--root",
        small,
        "--controls-root",
        control,
        "--verify-rounding",
        "--out",
        OUTPUT / "short",
    )
    extra = []
    early = control.parent / "interim-results"
    if early.exists():
        dest = OUTPUT / "interim"
        evidence = PROOF / "hosts" / label / "interim_audit.json"
        run("scripts.check_runs", "--root", early, "--verify-rounding", "--out", evidence)
        run("scripts.interim", "--root", early)
        run("scripts.paired_prediction", "--root", early, "--controls", control, "--optional")
        run(
            "selectpfn.report",
            "--root",
            early,
            "--controls-root",
            control,
            "--verify-rounding",
            "--out",
            dest,
        )
        run(
            "scripts.calibration_panel",
            "--root",
            early,
            "--controls",
            control,
            "--report",
            dest,
            "--optional",
        )
        run("scripts.check_calibration_ties")
        run(
            "scripts.intermediate_response",
            "--root",
            early,
            "--controls",
            control,
            "--replay",
            hold / "tab-replay/response/tab_all.jsonl",
            "--report",
            dest,
            "--optional",
        )
        extra = ["--secondary", dest, early, control]
    budget = control.parent / "budget-results"
    if budget.is_dir():
        dest = OUTPUT / "budget/report"
        run(
            "selectpfn.report",
            "--root",
            budget,
            "--verify-rounding",
            "--family-panel",
            "balanced",
            "--out",
            dest,
        )
        extra.extend(["--secondary", dest, budget, "-"])
        extended = hold / "extended"
        if extended.is_dir():
            dest = OUTPUT / "extended"
            run(
                "selectpfn.report",
                "--root",
                extended,
                "--controls-root",
                control,
                "--verify-rounding",
                "--out",
                dest,
            )
            extra.extend(["--secondary", dest, extended, control])
        omega = hold / "omega-compact"
        if omega.is_dir():
            dest = OUTPUT / "omega-compact"
            run("selectpfn.report", "--root", omega, "--verify-rounding", "--out", dest)
            extra.extend(["--secondary", dest, omega, "-"])
        gp = hold / "gp-compact"
        if (gp / "numerics/gp.jsonl").is_file():
            if checksum(gp / "numerics/gp.jsonl") != checksum(control / "numerics/gp.jsonl"):
                raise ValueError("The compact GP report must use the shared exact reference")
            dest = OUTPUT / "gp-compact"
            run("selectpfn.report", "--root", gp, "--verify-rounding", "--out", dest)
            extra.extend(["--secondary", dest, gp, "-"])
    run(
        "scripts.replay_records",
        "--assemble",
        "--panels",
        hold / "sensitivity",
        *main,
        "--extra",
        "pilot/paper",
        "runs/colab/live-backup",
        "checkpoints/apple/main-0",
        hold,
        "--report",
        OUTPUT / "report",
        "--secondary",
        OUTPUT / "short",
        small,
        control,
        *extra,
    )
    if (hold / "tab-prediction/control/prediction/tab_all.jsonl").is_file():
        run("scripts.prediction_identity")
    run("scripts.research_report")
    if budget.is_dir():
        run("scripts.table_companion")
        if (hold / "trajectory").is_dir():
            run("scripts.build_replay")
    run("scripts.release_status")
    if budget.is_dir():
        run("scripts.bilan")
        run("scripts.budget_dashboard")
        with (PROOF / "budget_ui.json").open("w") as f:
            subprocess.run(["node", "scripts/test_budget_ui.cjs"], stdout=f, check=True)
        with (PROOF / "comparison_ui.json").open("w") as f:
            subprocess.run(["node", "scripts/test_evidence_map.cjs"], stdout=f, check=True)
    if package:
        run("scripts.package")
        run(
            "scripts.package",
            "--verify",
            OUTPUT / "SelectPFN-reproduction.zip",
            OUTPUT / "SelectPFN-records.zip",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--export", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-package", action="store_true")
    opt = parser.parse_args()
    rebuild(opt.label, opt.export, opt.resume, not opt.no_package)
