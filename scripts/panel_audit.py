"""Recompute sensitivity estimates on a frozen set of records.

No model is trained. Figure 1 readings enter only the decomposition of the
gap after estimating AUPRCs. Many diagnostics use a small paired panel.
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from scripts import ard_path, dart_sensitivity, gp_ard_sensitivity, neural_sensitivity, response_ranges
from scripts.gp_controls import read_tasks
from selectpfn.bench import parts
from selectpfn.comparability import collect_witnesses
from selectpfn.data import grid
from selectpfn.report import write_csv

COUNT = {
    "ard_path": 144,
    "ard_extended": 144,
    "design_D_65": 1620,
    "gp_ard": 2000,
    "gp_dart_sizes": 2000,
    "gp_mixtures": 2000,
    "neural_low": 48,
    "neural_main": 144,
}


def verify_rows(path, key, study):
    if not path.stat().st_size:
        return []
    with path.open("rb") as f:
        f.seek(-1, 2)
        if f.read(1) != b"\n":
            raise ValueError(f"{path.name} has an incomplete last record")
    rows = list(parts(path))
    if study is not None:
        expected = [
            c.key
            for c in grid(study, 30 if study == "support" else 1)
            if study != "support" or c.design == "D"
        ]
    else:
        expected = list(map(str, range(COUNT[key])))
    if len(expected) != COUNT[key] or [r["key"] for r in rows] != expected[: len(rows)]:
        raise ValueError(f"Invalid panel or record order in {path}")
    return rows


def path_check(rows, settings, primary, shorter=None):
    for record in rows:
        key = record["key"]
        ref = primary[key]
        if record["fingerprint"] != ref["fingerprint"] or (record["n"], record["p"]) != (
            ref["n"],
            ref["p"],
        ):
            raise ValueError(f"Unpaired dataset {key}")
        at = record["path"]
        if set(at) != set(map(str, settings)):
            raise ValueError(f"Wrong set of iteration limits at {key}")
        for metric in ("auprc", "auroc"):
            np.testing.assert_allclose(at["80"][metric], ref[metric], atol=1e-12, rtol=0)
        if shorter is not None:
            for k, old in shorter[key]["path"].items():
                for m, val in old.items():
                    if m != "converged" and not abs(val - at[k][m]) <= 1.0e-10:
                        raise ValueError(f"Changed solver history at {key}, limit {k}, metric {m}")


def design_check(rows, root, dest):
    primary = {r["key"]: r for r in parts(root / "support/ols.jsonl") if r["design"] == "D"}
    for r in rows:
        base = primary[r["key"]]
        values = np.asarray(r["ratios"])
        if (
            len(values) != 65
            or r["fingerprint"] != base["fingerprint"]
            or not np.isfinite(values).all()
            or np.min(values) <= 0
            or abs(values[0] - base["ratio_noise"]) > 1e-8
        ):
            raise ValueError(f"Unpaired neural-network sensitivity input on {r['key']}")
    with dest.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["n", "fixed_seed", "cases", "geometric_mean_rmse_over_noise"])
        for n in (100, 300, 800):
            subset = np.array([r["ratios"] for r in rows if r["n"] == n])
            if len(subset):
                gm = np.exp(np.log(subset).mean(0))
                writer.writerows((n, i, len(subset), float(v)) for i, v in enumerate(gm))


def recalculate(root, folder, dest, model_roots=()):
    """Read immutable inputs. Write all rebuilt tables to a separate directory."""
    if folder.resolve() == dest.resolve():
        raise ValueError("Use a fresh directory to rebuild the statistics")
    dest.mkdir(parents=True, exist_ok=True)
    lengths = []
    history = None
    with collect_witnesses(True), tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for key, expected in COUNT.items():
            f = folder / f"{key}.jsonl"
            if not f.exists():
                continue
            study = {
                "neural_low": "low",
                "neural_main": "main",
                "ard_path": "main",
                "ard_extended": "main",
                "design_D_65": "support",
            }.get(key)
            rows = verify_rows(f, key, study)
            if not rows:
                continue
            lengths.append(
                dict(panel=key, cases=len(rows), planned=expected, complete=len(rows) == expected)
            )
            original = work / f.name
            shutil.copyfile(f, original)
            if key == "gp_ard":
                gp_ard_sensitivity.summarize(original, root, work)
            elif key == "gp_mixtures":
                from scripts import gp_mixtures

                ref = read_tasks(root / "numerics/gp.jsonl", gp_mixtures.COUNT)
                gp_mixtures.summarize(rows, ref, original.with_suffix(".csv"))
                for path in sorted(folder.glob("mixture_*.jsonl")):
                    overlay = verify_rows(path, key, None)
                    if not overlay:
                        continue
                    if len(overlay) > len(rows) or any(
                        t["data_sha256"] != r["data_sha256"] for t, r in zip(overlay, rows)
                    ):
                        raise ValueError(f"{path} not paired to the same GP inputs")
                    panel = overlay[0].get("model_panel", "paper")
                    expected = gp_mixtures.record_count("gp", panel)
                    candidates = [
                        p
                        for base in dict.fromkeys((*model_roots, folder.parent / "gp-compact"))
                        for p in (base / "gp").glob("*.meta.json")
                        if json.loads(p.read_text()).get("sha256") == overlay[0]["sha256"]
                        and sum(1 for _ in parts(p.with_name(p.name.removesuffix(".meta.json") + ".jsonl")))
                        == expected
                    ]
                    if len(candidates) != 1:
                        raise ValueError(f"{path} lacks a unique model comparison")
                    meta = json.loads(candidates[0].read_text())
                    records = candidates[0].with_name(
                        candidates[0].name.removesuffix(".meta.json") + ".jsonl"
                    )
                    if any(
                        r["sha256"] != meta["sha256"] or r["full_schedule"] != meta["full_schedule"]
                        for r in overlay
                    ):
                        raise ValueError("Mixed GP model runs")
                    if len(overlay) > expected or any(
                        r.get("model_panel", "paper") != panel for r in overlay
                    ):
                        raise ValueError("Mixed GP model panels")
                    model = read_tasks(records, expected)
                    gp_mixtures.summarize(overlay, ref, work / path.with_suffix(".csv").name, model)
                    lengths.append(
                        dict(
                            panel=path.stem,
                            cases=len(overlay),
                            planned=expected,
                            complete=len(overlay) == expected,
                        )
                    )
            elif key == "gp_dart_sizes":
                dart_sensitivity.summarize(
                    original,
                    read_tasks(root / "numerics/gp.jsonl", 2000),
                    read_tasks(root / "numerics/dart.jsonl", 2000),
                )
            elif key == "design_D_65":
                design_check(rows, root, original.with_suffix(".csv"))
            elif key.startswith("ard_"):
                primary = {r["key"]: r for r in parts(root / "main/gpard.jsonl")}
                settings = ard_path.STEPS if key == "ard_path" else ard_path.EXTENDED
                if key == "ard_extended" and history is None:
                    raise ValueError("The shorter optimizer run is needed to verify the longer one")
                path_check(rows, settings, primary, history)
                if key == "ard_path":
                    history = {r["key"]: r for r in rows}
                ard_path.summarize(rows, original.with_suffix(".csv"), settings)
        if any(k["panel"].startswith("neural_") for k in lengths):
            neural_sensitivity.summarize(work, root)
        design = folder / "design_c_moments.csv"
        if design.exists():
            from scripts import design_c_marginals

            with design.open() as f:
                tasks = list(csv.DictReader(f))
            design_c_marginals.summarize(tasks, work)
            design_c_marginals.check_selection(tasks, root, work)
            lengths.append(
                dict(
                    panel="design_c_moments",
                    cases=len(tasks),
                    planned=len(design_c_marginals.case_list()),
                    complete=True,
                )
            )
        scale = folder / "response_ranges.csv"
        if scale.exists() and (root / "response/tab_all.jsonl").exists():
            with scale.open() as f:
                ranges = list(csv.DictReader(f))
            if [r["key"] for r in ranges] != [c.key for c in grid("response")]:
                raise ValueError("Response panel does not cover the expected grid")
            response_ranges.influence(root / "response", work, ranges)
        trajectory = folder.parent / "trajectory"
        # A training-only export has no final measurements. Older archives
        # must keep their original inventory of replay tables.
        pair_plan = folder.parent / "standard-pairs.json"
        if pair_plan.is_file():
            from scripts import calibration_panel, standard_pairs, standard_sweep

            if not model_roots or json.loads(pair_plan.read_text()) != standard_pairs.plan():
                raise ValueError("Missing or different final comparison plan")
            lengths.extend(standard_pairs.evaluate(model_roots[0], root, work))
            lengths.extend(standard_sweep.evaluate(model_roots[0], work))
            lengths.extend(calibration_panel.evaluate(model_roots[0], root, trajectory, work))
        importance = folder.parent / "importance-pairs.json"
        if importance.is_file():
            from scripts import importance_pairs

            if not pair_plan.is_file() or json.loads(importance.read_text()) != importance_pairs.plan():
                raise ValueError("Missing or different balanced TabPFN comparison plan")
            (budget,) = [p for p in model_roots if p.name == "budget-results"]
            lengths.extend(importance_pairs.evaluate(model_roots[0], budget, work))
            full_ensemble = folder.parent / "permutation-eight"
            if full_ensemble.is_dir():
                from scripts import permutation_panel

                lengths.extend(permutation_panel.evaluate(model_roots[0], budget, root, full_ensemble, work))
        if trajectory.is_dir():
            from scripts import draw_panel, learning_curve

            (budget,) = [p for p in model_roots if p.name == "budget-results"]
            lengths.extend(learning_curve.evaluate(budget, trajectory, work))
            lengths.extend(draw_panel.evaluate(trajectory, work))
            tab = folder.parent / "tab-prediction"
            if (tab / "design.json").is_file():
                from scripts import tab_prediction

                lengths.extend(tab_prediction.evaluate(budget, trajectory, tab, work))
            prediction = folder.parent / "support-prediction"
            if (prediction / "design.json").is_file():
                from scripts import support_prediction

                lengths.extend(support_prediction.evaluate(root, budget, trajectory, prediction, work))
        extended = folder.parent / "extended"
        training = folder.parent / "prediction-training"
        if (training / "design.json").is_file():
            from scripts import prediction_training

            if not pair_plan.is_file() or not extended.is_dir():
                raise ValueError("Missing fixed-weight prediction inputs")
            (budget,) = [p for p in model_roots if p.name == "budget-results"]
            lengths.extend(prediction_training.evaluate(model_roots[0], budget, extended, training, work))
        response_plan = folder.parent / "response-pairs.json"
        if response_plan.is_file():
            from scripts import response_identity

            if (
                not scale.is_file()
                or not (root / "response/tab_all.jsonl").is_file()
                or not model_roots
                or json.loads(response_plan.read_text()) != response_identity.PLAN
            ):
                raise ValueError("Missing or different real-response identity plan")
            sources = [
                (extended, "main-0", 4000),
                (extended, "large", 6000),
                (root.parent / "interim-results", "main-0", 36662),
            ]
            if model_roots[0] != root:
                sources.append((model_roots[0], "main-0", 80000))
                from scripts import openml_changes

                changes = openml_changes.evaluate(root.parent / "interim-results", model_roots[0], work)
                for record in changes:
                    if record["source"] == "all" and record["metric"] in ("auprc", "rmse"):
                        lengths.append(
                            dict(
                                panel="openml_changes_" + record["study"],
                                cases=record["cases"],
                                planned=1400 if record["study"] == "known" else 350,
                                complete=True,
                            )
                        )
            lengths.extend(
                response_identity.evaluate(root, folder.parent / "tab-replay", ranges, sources, work)
            )
        if extended.is_dir():
            from scripts import extended_results

            (budget,) = [p for p in model_roots if p.name == "budget-results"]
            lengths.extend(extended_results.evaluate(budget, extended, root, work))
            if pair_plan.is_file():
                from scripts import standard_support

                completed = standard_support.evaluate(model_roots[0], extended, work)
                lengths.extend(completed)
                if completed and trajectory.is_dir():
                    draw_panel.recovery(trajectory, model_roots[0], work)
            if trajectory.is_dir():
                from scripts import checkpoint_grid

                lengths.extend(
                    checkpoint_grid.evaluate(
                        budget, extended, trajectory, root, work, interim=root.parent / "interim-results"
                    )
                )
        if (folder.parent / "gp-study.json").exists():
            from scripts import gp_stages

            compact = folder.parent / "gp-compact"
            if (
                compact in model_roots
                and (compact / "numerics/gp.jsonl").read_bytes()
                != (root / "numerics/gp.jsonl").read_bytes()
            ):
                raise ValueError("The two GP reference copies do not match")
            (budget,) = [p for p in model_roots if p.name == "budget-results"]
            (short,) = [p for p in model_roots if p.name == "short-results"]
            lengths.extend(
                gp_stages.evaluate(root, short, budget, extended, folder.parent / "gp-compact", work)
            )
        omega = folder.parent / "omega-compact"
        if omega.is_dir():
            from scripts.omega_diagnostic import pair_schedules

            if omega not in model_roots or extended not in model_roots:
                raise ValueError("Both Table 6 reports must be verified before pairing")
            lengths.extend(pair_schedules(extended, omega, work))
        repeated = folder.parent / "tree-replay"
        if repeated.is_dir():
            from scripts.check_trees import compare

            trees = compare(root, repeated, work / "tree_replay.csv")
            lengths.append(
                dict(
                    panel="tree_replay",
                    cases=sum(r["identical"] for r in trees),
                    planned=sum(r["planned"] for r in trees),
                    complete=all(r["completed"] for r in trees),
                )
            )
        if not lengths:
            raise ValueError("The sensitivity folder contains no measured panel")
        write_csv(work / "sensitivity_status.csv", lengths)
        names = []
        for file in sorted(work.glob("*.csv")):
            shutil.copyfile(file, dest / file.name)
            names.append(file.name)
        return names
