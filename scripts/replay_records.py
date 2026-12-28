"""Rebuild the reported estimates in a clean directory from the separate record ZIP.

By design this path never loads checkpoints or imports code from the records archive.
Run from the root of a trusted source package. Make a release only from frozen files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from scripts import knockoff_audit, response_components
from scripts.package import BASE, OUT, RECORDS, checksum, collect, package, verify
from selectpfn.report import build, dump

REPORT_FILES = (
    "comparison.csv",
    "prose.csv",
    "markers.csv",
    "coverage.csv",
    "jobs.csv",
    "training_plan.csv",
    "summary.json",
)
OMEGA_FILES = (
    "omega_diagnostic.csv",
    "omega_contrasts.csv",
    "omega_conditions.csv",
    "omega_pooled.csv",
    "omega_sweep_counts.csv",
)
ZIP = OUT / "SelectPFN-records.zip"
MANIFEST = OUT / "verification" / "record_manifest.json"


def record_path(key):
    k = PurePosixPath(key)
    if (
        not k.parts
        or k.parts[0] not in ("results", "runs", "pilot", "checkpoints")
        or ".." in k.parts
        or str(k) != str(key)
    ):
        raise ValueError(f"Unknown record directory {key}")
    return k


def report_spec(root, controls, report):
    report = Path(report).resolve()
    rel = report.relative_to(BASE).as_posix()
    inputs = {k: checksum(report / k) for k in REPORT_FILES}
    study = BASE / record_path(root)
    control = BASE / record_path(controls) if controls else None
    panel = "balanced" if rel == "output/budget/report" else "paper"
    if rel in ("output/budget/report", "output/extended") and knockoff_audit.model_counts(
        study, report, panel
    ):
        name = knockoff_audit.MODEL_COUNTS
        inputs[name] = checksum(report / name)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        if response_components.evaluate(study, target, control, report / "comparison.csv", panel):
            for name in response_components.FILES:
                shutil.copyfile(target / name, report / name)
                inputs[name] = checksum(report / name)
    if any((study / "sweep").glob("omega-*.jsonl")):
        from scripts.omega_diagnostic import evaluate

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            evaluate(study, target, panel)
            for name in OMEGA_FILES:
                if (target / name).exists():
                    shutil.copyfile(target / name, report / name)
                    inputs[name] = checksum(report / name)
    return dict(root=root, controls_root=controls, report=rel, report_sha256=inputs)


def release(root, controls, extra, report, secondary=(), panels=None):
    main = report_spec(root, controls, report)
    supplemental_reports = [
        report_spec(src, None if ctrl == "-" else ctrl, rep) for rep, src, ctrl in secondary
    ]
    suites = [main, *supplemental_reports]
    if len({r["report"] for r in suites}) != len(suites):
        raise ValueError("Expected distinct report destinations")
    for suite in suites:
        if suite["report"] == "output/budget/report":
            from scripts import adapted_coverage
            from scripts.budget_analysis import evaluate as budget_analysis

            suite["family_panel"] = "balanced"
            target_report = BASE / suite["report"]
            adapted_coverage.evaluate(target_report)
            suite["report_sha256"][adapted_coverage.FILENAME] = checksum(
                target_report / adapted_coverage.FILENAME
            )
            labels = {"output/short": "short", "output/interim": "interim"}
            refs = {labels[s["report"]]: s["root"] for s in suites if s["report"] in labels}
            if main["controls_root"]:
                refs["paper"] = main["root"]
            for source in extra:
                bundle = BASE / record_path(source) / "budget-colab"
                if (bundle / "validation.json").is_file():
                    if "colab" in refs:
                        raise ValueError("Ambiguous budget validation")
                    refs["colab"] = (bundle / "results").relative_to(BASE).as_posix()
            suite["paired_references"] = refs
            folders = {k: BASE / record_path(v) for k, v in refs.items()}
            with tempfile.TemporaryDirectory() as temporary:
                target = Path(temporary)
                names = budget_analysis(BASE / record_path(suite["root"]), target, folders)
                for name in names:
                    shutil.copyfile(target / name, BASE / suite["report"] / name)
                    suite["report_sha256"][name] = checksum(target / name)
    keys = [p for item in suites for p in (item["root"], item["controls_root"]) if p]
    paths = [BASE / record_path(k) for k in set(keys + list(extra))]
    panel_spec = None
    if panels:
        from scripts.panel_audit import recalculate

        source = BASE / record_path(panels)
        if source.parent not in paths or source.name != "sensitivity" or "supplements" not in source.parts:
            raise ValueError("Provide the frozen supplements/sensitivity folder in an included snapshot")
        # Refresh summaries on the copy, since live fits can advance between
        # the previous summary and the exact moment the records were frozen.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            models = [BASE / record_path(r["root"]) for r in suites]
            names = recalculate(BASE / record_path(controls or root), source, target, models)
            evidence = OUT / "verification" / "panels"
            evidence.mkdir(exist_ok=True, parents=True)
            for name in names:
                shutil.copyfile(target / name, source / name)
                shutil.copyfile(target / name, evidence / name)
        panel_spec = dict(folder=str(panels), files={name: checksum(source / name) for name in names})
    package(ZIP, (f for path in paths for f in collect(path, RECORDS)))
    data = dict(
        format=1,
        records_archive=ZIP.name,
        archive_sha256=checksum(ZIP),
        supplemental=extra,
        secondary=supplemental_reports,
        panels=panel_spec,
        **main,
    )
    dump(MANIFEST, data)
    return data


def unpack(archive, raw, work):
    if raw["format"] != 1 or checksum(archive) != raw["archive_sha256"]:
        raise ValueError("Record archive digest mismatch. Check the release manifest.")
    count = verify(archive)
    with zipfile.ZipFile(archive) as z:
        if sum(f.file_size for f in z.infolist()) > 16 * 1024**3 or count > 10000:
            raise ValueError("Record archive exceeds the expected size")
        for entry in z.infolist():
            if entry.filename == "SHA256SUMS":
                continue
            key = record_path(entry.filename)
            if key.suffix not in RECORDS:
                raise ValueError(f"Unexpected record extension {key}")
            dest = work / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(entry) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return count


def compare_csv(a, b, sensitivity=False):
    # A new library version can introduce sub-ULP differences. Keep an exact
    # byte equality flag even when all text and estimates are reproducible.
    with a.open() as f, b.open() as g:
        left = list(csv.reader(f))
        right = list(csv.reader(g))
    if len(left) != len(right):
        raise ValueError(f"{a.name} length changed")
    numeric = 0
    worst = 0.0
    for i, (original, rebuilt) in enumerate(zip(left, right, strict=True), start=1):
        for j, (x, y) in enumerate(zip(original, rebuilt, strict=True), start=1):
            if x == y:
                continue
            if sensitivity or left[0][j - 1] in {
                "measured",
                "difference",
                "measured_x",
                "measured_y",
                "measured_lo",
                "measured_hi",
            }:
                try:
                    v, w = float(x), float(y)
                    if math.isclose(v, w, rel_tol=1e-10, abs_tol=1e-12):
                        numeric += 1
                        worst = max(worst, abs(v - w))
                        continue
                except ValueError:
                    pass
            raise ValueError(f"{a.name} row {i} field {j}: expected {x!r}, observed {y!r}")
    return dict(rows=len(left) - 1, numerical_deltas=numeric, max_abs=worst)


def replay_report(working, raw, out, figures=False):
    ref = (BASE / raw["report"]).resolve()
    ref.relative_to(BASE)
    for k in REPORT_FILES:
        if checksum(ref / k) != raw["report_sha256"][k]:
            raise ValueError(f"Reference report changed since this release: {k}")
    main = working / record_path(raw["root"])
    cc = raw["controls_root"]
    ctrl = working / record_path(cc) if cc else None
    if not main.is_dir() or (ctrl and not ctrl.is_dir()):
        raise ValueError("The indicated record directories are unavailable")
    build(
        root=main,
        out=out,
        controls_root=ctrl,
        verify_rounding=True,
        figures=figures,
        family_panel=raw.get("family_panel"),
    )
    comparisons = {}
    additional = [
        name for name in (*OMEGA_FILES, *response_components.FILES) if name in raw["report_sha256"]
    ]
    panel = raw.get("family_panel", "paper")
    if knockoff_audit.MODEL_COUNTS in raw["report_sha256"]:
        if not knockoff_audit.model_counts(main, out, panel):
            raise ValueError("Missing complete knockoff evaluation")
        additional.append(knockoff_audit.MODEL_COUNTS)
    if set(additional).intersection(response_components.FILES):
        response_components.evaluate(main, out, ctrl, out / "comparison.csv", panel)
    if set(additional).intersection(OMEGA_FILES):
        from scripts.omega_diagnostic import evaluate

        evaluate(main, out, panel)
    if "paired_references" in raw:
        from scripts import adapted_coverage
        from scripts.budget_analysis import FILES as budget_files
        from scripts.budget_analysis import evaluate as budget_analysis

        refs = {k: working / record_path(v) for k, v in raw["paired_references"].items()}
        if adapted_coverage.FILENAME in raw["report_sha256"]:
            adapted_coverage.evaluate(out)
            additional.append(adapted_coverage.FILENAME)
        measured = budget_analysis(main, out, refs)
        if set(measured) != set(budget_files).intersection(raw["report_sha256"]):
            raise ValueError("Budget analysis files differ")
        additional.extend(measured)
    for f in (*REPORT_FILES, *additional):
        equal = checksum(out / f) == raw["report_sha256"][f]
        entry = dict(byte_identical=equal)
        if checksum(ref / f) != raw["report_sha256"][f]:
            raise ValueError(f"Different recorded file {f}")
        if f.endswith(".csv"):
            entry.update(compare_csv(ref / f, out / f, sensitivity=f in additional))
        elif not equal and json.loads((out / f).read_text()) != json.loads((ref / f).read_text()):
            raise ValueError("Summary differs")
        comparisons[f] = entry
    return comparisons


def save_regenerated(path, reports, answer):
    """Include only fresh report contents. Never copy the release or input records into this ZIP."""
    files = {}
    for label, source in reports.items():
        rel = PurePosixPath(label)
        if not rel.parts or ".." in rel.parts or rel.parts[0] != "output" or str(rel) != label:
            raise ValueError("Expected an output-relative report name")
        for item in sorted(source.rglob("*")):
            if item.is_symlink():
                raise ValueError("Unexpected link inside a regenerated report")
            if item.is_file() and item.suffix in (".csv", ".json", ".html", ".svg", ".png"):
                name = (rel / item.relative_to(source)).as_posix()
                if name in files:
                    raise ValueError("Duplicate regenerated report member")
                files[name] = item
    if not files or path.suffix != ".zip":
        raise ValueError("Expected regenerated files and a new ZIP path")
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as z:
        for name, item in files.items():
            z.write(item, name)
        z.writestr("verification.json", json.dumps(answer, indent=2) + "\n")


def replay(archive, raw, dest=None, tables_zip=None):
    with tempfile.TemporaryDirectory() as temp:
        working = Path(temp)
        n = unpack(archive, raw, working)
        reports = {raw["report"]: working / "report"}
        comparisons = replay_report(working, raw, working / "report", figures=tables_zip is not None)
        secondary = {}
        for i, spec in enumerate(raw.get("secondary", [])):
            name = spec["report"]
            if name in secondary or name == raw["report"]:
                raise ValueError("Repeated report")
            reports[name] = working / f"report{i + 1}"
            secondary[name] = replay_report(working, spec, reports[name], figures=tables_zip is not None)
        panels = {}
        if raw.get("panels"):
            from scripts.panel_audit import recalculate

            source = working / record_path(raw["panels"]["folder"])
            control = working / record_path(raw["controls_root"] or raw["root"])
            rebuilt = working / "panel-replay"
            reports["output/verification/panels"] = rebuilt
            models = [working / record_path(r["root"]) for r in (raw, *raw.get("secondary", []))]
            tables = recalculate(control, source, rebuilt, models)
            if set(tables) != set(raw["panels"]["files"]):
                raise ValueError("Inconsistent panel inventory")
            for name in tables:
                expected = raw["panels"]["files"][name]
                if (
                    checksum(source / name) != expected
                    or checksum(OUT / "verification/panels" / name) != expected
                ):
                    raise ValueError(f"Different panel summary for {name}")
                panels[name] = dict(
                    byte_identical=checksum(rebuilt / name) == expected,
                    **compare_csv(source / name, rebuilt / name, sensitivity=True),
                )
        answer = dict(
            verified_members=n,
            records_sha256=raw["archive_sha256"],
            files=comparisons,
            secondary=secondary,
            panels=panels,
            byte_identical=all(
                r["byte_identical"]
                for table in (comparisons, *secondary.values(), panels)
                for r in table.values()
            ),
        )
        if tables_zip is not None:
            if "output/budget/report" in reports:
                from scripts.evidence_map import build

                comparison = working / "comparison"
                answer["aligned_entries"] = build(reports, comparison)
                reports["output/compare"] = comparison
            save_regenerated(Path(tables_zip), reports, answer)
        if dest:
            dump(dest, answer)
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assemble", action="store_true", help="Produce the verified export from original data files"
    )
    parser.add_argument("--root", help="Project-relative results folder")
    parser.add_argument("--controls-root", help="Optional project-relative comparison folder")
    parser.add_argument("--extra", nargs="*", default=[])
    parser.add_argument("--panels", help="Frozen sensitivity input folder under an included supplement")
    parser.add_argument("--report", type=Path, default=OUT / "report")
    parser.add_argument(
        "--secondary",
        action="append",
        nargs=3,
        metavar=("REPORT", "ROOT", "CONTROLS"),
        default=[],
        help="Also bundle and verify a separately reported schedule. Use - for no controls.",
    )
    parser.add_argument("--archive", type=Path, default=ZIP)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--tables-zip",
        type=Path,
        help="Write the newly regenerated tables, figures and audit to a new archive",
    )
    args = parser.parse_args()
    if args.assemble:
        if not args.root or args.archive != ZIP or args.manifest != MANIFEST:
            parser.error("Use --root and the default output locations to create a release")
        raw = release(args.root, args.controls_root, args.extra, args.report, args.secondary, args.panels)
        dest = args.out or OUT / "verification" / "replayed_records.json"
    else:
        raw = json.loads(args.manifest.read_text())
        dest = args.out
    ans = replay(args.archive, raw, dest, tables_zip=args.tables_zip)
    print(json.dumps(ans, indent=2))


if __name__ == "__main__":
    main()
