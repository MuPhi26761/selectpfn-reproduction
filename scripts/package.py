"""Build and verify deterministic, local-only reproduction and data archives."""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
ROOT_FILES = (
    "README.md",
    "CHECKPOINT.md",
    "EXPERIENCES.md",
    "METHODOLOGY.md",
    "docs/NUMBERS.md",
    "docs/REPRODUCTION_LOG.md",
    "docs/technical/methodology.md",
    "docs/technical/theory.md",
    "analysis/gaps/README.md",
    "analysis/gaps/calibration.csv",
    "analysis/gaps/controls.csv",
    "analysis/gaps/coverage.csv",
    "analysis/gaps/generator_associations.csv",
    "analysis/gaps/generator_features.csv",
    "analysis/gaps/generator_summary.csv",
    "analysis/gaps/gp_errors.csv",
    "analysis/gaps/inputs/calibration_scores.csv",
    "analysis/gaps/inputs/generator_hits.csv",
    "analysis/gaps/inputs/gp_tasks.csv",
    "analysis/gaps/inputs/manifest.json",
    "analysis/gaps/inputs/rank_blocks.csv",
    "analysis/gaps/inputs/sweep_cases.csv",
    "analysis/gaps/integration.csv",
    "analysis/gaps/interactions.csv",
    "analysis/gaps/knockoffs.csv",
    "analysis/gaps/localization.csv",
    "analysis/gaps/prediction.csv",
    "analysis/gaps/real_prediction.csv",
    "analysis/gaps/support.csv",
    "analysis/gaps/support_groups.csv",
    "analysis/gaps/training.csv",
    "analysis/gaps/visibility.csv",
    "docs/figures/01-prototype.png",
    "docs/figures/02-advantages.png",
    "docs/figures/03-designs.png",
    "docs/figures/04-interactions.png",
    "docs/figures/05-prediction.png",
    "docs/figures/06-generator.png",
    "pyproject.toml",
    "docs/environment/r-environment.yml",
    "docs/environment/requirements-lock.txt",
    "docs/notebooks/SelectPFN_Colab.ipynb",
    "docs/notebooks/archive/SelectPFN_Studies.ipynb",
    "docs/notebooks/archive/SelectPFN_GP.ipynb",
    "docs/notebooks/SelectPFN_Budget.ipynb",
    "output/colab/restore_cell.py",
)
SOURCES = {".py", ".cpp", ".R", ".cjs"}
EVIDENCE = {".csv", ".json", ".jsonl", ".png", ".svg", ".pdf", ".html", ".md"}
RECORDS = {".csv", ".json", ".jsonl"}
STAMP = (2026, 10, 21, 0, 0, 0)


def collect(directory, extensions):
    if not directory.is_dir() or directory.is_symlink() or not directory.resolve().is_relative_to(BASE):
        raise ValueError(f"Unknown project folder {directory}")
    for path in sorted(directory.rglob("*")):
        if path.suffix not in extensions or not path.is_file():
            continue
        if any(s.startswith(".") or s == "__pycache__" for s in path.relative_to(BASE).parts):
            continue
        if path.resolve() != path or path.is_symlink():
            raise ValueError(f"Refusing a symbolic link {path}")
        yield path


def project():
    for name in ROOT_FILES:
        yield BASE / name
    if (OUT / "BILAN.md").is_file():
        yield OUT / "BILAN.md"
    replay = BASE / "docs/notebooks/archive/SelectPFN_Replay.ipynb"
    if replay.exists():
        import json

        proof = json.loads((OUT / "verification/replay_notebook.json").read_text())
        if (
            checksum(replay) != proof["sha256"]
            or checksum(OUT / "SelectPFN-records.zip") != proof["archive_sha256"]
        ):
            raise ValueError("Rebuild the Colab replay notebook for the current records archive")
        yield replay
    for name in ("scripts", "selectpfn", "tests"):
        yield from collect(BASE / name, SOURCES)
    yield from collect(BASE / "reference", EVIDENCE | {".gz"})
    for folder in ("pdf", "report", "verification"):
        for entry in collect(OUT / folder, EVIDENCE):
            if entry == OUT / "verification/tested_replay_notebook.json":
                if not replay.exists() or json.loads(entry.read_text())["sha256"] != proof["sha256"]:
                    # Test results from an earlier archive do not speak for this notebook.
                    continue
            yield entry
    for folder in (
        "short",
        "full",
        "interim",
        "budget",
        "extended",
        "omega-compact",
        "gp-compact",
        "compare",
    ):
        if (OUT / folder).is_dir():
            yield from collect(OUT / folder, EVIDENCE)
    if (OUT / "colab/omega").is_dir():
        from scripts.build_omega import cell

        identity, source = cell()
        notebook = OUT / "colab/omega" / f"SelectPFN-omega-L4-{identity[:12]}.ipynb"
        if notebook.is_file():
            cells = json.loads(notebook.read_bytes())["cells"]
            if (
                [c["cell_type"] for c in cells] != ["markdown", "code"]
                or "".join(cells[-1]["source"]) != source
                or cells[-1]["outputs"]
                or cells[-1]["execution_count"] is not None
            ):
                raise ValueError("Check the inert Table 6 notebook")
            yield notebook
    for name in (
        "SelectPFN_Continue.ipynb",
        "SelectPFN_Colab.submitted.ipynb",
        "SelectPFN_Studies.submitted.ipynb",
        "SelectPFN_Budget.submitted.ipynb",
        "reports/SelectPFN_Budget.ipynb",
        "a100/SelectPFN_A100.ipynb",
        "a100/a100_cell.py",
        "a100/SelectPFN-A100-48067.zip",
        "a100/SelectPFN-A100-48067.zip.sha256",
        "gpu/SelectPFN_GPU.ipynb",
        "gpu/gpu_cell.py",
        "gpu/SelectPFN-GPU-48067.zip.sha256",
        "compact-gpu/SelectPFN-GP-compact-4738.ipynb",
        "compact-gpu/SelectPFN-GP-compact-4738.py",
        "compact-gpu/SelectPFN-GP-compact-4738.zip.sha256",
        "compact/SelectPFN-GP-compact-4738.py",
        "compact/SelectPFN-GP-compact-4738.zip",
        "compact/SelectPFN-GP-compact-4738.zip.sha256",
        "restore_cell.py",
        "native_precision.py",
        "studies_cell.py",
        "budget_cell.py",
        "paired_evaluation.py",
        "run_studies.py",
    ):
        file = OUT / "colab" / name
        if file.is_file():
            yield file


def checksum(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def member(name):
    if (
        not re.fullmatch(r"[a-zA-Z0-9._/-]+", name)
        or ".." in PurePosixPath(name).parts
        or name.startswith("/")
    ):
        raise ValueError("Unexpected archive member")
    item = zipfile.ZipInfo(name, STAMP)
    item.external_attr = 0o100644 << 16
    item.create_system = 3
    item.compress_type = zipfile.ZIP_DEFLATED
    return item


def verify(path):
    with zipfile.ZipFile(path) as archive:
        lines = archive.read("SHA256SUMS").decode().splitlines()
        expected = [s.split("  ", 1) for s in lines]
        filenames = [name for _, name in expected]
        if len(set(filenames)) != len(filenames) or filenames + ["SHA256SUMS"] != archive.namelist():
            raise ValueError("ZIP inventory differs from manifest")
        for digest, name in expected:
            member(name)
            with archive.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Digest mismatch {name}")
    return len(expected)


def package(target, sources):
    paths = sorted(set(sources))
    if not paths:
        raise ValueError("Nothing to export")
    manifest = []
    tmp = target.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as archive:
        for path in paths:
            name = path.relative_to(BASE).as_posix()
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Missing file or link {name}")
            before = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as src, archive.open(member(name), "w", force_zip64=True) as dst:
                while data := src.read(1024 * 1024):
                    if any(s in data for s in (b"/Use" + b"rs/", b"/private/" + b"var/folders/")):
                        raise ValueError(
                            f"Local path in {name}. Omit this file or make the output portable."
                        )
                    digest.update(data)
                    dst.write(data)
            after = path.stat()
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                raise ValueError(f"File changed during export {name}")
            manifest.append(f"{digest.hexdigest()}  {name}\n")
        archive.writestr(member("SHA256SUMS"), "".join(manifest).encode())
    count = verify(tmp)
    tmp.replace(target)
    digest = checksum(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    print(target.name, count, "files", target.stat().st_size, "bytes", digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", type=Path, nargs="+", help="Project-relative folders of finished trials."
    )
    parser.add_argument("--verify", type=Path, nargs="+")
    args = parser.parse_args()
    if args.verify:
        for path in args.verify:
            print(path.name, verify(path), "members checked", checksum(path))
    elif args.records:
        for p in args.records:
            if p.is_absolute() or ".." in p.parts or p.parts[0] not in ("results", "pilot", "runs"):
                raise ValueError(f"Expected research data under results, pilot or runs. Got {p}.")
        records = (file for p in args.records for file in collect(BASE / p, RECORDS))
        package(OUT / "SelectPFN-records.zip", records)
    else:
        package(OUT / "SelectPFN-reproduction.zip", project())


if __name__ == "__main__":
    main()
