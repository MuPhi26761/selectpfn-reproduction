"""Prepare manual Google Colab CLI commands from the local, trusted Studies notebook.

This writes three standalone Python files. It does not contact Google, allocate a
runtime, or use credentials. The input ZIP should come from a verified export.
Run from the repository root with python -m scripts.cli_colab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from scripts.build_notebook import payload


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def generate(
    archive,
    sha256,
    out,
    kind="training",
    minutes=35,
    controls="",
    models="main-0,gp",
    preview=False,
    profile="paper",
):
    if not re.fullmatch(r"[a-f0-9]{64}", sha256) or checksum(archive) != sha256:
        raise ValueError("Check the hash against a verified export")
    if kind not in ("training", "studies") or profile not in ("short", "paper", "check"):
        raise ValueError("Unknown input format or training profile")
    if not 1 <= minutes <= 180 or not re.fullmatch(r"[a-z0-9-]+(,[a-z0-9-]+)*", models):
        raise ValueError("Check the session length or model list")
    if controls and not re.fullmatch(r"[a-z]+=[1-9]\d*(,[a-z]+=[1-9]\d*)*", controls):
        raise ValueError("Expected a list of CPU worker counts")
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.zip", archive.name):
        raise ValueError("Use a simple filename")
    book = Path("docs/notebooks/archive/SelectPFN_Studies.ipynb")
    cells = json.loads(book.read_bytes())["cells"]
    sources = {}
    for i in (1, 3, 4, 6, 7):
        if cells[i]["cell_type"] != "code" or cells[i]["id"] != f"studies-{i:02d}":
            raise ValueError("Rebuild both notebooks first")
        sources[i] = "".join(cells[i]["source"])
    project_hash = payload()[0]
    if f'DIGEST = "{project_hash}"' not in sources[4]:
        raise ValueError("The embedded project is stale. Rebuild both notebooks.")
    params = dict(
        profile=profile,
        stage="pipeline",
        models=models,
        session_minutes=minutes,
        workers=0 if profile == "check" else 3,
        cpu_controls=controls,
        dry_run=preview,
        automatic_gpu_memory=True,
        training_microbatch_cells=380000,
        fast_draws=True,
        max_prediction_cells=320000,
        save_to_drive=False,
        download_snapshot=True,
    )
    settings = "\n".join(f"{k} = {v!r}" for k, v in params.items())
    # CLI file transfers are explicit. Never invoke the browser file picker or mount.
    preamble = "\n".join(
        [
            sources[1],
            settings,
            "from pathlib import Path",
            "NOTEBOOK_HOME = Path.cwd()",
            sources[3],
            "on_colab = False",
            sources[4],
        ]
    )
    resume = f"""
archive = NOTEBOOK_HOME / {archive.name!r}
expected = {sha256!r}
with archive.open("rb") as fp:
    if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
        raise ValueError("Wrong upload")
"""
    if kind == "training":
        resume += """
run_python("scripts/restore_host.py", archive, "--work", RUN_HOME,
           "--profile", profile, "--sha256", expected)
"""
    else:
        resume += """
if RUN_HOME.is_dir() and not any(RUN_HOME.iterdir()):
    RUN_HOME.rmdir()
run_python("scripts/check_studies.py", archive, "--profile", profile,
           "--dest", RUN_HOME, "--sha256", expected)
"""
    guard = """
source_log = RUN_DIR / "checkpoints/main-0/training.jsonl"
if not source_log.is_file() or not source_log.stat().st_size:
    raise FileNotFoundError("First restore the main-0 training state.")
"""
    export = sources[7].replace('zipfile.ZipFile(dest,"w",', 'zipfile.ZipFile(dest,"x",')
    commands = {
        "restore.py": resume + guard,
        "run.py": guard + sources[6] + "\n" + export + "\nif status:\n    raise RuntimeError(status)\n",
        "export.py": guard + "dry_run = False\n" + export,
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        notebook=checksum(book),
        project=project_hash,
        input=archive.name,
        sha256=sha256,
        format=kind,
        settings=params,
        programs={},
    )
    for name, content in commands.items():
        program = preamble + "\n" + content + "\n"
        compile(program, name, "exec")
        dst = out / name
        dst.write_text(program)
        manifest["programs"][name] = checksum(dst)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=Path("tmp/cli-programs"))
    p.add_argument("--kind", choices=["training", "studies"], default="training")
    p.add_argument("--profile", choices=["short", "paper", "check"], default="paper")
    p.add_argument("--minutes", type=int, default=35)
    p.add_argument("--controls", default="")
    p.add_argument("--models", default="main-0,gp")
    p.add_argument("--preview", action="store_true")
    print(json.dumps(generate(**vars(p.parse_args())), indent=2))
