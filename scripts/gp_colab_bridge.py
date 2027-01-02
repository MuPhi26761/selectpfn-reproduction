"""Make the 25k + 75k GP sensitivity study portable at unchanged 16k-cell batches.

It remains a separate compact experiment. The validated budget notebook supplies
the actual training code and case schedule. A bridge does not run any experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "f691e3e87416f8e3d0850644160401a565b7f481a47b3a99a59ed30f9947f04f"
FIRST = "c402aaf45091d53350d4e77916cf72364f541df9b6da4ffb1feb583a72d83add"
REFERENCE_KIT = "f6cea8ff9562a636ddc5579b2acf36470b6b2a018c6dcc0d66c592f919206054"
REL = "compact/checkpoints/gp/"
TASKS = 49592
CELLS = 75790993


def digest(data):
    return hashlib.sha256(data).hexdigest()


def keep(file, data):
    if file.exists():
        if not file.is_file() or file.is_symlink() or file.read_bytes() != data:
            raise FileExistsError(file)
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as f:
            f.write(data)


def gpu_family(name):
    if "RTX PRO 6000" in name.upper():
        return "G4"
    if "A100" in name:
        return "A100"
    for gpu in ("L4", "T4"):
        if gpu in name.split():
            return gpu
    raise ValueError("Unvalidated GPU")


def budget(minutes, rate, ceiling, elapsed, gpu="A100"):
    """Keep a buffer for both transfer and verification on a non-automated Colab VM."""
    if not (
        isinstance(minutes, int)
        and 1 <= minutes <= 55
        and math.isfinite(rate)
        and {"A100": 9.59, "L4": 2.73, "T4": 1.32, "G4": 1.32}.get(gpu, math.inf) <= rate <= 30
        and 0 < ceiling <= 35
        and math.isfinite(elapsed)
        and elapsed >= 0
    ):
        raise ValueError("Confirm the new allowance, rate and connection time")
    left = 3600 * ceiling / rate - elapsed
    if left < (minutes + 6) * 60:
        raise ValueError("Not enough time for a segment and transfer")
    return left


def build(snapshot, expected, dest, source=ROOT / "docs/notebooks/SelectPFN_Budget.ipynb"):
    from scripts.check_studies import restore

    if (
        not snapshot.exists()
        and expected == FIRST
        and snapshot == ROOT / "output/colab/SelectPFN-compact-gp-4738.zip"
    ):
        original = ROOT / "output/colab/compact/SelectPFN-GP-compact-4738.zip"
        if digest(original.read_bytes()) != REFERENCE_KIT:
            raise ValueError("Unverified compact GP release")
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(original) as archive:
            base = Path(tmp) / "base.zip"
            base.write_bytes(archive.read("base.zip"))
            return build(base, expected, dest, source)
    raw = snapshot.read_bytes()
    notebook = source.read_bytes()
    if digest(raw) != expected or digest(notebook) != SRC:
        raise ValueError("A verified snapshot and the original budget notebook are required")
    with tempfile.TemporaryDirectory() as d:
        audit = restore(snapshot, "compact", expected, Path(d) / "work")
    if set(audit["runs"]) != {"gp"} or audit["runs"]["gp"]["complete"]:
        raise ValueError("Expected a partial GP model")
    run = audit["runs"]["gp"]
    step = run["last"]["step"]
    if not run["schedule_verified"] or not 4738 <= step < 100000:
        raise ValueError("Wrong GP schedule")
    if step == 4738 and (
        expected != FIRST or (run["last"]["tasks"], run["last"]["cells"]) != (TASKS, CELLS)
    ):
        raise ValueError("Different GP checkpoint at 4738")
    with zipfile.ZipFile(snapshot) as current:
        files = {name: digest(current.read(name)) for name in current.namelist()}
    if any(not s.startswith(REL) for s in files):
        raise ValueError("Export the GP training files separately from all inference results")
    metadata = json.dumps(dict(step=step, source=expected, files=files), indent=2, sort_keys=True).encode()
    data = {
        "source.ipynb": notebook,
        "base.zip": raw,
        "gp_colab_bridge.py": Path(__file__).read_bytes(),
        "lineage.json": metadata,
    }
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as z:
        for name, content in sorted(data.items()):
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            z.writestr(
                info,
                content,
                compress_type=zipfile.ZIP_STORED if name.endswith(".zip") else zipfile.ZIP_DEFLATED,
            )
    kit = dest / f"SelectPFN-GP-compact-{step}.zip"
    content = target.getvalue()
    sha = digest(content)
    keep(kit, content)
    keep(kit.with_suffix(".zip.sha256"), f"{sha}  {kit.name}\n".encode())
    launcher = cell(kit.name, sha, step)
    keep(kit.with_suffix(".py"), launcher.encode())
    keep(kit.with_suffix(".ipynb"), notebook_for_gpu(launcher, step, kit.name))
    print(kit, kit.stat().st_size, sha)
    return kit


def notebook_for_gpu(launcher, step, name):
    import nbformat

    book = nbformat.v4.new_notebook(
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": "L4"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        }
    )
    book.cells = [
        nbformat.v4.new_markdown_cell(f"""# SelectPFN et processus gaussiens

Cette étude de sensibilité conserve les deux phases du calendrier, avec 16 000 cellules visées par mise à jour. Elle est indépendante du modèle principal.

1. Vérifier le GPU attribué et le tarif réel. Charger `{name}` dans le stockage de la session. Fixer le tarif et une enveloppe prudente après prise en compte de la connexion et des unités déjà utilisées.
2. Lancer `restore` à l’étape {step} avec 0 minute. Vérifier la sauvegarde avant de lancer `train` pour 1 à 55 minutes. Le programme s’arrête à 25 000 puis à 100 000 étapes.
3. Contrôler le fichier et son empreinte après chaque segment. Conserver l’export à 25 000. Saisir la nouvelle étape avant de relancer. Les modes `status` et `export` permettent de vérifier ou récupérer le dernier état.
4. Après la dernière vérification, revenir en mode `idle`, mettre la durée et l’enveloppe à zéro, puis libérer la session."""),
        nbformat.v4.new_code_cell(launcher, metadata={"cellView": "form"}),
    ]
    book.cells[0]["id"] = "gp-intro"
    book.cells[1]["id"] = "gp-run"
    nbformat.validate(book)
    return (nbformat.writes(book) + "\n").encode()


def cell(filename, sha, step):
    text = f'''#@title SelectPFN · GP compact sur GPU · 25 000 et 100 000 étapes
gp_mode = "idle" #@param {{type:"string"}}
gp_step = {step} #@param {{type:"integer"}}
gp_minutes = 0 #@param {{type:"integer"}}
gp_rate = 0.0 #@param {{type:"number"}}
gp_allowance = 0.0 #@param {{type:"number"}}
if gp_mode != "idle":
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as gp_files
    gp_zip = Path("/content/{filename}")
    gp_sha = "{sha}"
    with gp_zip.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != gp_sha:
            raise ValueError("Empreinte du kit différente")
    gp_root = gp_zip.parent / ("gp-" + gp_sha[:14])
    gp_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(gp_zip) as ark:
        for item in ark.namelist():
            path = gp_root / item
            if path.parent.resolve() != gp_root.resolve() or path.is_symlink():
                raise ValueError(item)
            if not path.exists():
                path.write_bytes(ark.read(item))
            if path.read_bytes() != ark.read(item):
                raise ValueError(item)
    runpy.run_path(str(gp_root / "gp_colab_bridge.py"))["execute"](
        gp_root, gp_mode, gp_step, gp_minutes, gp_rate, gp_allowance, gp_files.download)
'''
    compile(text, "colab_gp_cell.py", "exec")
    return text


def prepare(root, cpu_check=False):
    """Load the approved notebook, then restore the named GP files into a dedicated work folder."""
    meta = json.loads((root / "lineage.json").read_text())
    raw = (root / "source.ipynb").read_bytes()
    if digest(raw) != SRC or digest((root / "base.zip").read_bytes()) != meta["source"]:
        raise ValueError("GP inputs changed")
    env = {"NOTEBOOK_HOME": root / "workspace"}
    env["NOTEBOOK_HOME"].mkdir(exist_ok=True)
    cells = json.loads(raw)["cells"]
    exec("".join(cells[1]["source"]), env)
    env.update(profile="compact", models="gp", panel="paper", stage="train", dry_run=True)
    for idx in [3, 4]:
        exec("".join(cells[idx]["source"]), env)
    if not cpu_check and env["device"] != "cuda":
        raise RuntimeError("Requested accelerator required")
    with zipfile.ZipFile(root / "base.zip") as pack:
        if set(pack.namelist()) != set(meta["files"]) or len(pack.namelist()) != len(meta["files"]):
            raise ValueError("Unexpected checkpoint package")
        for name, sha in meta["files"].items():
            if (
                not name.startswith(REL)
                or Path(name).parent != Path(REL)
                or not name.endswith((".jsonl", ".pt", ".json"))
            ):
                raise ValueError(name)
            content = pack.read(name)
            if digest(content) != sha:
                raise ValueError(name)
            keep(env["RUN_HOME"] / name, content)
    return env


def state(root):
    import torch

    folder = root / "workspace/SelectPFN-runs" / REL
    latest = folder / "latest.pt"
    obj = torch.load(latest, map_location="cpu", weights_only=True)
    cfg = json.loads((folder / "config.json").read_text())
    if (
        obj["config"] != cfg
        or cfg["name"] != "gp"
        or cfg["cells"] != 16000
        or cfg["steps"] != 100000
        or not obj["optimizer"]
        or not 4738 <= obj["step"] <= 100000
    ):
        raise ValueError("Unexpected GP state")
    return {k: obj[k] for k in ["step", "tasks", "cells"]}, folder


def export(root, send):
    stats, folder = state(root)
    step = stats["step"]
    output = root / f"SelectPFN-compact-gp-{step}.zip"
    files = {
        "config.json": (folder / "config.json").read_bytes(),
        "latest.pt": (folder / "latest.pt").read_bytes(),
    }
    for n in [25000, 100000]:
        if n <= step:
            name = f"model-{n}.pt"
            files[name] = (folder / name).read_bytes()
    for name in ["training.jsonl", "performance.jsonl"]:
        if not (folder / name).is_file():
            continue
        rows = [
            row
            for row in (folder / name).read_bytes().splitlines(keepends=True)
            if row.endswith(b"\n") and json.loads(row)["step"] <= step
        ]
        if not rows or json.loads(rows[-1])["step"] != step:
            raise ValueError("No committed log for the optimizer")
        files[name] = b"".join(rows)
    with zipfile.ZipFile(root / "base.zip") as old:
        if not files["training.jsonl"].startswith(old.read(REL + "training.jsonl")):
            raise ValueError("Training prefix changed")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as z:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(REL + name)
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)
    keep(output, payload.getvalue())
    print(
        "GP", stats, "Download", output.name, output.stat().st_size, digest(payload.getvalue()), flush=True
    )
    send(str(output))
    return output


def execute(root, action, step, minutes, rate, allowance, send):
    import torch

    if action not in ("restore", "status", "train", "export"):
        raise ValueError("Choose restore, status, train or export")
    if not torch.cuda.is_available():
        raise RuntimeError("Verified GPU required")
    gpu = gpu_family(torch.cuda.get_device_name(0))
    precision = "fp16" if gpu == "T4" else "bf16"
    if precision == "bf16" and torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("BF16 unavailable")
    meter = root.parent / "SelectPFN-compact-gp-start.json"
    about = json.loads((root / "lineage.json").read_text())
    if action == "restore":
        if minutes or meter.exists() or step != about["step"]:
            raise ValueError("Use a new work area at the declared step with zero training minutes")
        budget(1, rate, allowance, 0, gpu)
        start = time.monotonic()
        env = prepare(root)
        stats, folder = state(root)
        if stats["step"] != step:
            raise ValueError("Restored step differs")
        keep(
            meter,
            json.dumps(
                dict(
                    root=root.name,
                    start=start,
                    rate=rate,
                    allowance=allowance,
                    project=env["PROJECT"].name,
                    gpu=gpu,
                    precision=precision,
                )
            ).encode(),
        )
        print("Verified GP source", stats, digest((folder / "latest.pt").read_bytes()))
        return
    if action == "export":
        return export(root, send)
    stats, folder = state(root)
    if action == "status":
        print(stats, digest((folder / "latest.pt").read_bytes()))
        return
    watch = json.loads(meter.read_text())
    if watch["root"] != root.name or watch["rate"] != rate or allowance > watch["allowance"]:
        raise ValueError("Session parameters changed")
    elapsed = time.monotonic() - watch["start"]
    if (watch["gpu"], watch["precision"]) != (gpu, precision):
        raise ValueError("GPU changed within the session")
    left = budget(minutes, rate, allowance, elapsed, gpu)
    if not stats["step"] == step or step >= 100000:
        raise ValueError("Confirm a verified step before running another segment")
    main_meter = root.parent / f"SelectPFN-{gpu}-start.json"
    if main_meter.is_file():
        m = json.loads(main_meter.read_text())
        dt = time.monotonic() - m["start"]
        if m["rate"] != rate or dt < 0 or (minutes + 6) * 60 + dt > m["allowance"] * 3600 / rate:
            raise ValueError("Not enough time left in the original GPU allocation")
    project = root / "workspace" / watch["project"]
    env = dict(
        os.environ,
        PYTHONPATH=str(project),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    stop = 25000 if step < 25000 else 100000
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "selectpfn.train",
        "gp",
        "--folder",
        str(folder),
        "--device",
        "cuda",
        "--precision",
        precision,
        "--workers",
        "4",
        "--cells",
        "16000",
        "--checkpoint-cells",
        "50000",
        "--micro-cells",
        "30000",
        "--log-every",
        "100",
        "--save-every",
        "500",
        "--stop-after",
        str(stop),
        "--minutes",
        str(minutes),
    ]
    print(
        "GP compact",
        step,
        "to",
        stop,
        "limit",
        minutes,
        "minutes",
        "GP allowance",
        round(left * rate / 3600, 2),
    )
    subprocess.run(cmd, cwd=project, env=env, check=True, timeout=minutes * 60 + 120)
    return export(root, send)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "output/colab/SelectPFN-compact-gp-4738.zip"
    )
    parser.add_argument("--expected", default=FIRST)
    parser.add_argument("--dest", type=Path, default=ROOT / "output/colab/compact-gpu")
    opts = parser.parse_args()
    build(opts.snapshot, opts.expected, opts.dest)
