"""A bounded main-0 fit in an already restored, validated Colab L4 session.

A manual launch runs a finite number of normal training blocks. The Colab
kernel checks the new archive between blocks even if the browser is offline.
No runtime allocation, authentication, retries, scheduling or keep-alives.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path("/content")
ANCHOR = 51039
KIT = f"SelectPFN-L4-reprise-{ANCHOR}.zip"
KIT_SHA = "66be109283f789df2f2469323c9f27187c74be5b1ec94c8743b9dc53c0b0429e"
FOLDER = "paper/checkpoints/main-0/"
RATE = 2.73
MAXIMUM = 30
FINAL = 80000
MIN_MARGIN = 15 * 60


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def next_minutes(meter, now, rate, allowance):
    """Count the entire session once, including non-training time after restoration."""
    elapsed = now - meter["start"]
    if (
        not math.isfinite(elapsed)
        or elapsed < 0
        or rate != RATE
        or not 0 < allowance <= MAXIMUM
        or rate != meter["rate"]
        or allowance != meter["allowance"]
    ):
        raise ValueError("The recorded L4 rate or allocation changed")
    available = 3600 * allowance / rate - elapsed - MIN_MARGIN
    return max(0, min(60, math.floor(available / 60)))


def check_kit(home):
    kit = home / KIT
    if digest(kit) != KIT_SHA:
        raise ValueError("Unverified L4 kit")
    root = home / ("a100-" + KIT_SHA[:14])
    with zipfile.ZipFile(kit) as packed:
        for file in packed.namelist():
            path = root / file
            if not path.resolve().is_relative_to(root.resolve()) or path.read_bytes() != packed.read(file):
                raise ValueError(f"Different recovery file at {file}")
    return root


def live_match(source, sha, step, work):
    """Do not let a stale, paused or incomplete state start a new block."""
    if not re.fullmatch("[a-f0-9]{64}", sha) or digest(source) != sha:
        raise ValueError("Unexpected starting archive")
    with zipfile.ZipFile(source) as z:
        for name in ("latest.pt", "training.jsonl", "performance.jsonl", "config.json"):
            if (work / name).read_bytes() != z.read(FOLDER + name):
                raise ValueError(f"Unverified current state in {name}")
        if json.loads(z.read(FOLDER + "training.jsonl").splitlines()[-1])["step"] != step:
            raise ValueError("Wrong update number")


def verify_pair(source, old_sha, path, sha):
    """Called in a CPU subprocess with the exact training code on its path."""
    from scripts import check_colab, segment_chain

    if digest(source) != old_sha:
        raise ValueError("Predecessor changed")
    old = check_colab.verify(source, "paper", "main-0")
    if old["archive_sha256"] != old_sha:
        raise ValueError("Predecessor changed during verification")
    previous = old["last"]["step"]
    result = segment_chain.check_pair(path, previous, sha, source, old, same_settings=previous >= 51039)
    if (result["hardware"], result["precision"]) != ("NVIDIA L4", "bf16"):
        raise ValueError("Unexpected accelerator or arithmetic")
    return result


def check_in_process(bundle, root, source, old_sha, path, sha):
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    check = subprocess.run(
        [sys.executable, "-B", str(bundle), "check", str(source), old_sha, str(path), sha],
        cwd=root,
        env=env,
        check=True,
        timeout=120,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(check.stdout.strip().splitlines()[-1])


def export_name(path, sha):
    """Keep the remote checksum visible in the download if the Colab output is clipped."""
    if not re.fullmatch("[a-f0-9]{64}", sha) or digest(path) != sha:
        raise ValueError("Export changed before download")
    named = path.with_name(f"{path.stem}-{sha}.zip")
    if not named.exists():
        with path.open("rb") as source, named.open("xb") as target:
            shutil.copyfileobj(source, target)
    if digest(named) != sha:
        raise ValueError("Digest mismatch in the copy for download")
    return named


def first_export(bundle, root, work, source, source_sha, home):
    """Validate an optional first hour launched from the restored checkpoint.

    Colab serializes cells. The next cell can therefore check the finished
    first export against its known predecessor before it requests more work.
    A failed, interrupted or short first block never advances automatically.
    """
    if digest(source) != source_sha:
        raise ValueError("The first L4 checkpoint differs from its local receipt")
    step = json.loads((work / "training.jsonl").read_bytes().splitlines()[-1])["step"]
    if type(step) is not int or not ANCHOR < step < FINAL:
        raise ValueError("Missing first L4 continuation")
    path = home / f"SelectPFN-paper-main-0-{step}.zip"
    sha = digest(path)
    live_match(path, sha, step, work)
    proof = check_in_process(bundle, root, source, source_sha, path, sha)
    if (
        proof["previous"] != ANCHOR
        or proof["previous_sha256"] != source_sha
        or proof["last"] != step
        or proof["sha256"] != sha
        or not 59 * 60 <= proof["seconds"] <= 62 * 60
        or (work / "PAUSE").exists()
    ):
        raise ValueError("Expected one complete hour after the initial L4 restoration")
    receipt = path.with_suffix(".receipt.json")
    data = json.dumps(proof, indent=2, allow_nan=False)
    if not receipt.exists():
        with receipt.open("x") as f:
            f.write(data)
    if receipt.read_text() != data:
        raise ValueError("Conflicting first receipt")
    print("Verified first hour", step, sha, flush=True)
    return step, sha, path


def run_fit(bundle, start, verified_sha, blocks, rate, allowance, send, home=ROOT, *, after_hour=False):
    if (
        type(start) is not int
        or not ANCHOR <= start < FINAL
        or type(blocks) is not int
        or not 1 <= blocks <= 8
    ):
        raise ValueError("Confirm the verified L4 step and one to eight blocks")
    root = check_kit(home)
    meter = home / "SelectPFN-L4-start.json"
    work = home / "SelectPFN-runs" / FOLDER
    source = root / "continuation.zip" if start == ANCHOR else home / f"SelectPFN-paper-main-0-{start}.zip"
    dispatch = runpy.run_path(str(root / "a100_recovery.py"))["dispatch"]
    step, prior = start, verified_sha
    if after_hour:
        if start != ANCHOR:
            raise ValueError(f"Use the initial {ANCHOR} archive for the first hour")
        step, prior, source = first_export(bundle, root, work, source, prior, home)
    for _ in range(blocks):
        if step == FINAL or (work / "PAUSE").exists():
            break
        live_match(source, prior, step, work)
        minutes = next_minutes(json.loads(meter.read_text()), time.monotonic(), rate, allowance)
        if not minutes:
            break
        archive = []
        dispatch(root, "train", minutes, step, archive.append, rate, allowance)
        if len(archive) != 1:
            raise RuntimeError("Training did not export exactly one checkpoint")
        path = Path(archive[0])
        sha = digest(path)
        proof = check_in_process(bundle, root, source, prior, path, sha)
        new = proof["last"]
        if (
            proof["previous"] != step
            or proof["previous_sha256"] != prior
            or proof["sha256"] != sha
            or not step < new <= FINAL
            or path != home / f"SelectPFN-paper-main-0-{new}.zip"
        ):
            raise ValueError("Broken checkpoint chain")
        live_match(path, sha, new, work)
        receipt = path.with_suffix(".receipt.json")
        with receipt.open("x") as f:
            json.dump(proof, f, indent=2, allow_nan=False)
        print("Checked", new, sha, flush=True)
        send(str(export_name(path, sha)))
        step, prior, source = new, sha, path
    print("Last verified step", step, prior, flush=True)
    return step


def build(folder, anchor=ANCHOR, kit_sha=KIT_SHA):
    """Pack a small independent verifier. No weights or account data in the helper."""
    from scripts.a100_recovery import same_file

    if type(anchor) is not int or not ANCHOR <= anchor < FINAL or not re.fullmatch("[0-9a-f]{64}", kit_sha):
        raise ValueError("Invalid L4 anchor or digest")
    source = folder / f"SelectPFN-L4-reprise-{anchor}.zip"
    if digest(source) != kit_sha:
        raise ValueError(f"Expected the verified {anchor} L4 kit")
    # Pin the helper to the exact recovery ZIP. Neither an unverified VM
    # file nor a mutable notebook field can override these two values.
    driver = Path(__file__).read_text()
    for before, after in (
        (f"ANCHOR = {ANCHOR}", f"ANCHOR = {anchor}"),
        (f'KIT_SHA = "{KIT_SHA}"', f'KIT_SHA = "{kit_sha}"'),
    ):
        if driver.count(before) != 1:
            raise ValueError("Unexpected L4 helper template")
        driver = driver.replace(before, after)
    compile(driver, "__main__.py", "exec")
    members = {
        "__main__.py": driver.encode(),
        "scripts/segment_chain.py": Path(__file__).with_name("segment_chain.py").read_bytes(),
        "scripts/__init__.py": b"",
    }
    with zipfile.ZipFile(source) as kit:
        meta = json.loads(kit.read("recovery.json"))
        if meta["step"] != anchor or meta["target"] != "L4":
            raise ValueError("Recovery kit is for a different GPU or step")
        for name in ("check_colab.py", "a100_recovery.py"):
            members["scripts/" + name] = kit.read(name)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for key, blob in sorted(members.items()):
            item = zipfile.ZipInfo(key)
            item.external_attr = 0o100644 << 16
            z.writestr(item, blob, compress_type=zipfile.ZIP_DEFLATED)
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    path = folder / f"SelectPFN-L4-fit-{sha[:12]}.zip"
    same_file(path, buf.getvalue())
    same_file(path.with_suffix(".zip.sha256"), f"{sha}  {path.name}\n".encode())
    cell = f'''#@title SelectPFN · entraînement L4 avec vérification de chaque heure
fit_mode = "idle" #@param {{type:"string"}}
fit_step = 0 #@param {{type:"integer"}}
fit_sha = "" #@param {{type:"string"}}
fit_blocks = 0 #@param {{type:"integer"}}
fit_rate = 0.0 #@param {{type:"number"}}
fit_allowance = 0.0 #@param {{type:"number"}}
if fit_mode != "idle":
    from google.colab import files as fit_files
    import hashlib, runpy
    from pathlib import Path
    fit_code = Path("/content/{path.name}")
    if fit_mode not in ("train", "after_hour") or hashlib.sha256(fit_code.read_bytes()).hexdigest() != "{sha}":
        raise ValueError("Vérifier le mode et le fichier de contrôle")
    runpy.run_path(str(fit_code))["run_fit"](fit_code, fit_step, fit_sha, fit_blocks, fit_rate, fit_allowance, fit_files.download, after_hour=fit_mode == "after_hour")
'''
    compile(cell, "fit.py", "exec")
    same_file(path.with_suffix(".py"), cell.encode())
    print(path, sha)
    return path


def notebook(step, folder=Path("output/colab/a100/recovery"), output=Path("output")):
    """Make an inactive two-cell notebook for a locally verified restoration."""
    import base64

    import nbformat as nb

    from scripts import resume_notebook
    from scripts.a100_recovery import same_file

    if type(step) is not int or not ANCHOR <= step < FINAL:
        raise ValueError("Check the L4 continuation step")
    base = resume_notebook.build(step, float(MAXIMUM), folder, output)
    kit = base.with_suffix(".zip")
    helper = build(folder, step, digest(kit))
    with zipfile.ZipFile(kit) as z:
        proof = json.loads(z.read("recovery.json"))
        if hashlib.sha256(z.read("continuation.zip")).hexdigest() != proof["source"]:
            raise ValueError("Wrong source checkpoint")
    book = nb.read(base, as_version=4)
    cell = helper.with_suffix(".py").read_text()
    payload = base64.b64encode(helper.read_bytes()).decode("ascii")
    init = (
        "    import base64\n"
        "    if not fit_code.exists():\n"
        "        with fit_code.open('xb') as f:\n"
        f"            f.write(base64.b64decode('{payload}', validate=True))\n"
    )
    cell = cell.replace('fit_mode not in ("train", "after_hour")', 'fit_mode != "train"')
    cell = cell.replace("    if fit_mode !=", init + "    if fit_mode !=")
    cell = cell.replace("fit_step = 0 ", f"fit_step = {step} ")
    cell = cell.replace('fit_sha = "" ', f'fit_sha = "{proof["source"]}" ')
    cell = cell.replace(', after_hour=fit_mode == "after_hour"', "")
    compile(cell, "fit.py", "exec")
    book.cells[0].source += (
        "\n\n### Poursuite contrôlée après restauration\n\n"
        "Après avoir vérifié la restauration dans la première cellule, remettre son mode à `idle`. "
        "Pour enchaîner des tranches d’une heure, utiliser uniquement la seconde cellule. "
        "Elle embarque le vérificateur de `scripts.l4_fit` et garde le modèle et les données de la première cellule. "
        "Confirmer le tarif et le crédit de départ de la même session, le dernier pas et l’empreinte de son archive. "
        "Choisir de 1 à 8 tranches et lancer en mode `train`. Chaque archive est contrôlée avant la suivante. "
        "Le calcul s’arrête au plus tard à 80 000 pas. Pour une pause anticipée, créer le fichier "
        "`/content/SelectPFN-runs/paper/checkpoints/main-0/PAUSE` dans le terminal. "
        "Vérifier ensuite les téléchargements, désactiver les deux cellules et libérer la machine."
    )
    book.cells.append(nb.v4.new_code_cell(cell, id="fit-main", metadata={"cellView": "form"}))
    nb.validate(book)
    raw = (nb.writes(book) + "\n").encode()
    destination = folder / f"SelectPFN-L4-suite-{step}-{digest(helper)[:8]}.ipynb"
    same_file(destination, raw)
    same_file(
        destination.with_suffix(".ipynb.sha256"), f"{digest(destination)}  {destination.name}\n".encode()
    )
    return destination


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "check":
        print(json.dumps(verify_pair(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5])))
    elif len(sys.argv) == 2 and sys.argv[1] == "build":
        build(Path("output/colab/a100/recovery"))
    elif len(sys.argv) == 3 and sys.argv[1] == "notebook":
        print(notebook(int(sys.argv[2])))
    else:
        raise SystemExit("Use python -m scripts.l4_fit build to prepare the optional L4 cell")
