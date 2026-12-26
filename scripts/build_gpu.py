"""Assemble the G4, L4 and T4 comparison from the verified portable starting state."""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import nbformat as nb

from scripts.build_a100 import BASE, CHECK, KIT, digest
from scripts.gp_colab_bridge import keep

ANCHOR = "387b3252b18205690d3ba37c3f797ceb0317b4b50af13dc0c329117d3e608272"
FILENAME = "SelectPFN-GPU-48067.zip"


def launcher(sha):
    code = f'''#@title SelectPFN · GPU · essais isolés et reprise
gpu_type = "G4" #@param {{type:"string"}}
gpu_mode = "idle" #@param {{type:"string"}}
gpu_minutes = 0 #@param {{type:"integer"}}
gpu_step = 48067 #@param {{type:"integer"}}
gpu_rate = 0.0 #@param {{type:"number"}}
gpu_allowance = 0.0 #@param {{type:"number"}}
if gpu_mode != "idle":
    if gpu_type not in ("G4", "L4", "T4"):
        raise ValueError("Choisir le GPU attribué dans Ressources")
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as gpu_files
    gpu_zip = Path("/content/{FILENAME}")
    gpu_sha = "{sha}"
    with gpu_zip.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != gpu_sha:
            raise ValueError("Empreinte du kit GPU incorrecte")
    gpu_dir = gpu_zip.parent / ("gpu-" + gpu_sha[:14])
    gpu_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(gpu_zip) as pack:
        for name in pack.namelist():
            item = gpu_dir / name
            if not item.resolve().is_relative_to(gpu_dir.resolve()) or item.is_symlink():
                raise ValueError(name)
            item.parent.mkdir(exist_ok=True, parents=True)
            if not item.exists():
                item.write_bytes(pack.read(name))
            if item.read_bytes() != pack.read(name):
                raise ValueError(name)
    runpy.run_path(str(gpu_dir/"a100_session.py"))["execute"](
        gpu_dir, gpu_mode, gpu_minutes, gpu_step, gpu_files.download, gpu_rate, gpu_allowance, gpu_type)
else:
    print("GPU désactivé. Aucune étape lancée.")'''
    compile(code, "gpu_cell.py", "exec")
    return code


def build(dest):
    archive = BASE / "output/colab/a100" / KIT
    if digest(archive.read_bytes()) != ANCHOR:
        raise ValueError("The source kit is not the verified 48,067-step snapshot")
    with zipfile.ZipFile(archive) as z:
        data = {n: z.read(n) for n in z.namelist()}
    if digest(data["segment.zip"]) != CHECK:
        raise ValueError("Wrong training segment")
    for name in ("a100_benchmark.py", "a100_run.py", "a100_session.py"):
        data[name] = (BASE / "scripts" / name).read_bytes()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, blob in sorted(data.items()):
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            z.writestr(
                info,
                blob,
                compress_type=zipfile.ZIP_STORED if name.endswith(".zip") else zipfile.ZIP_DEFLATED,
            )
    raw = out.getvalue()
    sha = digest(raw)
    target = dest / FILENAME
    keep(target, raw)
    keep(target.with_suffix(".zip.sha256"), f"{sha}  {target.name}\n".encode())
    code = launcher(sha)
    keep(dest / "gpu_cell.py", (code + "\n").encode())
    book = nb.v4.new_notebook(
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": "G4"},
            "kernelspec": {"display_name": "Python 3", "language": "python3", "name": "python3"},
        }
    )
    book.cells = [
        nb.v4.new_markdown_cell("""# SelectPFN sur G4, L4 ou T4

Le modèle principal repart de la mise à jour 48 067 sur 80 000 avec l’état de son optimiseur. Les 350 000 cellules visées par mise à jour et les tirages des tâches restent inchangés. Les tests utilisent des copies temporaires du modèle.

1. Vérifier le matériel réellement attribué, le solde et le tarif dans Ressources. Renseigner `gpu_type` avec G4, L4 ou T4. Sur T4, la précision FP16 et le facteur d’échelle sont repris du point de départ. Sur G4 et L4, les calculs utilisent BF16. Téléverser `SelectPFN-GPU-48067.zip` dans une session vierge.
2. Saisir le tarif observé et le nombre d’unités allouées à cette session après déduction du temps déjà connecté. Le plafond technique est de 76 unités. Garder une marge pour les transferts et la déconnexion.
3. Lancer `bench` puis `flow` avec 0 minute et 48 067 comme point de départ. Enregistrer les deux fichiers JSON et contrôler leurs empreintes avec `scripts.a100_audit` en spécifiant le kit GPU. Les modes `paired` et `validation` les téléchargent à nouveau.
4. Après validation, choisir `train`, une durée de 1 à 65 minutes et la dernière étape vérifiée. Vérifier l’export ZIP avant de continuer. Le mode `status` affiche le dernier compteur et `export` récupère la dernière sauvegarde après interruption.
5. Remettre `idle`, 0 minute et 0 unité à la fin. Supprimer la session après vérification du dernier export. La facturation continue tant que le GPU reste connecté."""),
        nb.v4.new_code_cell(code, metadata={"cellView": "form"}),
    ]
    for c, label in zip(book.cells, ("instructions", "gpu"), strict=True):
        c["id"] = label
    nb.validate(book)
    keep(dest / "SelectPFN_GPU.ipynb", (nb.writes(book) + "\n").encode())
    print(target, len(raw), sha)
    return sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=BASE / "output/colab/gpu")
    build(parser.parse_args().dest)
