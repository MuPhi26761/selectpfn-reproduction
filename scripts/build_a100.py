"""Create an offline, hash-bound A100 kit from the originally submitted notebook."""

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import nbformat

BASE = Path(__file__).resolve().parents[1]
PROOF = "2018f6dcc9c4385232259ea1ac0d8a002523bb08bb6f4cb13c1897c431ef486f"
CHECK = "dc2669a6be721216af723500e1999a83ef663fd9993111ef51fb705988a54393"
KIT = "SelectPFN-A100-48067.zip"
FROZEN = "387b3252b18205690d3ba37c3f797ceb0317b4b50af13dc0c329117d3e608272"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def build(dest):
    host = BASE / "output/colab"
    doc = json.loads((host / "SelectPFN_Colab.submitted.ipynb").read_text())
    txt = "".join(doc["cells"][4]["source"])
    original = base64.b64decode(txt.split('PAYLOAD = """')[1].split('"""')[0])
    if digest(original) != PROOF:
        raise ValueError("Unexpected notebook sources")
    with zipfile.ZipFile(io.BytesIO(original)) as z:
        data = {s: z.read(s) for s in z.namelist() if s.startswith("selectpfn/") and s.endswith(".py")}
    # The three A100-only scripts are fixed at the original release. Their
    # maintained successors power scripts.build_gpu, including FP16 on T4.
    frozen = host / "a100" / KIT
    if digest(frozen.read_bytes()) != FROZEN:
        raise ValueError("Mismatched A100 reference kit")
    with zipfile.ZipFile(frozen) as previous:
        for name in ("a100_benchmark.py", "a100_run.py", "a100_session.py"):
            data[name] = previous.read(name)
    for f in ("check_colab", "colab_segment", "restore_host"):
        data[f + ".py"] = (BASE / "scripts" / (f + ".py")).read_bytes()
    source = host / "main-0-paper-48067.zip"
    if source.is_file():
        data["segment.zip"] = source.read_bytes()
    else:
        # The portable release includes this export just once, inside its original A100 kit.
        with zipfile.ZipFile(host / "a100" / KIT) as previous:
            data["segment.zip"] = previous.read("segment.zip")
    if digest(data["segment.zip"]) != CHECK:
        raise ValueError("Source segment mismatch")
    dest.mkdir(exist_ok=True, parents=True)
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        for k, v in sorted(data.items()):
            item = zipfile.ZipInfo(k)
            item.external_attr = 0o100644 << 16
            z.writestr(
                item, v, compress_type=zipfile.ZIP_STORED if k.endswith(".zip") else zipfile.ZIP_DEFLATED
            )
    stamp = digest(raw.getvalue())
    target = dest / KIT
    if target.exists() and digest(target.read_bytes()) != stamp:
        raise FileExistsError("Use a separate directory for a different version of this kit")
    target.write_bytes(raw.getvalue())
    target.with_suffix(".zip.sha256").write_text(f"{stamp}  {target.name}\n")
    code = f'''#@title SelectPFN · A100 · essais isolés et reprise vérifiée
a100_mode = "idle" #@param {{type:"string"}}
a100_minutes = 0 #@param {{type:"integer"}}
a100_step = 48067 #@param {{type:"integer"}}
if a100_mode != "idle":
    import hashlib, zipfile, runpy
    from pathlib import Path
    from google.colab import files as a100_files
    a100_zip = Path("/content/{KIT}")
    a100_hash = "{stamp}"
    with a100_zip.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == a100_hash
    a100_dir = a100_zip.parent / ("a100-" + a100_hash[:14])
    a100_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(a100_zip) as pack:
        for member in pack.namelist():
            item = a100_dir / member
            assert item.resolve().is_relative_to(a100_dir.resolve())
            item.parent.mkdir(exist_ok=True, parents=True)
            if not item.exists():
                item.write_bytes(pack.read(member))
            assert item.read_bytes() == pack.read(member)
    runpy.run_path(str(a100_dir/"a100_session.py"))["execute"](a100_dir, a100_mode, a100_minutes, a100_step, a100_files.download)
else:
    print("A100 désactivé. Aucune étape lancée.")'''
    compile(code, "a100_cell.py", "exec")
    (dest / "a100_cell.py").write_text(code + "\n")
    notebook = nbformat.v4.new_notebook(
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        }
    )
    notebook.cells = [
        nbformat.v4.new_markdown_cell("""# SelectPFN sur A100

Cette expérience reprend le modèle principal à 48 067 étapes. Elle sépare la mesure des performances et la reprise du modèle. Le mode initial est désactivé.

1. Contrôler le solde et le tarif dans Ressources, puis choisir une A100. Le kit est prévu pour 9,59 unités par heure et une enveloppe maximale de 76 unités à partir du premier essai. Déduire aussi le temps déjà connecté et les consommations antérieures.
2. Importer le fichier local `SelectPFN-A100-48067.zip` via Fichiers. Le programme vérifie son empreinte. La session doit être vierge.
3. Lancer la cellule avec `bench` puis `flow`. Les deux fichiers JSON téléchargés documentent les mesures, les tolérances et les contrôles. Le modèle principal reste inchangé. `paired` et `validation` retéléchargent les mesures.
4. Après vérification des résultats, le mode `train` exige le numéro de la dernière étape vérifiée et une durée de 1 à 65 minutes. Chaque segment exporte un ZIP complet. Vérifier la copie, actualiser l’étape et confirmer le budget avant de recommencer. `status` indique le dernier compteur. `export` permet de récupérer la sauvegarde après une interruption.
5. Remettre `idle` et 0 minute après usage. Supprimer la session Colab après avoir vérifié la dernière copie. La durée des calculs est limitée dans le code. Colab peut continuer à facturer le GPU tant qu’il reste connecté.
"""),
        nbformat.v4.new_code_cell(code, metadata={"cellView": "form"}),
    ]
    for c, key in zip(notebook.cells, ["instructions", "a100"]):
        c["id"] = key
    nbformat.validate(notebook)
    nbformat.write(notebook, dest / "SelectPFN_A100.ipynb")
    print(stamp, target, len(raw.getvalue()), len(data))
    return stamp


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=BASE / "output/colab/a100")
    build(parser.parse_args().dest)
