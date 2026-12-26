"""Create an optional CPU-default Colab notebook for the mixed-size training continuation."""

from __future__ import annotations

import json

import nbformat as nb

from scripts.build_replay import BASE, PROOF, payload
from scripts.main_continuation import KIT_HASH
from scripts.package import checksum

TARGET = BASE / "output/colab/SelectPFN_Continue.ipynb"

INTRO = """# SelectPFN · Reprendre à partir de l’étape 48 067

Le modèle initial a appris avec des lots de 350 000 cellules visées sur Colab. Cette expérience complémentaire conserve le calendrier des 80 000 mises à jour, les poids et les moments d’AdamW. À partir de l’étape 48 068, la cible passe à **16 000 cellules**. Les résultats restent séparés de ceux du protocole complet et des 17 entraînements réduits.

1. En mode **Aperçu**, exécutez tout sur CPU pour obtenir le plan sans charger de fichier.
2. Pour démarrer, choisissez **Vérifier**, puis fournissez le fichier **recover-main-0-paper-48067.zip** du projet. Pour reprendre une session précédente, utilisez le ZIP de continuation et sa somme SHA-256. Les données et les paramètres restent dans un répertoire temporaire du runtime.
3. Pour un entraînement ou une évaluation, indiquez les minutes et le tarif affiché dans le panneau Ressources. Limitez les unités à celles qui restent disponibles et autorisées. En l’absence de solde fiable, utilisez uniquement un environnement confirmé sans frais. Les valeurs initiales n’autorisent aucune dépense.
4. Exécutez la dernière cellule pour enregistrer le résultat. Pour continuer sur le même runtime, relancez seulement cette cellule. Après chaque segment, téléchargez le ZIP et gardez sa somme de contrôle. Dans Colab, déconnectez et supprimez le runtime après vérification du téléchargement.

Le temps limite est contrôlé entre mises à jour ou évaluations. La durée d’une opération peut dépasser le temps prévu. Une marge de 8 minutes est réservée pour l’export. Le compteur ne coupe pas le runtime. L’évaluation complète des neuf études utilise 4 998 cas et peut télécharger les quatre jeux OpenML publics. Le mode principal seul utilise 720 cas simulés.
"""

FIRST = """#@title 1 · Ouvrir le code de l’expérience
import base64, hashlib, importlib.util, io, json, math, os, sys, tempfile, time, zipfile
from pathlib import Path, PurePosixPath
if "opened_at" not in globals():
    opened_at = time.monotonic()
if sys.version_info < (3,11):
    raise RuntimeError("Python 3.11 ou version plus récente requis.")
on_colab = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
blob = base64.b64decode('''@@DATA@@''')
if hashlib.sha256(blob).hexdigest() != "@@HASH@@":
    raise ValueError("Le code du notebook a changé.")
if "continuation_workspace" not in globals():
    if any(name.split(".")[0] in ("scripts","selectpfn") for name in sys.modules):
        raise RuntimeError("Utilisez un runtime vierge pour ce notebook.")
    continuation_workspace = Path(tempfile.mkdtemp(prefix="selectpfn-continue-"))
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for entry in z.infolist():
            rel = PurePosixPath(entry.filename)
            if not rel.parts or rel.parts[0] not in ("scripts", "selectpfn") or ".." in rel.parts or rel.suffix != ".py":
                raise ValueError("Chemin inattendu.")
            path = continuation_workspace / rel
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(z.read(entry))
    (continuation_workspace/"scripts"/"__init__.py").touch()
    sys.path.insert(0,str(continuation_workspace))
del blob
import torch
from scripts import main_continuation as experiment, continuation_bundle as transfer
from selectpfn.budget import Allowance
from selectpfn.train import train
from selectpfn.evaluate import run
from scripts.fast_eval import faster_draws
if not Path(experiment.__file__).resolve().is_relative_to(continuation_workspace):
    raise RuntimeError("Conflit avec un autre projet dans le runtime.")
torch.set_num_threads(1)
work = continuation_workspace / "study"
weights = work / transfer.BASE
print("Modèle initial",experiment.PREFIX)
print("Objectif après adaptation",experiment.counts(80000))
print("Processeur disponible",torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
"""

IMPORT = """#@title 2 · Charger un seul ZIP vérifié
mode = "Aperçu" #@param ["Aperçu","Vérifier","Entraîner","Évaluer"]
archive = "recover-main-0-paper-48067.zip" #@param {type:"string"}
resume_sha256 = "" #@param {type:"string"}
if mode != "Aperçu":
    if not work.exists():
        source = Path(archive).expanduser()
        if not source.is_file() and on_colab:
            from google.colab import files
            selected=files.upload()
            if len(selected)!=1:
                raise ValueError("Choisissez un seul ZIP.")
            source=Path(next(iter(selected)))
            del selected
        if not source.is_file():
            raise FileNotFoundError("Indiquez le chemin du fichier ZIP.")
        sha=resume_sha256.strip().lower()
        if not sha or sha==experiment.KIT_HASH:
            active=experiment.prepare(source,weights)
        else:
            active=transfer.restore(source,sha,work)
    else:
        active=transfer.inspect(work)
        print("Le runtime contient déjà une copie. La reprise utilise cette copie locale.")
    print("Étape vérifiée",active["step"],"sur 80000")
else:
    print("Aperçu sans chargement de poids ni entraînement.")
"""

RUN = """#@title 3 · Calculer et exporter un segment
minutes = 30 #@param {type:"integer"}
already_connected_minutes = 2 #@param {type:"number"}
authorized_session_units = 0.0 #@param {type:"number"}
displayed_balance = 0.0 #@param {type:"number"}
displayed_units_per_hour = 0.0 #@param {type:"number"}
confirmed_free_runtime = False #@param {type:"boolean"}
until_step = 80000 #@param {type:"integer"}
study = "main" #@param ["main","recommended"]
download_zip = True #@param {type:"boolean"}

def allowance():
    values=(minutes,already_connected_minutes,authorized_session_units,displayed_balance,displayed_units_per_hour)
    if any(not math.isfinite(x) or x<0 for x in values) or not 1<=minutes<=120:
        raise ValueError("Vérifiez les montants et la durée demandée.")
    if confirmed_free_runtime:
        if displayed_units_per_hour!=0 or authorized_session_units!=0:
            raise ValueError("Une session sans frais requiert un tarif et un budget nuls.")
        return minutes
    if not (0<authorized_session_units<=150 and displayed_units_per_hour>0 and displayed_balance>0):
        raise ValueError("Vérifiez les unités restantes et le tarif avant tout calcul.")
    spent=60*already_connected_minutes+time.monotonic()-opened_at
    budget=Allowance(authorized_session_units,0,displayed_balance,displayed_units_per_hour,0,8)
    return budget.minutes(minutes,spent)

if mode=="Aperçu":
    print("Aperçu terminé. Aucun calcul facturable demandé.")
elif mode=="Vérifier":
    print("Vérification réussie. Étape",transfer.inspect(work)["step"])
elif mode in ("Entraîner","Évaluer"):
    info=transfer.inspect(work)
    device="cuda" if torch.cuda.is_available() else "cpu"
    allowed=allowance()
    if allowed<1:
        raise RuntimeError("La marge de temps est insuffisante. Aucun nouveau calcul.")
    print("Durée maximale demandée",allowed,"min",device)
    if mode=="Entraîner":
        if not isinstance(until_step,int) or not info["step"]<until_step<=80000:
            raise ValueError("Choisissez une étape ultérieure ou passez à Évaluer.")
        train(experiment.specification(),weights,device=device,micro_cells=30000,checkpoint_cells=50000,
              workers=0,save_every=100,log_every=100,stop_after=until_step,minutes=allowed,precision="auto")
    else:
        if not info["complete"] or study not in ("main","recommended"):
            raise ValueError("L’évaluation finale commence après les 80 000 mises à jour.")
        with faster_draws():
            run(study,weights/"latest.pt",root=work/"results",device=device,precision="fp32",max_cells=60000,
                packed=True,panel="balanced",minutes=allowed,draws=64)
    checkpoint=torch.load(weights/"latest.pt",map_location="cpu",weights_only=True)
    output_zip=Path.cwd()/("SelectPFN-continuation-"+str(checkpoint["step"])+"-"+str(time.time_ns())+".zip")
    receipt=transfer.snapshot(work,output_zip)
    print("Export vérifié",output_zip.name,output_zip.stat().st_size,"octets")
    print("Étape",receipt["step"],"évaluations",receipt["evaluated"])
    print("SHA-256",receipt["sha256"])
    if download_zip and on_colab:
        from google.colab import files
        files.download(str(output_zip))
    print("Conservez le ZIP et sa somme SHA-256 avant de libérer le runtime.")
else:
    raise ValueError("Mode inconnu.")
"""


def build():
    sources = set((BASE / "selectpfn").glob("*.py"))
    sources.update(
        (BASE / "scripts" / (k + ".py"))
        for k in (
            "check_colab",
            "fast_eval",
            "main_continuation",
            "continuation_bundle",
        )
    )
    code_hash, encoded = payload(sources)
    book = nb.v4.new_notebook(
        metadata=dict(
            colab=dict(name=TARGET.name),
            accelerator="CPU",
            kernelspec=dict(display_name="Python 3", name="python3", language="python"),
        )
    )
    for i, content in enumerate(
        (INTRO, FIRST.replace("@@DATA@@", encoded).replace("@@HASH@@", code_hash), IMPORT, RUN)
    ):
        key = f"cont{i:02d}"
        if i:
            compile(content, key, "exec")
            cell = nb.v4.new_code_cell(content, id=key, metadata=dict(id=key, cellView="form"))
        else:
            cell = nb.v4.new_markdown_cell(content, id=key, metadata=dict(id=key))
        book.cells.append(cell)
    nb.validate(book)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    nb.write(book, TARGET)
    proof = dict(sha256=checksum(TARGET), payload_sha256=code_hash, kit_sha256=KIT_HASH)
    (PROOF / "continuation-notebook.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(TARGET.name, proof["sha256"])


if __name__ == "__main__":
    build()
