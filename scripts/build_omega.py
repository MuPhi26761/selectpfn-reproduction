"""Build the inert, self-contained Colab form for a bounded Table 6 run."""

from __future__ import annotations

import base64
import hashlib
import io
import zipfile
from pathlib import Path

from scripts.omega_fit import ORDER, store

SOURCE = Path(__file__).resolve().parents[1]
MODULES = {
    "selectpfn": (
        "__init__",
        "bench",
        "budget",
        "data",
        "model",
        "plan",
        "power",
        "prior",
        "train",
        "transfer",
    ),
    "scripts": ("check_colab", "colab_segment", "omega_fit"),
}


def payload(root=SOURCE):
    """Include source code only. Never include a checkpoint or account information."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for folder, names in MODULES.items():
            for module in names:
                name = f"{folder}/{module}.py"
                source = (root / name).read_bytes()
                compile(source, name, "exec")
                z.writestr(zipfile.ZipInfo(name), source, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("scripts/__init__.py"), b"")
    blob = buf.getvalue()
    return hashlib.sha256(blob).hexdigest(), base64.b64encode(blob).decode()


def cell():
    sha, code = payload()
    form = """#@title SelectPFN · tableau 6 · L4
omega_action = "idle" #@param ["idle", "train"]
omega_profile = "compact" #@param ["compact", "paper"]
omega_model = "omega-00-0" #@param OPTIONS
omega_count = 1 #@param {type:"integer"}
omega_step = 0 #@param {type:"integer"}
omega_sha = "" #@param {type:"string"}
omega_blocks = 0 #@param {type:"integer"}
omega_rate = 0.0 #@param {type:"number"}
omega_allowance = 0.0 #@param {type:"number"}

def fit_omega():
    import base64, hashlib, io, re, runpy, sys, zipfile
    from pathlib import Path
    from google.colab import files as omega_files
    if omega_action != "train":
        raise ValueError("Choose train")
    if omega_step and not re.fullmatch("[a-f0-9]{64}",omega_sha):
        raise ValueError("Enter the digest of the starting receipt")
    raw = base64.b64decode("PAYLOAD", validate=True)
    identity = hashlib.sha256(raw).hexdigest()
    if identity != "EXPECTED":
        raise ValueError("Different project source")
    home = Path("/content")
    root = home / ("SelectPFN-omega-" + identity[:12])
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for key in z.namelist():
            file = root / key
            if not file.resolve().is_relative_to(root.resolve()):
                raise ValueError(key)
            file.parent.mkdir(parents=True,exist_ok=True)
            data = z.read(key)
            if not file.exists():
                with file.open("xb") as f:
                    f.write(data)
            if file.is_symlink() or file.read_bytes()!=data:
                raise ValueError(key)
    driver = runpy.run_path(str(root / "scripts/omega_fit.py"))
    driver["validate_run"](omega_profile,omega_model,omega_step)
    selected = driver["lineup"](omega_profile,omega_model,omega_count)
    print("Modèles sélectionnés",selected,flush=True)
    if omega_step:
        expected = home / f"SelectPFN-{omega_profile}-{omega_model}-{omega_step}-{omega_sha}.zip"
        if not expected.exists():
            uploaded = omega_files.upload()
            if len(uploaded)!=1 or hashlib.sha256(next(iter(uploaded.values()))).hexdigest()!=omega_sha:
                raise ValueError("Choose one verified export")
            driver["store"](expected,next(iter(uploaded.values())))
    # Refuse module reuse if another code revision is already in this kernel.
    for key,module in list(sys.modules.items()):
        if key.split(".")[0] in ("selectpfn","scripts"):
            origin = getattr(module,"__file__",None)
            if not origin or not Path(origin).resolve().is_relative_to(root.resolve()):
                raise RuntimeError("Use a clean Python kernel for this revision")
    sys.path.insert(0,str(root))
    try:
        driver["run_series"](root,home,omega_profile,omega_model,omega_count,
                             omega_step,omega_sha,omega_blocks,omega_rate,omega_allowance)
    finally:
        sys.path.pop(0)
if omega_action == "idle":
    print("Aucun entraînement demandé.")
else:
    fit_omega()
"""
    import json

    result = (
        form.replace("OPTIONS", json.dumps(list(ORDER))).replace("EXPECTED", sha).replace("PAYLOAD", code)
    )
    compile(result, "omega_cell.py", "exec")
    return sha, result


def build(dest=Path("output/colab/omega")):
    import nbformat as nb

    sha, program = cell()
    text = """# SelectPFN · fréquence des interactions pures

L’action initiale **idle** ne lance aucun calcul. Le profil **compact** conserve les 40 000 étapes avec une cible de 16 000 cellules. **paper** vise 350 000 cellules. Les résultats restent distincts.

Le champ **omega_count** choisit le nombre de modèles consécutifs à entraîner à partir de **omega_model**. En mode compact, la graine 0 couvre les poids de 0, 30, 12, 3 et 1 %, puis la graine 1 couvre 30, 12, 3 et 1 %. Le profil paper accepte un seul réseau à la fois. Chaque réseau a sa propre initialisation et son propre optimiseur. La série s'arrête dès qu’un modèle reste incomplet.

Sélectionner une L4 puis vérifier le tarif et le solde avant chaque lancement. Indiquer un maximum de 1 à 14 blocs par réseau et un plafond commun à toute la session, au plus égal au budget disponible après la connexion. Un bloc dure au plus une heure d’entraînement. Le programme réserve trente minutes pour les transferts. **Une session Colab connectée peut continuer à consommer des unités après la fin du calcul.** Dans le panneau Fichiers, télécharger chaque archive ZIP et le reçu JSON correspondant avant de déconnecter le GPU.

À la première exécution, conserver l’étape 0 et une empreinte vide. Pour reprendre, sélectionner le premier modèle inachevé et fournir le numéro d’étape et l’empreinte SHA‑256 de sa dernière archive vérifiée. Le carnet demande le fichier si nécessaire. Pour interrompre la série, créer un fichier vide nommé `PAUSE` dans le dossier du modèle actif sous `/content/SelectPFN-omega-runs/<profil>/checkpoints/<modèle>/` ainsi que dans `/content/SelectPFN-omega-runs/`. Remettre le formulaire en mode inactif avant de l’enregistrer.
"""
    book = nb.v4.new_notebook(
        cells=[
            nb.v4.new_markdown_cell(text, id="omega-intro"),
            nb.v4.new_code_cell(program, id="omega-form", metadata={"cellView": "form"}),
        ],
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "colab": {"provenance": []},
        },
    )
    nb.validate(book)
    dest.mkdir(parents=True, exist_ok=True)
    return store(dest / f"SelectPFN-omega-L4-{sha[:12]}.ipynb", nb.writes(book).encode())


if __name__ == "__main__":
    print(build())
