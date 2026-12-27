"""Build a Colab form paired with one verified restore kit, with zero spend by default."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import zipfile
from pathlib import Path

import nbformat as nb

from scripts import a100_recovery as recovery


def count(n):
    return f"{n:,}".replace(",", " ")


def render(filename, digest, meta, last, limit):
    step, target = meta["step"], meta["target"]
    if (
        not recovery.START <= step < 80_000
        or last["step"] != step
        or filename != f"SelectPFN-{target}-reprise-{step}.zip"
    ):
        raise ValueError("The kit and training counters must be for the same step")
    if target not in {"L4", "T4", "G4", "A100"} or not (math.isfinite(limit) and 0 < limit <= 76):
        raise ValueError("Check accelerator and maximum allocation")
    choice = meta["selected"]
    intro = f"""# SelectPFN · reprise à {count(step)} étapes sur {target}

Le modèle principal a traité **{count(last["tasks"])} tâches** et **{count(last["cells"])} cellules**. La prochaine mise à jour est la {count(step + 1)}. Il reste {count(80_000 - step)} étapes avec des lots d’environ 350 000 cellules.

**Vérifier les ressources avant l’exécution**. Demander une seule machine {target}. Vérifier le matériel attribué, le nombre de sessions et le tarif horaire dans Ressources. Libérer toute machine incompatible. La session consomme des unités pendant les transferts et les périodes d’inactivité.

1. Dans Fichiers, déposer `{filename}` dans `/content`. Indiquer le tarif horaire et le crédit affecté à cette session en retirant le coût de la connexion et la réserve. Utiliser au plus {limit:g} unités et réduire ce montant si le budget disponible est inférieur.
2. Régler le mode sur `restore` avec 0 minute et l’étape {step}. Vérifier les compteurs et l’empreinte du modèle ci-dessous. La restauration contrôle aussi le type de GPU et les bibliothèques.
3. Choisir `train` pour 1 à 60 minutes. Le programme réutilise le réglage testé `{choice["variant"]}` avec {choice["workers"]} processus et {choice["prefetch"]} lots préparés par processus.
4. Après chaque tranche, conserver le ZIP téléchargé et vérifier son SHA-256 avant d’indiquer la nouvelle étape. Garder le même tarif et le même crédit initial pour toute la session. Les modes `status` et `export` consultent ou téléchargent la dernière sauvegarde sans entraîner.
5. Repasser en mode `idle` avec les trois valeurs de durée, tarif et crédit à zéro. Enregistrer le carnet. Libérer la machine depuis Gérer les sessions et vérifier que le débit est nul.

**SHA-256 du modèle à restaurer**\x20\x20
`{meta["checkpoint"]}`

**SHA-256 du kit**\x20\x20
`{digest}`"""
    name = "a100" if target == "A100" else "gpu"
    code = recovery.launcher(filename, digest, step, target)
    gate = f'if {name}_mode != "idle":'
    guard = f"""{gate}
    if {name}_mode not in ("restore", "train", "status", "export"):
        raise ValueError("Mode de reprise inconnu")
    if not (0 < {name}_allowance <= {limit!r}):
        raise ValueError("Vérifier le crédit restant pour cette session")
    if {name}_mode == "train" and (type({name}_minutes) is not int or not 1 <= {name}_minutes <= 60):
        raise ValueError("Utiliser une durée entière de 1 à 60 minutes")
    if {name}_mode != "train" and {name}_minutes != 0:
        raise ValueError("Mettre la durée à zéro hors entraînement")
    if type({name}_step) is not int or not {step} <= {name}_step <= 80000:
        raise ValueError("Vérifier la dernière étape exportée")
    if {name}_mode == "restore" and {name}_step != {step}:
        raise ValueError("Le point de départ doit correspondre au kit")"""
    if code.count(gate) != 1:
        raise ValueError("Unexpected recovery launcher")
    code = code.replace(gate, guard)
    if target == "A100":
        code = code.replace("a100_rate = 9.59", "a100_rate = 0.0")
    compile(code, "resume.py", "exec")
    book = nb.v4.new_notebook(
        metadata={
            "accelerator": "GPU",
            "colab": {"gpuType": target},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        }
    )
    book.cells = [
        nb.v4.new_markdown_cell(intro, id="start-here"),
        nb.v4.new_code_cell(code, id="resume-main", metadata={"cellView": "form"}),
    ]
    nb.validate(book)
    return (nb.writes(book) + "\n").encode()


def build(step, limit, dest, output=recovery.DEFAULT):
    # Rebuild from validated input bytes, not a foreign ZIP or notebook.
    with tempfile.TemporaryDirectory() as tmp:
        kit = recovery.make(step, Path(tmp), output)
        raw = kit.read_bytes()
        with zipfile.ZipFile(kit) as z:
            config = json.loads(z.read("recovery.json"))
        latest = recovery.read(output / "verification" / f"colab-main-0-paper-{step}.json")
        if (
            config["checkpoint"] != latest["checkpoint_sha256"]
            or config["source"] != latest["archive_sha256"]
        ):
            raise ValueError("Checkpoint evidence differs")
        book = render(kit.name, recovery.sha(raw), config, latest["last"], limit)
        dest.mkdir(parents=True, exist_ok=True)
        for ext in (".zip", ".zip.sha256", ".py"):
            name = kit.with_suffix(ext).name
            recovery.same_file(dest / name, (kit.parent / name).read_bytes())
        path = dest / kit.with_suffix(".ipynb").name
        recovery.same_file(path, book)
        recovery.same_file(
            path.with_suffix(".ipynb.sha256"), f"{recovery.sha(book)}  {path.name}\n".encode()
        )
        return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    parser.add_argument("--limit", type=float, required=True, help="Session ceiling in compute units")
    parser.add_argument("--dest", type=Path, default=Path("output/colab/a100/recovery"))
    args = parser.parse_args()
    print(build(args.step, args.limit, args.dest))
