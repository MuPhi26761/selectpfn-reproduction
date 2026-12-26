"""Produce a French reading guide from the verified measurements of this experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts import a100_audit, a100_benchmark, a100_recovery

NAMES = {
    "auto": "PyTorch automatique",
    "cache": "Conservation de davantage d’activations",
    "flash": "FlashAttention sans masque",
    "efficient_short": "Attention économe si longueur ≤ 64",
    "native_ln": "LayerNorm sans promotion automatique",
    "wide": "Micro-lot plafonné à 520 000",
    "no_slice": "Suppression d’une copie du contexte",
    "compiled_mlp": "Compilation du MLP",
}


def name(code, device="A100"):
    label = " + ".join(NAMES[key] for key in code.split("+"))
    return label.replace("520 000", "225 000") if device == "T4" else label


def num(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def percent(value, d=1):
    return num(100 * value, d) + " %"


def pool(trials, selection):
    chosen = [x for x in trials if all(x[k] == selection[k] for k in ("variant", "workers", "prefetch"))]
    if not chosen or len({x["stop"] for x in chosen}) != len(chosen):
        raise ValueError("Missing or duplicate condition")
    total = sum(x["measured_steps"] for x in chosen)
    duration = sum(x["steady_s"] for x in chosen)
    wait = sum(x["wait_s"] * x["measured_steps"] for x in chosen)
    return dict(
        measured=total,
        steps_h=3600 * total / duration,
        s_step=duration / total,
        wait=wait / duration,
        peak=max(t["peak_gb"] for t in chosen),
        n=len(chosen),
        passed=all(t["pass"] for t in chosen),
        delta=max(t["delta_ratio"] for t in chosen),
        selection=max(t["max_loss_diff"]["selection_bce"] for t in chosen),
        prediction=max(t["max_loss_diff"]["prediction_nll"] for t in chosen),
    )


def input_note(data, evidence):
    """Summarise component differences, retaining the original bitwise test."""
    from scripts.input_parity import combine

    rows = data["batches_detail"]
    if (
        not evidence
        or data["benchmark_sha256"] != evidence["benchmark_sha256"]
        or len(rows) != evidence["paired_input_hashes"]
        or len({r["step"] for r in rows}) != len(rows)
        or sum(r["identical"] for r in rows) != evidence["local_byte_matches"]
        or sum(r["tasks"] for r in rows) != data["tasks"]
        or combine(rows) != data["summary"]
    ):
        raise ValueError("Input comparison differs from the paired experiment")
    if {r["step"] - 1 for r in rows} != set(
        a100_benchmark.PHASE2 + a100_benchmark.PHASE3 + a100_benchmark.STRESS
    ):
        raise ValueError("Input comparison used another schedule")
    stats = data["summary"]
    lab = stats["labels"]
    masks = sum(stats[k]["values_differ"] for k in ("forced_mask", "sample_flag", "uniform_1", "uniform_2"))
    details = []
    for k, label in (("features", "variables explicatives"), ("responses", "réponses")):
        r = stats[k]
        if r["bits_differ"] == 0:
            details.append(f"Les {num(r['size'])} valeurs des {label} sont identiques à l’octet près.")
            continue
        peak = f"{r['max_abs']:.3g}".replace(".", ",")
        details.append(
            f"Pour les {label}, {num(r['values_differ'])} valeurs sur {num(r['size'])} diffèrent "
            f"avec un écart absolu maximal de {peak}."
        )
    labels = (
        f"Les étiquettes de pertinence coïncident pour les {num(lab['size'])} variables."
        if not lab["values_differ"]
        else f"La pertinence diffère pour {num(lab['values_differ'])} des {num(lab['size'])} variables."
    )
    subsets = (
        "Les masques imposés et les tirages de sous-ensembles coïncident."
        if not masks
        else f"Les masques imposés et les tirages de sous-ensembles présentent {num(masks)} différences."
    )
    return " ".join(
        [f"Comparaison Mac et Colab sur {num(data['tasks'])} tâches simulées.", labels, subsets, *details]
    )


def render(evidence, inputs, budget, schedule, completed, parity=None):
    sections = []
    add = sections.append
    target = a100_recovery.device(evidence["gpu"]) if evidence else "GPU"
    probe, validation = a100_recovery.filenames(target)
    precision = "FP16 avec ajustement de l’échelle des gradients" if target == "T4" else "BF16"
    add(f"# SelectPFN sur {target}")
    if not evidence:
        add("**Mesures GPU en attente.** Aucune accélération n’est encore établie pour cette reprise.")
    elif "flow" not in evidence:
        add(
            "**Comparaison des opérations terminée.** La validation avec le chargement des données reste à faire."
        )
    else:
        pick = evidence["flow"]["selected"]
        gain = pick["speedup"]
        if gain > 1:
            add(
                f"**Gain de débit de {percent(gain - 1)}** sur les deux fenêtres de validation réunies. "
                f"Cela correspond à {percent(1 - 1 / gain)} de temps en moins pour le même nombre de mises à jour sur ces fenêtres."
            )
        else:
            add(
                "**Réglage de référence conservé.** Aucune autre configuration testée n’a rempli tous les critères de vitesse et de fidélité de bout en bout."
            )
        add(
            f"Le réglage retenu pour le modèle principal associe « {name(pick['variant'], target)} » à {pick['workers']} processus de chargement "
            f"et jusqu’à {pick['prefetch']} lots préparés à l’avance par processus."
        )
    add("## Protocole et mesures de contrôle")
    add(
        "Le modèle principal repart de la sauvegarde vérifiée à 48 067 étapes, avec l’état d’AdamW et sa courbe de taux d’apprentissage. "
        f"La référence emploie PyTorch, la précision mixte {precision}, AdamW fusionné, cinq processus et deux lots anticipés par processus. "
        "Le modèle a six couches et une largeur de 128. Il vise 350 000 cellules par mise à jour, avec le tirage des tables en ligne, "
        "le sous-échantillonnage du modèle et l’écrêtage du gradient à 1. "
        "La limite de découpage en micro-lots change uniquement la répartition du calcul d’une mise à jour. "
        "Le plan suit la section sur l’entraînement de [SelectPFN, version 1](https://arxiv.org/abs/2610.21950v1)."
    )
    add(
        "Les étapes 1 à 36 662 ont utilisé une A100 en BF16, puis les étapes 36 663 à 48 067 un T4 en FP16. "
        "Les essais temporaires repartent du même point et sont écartés de la trajectoire. "
        "Le modèle à lots réduits de 16 000 cellules reste une expérience distincte."
    )
    add(
        f"Les {num(len(inputs))} lots appariés représentent {num(sum(r['dimensions'][0] for r in inputs.values()))} tâches "
        f"et {num(sum(r['cells'] for r in inputs.values()))} cellules. "
        "Deux passages chronométrés en ordre inverse portent chacun sur 12 lots de la deuxième phase et 24 de la troisième. "
        "Douze vérifications numériques indépendantes incluent quatre cas de grande dimension. "
        "Seuils sur les différences absolues des pertes de sélection et de prédiction ≤ 0,001 et 0,005. "
        "Écarts relatifs maximaux de 2,5 % sur les gradients et 5 % sur la mise à jour, sans changement de masque."
    )
    if target == "T4":
        add(
            "La limite de référence sur T4 est de 147 000 cellules par micro-lot. "
            "La variante élargie en vise 225 000. La mise à jour d’AdamW intervient après l’accumulation de tous les gradients du lot."
        )
    else:
        add(
            "Au plafond de 380 000 cellules, le découpage en plusieurs micro-lots concerne "
            "[983 des 31 933 mises à jour restantes](partitions.json), soit 3,08 %. Avant les essais, "
            "le choix des lots a été ajusté sur les seules dimensions pour inclure un tel découpage "
            "sur 36 lots chronométrés et deux sur quatre cas de grande dimension. Ces quelques cas "
            "permettent de vérifier le code mais limitent la précision du gain attribuable au seul découpage."
        )
    if evidence:
        gpu = evidence["gpu"]
        repeat = evidence["reference_repeat"]
        add(
            f"GPU {gpu['name']} de {num(gpu['memory_gb'], 1)} Go. PyTorch {gpu['torch']}, CUDA {gpu['cuda']}. "
            f"Le contrôle répété du réglage de référence {'satisfait' if repeat['accepted'] else 'dépasse'} les seuils numériques. "
            f"Les variantes partagent {evidence['paired_input_hashes']} empreintes de lots sur cette machine. "
            f"La régénération sur le Mac en retrouve {evidence['local_byte_matches']} à l’octet près. "
            "Les empreintes portent uniquement sur les données générées pour cette reproduction."
        )
        if parity:
            add(input_note(parity, evidence) + " [Détail par lot et par composante](input-parity.json)")
        add("## Temps de calcul des mises à jour")
        add(
            "Le chronométrage couvre le transfert des tenseurs, les deux passes du modèle, les gradients et AdamW. "
            "Il exclut la création des tâches sur CPU. Le débit relatif vaut le temps de référence divisé par le temps de la variante, pour les mêmes lots. "
            "Les bornes à 95 % proviennent de 5 000 rééchantillonnages appariés des 36 lots, en gardant ensemble les deux passages. "
            "Elles ne mesurent pas la variabilité entre machines."
        )
        table = [
            "| Variante | Étapes/h | Débit relatif | Bornes à 95 % | Pic en Go | Masques modifiés¹ | Critères numériques |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in evidence["rows"]:
            label = name(r["option"], target)
            if r["status"] != "checked":
                table.append(f"| {label} | — | — | — | — | — | Essai incomplet |")
                continue
            table.append(
                f"| {label} | {num(r['rate'])} | ×{num(r['speedup'], 3)} | {num(r['low'], 3)} – {num(r['high'], 3)} | "
                f"{num(r['peak_gb'], 2)} | {num(r['mask_changes'])} | {'Oui' if r['eligible'] else 'Non'} |"
            )
        add("\n".join(table))
        add(
            "¹ Nombre maximal de décisions différentes pour un même lot par rapport à la référence. "
            "La sélection exige aussi un gain global d’au moins 3 %, un gain sur chacun des passages, "
            "aucune baisse en troisième phase, au plus 5 % de baisse en deuxième phase et un pic inférieur à 90 % de la mémoire du GPU. "
            f"La variante retenue pour la validation est « {name(evidence['candidate'], target)} »."
        )
        if "flow" in evidence:
            add("## Entraînement avec le chargement des données")
            add(
                "Les deux fenêtres utilisent 48 et 64 mises à jour après 13 étapes d’amorçage chacune. "
                "Elles partent de copies du même modèle à l’étape 48 067. "
                "Les compteurs, les taux d’apprentissage et la chronologie des lots sont contrôlés. "
                "L’adoption d’un changement exige au moins 2,5 % de gain global et un gain dans les deux fenêtres. "
                "Les écarts des pertes doivent rester sous 0,002 et 0,01 et la distance finale aux poids de référence "
                "doit rester inférieure ou égale à 8 % de la distance parcourue par la référence."
            )
            flow = evidence["flow"]
            keys = ("variant", "workers", "prefetch")
            choices = list(dict.fromkeys(tuple(t[k] for k in keys) for t in flow["trials"]))
            table = [
                "| Variante | Processus | Anticipation | Étapes/h | Attente des données | Écart relatif des poids | Fenêtres validées |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for condition in choices:
                selection = dict(zip(keys, condition, strict=True))
                stats = pool(flow["trials"], selection)
                label = name(selection["variant"], target)
                if all(pick[k] == v for k, v in selection.items()):
                    label = f"**{label}**"
                table.append(
                    f"| {label} | {condition[1]} | {condition[2]} | {num(stats['steps_h'])} | "
                    f"{percent(stats['wait'])} | {percent(stats['delta'], 3)} | "
                    f"{'Oui' if stats['n'] == 2 and stats['passed'] else 'Non'} |"
                )
            add("\n".join(table))
            add(
                "Ces mesures de bout en bout concernent la deuxième phase. Le coût par étape peut changer à partir de la 53 335ᵉ, "
                "où les tables peuvent avoir jusqu’à 500 colonnes. Les calculs sur des lots isolés de troisième phase ne remplacent pas la mesure sur la trajectoire."
            )
    add("## Avancement vérifié et budget")
    last = completed["last"]
    left = schedule[80000]
    add(
        f"**{num(last['step'])} / 80 000 étapes** vérifiées dans l’export, soit {num(last['tasks'])} tâches et {num(last['cells'])} cellules. "
        f"Le calendrier déterministe prévoit {num(left['predicted_tasks'])} tâches et {num(left['predicted_cells'])} cellules au terme des 80 000 étapes. "
        "Les projections sont issues des seules dimensions des tables."
    )
    if last["step"] > 48067:
        duration = last["seconds"] - float(schedule[48067]["seconds"])
        n = last["step"] - 48067
        add(
            f"Les {num(n)} nouvelles étapes exportées ont pris {num(duration / 3600, 2)} h d’entraînement mesuré, "
            f"soit {num(n * 3600 / duration)} étapes/h en incluant les attentes de chargement. "
            "Le temps de connexion supplémentaire est comptabilisé dans le suivi des unités."
        )
    add(
        f"À la date de la lecture du {budget['through'][:10]} à {budget['through'][11:19]} UTC, "
        f"le solde estimé sous le plafond cumulé de {num(budget['cap'])} unités était de {num(budget['remaining_before_reserve'], 2)} unités. "
        f"Après la réserve de {num(budget['reserve'])} unités, cela laisse {num(budget['available_after_reserve'], 2)} unités. "
        "Le suivi prend la plus prudente des estimations issues de la durée de connexion et des variations du solde corrigées du changement d’abonnement."
    )
    add("## Fichiers de contrôle")
    links = [
        "[Lots régénérés](../a100-local-inputs.json)",
        "[Calendrier](../stream_check.csv)",
        "[Budget](allowance.json)",
    ]
    if evidence:
        links.extend(
            [
                "[Temps et écarts](measures.csv)",
                "[Analyse](audit.json)",
                f"[Mesures brutes]({probe})",
            ]
        )
        if "flow" in evidence:
            links.extend(
                ["[Validation des réglages](pipeline.csv)", f"[Journaux des essais]({validation})"]
            )
    add(" · ".join(links))
    return "\n\n".join(sections) + "\n"


def report(output):
    root = output / "verification"
    dest = root / "a100"
    dest.mkdir(exist_ok=True, parents=True)
    read = a100_recovery.read
    data = read(root / "a100-local-inputs.json")
    checked = None
    if (dest / "audit.json").exists():
        checked = read(dest / "audit.json")
        probe, final = a100_recovery.filenames(a100_recovery.device(checked["gpu"]))
        pair = dest / probe
        a100_audit.match_sha(pair, checked["benchmark_sha256"])
        if "flow" in checked:
            valid = dest / final
            a100_audit.match_sha(valid, checked["flow"]["validation_sha256"])
            if a100_audit.end_to_end(valid, pair) != checked["flow"]:
                raise ValueError("Validation differs")
        if "variants" not in read(pair) or read(pair)["limits"] != a100_benchmark.THRESHOLDS:
            raise ValueError("Unexpected measurement format")
    with (root / "stream_check.csv").open() as stream:
        schedule = {
            int(r["step"]): {k: int(r[k]) for k in ("predicted_tasks", "predicted_cells")}
            for r in csv.DictReader(stream)
        }
    schedule[48067] = {"seconds": read(root / "colab-main-0-paper-48067.json")["last"]["seconds"]}
    latest = max(root.glob("colab-main-0-paper-*.json"), key=lambda p: int(p.stem.split("-")[-1]))
    completed = read(latest)
    if not completed["schedule_verified"]:
        raise ValueError("Schedule not verified")
    if completed["last"]["step"] > 48067:
        if not checked or "flow" not in checked:
            raise ValueError("No GPU validation for the new work")
        a100_recovery.verify_history(
            read(root / "colab-main-0-paper-48067.json"),
            completed,
            checked["flow"]["selected"],
            checked["gpu"],
        )
    ledger = root / "budget_usage.json"
    overview = dest / "allowance.json"
    if ledger.exists():
        total = read(ledger)
        keys = (
            "through",
            "cap",
            "reserve",
            "released_sessions",
            "active_at_observation",
            "unreconciled_display",
            "connected_time_units",
            "remaining_before_reserve",
            "available_after_reserve",
        )
        overview.write_text(json.dumps({k: total[k] for k in keys}, indent=2) + "\n")
    parity = dest / "input-parity.json"
    content = render(
        checked,
        data["inputs"],
        read(overview),
        schedule,
        completed,
        read(parity) if parity.is_file() else None,
    )
    path = dest / "README.md"
    path.write_text(content)
    print(path, completed["last"]["step"], "tested" if checked else "pending")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("output"))
    report(cli.parse_args().output)
