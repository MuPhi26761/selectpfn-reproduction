"""Build a short French reading guide from verified snapshot records."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from scripts.release_status import load, read


def num(x, precision=0):
    return f"{float(x):,.{precision}f}".replace(",", " ").replace(".", ",")


def real_data(rows, values):
    """Check the shared observations before comparing the two OpenML panels."""
    available = {(r["study"], r["method"], r["metric"]): r for r in rows}
    details = []
    for study, table, measures in [
        ("known", "12", [("auprc", "AUPRC"), ("fdp", "Part de fausses découvertes")]),
        ("response", "13", [("null_share", "Part de variables ajoutées"), ("tab_ratio", "RMSE / TabPFN")]),
    ]:
        for method, label in [("main-0", "Standard"), ("large", "Grand")]:
            if not any((study, method, m) in available for m, _ in measures):
                continue
            for metric, title in measures:
                row = available[study, method, metric]
                initial = values[table, method, metric]
                if (
                    int(row["initial_cases"]) != int(initial["available"])
                    or int(row["full_cases"]) != int(initial["expected"])
                    or not math.isclose(float(initial["measured"]), float(row["initial"]), abs_tol=1e-12)
                ):
                    raise ValueError(f"OpenML panel mismatch for {method}/{metric}")
                details.append(
                    f"| {table} | {label} | {title} | {num(row['initial_cases'])} → {num(row['full_cases'])} | "
                    f"{num(row['initial'], 4)} | {num(row['full'], 4)} | {initial['published'].replace('.', ',')} |"
                )
    if not details:
        return []
    return [
        "",
        "### Tests sur les données OpenML",
        "",
        "Le tableau 12 utilise des données réelles avec une réponse simulée et des variables actives connues. "
        "Le tableau 13 conserve la réponse observée et ajoute des variables sans signal. "
        "Chaque extension conserve les poids du modèle adapté et tous les cas du test initial.",
        "",
        "| Tableau | Modèle | Mesure | Nombre de cas | Test initial | Test complet | Article |",
        "|---:|---|---|---:|---:|---:|---:|",
        *details,
        "",
        "La RMSE est la racine de l’erreur quadratique moyenne. On calcule la moyenne géométrique "
        "des rapports entre la RMSE de SelectPFN et celle de TabPFN sur chaque cas. "
        "Au-dessus de 1, TabPFN prédit mieux. Les [mesures détaillées](verification/panels/extended_results.csv) "
        "séparent les cas initiaux des cas supplémentaires.",
    ]


def prediction_panel(rows):
    lines = []
    for r in rows:
        if r["group"] != "all" or r["measure"] != "bma_tab":
            continue
        cases, reps, step = (int(r[k]) for k in ("cases", "replicates", "step"))
        x, lo, hi = (float(r[k]) for k in ("estimate", "lo", "hi"))
        if reps not in (1, 5) or cases != 144 * reps or not (0 < lo <= hi < math.inf and 0 < x < math.inf):
            raise ValueError("Inconsistent paired prediction summary")
        name = "Grand adapté" if r["model"] == "large" else "Standard adapté" if step == 4000 else "Lots d’origine"
        lines.append(
            f"| {name} | {num(step)} | {num(cases)} | {num(x, 4)} | {num(lo, 4)} à {num(hi, 4)} |"
        )
    if not lines:
        return []
    return [
        "",
        "### Prédiction sur données simulées",
        "",
        "Une valeur inférieure à 1 indique que SelectPFN prédit mieux que TabPFN en moyenne géométrique. "
        "Chaque rapport compare les racines des erreurs quadratiques moyennes (RMSE) sur les mêmes observations. "
        "SelectPFN utilise 64 tirages et TabPFN un ensemble de huit modèles.",
        "",
        "| Modèle | Étapes | Cas | RMSE SelectPFN / TabPFN | Intervalle à 95 % |",
        "|---|---:|---:|---:|---:|",
        *lines,
        "",
        "Les [comparaisons appariées](verification/panels/tab_prediction_pairs.csv) couvrent 144 configurations. "
        "Chaque extension à cinq répétitions inclut la première. L’article en utilise 50. "
        "Les intervalles reposent sur 2 000 rééchantillonnages des jeux de données à poids fixes.",
    ]


def budget_note(cloud):
    status = " et une session en cours" if cloud.get("active_at_observation") else ""
    stamp = datetime.fromisoformat(cloud["through"]).astimezone(timezone.utc).strftime("%d/%m/%Y à %H h %M")
    summary = (
        f"Au relevé du {stamp} UTC, Colab comptait {cloud['released_sessions']} sessions libérées{status}. "
        f"La durée des connexions et leurs tarifs donnent une consommation estimée de "
        f"**{num(cloud['connected_time_units'], 2)} unités** sur les {num(cloud['cap'])} autorisées. "
    )
    if cloud.get("unreconciled_display"):
        return summary + "L’écart avec le solde affiché reste à vérifier avant toute nouvelle dépense."
    return summary + (
        f"Après une réserve de {num(cloud['reserve'])} unités, le [budget disponible](verification/a100/allowance.json) "
        f"est estimé à {num(cloud['available_after_reserve'], 2)} unités."
    )


def build(out):
    proof = out / "verification"
    panel = out / "budget/report"
    info = load(panel / "panel_summary.json")
    cloud = (
        load(proof / "budget_usage.json")
        if (proof / "budget_usage.json").exists()
        else load(proof / "a100/allowance.json")
    )
    replay = load(proof / "replayed_records.json")
    manifest = load(proof / "record_manifest.json")
    if not replay["byte_identical"] or replay["records_sha256"] != manifest["archive_sha256"]:
        raise ValueError("Rebuild and verify the measured reports first")
    precision = {r["report"]: r for r in read(proof / "precision_by_schedule.csv") if r["table"] == "all"}
    complete = precision["output/report"]
    reduced = precision["output/budget/report"]
    saved = {(r["profile"], r["model"]): r for r in read(proof / "verified_models.csv")}
    plans = [r for r in read(out / "budget/training.csv") if r["profile"] == "budget"]
    models = [saved.get(("budget", r["model"]), {}) for r in plans]
    count = sum(r.get("complete") == "True" for r in models)
    steps = sum(int(r.get("step", 0)) for r in models)
    neural, other = info["model"], info["control"]
    paper = saved["paper", "main-0"]
    case_table = read(proof / "panels/full_main_grid.csv")
    main = {r["method"]: r for r in case_table if r["group"] == "all" and r["metric"] == "auprc"}
    comp = read(panel / "comparison.csv")
    values = {
        (r["table"], r["row"], r["metric"]): r
        for r in comp
        if r["statistic"] == "estimate" and r["kind"] == "performance"
    }
    files = manifest["panels"]["files"]
    guide = [
        "# SelectPFN · Bilan de la reproduction",
        "",
        f"Cette version correspond à l’archive de mesures `{manifest['archive_sha256'][:16]}…`. "
        "Les chiffres ci-dessous concernent les résultats sauvegardés et vérifiés. "
        "Un calcul encore en cours peut être plus avancé.",
        "",
        "**Le rendu des 59 pages a été reproduit. Les résultats expérimentaux diffèrent encore.** "
        "Le [contrôle du PDF](../reference/render_audit.json) compare le texte et les pixels à 144 ppp. "
        "Le recalcul indépendant des tableaux et figures à partir des données sauvegardées a reproduit "
        "les fichiers numériques de cette version à l’octet près.",
        "",
        "[Comparer les résultats](compare/index.html) · [Tableaux et figures en PDF](pdf/SelectPFN-comparison.pdf) "
        "· [Tableau de bord](budget/index.html) · [Rapport de recherche](pdf/SelectPFN-independent.pdf)",
        "",
        "## Avancement du protocole adapté",
        "",
        "| Travail | Terminé | Prévu |",
        "|---|---:|---:|",
        f"| Entraînements | {count} | {len(plans)} |",
        f"| Mises à jour des paramètres | {num(steps)} | {num(sum(int(r['updates']) for r in plans))} |",
        f"| Évaluations des modèles | {neural['complete']} | {neural['jobs']} |",
        f"| Cas mesurés pour ces modèles | {num(neural['observed'])} | {num(neural['planned'])} |",
        f"| Comparaisons avec les autres méthodes | {other['complete']} | {other['jobs']} |",
        f"| Cas mesurés pour les comparaisons | {num(other['observed'])} | {num(other['planned'])} |",
        "",
        "Chaque entraînement adapté conserve les dimensions du réseau, les familles de simulations et les tailles maximales de tableaux. "
        "Il utilise 5 % des mises à jour avec une cible de 16 000 cellules par lot au lieu de 350 000. "
        "Le coût d’une mise à jour dépend des dimensions et du modèle.",
        "",
        "## Résultats principaux",
        "",
        "L’AUPRC mesure la qualité du classement des variables pertinentes. Une valeur plus élevée est préférable. "
        "Chaque colonne ci-dessous utilise les mêmes cas pour les méthodes présentées. "
        "Les 720 premiers cas font partie des 7 200.",
        "",
        "| Modèle | Étapes | AUPRC sur 720 cas | AUPRC sur 7 200 cas |",
        "|---|---:|---:|---:|",
    ]
    for name in ["main-0", "main-1", "main-2", "ablation", "large"] + sorted(
        [n for n in main if n.startswith("paper-")], key=lambda n: int(n.split("-")[1])
    ):
        if name in main:
            row = main[name]
            title = "Lots d’origine" if name.startswith("paper-") else "Adapté · " + name
            guide.append(
                f"| {title} | {num(row['step'])} | {num(row['initial'], 4)} | {num(row['full'], 4)} |"
            )
    if all(f"main-{i}" in main for i in range(3)):
        averages = [
            statistics.mean(float(main[f"main-{i}"][key]) for i in range(3)) for key in ("initial", "full")
        ]
        guide.extend(
            [
                "",
                f"Pour les trois graines d’entraînement, la moyenne des modèles adaptés passe de **{num(averages[0], 4)}** "
                f"à **{num(averages[1], 4)}** en étendant le test. La moyenne publiée au tableau 11 est de **0,750**. "
                "L’augmentation du nombre de cas modifie peu la moyenne.",
            ]
        )
    guide.extend(
        [
            "",
            f"L’entraînement principal sur Colab avec les lots d’origine a été vérifié jusqu’à **{num(paper['step'])} "
            "étapes sur 80 000**. Le tableau 1 indique 0,754 pour le modèle final. "
            + (
                "Les mesures intermédiaires ne permettent pas de conclure sur la valeur finale."
                if int(paper["step"]) < 80000
                else f"Le modèle final obtient {num(main['paper-80000']['full'], 6)} sur les 7 200 cas."
                if "paper-80000" in main
                else "Le panel final de 7 200 cas reste à vérifier."
            ),
        ]
    )
    if (proof / "a100/README.md").is_file():
        guide.extend(
            [
                "",
                "Le [suivi GPU](verification/a100/README.md) distingue les essais de vitesse de "
                "l’entraînement du modèle principal. Le [carnet Colab](colab/gpu/SelectPFN_GPU.ipynb) "
                "reprend les lots d’origine à 48 067 étapes sur G4, L4 ou T4. "
                "La commande `python -m scripts.build_gpu` reconstruit son kit à partir du "
                "[point de départ vérifié](colab/a100/SelectPFN-A100-48067.zip).",
            ]
        )
        if (proof / "a100/index.html").is_file() and (proof / "a100/audit.json").is_file():
            audit = load(proof / "a100/audit.json")
            if "flow" in audit:
                selection = audit["flow"]["selected"]
                gain = float(selection["speedup"])
                status = (
                    f"Le débit a augmenté de **{num((gain - 1) * 100, 1)} %** "
                    "sur les deux séries de validation réunies."
                    if gain > 1
                    else "Les critères de validation ont conduit à conserver le réglage de référence."
                )
                guide.extend(
                    [
                        "",
                        f"[Comparaison sur {audit['gpu']['name']}](verification/a100/index.html). {status} "
                        "Ces mesures incluent la génération des données. Les essais ont utilisé des copies indépendantes.",
                    ]
                )
    transfer = proof / "continuation-transfer.json"
    if transfer.exists():
        saved_tail = load(transfer)
        guide.extend(
            [
                "",
                f"Une copie du modèle à l’étape 48 067 est passée à des lots de 16 000 cellules pour la suite. "
                f"Cette [expérience distincte](verification/continuation-transfer.json) a atteint "
                f"{num(saved_tail['step'])} étapes. Elle conserve l’état de l’optimiseur et le calendrier du taux d’apprentissage.",
            ]
        )
    if "full_main_blocks.csv" in files:
        guide.extend(
            [
                "",
                "[Dix groupes indépendants de cas](verification/panels/full_main_blocks.csv) permettent de vérifier "
                "la variabilité d’un test à cinq répétitions par configuration, à poids fixes.",
            ]
        )
    if "ablation_by_design.csv" in files:
        ablation = [r for r in read(proof / "panels/ablation_by_design.csv") if r["metric"] == "auprc"]
        if [r["group"] for r in ablation] != ["all", *"ABCD"]:
            raise ValueError("Incomplete matched comparison for Table 5")
        guide.extend(
            [
                "",
                "### Comment le changement du mélange d’entraînement affecte-t-il les résultats ?",
                "",
                f"Les deux modèles adaptés ont reçu {num(main['main-0']['step'])} mises à jour. "
                "La variante du tableau 5 retire la famille d’interactions pures, redistribue les poids "
                "et modifie le tirage de certains coefficients. "
                "On soustrait son AUPRC à celle du modèle principal "
                "sur chaque jeu de données. Un écart positif favorise le modèle principal.",
                "",
                "| Scénario | Cas appariés | Principal | Variante | Écart | Intervalle à 95 % |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ablation:
            name = "Ensemble" if row["group"] == "all" else row["group"]
            guide.append(
                f"| {name} | {num(row['cases'])} | {num(row['value'], 4)} | "
                f"{num(row['baseline_value'], 4)} | {num(row['estimate'], 4)} | "
                f"[{num(row['lo'], 4)} à {num(row['hi'], 4)}] |"
            )
        guide.extend(
            [
                "",
                "L’article indique un écart de 0,026 sur l’ensemble et de 0,106 sur C. "
                "Les [intervalles appariés](verification/panels/ablation_by_design.csv) reposent sur "
                "2 000 rééchantillonnages des cas, à poids fixes. Ils ne mesurent pas la variation entre entraînements.",
            ]
        )
    if "extended_results.csv" in files:
        guide.extend(real_data(read(proof / "panels/extended_results.csv"), values))
    if "tab_prediction_pairs.csv" in files:
        guide.extend(prediction_panel(read(proof / "panels/tab_prediction_pairs.csv")))
    if "gp_schedules.csv" in files:
        guide.extend(
            [
                "",
                "### Processus gaussiens",
                "",
                "Le tableau 7 compare les probabilités d’inclusion à une référence calculée par énumération. "
                "L’erreur absolue moyenne doit être faible et l’accord sur l’ensemble des variables doit être élevé.",
                "",
                "| Modèle adapté | Erreur moyenne | Article | Accord | Article |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, title in [
            ("gp-25k", "1 250 étapes"),
            ("gp-100k", "5 000 étapes"),
            ("gp-large", "Grand modèle · 4 000 étapes"),
        ]:
            a, b = (values["7", name, m] for m in ("mae", "agreement"))
            if a["measured"] and b["measured"]:
                guide.append(
                    f"| {title} | {num(a['measured'], 4)} | {num(a['published'], 3)} | "
                    f"{num(b['measured'], 4)} | {num(b['published'], 3)} |"
                )
        guide.extend(
            [
                "",
                "[Détail par durée d’entraînement](verification/panels/gp_schedules.csv). "
                "Les premiers tests utilisent 500 cas. Les extensions à 2 000 cas sont présentées séparément.",
            ]
        )
        expanded = [
            r
            for r in read(proof / "panels/gp_schedules.csv")
            if r["profile"] in ("budget", "compact") and int(r["task_count"]) == 2000
        ]
        if expanded:
            guide.extend(
                [
                    "",
                    "Les résultats suivants portent sur les 2 000 cas du protocole de test. "
                    "La cible d’entraînement reste fixée à 16 000 cellules par mise à jour.",
                    "",
                    "| Modèle | Étapes | Erreur moyenne | Accord | Accord si la référence sélectionne au moins une variable |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for row in expanded:
                label = "Grand" if row["method"] == "gp-large" else "Standard"
                guide.append(
                    f"| {label} | {num(row['step'])} | {num(row['mae'], 4)} | {num(row['agreement'], 4)} | "
                    f"{num(row['reference_nonempty_agreement'], 4)} |"
                )
    guide.extend(
        [
            "",
            "## Dans quelle mesure les chiffres coïncident-ils ?",
            "",
            f"- Le protocole adapté fournit **{reduced['observed']} des 848 estimations**. "
            f"{reduced['meets_point']} respectent l’arrondi ou l’inégalité publiée. "
            f"Sur les {reduced['observed_with_uncertainty']} estimations avec toutes les statistiques associées, "
            f"{reduced['meets_with_uncertainty']} satisfont aussi ces comparaisons.",
            f"- À l’échelle d’origine, **{complete['original_scale_match']} des {complete['original_scale']} estimations "
            "entièrement comparables** concordent avec toutes leurs statistiques associées. "
            "Ces résultats incluent des méthodes de référence. Les comptes des différents protocoles se recoupent.",
            "- Les 848 estimations comptent les répétitions entre tableaux. Les effectifs sont suivis séparément. "
            "Un accord après arrondi ne prouve pas une identité des valeurs avant arrondi.",
            "- Les [sources publiques](verification/public_material.json) consultées ne fournissent ni les poids de l’auteur "
            "ni la convention exacte de hachage des simulations. Le tirage des poids du réseau du scénario D reste inconnu. "
            "Le texte et le tableau 20 donnent deux bornes différentes pour la même comparaison avec LinearPFN, 0,054 et 0,053.",
            "",
            "## Budget et reprise",
            "",
            budget_note(cloud),
            "",
            "1. Pour recalculer les résultats sans entraînement, ouvrez [le notebook CPU](../SelectPFN_Replay.ipynb) "
            "dans Colab avec le fichier **SelectPFN-records.zip** de la même version.",
            "2. Pour reproduire le protocole adapté, utilisez [le notebook de budget](../SelectPFN_Budget.ipynb). "
            "Vérifiez le tarif et le temps restant avant toute utilisation payante.",
            "3. Pour reprendre le modèle principal avec des lots plus petits, ouvrez [le notebook de reprise](colab/SelectPFN_Continue.ipynb). "
            "Les archives de poids sont indépendantes du ZIP de mesures.",
            "",
            "## Couverture détaillée",
            "",
            "| Modèle | Mises à jour vérifiées | Objectif adapté |",
            "|---|---:|---:|",
        ]
    )
    for plan, state in zip(plans, models, strict=True):
        guide.append(f"| {plan['model']} | {num(state.get('step', 0))} | {num(plan['updates'])} |")
    guide.extend(
        [
            "",
            "Le [registre des évaluations](budget/report/panel_coverage.csv) indique les cas terminés et restants "
            "pour chaque étude et chaque méthode. La [comparaison complète](compare/results.csv) conserve les résultats "
            "sans arrondi, les effectifs et les absences de mesure.",
        ]
    )
    (out / "BILAN.md").write_text("\n".join(guide) + "\n")


if __name__ == "__main__":
    build(Path("output"))
