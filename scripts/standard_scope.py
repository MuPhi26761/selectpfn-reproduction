"""Identify the table metrics for which main-0 is the focal network.

Classify requirements using the registered estimands, never the numerical
outcome. Shared entries across tables are intentionally counted as printed.
"""

from __future__ import annotations

from collections import Counter

from selectpfn.aggregate import PAIRS


def requirement(table, row, metric):
    """Return the extra comparison required for a standard-model entry."""
    if table in PAIRS and row.startswith("main-0-vs-"):
        method = row.removeprefix("main-0-vs-")
        if ("main-0", method) not in PAIRS[table]:
            raise ValueError(f"Unknown comparison {row}")
        if metric == "holm":
            return "family", ("main" if table == 15 else "low"), ""
        return "paired", ("main" if table == 15 else "low"), method
    if row == "main-0":
        if table == 9 and metric in ("bma_tab", "oracle_tab_s0", "exceed", "worst"):
            return "paired", "prediction", "tab_all"
        if table == 13 and metric == "tab_ratio":
            return "paired", "response", "tab_all"
        return "standard", "", ""
    if metric == "main-0" or metric.startswith("main-0_"):
        return "standard", "", ""
    return None


def scope(metrics, jobs):
    """Count complete comparison inputs separately from actual final-model results."""
    lookup = {(r["study"], r["method"]): r for r in jobs}
    if len(lookup) != len(jobs):
        raise ValueError("Repeated study job")

    def ready(study, method):
        row = lookup[study, method]
        if row["status"] == "complete":
            if int(row["records"]) != int(row["expected"]) or not int(row["expected"]):
                raise ValueError("Invalid completed grid")
            if row["required_step"] and row["observed_step"] != row["required_step"]:
                raise ValueError("Wrong training endpoint")
            return True
        return False

    details = []
    for r in metrics:
        t, row, metric = r["table"], r["row"], r["metric"]
        req = requirement(t, row, metric)
        if not req:
            continue
        category, study, method = req
        if category == "family":
            others = sorted({m for pair in PAIRS[t] for m in pair if m != "main-0"})
            reference_complete = all(ready(study, m) for m in others)
            method = " ".join(others)
        else:
            reference_complete = category == "standard" or ready(study, method)
        if (r["complete"] and not reference_complete) or (r["all_match"] and not r["complete"]):
            raise ValueError(f"Inconsistent scope at {t}/{row}/{metric}")
        details.append(
            dict(
                table=t,
                row=row,
                metric=metric,
                requirement=category,
                reference_study=study,
                reference_method=method,
                reference_complete=reference_complete,
                result_complete=r["complete"],
                matches_at_print_precision=r["all_match"],
            )
        )
    return details


def note(rows, jobs, metrics):
    counts = Counter((r["requirement"], r["reference_complete"]) for r in rows)
    primary = [r for r in jobs if r["method"] == "main-0"]
    queries = sum(int(r["expected"]) for r in primary)
    complete = sum(r["result_complete"] for r in rows)
    matched = sum(r["matches_at_print_precision"] for r in rows)
    direct, paired = counts["standard", True], counts["paired", True]
    pending, family = counts["paired", False], counts["family", False] + counts["family", True]
    controls = sorted(
        {
            r["reference_method"]
            for r in rows
            if r["requirement"] == "paired" and not r["reference_complete"]
        }
    )
    finished = len(primary) == 9 and all(r["status"] == "complete" for r in primary)
    verb = "totalisent" if finished else "prévoient"
    if finished:
        remaining = [r for r in rows if not r["result_complete"]]
        missing = Counter(r["requirement"] for r in remaining)
        details = []
        if missing["paired"]:
            details.append(
                f"{missing['paired']} indicateurs dépendent encore de comparaisons "
                "avec une méthode de référence sur tous les cas."
            )
        if missing["family"]:
            details.append(
                f"{missing['family']} valeurs corrigées par la méthode de Holm demandent "
                "l’ensemble des tests de leur famille, y compris ceux du grand réseau."
            )
        if missing["standard"]:
            details.append(f"{missing['standard']} mesures directes restent à vérifier.")
        status = (
            f"Les neuf séries du modèle sont terminées. Sur les **{complete} indicateurs** calculés aux "
            f"effectifs de référence, **{matched}** concordent à la précision publiée, incertitude comprise."
        )
        if remaining:
            status += f" Il reste **{len(remaining)} indicateurs** à compléter. " + " ".join(details)
    else:
        status = (
            f"Avec les références déjà disponibles, {direct + paired} indicateurs peuvent être étudiés "
            "dès que les évaluations correspondantes du standard sont complètes. "
            f"Le rapport principal en contient actuellement **{complete}** à l’échelle de référence, "
            f"dont **{matched}** concordent à la précision affichée, incertitude comprise."
        )
    if controls:
        status += " Les comparaisons incomplètes concernent " + ", ".join(f"`{m}`" for m in controls) + "."
    return [
        "",
        "## Quelle partie des tableaux dépend du modèle standard de graine 0 ?",
        "",
        f"Les {len(primary)} séries de tests de ce modèle {verb} {queries:,} évaluations en comptant ".replace(
            ",", " "
        )
        + "séparément la sélection et la prédiction sur des jeux communs. "
        f"Le [détail par indicateur](verification/standard_scope.csv) recense **{len(rows)} indicateurs "
        f"répartis sur {len({r['table'] for r in rows})} tableaux** où le modèle standard est le sujet principal. "
        f"Les {metrics} indicateurs de l’article incluent des répétitions entre tableaux. "
        "Chaque estimation est regroupée avec son intervalle ou son erreur standard éventuels. "
        "Les effectifs et les paramètres du tableau 14 sont exclus.",
        "",
        "| Données nécessaires en plus des poids finaux et de leurs tests | Indicateurs |",
        "|---|---:|",
        f"| Aucune méthode concurrente | {direct} |",
        f"| Comparaison dont la méthode de référence a tous ses cas | {paired} |",
        f"| Comparaison dont la méthode de référence a encore des cas manquants | {pending} |",
        f"| Correction de Holm sur toute la famille, y compris le grand réseau | {family} |",
        "",
        status + " Les essais réduits et les mesures intermédiaires sont exclus de ce décompte.",
        "",
    ]
