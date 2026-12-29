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


def interval_summary(rows, diagnostics):
    """Reconcile complete main-0 results with the paper's paired bounds, retaining repeated tables."""
    completed = {
        (int(r["table"]), r["row"], r["metric"]) for r in rows if r["result_complete"] is True
    }
    selected = {}
    for r in diagnostics:
        key = (int(r["table"]), r["row"], r["metric"])
        if key not in completed:
            continue
        if key in selected or r["interval_relation"] not in {"disjoint", "overlap", "rounding dependent"}:
            raise ValueError(f"Unknown or repeated interval at {key}")
        if (
            type(r["triple_match"]) is not bool
            or type(r["estimate_match"]) is not bool
            or (r["triple_match"] and not r["estimate_match"])
        ):
            raise ValueError(f"Inconsistent printed interval at {key}")
        selected[key] = r
    pairs = [
        r
        for (t, name, key), r in selected.items()
        if t in PAIRS and name.startswith("main-0-vs-") and key == "delta"
    ]
    relations = Counter(r["interval_relation"] for r in selected.values())
    return dict(
        count=len(selected),
        overlap=relations["overlap"],
        disjoint=relations["disjoint"],
        rounding=relations["rounding dependent"],
        points=sum(r["estimate_match"] for r in selected.values()),
        triples=sum(r["triple_match"] for r in selected.values()),
        pairs=len(pairs),
        paired_positive=sum(float(r["paper"]) > 0 and float(r["measured"]) > 0 for r in pairs),
        paired_overlap=sum(r["interval_relation"] == "overlap" for r in pairs),
        paired_separate=sum(r["interval_relation"] == "disjoint" for r in pairs),
    )


def interval_note(rows, source):
    """Describe direction separately from matching at published precision."""
    from scripts.design_contributions import interval_diagnostics

    counts = interval_summary(rows, interval_diagnostics(source))
    if not counts["count"]:
        return []
    lines = ["### Retrouve-t-on les mêmes écarts entre les méthodes ?", ""]
    if counts["pairs"]:
        lines += [
            f"Sur les **{counts['pairs']} comparaisons d’AUPRC complètes** des tableaux 15 et 20 "
            f"portant sur le modèle standard, **{counts['paired_positive']}** donnent un avantage "
            "moyen à SelectPFN dans les deux études. Les intervalles se recoupent dans "
            f"{counts['paired_overlap']} cas et restent séparés dans {counts['paired_separate']} cas, "
            "en tenant compte de la précision des chiffres publiés. Cette lecture précède la "
            "correction de Holm sur la famille complète.",
            "",
        ]
    lines += [
        f"Au total, **{counts['count']} indicateurs complets du standard** comportent une estimation "
        "et deux bornes numériques. Le tableau compte chaque ligne publiée, y compris les résultats "
        "repris dans plusieurs tableaux. Les simulations ont été régénérées indépendamment.",
        "",
        "| Comparaison des intervalles | Nombre |",
        "|---|---:|",
        f"| Recouvrement certain malgré l’arrondi | {counts['overlap']} |",
        f"| Intervalles séparés malgré l’arrondi | {counts['disjoint']} |",
        f"| Conclusion sensible à l’arrondi | {counts['rounding']} |",
        "",
        f"À la précision publiée, {counts['points']} estimations ponctuelles concordent parmi ces "
        f"{counts['count']} indicateurs. Le nombre de concordances incluant aussi les deux bornes "
        f"est de **{counts['triples']}**. Le [détail des intervalles](verification/interval_diagnostics.csv) "
        "couvre toutes les méthodes. Le recouvrement reste descriptif et ne constitue pas un test "
        "d’équivalence entre les études.",
        "",
    ]
    return lines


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
