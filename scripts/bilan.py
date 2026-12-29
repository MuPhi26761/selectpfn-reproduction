"""Build a short French reading guide from verified snapshot records."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from scripts.release_status import filehash, load, read, summarize_metrics
from scripts.standard_scope import interval_note, scope
from scripts.standard_scope import note as scope_note
from selectpfn.report import write_csv


def num(x, precision=0):
    return f"{float(x):,.{precision}f}".replace(",", " ").replace(".", ",")


def training_guide(training, saved):
    """Keep the two main-0 schedules and the units of work distinct."""
    plan = {r["profile"]: r for r in training if r["model"] == "main-0"}
    lines = [
        "## Entraînement principal et entraînements adaptés",
        "",
        "À chaque étape, le réseau analyse un lot de tableaux simulés. Il apprend à reconnaître les "
        "variables utiles et à prédire la réponse sur de nouvelles lignes, puis ajuste ses poids une fois. "
        "Le nombre de cellules d’un tableau est le produit du nombre de lignes par le nombre de variables. "
        "Le nombre de tableaux par lot varie selon leur taille.",
        "",
        "Les deux entraînements ci-dessous ont la même architecture et la même graine aléatoire. "
        "Chacun possède ses propres poids et son propre compteur. Leurs étapes ne s’additionnent pas.",
        "",
        "| Entraînement de `main-0` | Étapes vérifiées | Étapes prévues | Cellules visées par lot | Tableaux vus |",
        "|---|---:|---:|---:|---:|",
    ]
    for profile, title in (("paper", "Principal"), ("budget", "Adapté")):
        row = plan[profile]
        state = saved.get((profile, "main-0"))
        target = int(row["updates"])
        if state and (
            int(state["steps"]) != target
            or not 0 <= int(state["step"]) <= target
            or (state["complete"] == "True") != (int(state["step"]) == target)
        ):
            raise ValueError(f"Inconsistent main-0 checkpoint for {profile}")
        step, tasks = (num(state["step"]), num(state["tasks"])) if state else ("—", "—")
        lines.append(f"| {title} | {step} | {num(target)} | {num(row['target_cells'])} | {tasks} |")
    fraction = 100 * int(plan["budget"]["cells"]) / int(plan["paper"]["cells"])
    lines.extend(
        [
            "",
            f"Sur l’ensemble du [plan d’entraînement](budget/training.csv), le modèle standard adapté "
            f"traite environ {num(fraction, 2)} % des cellules du modèle principal. "
            "Le temps de calcul dépend également des dimensions de chaque tableau.",
            "",
            "Un entraînement est terminé lorsque les poids ont été vérifiés à la dernière étape prévue. "
            "Une évaluation est terminée lorsque tous ses cas ont été mesurés. Un modèle peut avoir plusieurs "
            "évaluations. La concordance des résultats avec l’article se mesure séparément.",
            "",
        ]
    )
    return lines


def adapted_training(training, saved):
    """Count distinct training runs independently of seeds, test panels and saved milestones."""
    groups = [
        ("Standard, graines 0, 1 et 2", [f"main-{i}" for i in range(3)]),
        ("Grand réseau", ["large"]),
        ("Modification du mélange de simulations", ["ablation"]),
        (
            "Fréquence des interactions, tableau 6",
            [f"omega-{w:02d}-{s}" for w in (0, 1, 3, 12, 30) for s in range(2 if w else 1)],
        ),
        ("Variables témoins, knockoff+", ["knockoff"]),
        ("Processus gaussiens, réseau standard", ["gp"]),
        ("Processus gaussiens, grand réseau", ["gp-large"]),
    ]
    names = {m for _, models in groups for m in models}
    plan = {(r["profile"], r["model"]): r for r in training if r["profile"] in ("paper", "budget")}
    if set(plan) != {(k, m) for k in ("paper", "budget") for m in names} or len(plan) != sum(
        r["profile"] in ("paper", "budget") for r in training
    ):
        raise ValueError("Missing or repeated training plan")
    lines = [
        "",
        "### Que comptent les 17 entraînements adaptés ?",
        "",
        "Chaque ligne regroupe des modèles avec le même calendrier. Les deux dernières colonnes "
        "indiquent les nombres d’étapes prévus par modèle. Pour les lots d’origine, le protocole "
        "vise 350 000 cellules, au milieu de la plage de 300 000 à 400 000 de l’article. "
        "La variante du mélange reprend la durée standard par hypothèse. Pour knockoff+, "
        "le plan retient la borne haute de la plage de 50 000 à 60 000 étapes.",
        "",
        "| Famille | Adaptés terminés | Étapes adaptées | Étapes de référence |",
        "|---|---:|---:|---:|",
    ]
    for label, models in groups:
        ready = 0
        adapted, original = [int(plan[p, models[0]]["updates"]) for p in ("budget", "paper")]
        for m in models:
            for profile, target, cells in (("paper", original, 350000), ("budget", adapted, 16000)):
                entry = plan[profile, m]
                if (
                    int(entry["updates"]) != target
                    or int(entry["target_cells"]) != cells
                    or 20 * adapted != original
                ):
                    raise ValueError(f"Different training plans for {m}")
            state = saved.get(("budget", m))
            if not state:
                continue
            k = int(state["step"])
            if (
                int(state["steps"]) != adapted
                or not 0 <= k <= adapted
                or state["complete"] != str(k == adapted)
            ):
                raise ValueError(f"Inconsistent budget checkpoint for {m}")
            ready += k == adapted
        lines.append(f"| {label} | {ready} / {len(models)} | {num(adapted)} | {num(original)} |")
    lines.extend(
        [
            "",
            "Les deux évaluations du processus gaussien standard utilisent les poids enregistrés "
            "à deux moments du même entraînement. Le modèle principal avec les lots de 350 000 cellules "
            "et la série supplémentaire de 100 000 étapes en petits lots pour les processus gaussiens "
            "sont suivis séparément.",
        ]
    )
    return lines


def extension_guide(jobs, coverage):
    """Count complete test sets while keeping their smaller prefixes out of the totals."""
    plan = {(r["study"], r["method"]): r for r in jobs if r["role"] == "model"}
    done = set()
    initial = total = 0
    for row in coverage:
        key = row["study"], row["method"]
        if key not in plan or row["records"] != row["expected"]:
            continue
        job = plan[key]
        if (
            key in done
            or job["complete"] != "True"
            or job["paper"] != row["records"]
            or job["update"] != row["step"]
            or not job["weights"]
            or job["weights"] != row["sha256"]
        ):
            raise ValueError(f"Inconsistent test extension at {key}")
        done.add(key)
        initial += int(job["observed"])
        total += int(row["records"])
    if not done:
        return []
    return [
        "",
        f"**{len(done)} des {len(plan)} évaluations** ont aussi atteint "
        "l’[effectif de test de l’article](extended/coverage.csv) avec les mêmes poids adaptés. "
        f"Elles représentent {num(total)} observations, dont {num(initial)} déjà comptées "
        "dans les tests initiaux. Un cas testé sur deux modèles donne deux observations. "
        "Les extensions ne demandent aucun nouvel entraînement.",
    ]


def seed_table(comparisons):
    """Include a Table 11 row only after all three fits have the full test size for it."""
    data = {
        (r["metric"], r["row"], r["statistic"]): r
        for r in comparisons
        if r["table"] == "11" and r["kind"] == "performance"
    }
    results = []
    for metric, cases, title in (
        ("auprc", 7200, "AUPRC globale"),
        ("exact", 7200, "Récupération exacte"),
        ("C", 1800, "AUPRC du scénario C"),
        ("ece", 10000, "Erreur de calibration"),
        ("exact_C800", 540, "Récupération exacte en C à 800 lignes"),
    ):
        models = [data.get((metric, f"main-{seed}", "estimate")) for seed in range(3)]
        if not all(r and r["measured"] and r["available"] == str(cases) for r in models):
            continue
        if any(int(r["expected"]) != cases or r["coverage"] != "reduced" for r in models):
            raise ValueError(f"Different training or test scale at {metric}")
        values = [float(r["measured"]) for r in models]
        if not all(0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid seed estimate at {metric}")
        ours = []
        paper = []
        for stat, measure in [("estimate", statistics.mean), ("sd", statistics.stdev)]:
            row = data[metric, "mean", stat]
            if (
                int(row["available"]) != 3 * cases
                or int(row["expected"]) != 3 * cases
                or row["coverage"] != "reduced"
                or not math.isclose(float(row["measured"]), measure(values), abs_tol=1e-12)
            ):
                raise ValueError(f"Inconsistent Table 11 {stat} at {metric}")
            ours.append(num(row["measured"], 5 if metric == "ece" else 4))
            paper.append(row["published"].replace(".", ","))
        results.append(f"| {title} | {num(cases)} | {' ± '.join(ours)} | {' ± '.join(paper)} |")
    if not results:
        return []
    return [
        "",
        "### Quelle variation observe-t-on entre les trois entraînements standard ?",
        "",
        "Le [tableau 11](extended/comparison.csv) compare les graines 0, 1 et 2. "
        "Chaque ligne ci-dessous dispose des effectifs de test de l’article pour les trois réseaux "
        "adaptés. Les valeurs sont la moyenne des trois estimations et leur écart-type. "
        "Une valeur publiée de 0,000 est arrondie.",
        "",
        "| Mesure | Jeux par graine | Adapté · 4 000 étapes | Article · 80 000 étapes |",
        "|---|---:|---:|---:|",
        *results,
        "",
        "La graine 0 seule à 80 000 étapes permet d’évaluer le réseau de référence. "
        "Il faut aussi les graines 1 et 2 à la même échelle pour mesurer la variabilité publiée.",
    ]


def calibration_row(rows, model, cases):
    """Reconcile the pooled metrics in Table 8 with the ten observable groups of Table 17."""
    header = {r["metric"]: r for r in rows if r["table"] == "8" and r["row"] == model}
    strata = [
        r
        for r in rows
        if r["table"] == "17" and r["metric"] == model and r["row"].startswith(("n=", "p=", "dependence="))
    ]
    if set(header) != {"ece", "deviation", "auprc", "within"} or len(header) + len(strata) != 14:
        raise ValueError(f"Incomplete calibration report for {model}")
    if len({r["row"] for r in strata}) != 10 or any(
        int(r["available"]) != cases or int(r["expected"]) != 10000 for r in [*header.values(), *strata]
    ):
        raise ValueError("Mixed calibration panels")
    ece, maximum, auprc, within = (
        float(header[k]["measured"]) for k in ("ece", "deviation", "auprc", "within")
    )
    deviations = [float(r["measured"]) for r in strata]
    if not (0 <= ece <= maximum <= 1 and 0 <= auprc <= 1 and all(0 <= d <= 1 for d in deviations)):
        raise ValueError("Invalid calibration scale")
    if sum(d <= 0.05 for d in deviations) != within:
        raise ValueError("Calibration groups disagree with the overall count")
    return f"{num(ece, 5)} | {num(maximum, 5)} | {num(auprc, 4)} | {int(within)} / 10"


def calibration_sensitivity(out, job, values, evidence):
    """Bind the final tie check to the same inputs as the published estimates."""
    root = out / "verification"
    proof = load(root / "final_calibration.json")
    summary = proof["summary"]
    if (
        not proof["checked_report"]
        or proof["step"] != int(job["step"])
        or proof["model"] != job["sha256"]
        or proof["tasks"] != int(job["records"])
        or proof["details_sha256"] != filehash(out / "report/details.json")
        or summary["observable"] != 10
    ):
        raise ValueError("Final calibration audit belongs to a different run")
    for kind in (
        "calibration_strata",
        "calibration_latent",
        "calibration_bins",
        "calibration_ties",
        "reliability",
    ):
        filename = f"final_{kind}.csv"
        if (
            filehash(root / "panels" / filename) != proof["tables_sha256"][filename]
            or evidence.get(filename) != proof["tables_sha256"][filename]
        ):
            raise ValueError(f"Unverified calibration audit table {filename}")
    expected = (
        f"{num(summary['ece'], 5)} | {num(summary['deviation'], 5)}"
        f" | {num(summary['auprc'], 4)} | {summary['within']} / 10"
    )
    rows = read(root / "panels/final_calibration_strata.csv")
    robust = sum(float(r["max_over_ties"]) <= 0.05 for r in rows)
    figure = proof["figure4"]
    if (
        expected != values
        or len(rows) != 10
        or len({r["group"] for r in rows}) != 10
        or robust != summary["robust_groups"]
        or robust > summary["within"]
        or not summary["deviation"] <= summary["max_over_ties"] <= 1
    ):
        raise ValueError("Final calibration results and sensitivity analysis disagree")
    return [
        "",
        f"Sur les {num(summary['pairs'])} probabilités du modèle final, certaines sont identiques. "
        "Si l’on change l’ordre des ex æquo à la frontière des classes, "
        f"l’écart maximal sur l’ensemble peut atteindre {num(summary['max_over_ties'], 5)}. "
        f"Dans {robust} des [10 groupes](verification/panels/final_calibration_strata.csv), "
        "l’écart reste inférieur ou égal à 0,05 quel que soit cet ordre. "
        "Le [calcul par classe](verification/panels/final_calibration_ties.csv) donne les bornes. "
        "Un autre contrôle [fait varier le nombre de classes](verification/panels/final_calibration_bins.csv).",
        "",
        "La [figure 4](verification/panels/final_reliability.csv) utilise dix intervalles de largeur 0,1. "
        f"Ses points et barres d’erreur permettent de reconstituer {num(figure['paper_pairs'])} "
        f"probabilités dont {num(figure['paper_positives'])} variables actives pour l’article. "
        f"Nos 10 000 simulations contiennent {num(summary['pairs'])} probabilités "
        f"dont {num(summary['positives'])} variables actives. "
        "Les deux échantillons diffèrent donc malgré le même nombre de simulations. "
        "Avec ce découpage, l’erreur moyenne pondérée atteint "
        f"{num(figure['equal_width_ece'], 6)} ici et environ "
        f"{num(figure['paper_equal_width_ece'], 6)} d’après la figure. "
        "Ces deux valeurs dépendent du découpage et se lisent séparément de l’ECE du tableau 8.",
        "",
        "Le [reste du tableau 17](verification/panels/final_calibration_latent.csv) décrit 16 groupes "
        "définis à partir du simulateur. Les trois lignes correspondant à un signal nul, à la "
        "famille nulle et à zéro variable active portent sur les mêmes cas. "
        "Ces groupes sont exclus du décompte des 10 groupes observables.",
    ]


def calibration_table(out, manifest):
    """Read only the matched coverage and estimates of the current archive."""
    names = {
        "output/budget/report": "Adapté",
        "output/extended": "Adapté",
        "output/interim": "Intermédiaire",
        "output/report": "Principal",
    }
    data = {x["report"]: x["report_sha256"] for x in [manifest, *manifest["secondary"]]}
    results = []
    sensitivity = []
    for folder, title in names.items():
        if folder not in data:
            continue
        path = out / folder.removeprefix("output/")
        for filename in ("coverage.csv", "comparison.csv"):
            if filehash(path / filename) != data[folder][filename]:
                raise ValueError(f"Unverified calibration inputs in {folder}")
        rows = [r for r in read(path / "comparison.csv") if r["statistic"] == "estimate"]
        for job in read(path / "coverage.csv"):
            if job["study"] != "calibration" or job["method"] not in ("main-0", "large"):
                continue
            n = int(job["records"])
            if n not in (1000, 10000):
                continue
            model = job["method"]
            values = calibration_row(rows, model, n)
            if folder == "output/report" and model == "main-0" and int(job["step"]) == 80000 and n == 10000:
                sensitivity = calibration_sensitivity(out, job, values, manifest["panels"]["files"])
            results.append(f"| {title} · {model} | {num(job['step'])} | {num(n)} | {values} |")
    if not results:
        return []
    return [
        "",
        "### Les probabilités annoncées correspondent-elles aux fréquences observées ?",
        "",
        "Les tableaux 8 et 17 regroupent les variables par probabilité prédite, en dix classes de "
        "même effectif à une unité près. L’erreur de calibration (ECE) est la moyenne pondérée des "
        "écarts absolus entre la probabilité annoncée et la fréquence observée. Le maximum indique "
        "le plus grand de ces écarts. Une ECE de 0,01 représente un point de pourcentage.",
        "",
        "| Entraînement | Étapes | Cas | ECE | Maximum | AUPRC | Groupes à ±0,05 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
        "La dernière colonne compte les groupes définis par le nombre de lignes, le nombre de "
        "variables ou leur dépendance, où chaque classe a un écart inférieur ou égal à 0,05. "
        "L’article donne une ECE de 0,0005 et une AUPRC de 0,691 pour le modèle standard final. "
        "Ici, l’AUPRC classe ensemble les variables de tous les cas. Le tableau 1 calcule "
        "l’AUPRC pour chaque cas puis en prend la moyenne.",
        *sensitivity,
    ]


def knockoff_context(rows, results, folder):
    """Keep unconditional false discovery rates separate from rates after a nonempty selection."""
    seen = set()
    example = None
    for r in rows:
        group, kind = r["group"], r["construction"]
        level = {"0.1": "10", "0.2": "20"}[r["nominal"]]
        key = group, kind, level
        n, positive = int(r["n"]), int(r["nonempty"])
        if (
            r["method"] != "knockoff"
            or group not in ("small", "big")
            or kind not in ("exact", "second")
            or key in seen
            or not 0 <= positive <= n
            or n <= 0
        ):
            raise ValueError("Invalid Table 10 selection counts")
        seen.add(key)
        share = positive / n
        conditional = float(r["mean_fdp_conditional"]) if positive else 0
        if (
            not 0 <= conditional <= 1
            or not math.isclose(share, float(r["fraction_nonempty"]))
            or not math.isclose(share * conditional, float(r["fdr"]), abs_tol=1e-12)
            or float(r["power"]) > share + 1e-12
        ):
            raise ValueError("Invalid conditional Table 10 rate")
        for field in ("fdr", "power"):
            primary = results["10", f"{group}-{kind}-knockoff", f"{field}_{level}"]
            if int(primary["available"]) != n or not math.isclose(
                float(primary["measured"]), float(r[field]), abs_tol=1e-12
            ):
                raise ValueError("Table 10 does not match reconstructed decisions")
        if key == ("big", "exact", "10") and positive:
            example = n, positive, conditional, float(r["fdr"])
    if len(seen) != 8:
        raise ValueError("Incomplete Table 10 selection counts")
    if example is None:
        return []
    n, positive, conditional, fdr = example
    return [
        "",
        f"Avec 20 variables utiles, une covariance connue et un seuil de 10 %, le réseau sélectionne "
        f"au moins une variable sur [{num(positive)} des {num(n)} jeux]({folder}/knockoff_selection_counts.csv) "
        f"({num(100 * positive / n, 2)} %). Dans ces sélections non vides, la part moyenne de fausses "
        f"découvertes atteint {num(100 * conditional, 2)} %. En incluant les jeux sans sélection, "
        f"la FDR vaut {num(100 * fdr, 2)} %. La puissance tient également compte des jeux sans sélection.",
    ]


def knockoff_table(values, extended, out=None, manifest=None):
    """Compare FDR and power without pooling the two constructions on the same data."""
    groups = [("small", 3200, "5 à 8"), ("big", 1600, "20")]
    kinds = [("exact", "Exacte"), ("second", "Estimée")]
    jobs = [
        (f"{group}-{kind}-knockoff", target, size, label, level)
        for group, target, size in groups
        for kind, label in kinds
        for level in ("10", "20")
    ]

    def ready(source, scale):
        for name, target, _, _, level in jobs:
            for key in ("fdr_", "power_"):
                r = source.get(("10", name, key + level))
                if not r or r["measured"] == "" or int(r["available"]) != target // scale:
                    return False
                if int(r["expected"]) != target or not 0 <= float(r["measured"]) <= 1:
                    raise ValueError(f"Inconsistent Table 10 estimate at {name}")
        return True

    if not ready(values, 10):
        return []
    full = ready(extended, 1)
    chosen = extended if full else values
    scale = 1 if full else 10
    lines = [
        "",
        "### Fausses découvertes et puissance avec knockoff+",
        "",
        "Le réseau du tableau 10 a reçu 3 000 mises à jour. L’article indique 50 000 à 60 000 étapes. "
        f"Les deux constructions de variables témoins sont testées sur les mêmes {num(4800 // scale)} "
        "jeux de données. La construction exacte utilise la covariance connue. La seconde l’estime.",
        "",
        "La FDR est la moyenne des fractions de fausses découvertes, avec une fraction nulle pour les "
        "sélections vides. La puissance mesure la fraction des variables utiles retrouvées. Au seuil de "
        "10 %, la règle knockoff+ impose au moins dix sélections dès qu’elle en fait une. Avec au plus huit "
        "variables utiles, toute sélection non vide contient donc des erreurs.",
        "",
        "| Variables utiles | Construction | Cas | Seuil | FDR | Article | Puissance | Article |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, target, size, label, level in jobs:
        cells = [size, label, num(target // scale), f"{level} %"]
        for metric in ("fdr_" + level, "power_" + level):
            row = chosen["10", name, metric]
            if row["published"] != values["10", name, metric]["published"]:
                raise ValueError("Mismatched Table 10 target")
            cells.extend((num(row["measured"], 4), row["published"].replace(".", ",")))
        lines.append("| " + " | ".join(cells) + " |")
    if manifest is not None:
        from scripts.knockoff_audit import MODEL_COUNTS

        folder = "extended" if full else "budget/report"
        reports = {s["report"]: s["report_sha256"] for s in manifest["secondary"]}
        digest = reports.get("output/" + folder, {}).get(MODEL_COUNTS)
        if digest:
            path = out / folder / MODEL_COUNTS
            if filehash(path) != digest:
                raise ValueError("Unverified Table 10 selection counts")
            lines.extend(knockoff_context(read(path), chosen, folder))
    return lines


def large_comparison(snapshots):
    """Compare the two reduced architectures on common grids without assuming equal training lengths."""
    data = []
    for n, folder, records in snapshots:
        totals = [
            r
            for r in records
            if r["table"] == "1"
            and r["row"] in ("main-0", "large")
            and r["metric"] == "auprc"
            and r["statistic"] == "estimate"
        ]
        if len(totals) != 2 or any(r["available"] != str(n) or not r["measured"] for r in totals):
            continue
        comparison = [
            r
            for r in records
            if r["table"] in ("2", "15") and r["row"] == "large-vs-main-0" and r["metric"] == "delta"
        ]
        pairs = {(r["table"], r["statistic"]): r["measured"] for r in comparison}
        if (
            n not in (720, 7200)
            or len(pairs) != 6
            or len(comparison) != 6
            or any(
                r["available"] != str(n) or r["expected"] != "7200" or r["reduced"] != "True"
                for r in [*totals, *comparison]
            )
            or any(pairs["2", s] != pairs["15", s] for s in ("estimate", "lo", "hi"))
        ):
            raise ValueError("Invalid reduced comparison in Tables 1, 2 and 15")
        base = {r["row"]: float(r["measured"]) for r in totals}
        diff, lo, hi = (float(pairs["2", s]) for s in ("estimate", "lo", "hi"))
        if not lo <= diff <= hi or not math.isclose(diff, base["large"] - base["main-0"], abs_tol=1e-12):
            raise ValueError("Inconsistent change with the larger model")
        data.append(
            f"| [{num(n)}]({folder}/comparison.csv) | {num(base['main-0'], 4)} | {num(base['large'], 4)} | "
            f"{num(diff, 4)} [{num(lo, 4)} à {num(hi, 4)}] |"
        )
    if not data:
        return []
    return [
        "",
        "### Que gagne le grand modèle adapté sur les mêmes jeux ?",
        "",
        "Le standard adapté utilise 4 000 étapes et le grand réseau 6 000. La différence d’AUPRC "
        "compare deux entraînements qui diffèrent à la fois par leur architecture et leur durée. "
        "Chaque jeu de test compte une fois dans l’intervalle apparié à 95 %.",
        "",
        "| Jeux communs | Standard | Grand réseau | Grand moins standard |",
        "|---:|---:|---:|---:|",
        *data,
        "| Article · 7 200 | 0,754 | 0,771 | 0,017 [0,016 à 0,018] |",
        "",
        "Les tableaux 2 et 15 reprennent le même contraste. Le papier utilise 80 000 et 120 000 étapes.",
    ]


def final_change(initial, full, grid):
    """Compare two checkpoints from one fit on the same held-out cases."""
    titles = {
        "auprc": "AUPRC",
        "auroc": "AUROC",
        "tpr": "Variables utiles retrouvées",
        "fdp": "Part de fausses découvertes",
        "exact": "Sélection exacte",
    }
    initial = [
        row
        for row in initial
        if row["study"] == "main"
        and row["group"] == "all"
        and row["step"] == "80000"
        and row["baseline"] == "48067"
    ]
    full = [row for row in full if row["method"] == "paper-80000" and row["baseline"] == "paper-48067"]
    lookup = {
        (row["method"], row["metric"]): row
        for row in grid
        if row["group"] == "all" and row["method"] in {"paper-80000", "paper-48067"}
    }
    if not initial and not full:
        if ("paper-80000", "auprc") in lookup and ("paper-48067", "auprc") in lookup:
            raise ValueError("Missing paired training comparison")
        return []
    if not initial or bool(full) != (("paper-80000", "auprc") in lookup):
        raise ValueError("Final comparison does not match the available cases")
    for group, n, column in ((initial, 720, "initial"), (full, 7200, "full")):
        if not group:
            continue
        if len(group) != len(titles) or {r["metric"] for r in group} != set(titles):
            raise ValueError("Missing or repeated final metric")
        for r in group:
            base, value, delta, lo, hi = (
                float(r[key]) for key in ("baseline_value", "value", "estimate", "lo", "hi")
            )
            if (
                int(r["cases"]) != n
                or r.get("effect", "difference") != "difference"
                or not (0 <= base <= 1 and 0 <= value <= 1 and -1 <= lo <= delta <= hi <= 1)
                or not math.isclose(value - base, delta, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError("Invalid paired final estimate")
            for name, point in (("paper-80000", value), ("paper-48067", base)):
                ref = lookup.get((name, r["metric"]))
                if ref is None and name == "paper-80000" and not full:
                    continue
                if (
                    ref is None
                    or int(ref[column + "_cases"]) != n
                    or not math.isclose(float(ref[column]), point, abs_tol=1e-12, rel_tol=0)
                ):
                    raise ValueError("Paired estimates differ from the main grid")
    source = "full_main_contrasts" if full else "checkpoint_pairs"
    n = 7200 if full else 720
    records = {r["metric"]: r for r in (full or initial)}
    note = (
        "Les 720 premiers cas sont inclus dans ces 7 200 jeux."
        if full
        else "Ce premier échantillon couvre cinq des cinquante répétitions par configuration."
    )
    lines = [
        "",
        "### Que changent les 31 933 dernières mises à jour ?",
        "",
        f"Les deux étapes du même entraînement sont évaluées sur les mêmes {num(n)} jeux. {note} "
        "On soustrait la valeur à 48 067 étapes de la valeur finale. Une baisse est favorable "
        "pour la part de fausses découvertes. Les quatre autres mesures s’améliorent quand elles augmentent.",
        "",
        "| Mesure | 48 067 étapes | 80 000 étapes | Écart apparié et intervalle à 95 % |",
        "|---|---:|---:|---:|",
    ]
    for metric, title in titles.items():
        r = records[metric]
        a, b, d, lo, hi = (num(r[k], 4) for k in ("baseline_value", "value", "estimate", "lo", "hi"))
        lines.append(f"| {title} | {a} | {b} | {d} [{lo} à {hi}] |")
    lines.extend(
        [
            "",
            f"Les [intervalles appariés](verification/panels/{source}.csv) utilisent les mêmes jeux "
            "dans les deux colonnes à chaque rééchantillonnage. Ils décrivent les écarts entre "
            "ces deux jeux de poids sur les simulations reconstruites. La variabilité entre graines "
            "d’entraînement reste à mesurer à cette échelle.",
        ]
    )
    return lines


def latest_prediction(table, records, base):
    """Keep the largest verified, balanced extension visible without recounting its prefix."""
    from scripts.support_prediction import REPEATS as SUPPORT
    from scripts.tab_prediction import REPEATS

    field, size, allowed = {
        "9": ("bma_tab", 144, REPEATS),
        "19": ("bma", 18, SUPPORT),
    }[table]
    sizes = {}
    for r in records:
        if r["model"] != "main-0" or r["step"] != "80000" or (table == "19" and r["group"] != "C-800"):
            continue
        n = int(r["cases"])
        if (
            n in sizes
            or int(r["replicates"]) not in allowed
            or n != size * int(r["replicates"])
            or not 0 < float(r[field]) < math.inf
            or n > int(base["expected"])
        ):
            raise ValueError("Check the prediction grid or the number of repeats")
        sizes[n] = float(r[field])
    n = int(base["available"])
    if n in sizes and not math.isclose(sizes[n], float(base["measured"]), rel_tol=1e-12):
        raise ValueError("The diagnostic and primary estimates disagree on identical cases")
    if not sizes or max(sizes) <= n:
        return base
    count = max(sizes)
    if count == int(base["expected"]):
        raise ValueError("Include a completed extension in the primary report")
    return dict(base, available=str(count), measured=str(sizes[count]))


def standard_findings(primary, jobs, standard, prediction_panels=None):
    """Keep the first page focused on measurements at the final checkpoint."""
    plan = [r for r in jobs if r["method"] == "main-0"]
    if not any(r["study"] == "main" and r["status"] == "complete" for r in plan):
        return []
    if len(plan) != 9 or any(r["observed_step"] != "80000" for r in plan):
        raise ValueError("Check the nine standard-model evaluations")
    total = sum(int(r["records"]) for r in plan)
    if sum(int(r["expected"]) for r in plan) != 50990 or total > 50990:
        raise ValueError("Unexpected size for the final model test sets")
    done = sum(r["status"] == "complete" for r in plan)
    complete = [r for r in standard if r["result_complete"]]
    same = [r for r in complete if r["matches_at_print_precision"]]
    tests = sum(r["metric"] in ("p", "holm") for r in same)
    estimates = {
        (r["table"], r["row"], r["metric"]): r
        for r in primary
        if r["statistic"] == "estimate" and r["kind"] == "performance"
    }
    results, extra = [], []
    for table, method, metric, title, digits in (
        ("1", "main-0", "auprc", "Classement des variables utiles · AUPRC", 4),
        ("1", "main-0", "exact", "Sélection entièrement correcte", 4),
        ("1", "main-0", "fdp", "Part de fausses découvertes", 4),
        ("3", "main-0", "auprc", "Classement parmi 20 variables · AUPRC", 4),
        ("6", "main-0", "t50_34", "Seuil de détection à 50 % pour la deuxième interaction", 1),
        ("12", "main-0", "auprc", "OpenML avec réponse simulée · AUPRC", 4),
        ("13", "main-0", "tab_ratio", "OpenML avec réponse observée · RMSE / TabPFN", 4),
        ("8", "main-0", "ece", "Erreur de calibration moyenne", 5),
        ("9", "main-0", "bma_tab", "Simulations · RMSE / TabPFN", 4),
        ("11", "main-0", "exact_C800", "Sélection exacte dans le scénario C à 800 lignes", 4),
        ("19", "C-800", "main-0_bma", "RMSE / bruit dans le scénario C à 800 lignes", 4),
    ):
        row = estimates[table, method, metric]
        if prediction_panels and table in prediction_panels:
            later = latest_prediction(table, prediction_panels[table], row)
            if later != row:
                extra.append(table)
                row = later
        n, expected = int(row["available"]), int(row["expected"])
        if not n:
            continue
        if not 0 < n <= expected or row["reduced"] != "False":
            raise ValueError("Invalid standard model comparison")
        full = n == expected
        if full != (row["status"] in ("match", "different")):
            raise ValueError("Inconsistent status of final comparison")
        val = row["measured"]
        point = val.replace(".", ",") if val.startswith(("<", ">")) else num(val, digits)
        results.append(
            (
                not full,
                int(table),
                f"| {table} | {title} | {num(n)} / {num(expected)} | "
                f"{point} | {row['published'].replace('.', ',')} | {'Complet' if full else 'Partiel'} |",
            )
        )
    results.sort(key=lambda t: t[:2])
    supplement = []
    if extra:
        supplement = [
            "Pour "
            + ("les tableaux " if len(extra) > 1 else "le tableau ")
            + " et ".join(extra)
            + ", les mesures utilisent les plus grandes séries "
            "appariées vérifiées. Ces extensions contiennent les premiers cas et restent distinctes "
            "du total du rapport principal tant qu’elles sont partielles.",
            "",
        ]
    return [
        "## Résultats du modèle entraîné sur Colab",
        "",
        f"Le standard de graine 0 a terminé les **80 000 mises à jour**. Cette archive contient "
        f"**{num(total)} évaluations sur 50 990** et **{done} séries complètes sur 9**. "
        "Plusieurs tableaux réutilisent les mêmes jeux. Les petits entraînements sur le Mac "
        "sont présentés séparément plus bas.",
        "",
        "| Tableau | Mesure | Cas inclus / prévus | Modèle final | Article | Test |",
        "|---:|---|---:|---:|---:|---|",
        *(text for _, _, text in results),
        "",
        "Une AUPRC élevée indique un meilleur classement. Pour le rapport des erreurs de prédiction "
        "RMSE / TabPFN, un résultat inférieur à 1 donne l’avantage à SelectPFN. "
        "Les colonnes « Cas inclus / prévus » et « Test » concernent chaque mesure, "
        "y compris le nombre de comparaisons possibles avec TabPFN.",
        "",
        *supplement,
        f"Sur les **{len(complete)} indicateurs** du standard calculés avec les effectifs requis, "
        f"**{len(same)}** concordent à la précision publiée, bornes d’intervalle comprises. "
        f"Parmi ces concordances, **{tests}** portent sur des valeurs p. "
        "Le [décompte par indicateur](verification/standard_scope.csv) conserve les répétitions "
        "d’un tableau à l’autre. Une égalité après arrondi ne prouve pas l’identité des données.",
        "",
    ]


def main_report(rows, grid, primary):
    """Compare one model at the latest complete test grid with the five published triples."""
    titles = dict(
        auprc="Aire sous la courbe précision-rappel",
        auroc="Aire sous la courbe ROC",
        tpr="Part des variables utiles retrouvées",
        fdp="Part de fausses découvertes",
        exact="Récupération exacte",
    )
    index = {
        (r["method"], r["metric"]): r
        for r in grid
        if r["group"] == "all" and (r["method"] == "main-0" or r["method"].startswith("paper-"))
    }
    data = {}
    for r in rows:
        step, metric = int(r["step"]), r["metric"]
        key = r["method"], metric
        lo, point, hi = (float(r[k]) for k in ("lo", "estimate", "hi"))
        if (
            key not in index
            or key in data
            or metric not in titles
            or r["method"] != ("main-0" if step == 4000 else f"paper-{step}")
            or r["final"] != str(step == 80000)
            or r["cases"] != "7200"
            or r["draws"] != "2000"
            or r["step"] != index[key]["step"]
            or index[key]["full_cases"] != "7200"
            or not math.isclose(point, float(index[key]["full"]), rel_tol=0, abs_tol=1e-12)
            or not 0 <= lo <= point <= hi <= 1
        ):
            raise ValueError(f"Inconsistent Table 1 estimate at {key}")
        data[key] = r
    latest = max(int(r["step"]) for r in rows)
    if (
        set(index) != set(data)
        or latest <= 4000
        or len(data) != len(titles) * len({r["step"] for r in rows})
    ):
        raise ValueError("Incomplete Table 1 checkpoint comparison")
    ref = {
        (r["metric"], r["statistic"]): r
        for r in primary
        if r["table"] == "1" and r["row"] == "main-0" and r["kind"] == "performance"
    }
    stage = "final" if latest == 80000 else "intermédiaire"
    lines = [
        "",
        f"### Tableau 1 · Modèle {stage} à {num(latest)} étapes",
        "",
        "Sur les 7 200 jeux de test, chaque estimation est suivie de son intervalle à 95 %. "
        "L’écart est la mesure moins la valeur publiée. Une valeur plus faible est préférable "
        "pour la part de fausses découvertes et plus élevée pour les quatre autres mesures.",
        "",
        "| Mesure | Modèle Colab | Article · 80 000 étapes | Écart |",
        "|---|---:|---:|---:|",
    ]
    for metric, title in titles.items():
        value = data[f"paper-{latest}", metric]
        stats = ("estimate", "lo", "hi")
        observed, lo, hi = (num(value[s], 4) for s in stats)
        paper, a, b = (ref[metric, s]["published"].replace(".", ",") for s in stats)
        for s in stats:
            r = ref[metric, s]
            if r["coverage"] == "complete" and (
                latest != 80000
                or r["reduced"] != "False"
                or r["available"] != "7200"
                or float(r["measured"]) != float(value[s])
            ):
                raise ValueError(f"Different primary Table 1 result for {metric}/{s}")
        delta = float(value["estimate"]) - float(ref[metric, "estimate"]["published"])
        lines.append(f"| {title} | {observed} [{lo} à {hi}] | {paper} [{a} à {b}] | {num(delta, 4)} |")
    lines.extend(
        [
            "",
            "Les [intervalles par étape](verification/panels/main_intervals.csv) proviennent de 2 000 "
            "rééchantillonnages de jeux entiers à poids fixes. Ils décrivent la variabilité sur les "
            "jeux de test. L’incertitude entre entraînements demande plusieurs graines.",
        ]
    )
    return lines


def low_report(primary):
    """Table 3 at full training and test size, retaining the four reported designs."""
    titles = dict(auprc="AUPRC", tpr="Variables utiles retrouvées", fdp="Part de fausses découvertes")
    selected = [
        r for r in primary if r["table"] == "3" and r["row"] == "main-0" and r["kind"] == "performance"
    ]
    if not any(r["coverage"] == "complete" and r["reduced"] == "False" for r in selected):
        return []
    entries = {(r["metric"], r["statistic"]): r for r in selected}
    expected = {(m, s) for m in titles for s in ("estimate", "lo", "hi")}
    expected.update((d, "estimate") for d in "ABCD")
    if set(entries) != expected or len(entries) != len(selected):
        raise ValueError("Incomplete or repeated Table 3 values")
    for (m, _), r in entries.items():
        n = 2400 if m in titles else 600
        if (
            r["coverage"] != "complete"
            or r["reduced"] != "False"
            or r["available"] != str(n)
            or r["expected"] != str(n)
            or not 0 <= float(r["measured"]) <= 1
            or not 0 <= float(r["published"]) <= 1
        ):
            raise ValueError("Inconsistent sample size or score for Table 3")
    lines = [
        "",
        "### Tableau 3 · Sélection parmi 20 variables",
        "",
        "Le standard de graine 0 à 80 000 étapes est évalué sur les 2 400 jeux reconstruits. "
        "Les intervalles à 95 % portent sur les jeux de test à poids fixes. La dernière colonne "
        "soustrait la valeur publiée de la valeur obtenue.",
        "",
        "| Mesure | Modèle Colab | Article | Écart |",
        "|---|---:|---:|---:|",
    ]
    for m, label in titles.items():
        fields = [entries[m, key] for key in ("estimate", "lo", "hi")]
        a, b = [[float(item[key]) for item in fields] for key in ("measured", "published")]
        if any(not (x[1] <= x[0] <= x[2]) for x in (a, b)):
            raise ValueError("Invalid Table 3 interval")
        x, y = [[num(v, p) for v in group] for group, p in ((a, 4), (b, 3))]
        lines.append(
            f"| {label} | {x[0]} [{x[1]} à {x[2]}] | {y[0]} [{y[1]} à {y[2]}] | {num(a[0] - b[0], 4)} |"
        )
    a = [float(entries[d, "estimate"]["measured"]) for d in "ABCD"]
    b = [float(entries[d, "estimate"]["published"]) for d in "ABCD"]
    if (
        not math.isclose(
            statistics.mean(a), float(entries["auprc", "estimate"]["measured"]), rel_tol=0, abs_tol=1e-12
        )
        or abs(statistics.mean(b) - float(entries["auprc", "estimate"]["published"])) > 0.00100001
    ):
        raise ValueError("Design means do not reproduce the Table 3 average")
    lines.extend(["", "| Scénario | Jeux | AUPRC obtenue | Article | Écart |", "|---|---:|---:|---:|---:|"])
    for label, x, y in zip("ABCD", a, b, strict=True):
        lines.append(f"| {label} | 600 | {num(x, 4)} | {num(y, 3)} | {num(x - y, 4)} |")
    lines.extend(
        [
            "",
            f"Chaque scénario pèse un quart du résultat. L’écart de D contribue donc pour "
            f"{num((a[3] - b[3]) / 4, 4)} à l’écart global d’AUPRC, à l’arrondi près des valeurs publiées. "
            "Cette décomposition décrit où se trouve l’écart. Elle ne suffit pas à en déterminer la cause.",
        ]
    )
    return lines


def shap_extension(primary):
    """Report larger complete repeats without changing the paired first-repeat result."""
    data = {}
    for r in primary:
        if int(r["table"]) == 20 and r["row"] == "main-0-vs-tab_shap" and r["metric"] == "delta":
            if r["statistic"] in data:
                raise ValueError("Repeated SHAP comparison")
            data[r["statistic"]] = r
    if not data:
        return []
    counts = {(int(row["available"]), int(row["expected"])) for row in data.values()}
    if len(counts) != 1 or set(data) != {"estimate", "lo", "hi"}:
        raise ValueError("Incomplete SHAP interval")
    n, target = next(iter(counts))
    if target != 960 or n < 48 or n > target or n % 48:
        raise ValueError("Expected balanced 48-setting SHAP replicates")
    if n == 48:
        return []
    estimate, lo, hi = [float(data[k]["measured"]) for k in ("estimate", "lo", "hi")]
    if not (-1 <= estimate <= 1 and -1 <= lo <= hi <= 1):
        raise ValueError("Check SHAP difference or bounds")
    published = num(data["estimate"]["published"], 3)
    return [
        "",
        "#### Tableau 20 · Répétitions supplémentaires avec SHAP",
        "",
        f"Sur les **{num(n)} jeux sur 960** disponibles, l’écart moyen d’AUPRC entre le modèle à "
        f"80 000 étapes et TabPFN avec SHAP est de **{num(estimate, 4)}** "
        f"[{num(lo, 4)} à {num(hi, 4)}]. Le tableau 20 donne {published}. "
        f"Les {n // 48} répétitions des 48 configurations incluent les 48 jeux précédents. "
        "Les [mesures des tableaux 3 et 20](report/comparison.csv) utilisent les huit composantes "
        "de TabPFN et les mêmes simulations pour les deux méthodes.",
    ]


def importance_comparisons(rows, primary, budget):
    """Keep first-replicate comparisons outside the full Wilcoxon families."""
    from scripts.importance_pairs import summaries

    labels = {"tab_perm": "Permutation", "tab_shap": "SHAP"}
    lines = [
        "",
        "### Tableaux 15 et 20 · Que montre la première répétition face à TabPFN ?",
        "",
        "Ici, TabPFN classe les variables. On compare les AUPRC de sélection sur les mêmes jeux "
        "à 4 000 et à 80 000 étapes. Un écart positif favorise SelectPFN. Chaque ligne couvre une "
        "répétition de toutes les configurations. Les deux lignes d’une méthode réutilisent les mêmes jeux.",
        "",
        "| Méthode | Étapes | Jeux / prévus | AUPRC de SelectPFN | AUPRC de TabPFN | Écart et IC à 95 % | "
        "Écart du papier | Victoires / égalités / défaites |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r, published in summaries(rows, primary, budget):
        x, y, d, lo, hi = [num(r[k], 4) for k in ("selectpfn", "tabpfn", "estimate", "lo", "hi")]
        lines.append(
            f"| {labels[r['method']]} | {num(r['step'])} | {num(r['cases'])} / {num(r['target'])} | "
            f"{x} | {y} | {d} [{lo} à {hi}] | {num(published, 3)} | "
            f"{r['wins']} / {r['ties']} / {r['losses']} |"
        )
    return lines + [
        "",
        "La permutation utilise **une composante de TabPFN sur huit** et 144 jeux sur 1 440. "
        "SHAP garde les huit composantes, avec 48 jeux sur 960. Les intervalles proviennent de "
        "2 000 rééchantillonnages des paires de scores. Les [résultats par scénario]"
        "(verification/panels/importance_pairs.csv) restent exploratoires. Les tests à effectif complet "
        "et les corrections de Holm des deux tableaux restent à terminer.",
    ] + shap_extension(primary)


def permutation_comparisons(rows):
    """Keep the per-width eight-component trials separate from the complete Table 15 family."""
    data = {(r["features"], r["contrast"]): r for r in rows}
    widths = {r["features"] for r in rows}
    known = {"50", "200", "500"}
    expected = {(p, kind) for p in widths for kind in ("standard_minus_eight", "eight_minus_one")}
    if (
        not rows
        or widths - (known | {"all"})
        or ("all" in widths) != (known <= widths)
        or set(data) != expected
        or len(data) != len(rows)
        or len({r["sha256"] for r in rows}) != 1
    ):
        raise ValueError("Missing or repeated permutation comparisons")
    lines = [
        "",
        "#### Tableau 15 · Effet du nombre de composantes de TabPFN",
        "",
        "Chaque ligne couvre la première répétition des 48 configurations à nombre de variables fixé. "
        "Les deux versions de TabPFN utilisent les mêmes jeux et les mêmes graines de permutation. "
        "Les écarts d’AUPRC sont calculés par paire avec un intervalle à 95 %. "
        "L’article regroupe les trois tailles sur dix répétitions, soit 1 440 jeux.",
        "",
        "| Variables | Jeux | Standard à 80 000 étapes | TabPFN à 1 | TabPFN à 8 | Standard moins TabPFN à 8 "
        "| TabPFN à 8 moins TabPFN à 1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in ("50", "200", "500", "all"):
        if p not in widths:
            continue
        n = 144 if p == "all" else 48
        a = data[p, "standard_minus_eight"]
        keys = ("standard", "single", "ensemble")
        x, y, z = (float(a[k]) for k in keys)
        cells = ["Toutes" if p == "all" else p, str(n), num(x, 4), num(y, 4), num(z, 4)]
        for r, diff in ((a, x - z), (data[p, "eight_minus_one"], z - y)):
            lo, d, hi = (float(r[k]) for k in ("lo", "estimate", "hi"))
            counts = [int(r[k]) for k in ("wins", "ties", "losses")]
            if (
                min(counts) < 0
                or sum(counts) != n
                or int(r["cases"]) != n
                or not all(0 <= float(r[k]) <= 1 and float(r[k]) == float(a[k]) for k in keys)
                or not -1 <= lo <= d <= hi <= 1
                or not math.isclose(diff, d, abs_tol=1e-12)
            ):
                raise ValueError("Inconsistent permutation statistics")
            cells.append(f"{num(d, 4)} [{num(lo, 4)} à {num(hi, 4)}]")
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [
        "",
        "Ce [contrôle à huit composantes](verification/panels/permutation_ensemble.csv) reste partiel. "
        "Il ne contribue pas au test de Holm du tableau 15.",
    ]


def standard_comparisons(rows, primary, studies=("main", "low")):
    """Include only the final network paired with full 50-replicate controls."""
    from scripts.standard_pairs import MODEL, STUDIES, N, methods

    labels = {
        "bart": "BART",
        "dart": "DART",
        "lasso": "Lasso",
        "enet": "Elastic Net",
        "scad": "SCAD",
        "mcp": "MCP",
        "dc": "DC-SIS",
        "hsic": "HSIC-Lasso",
        "gpard": "GP-ARD",
        "group": "Group-MCP",
        "lassonet": "LassoNet",
        "sparse": "Réseau bayésien parcimonieux",
        "linear": "LinearPFN",
    }
    ref = {
        (int(r["table"]), r["row"], r["metric"], r["statistic"]): r
        for r in primary
        if r["coverage"] == "complete" and r["reduced"] == "False"
    }
    planned = {(s, m) for s in studies for m in methods(s)}
    by_name = {(r["study"], r["reference"]): r for r in rows}
    if set(by_name) != planned or len(rows) != len(planned):
        raise ValueError("Missing or repeated matched comparison")
    lines = [
        "",
        "### Sur combien de jeux le modèle standard classe-t-il mieux les variables utiles ?",
        "",
        "Chaque ligne compare le standard de graine 0 à une autre méthode sur les mêmes jeux. "
        "Une victoire correspond à une AUPRC strictement supérieure. Les égalités sont comptées "
        "séparément. L’écart moyen tient aussi compte de losses’ampleur de chaque gain ou perte. "
        "Les intervalles à 95 % reposent sur 2 000 rééchantillonnages de paires entières.",
    ]
    for study in studies:
        t, n = STUDIES[study], N[study]
        lines += [
            "",
            f"**Tableau {t} · {num(n)} jeux par méthode**",
            "",
            "| Méthode | Victoires | Égalités | Défaites | Écart moyen et intervalle | Écart publié |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in methods(study):
            r = by_name[study, m]
            row = f"{MODEL}-vs-{m}"
            wins, ties, losses = [int(r[k]) for k in ("wins", "ties", "losses")]
            if (
                int(r["table"]) != t
                or int(r["step"]) != 80000
                or int(r["cases"]) != n
                or wins + ties + losses != n
                or min(wins, ties, losses) < 0
                or not math.isclose(
                    float(r["standard_mean"]) - float(r["reference_mean"]),
                    float(r["estimate"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(f"Different samples or means for {t}/{m}")
            for key, stat, source in (
                ("delta", "estimate", "estimate"),
                ("delta", "lo", "lo"),
                ("delta", "hi", "hi"),
                ("count", "estimate", "cases"),
                ("p", "estimate", "wilcoxon_p"),
            ):
                item = ref.get((t, row, key, stat))
                if (
                    not item
                    or int(item["available"]) != n
                    or int(item["expected"]) != n
                    or float(item["measured"]) != float(r[source])
                ):
                    raise ValueError(f"Paired scores disagree with the primary report at {t}/{m}/{source}")
            published = ref[t, row, "delta", "estimate"]["published"].replace(".", ",")
            delta, lo, hi = (num(r[key], 4) for key in ("estimate", "lo", "hi"))
            lines.append(
                f"| {labels[m]} | {num(wins)} | {num(ties)} | {num(losses)} | {delta} [{lo} à {hi}] | {published} |"
            )
    lines += [
        "",
        "Les [différences par méthode](verification/panels/standard_pairs.csv) incluent aussi la valeur "
        "p bilatérale du test de Wilcoxon et son logarithme décimal, qui reste lisible quand la valeur "
        "calculée est trop petite pour être représentée directement. Les corrections de Holm demandent "
        "la famille complète. Les comparaisons avec TabPFN ont leurs propres effectifs et le grand "
        "réseau nécessite un entraînement distinct. Les choix de réimplémentation peuvent influencer "
        "les écarts, notamment pour Group-MCP et le réseau bayésien parcimonieux.",
    ]
    return lines


def design_progress(rows, grid):
    """Relate a signed total change to D without attributing it to a particular cause."""
    from scripts.design_contributions import checkpoint_designs

    rebuilt = checkpoint_designs(grid)
    if not rebuilt or rows != [{k: str(v) for k, v in r.items()} for r in rebuilt]:
        raise ValueError("Inconsistent decomposition of the main grid")
    values = {(r["step"], r["designs"]): r for r in rebuilt}
    steps = sorted({r["step"] for r in rebuilt})
    k = steps[-1]
    abc, d, all_four = (values[k, g] for g in ("ABC", "D", "ABCD"))
    lines = [
        "",
        "### Quelle part de l’écart d’AUPRC vient du scénario D ?",
        "",
        "Chacun des quatre scénarios pèse un quart de la moyenne. La colonne A, B et C regroupe les "
        "5 400 cas des trois premiers scénarios. D comprend 1 800 cas. La contribution de D vaut le "
        "quart de son écart à la figure 1 du papier. Les contributions s’additionnent avec leur signe.",
        "",
        "| Étapes | A, B et C | D | Ensemble | Écart global | Contribution de D |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| Figure 1 ≈ | {num(abc['figure_mean'], 4)} | {num(d['figure_mean'], 4)} "
        f"| {num(all_four['figure_mean'], 4)} | — | — |",
    ]
    for step in steps:
        part, fourth, total = (values[step, g] for g in ("ABC", "D", "ABCD"))
        lines.append(
            f"| {num(step)} | {num(part['measured'], 4)} | {num(fourth['measured'], 4)} | "
            f"{num(total['measured'], 4)} | {num(total['contribution_figure'], 4)} | "
            f"{num(fourth['contribution_figure'], 4)} |"
        )
    lines.extend(
        [
            "",
            "La figure donne des lectures approximatives. En tenant compte des arrondis des tableaux, "
            f"la contribution de D à {num(k)} étapes se situe entre {num(d['contribution_min'], 4)} "
            f"et {num(d['contribution_max'], 4)}. Ces [bornes d’arrondi](verification/panels/main_designs.csv) "
            "décrivent la précision du texte publié. Elles ne mesurent pas la variabilité statistique.",
            "",
            "Les poids fixes du réseau qui génère les réponses de D sont inconnus. La décomposition "
            "localise les écarts sans en établir la cause. Les quatre scénarios restent dans le résultat principal.",
        ]
    )
    return lines


def response_networks(summary, by_seed):
    """Keep distinct the generator's fixed weights, the test cases and the learned model."""
    from scripts.draw_panel import STEPS

    sizes = {"main": 72, "low": 24, "known": 28}
    labels = {"main": "Principale", "low": "20 variables", "known": "Variables réelles"}
    values = {}
    for r in by_seed:
        step, study, seed = int(r["step"]), r["study"], int(r["seed"])
        part = values.setdefault((step, study), {})
        v = float(r["auprc"])
        if (
            step not in STEPS
            or study not in sizes
            or int(r["cases"]) != sizes[study]
            or seed in part
            or seed not in range(65)
            or not 0 <= v <= 1
        ):
            raise ValueError("Invalid design D weight comparison")
        part[seed] = v
    expected = {(step, s) for step, _ in values for s in sizes}
    if not values or set(values) != expected or len(summary) != len(expected):
        raise ValueError("Incomplete design D weight panel")
    lines = [
        "",
        "### Que change le choix des poids du scénario D ?",
        "",
        "Ce diagnostic reprend deux répétitions de chaque configuration de D. Pour chaque réseau "
        "qui génère les réponses, les mêmes poids servent sur tous les jeux. Les variables, les "
        "indices actifs, le bruit standardisé, le rapport signal sur bruit et le modèle SelectPFN "
        "restent fixes à chaque étape. Seul le réseau générateur change.",
        "",
        "| Étapes | Étude | Jeux | AUPRC initiale | Moyenne des 64 autres tirages | Tirages au-dessus du premier |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary:
        step, study = int(r["step"]), r["study"]
        part = values.pop((step, study), {})
        if set(part) != set(range(65)):
            raise ValueError("Expected the original and 64 other weight draws")
        a = [part[i] for i in range(1, 65)]
        avg = statistics.mean(a)
        above = sum(v > part[0] for v in a)
        if (
            int(r["cases"]) != sizes[study]
            or int(r["alternatives"]) != 64
            or float(r["original"]) != part[0]
            or int(r["higher"]) != above
            or not math.isclose(float(r["mean"]), avg, abs_tol=1e-12)
        ):
            raise ValueError("Inconsistent design D seed summary")
        lines.append(
            f"| {num(step)} | {labels[study]} | {sizes[study]} | {num(part[0], 4)} "
            f"| {num(avg, 4)} | {above} / 64 |"
        )
    lines.extend(
        [
            "",
            "Le [détail par tirage](verification/panels/design_D_by_weight.csv) et la "
            "[dispersion](verification/panels/design_D_sensitivity.csv) mesurent la sensibilité à ce "
            "choix. Pour toutes les comparaisons principales, on conserve le tirage initial de graine 0. "
            "Aucun de ces tirages ne permet d’identifier les poids de l’auteur.",
        ]
    )
    return lines


def response_change(rows, by_seed):
    """Keep A, B and C fixed while comparing all predeclared generators of D."""
    names = {"main": "Principale", "low": "20 variables", "known": "Variables réelles"}
    sizes = {"main": 288, "low": 96, "known": 112}
    original = {(int(r["step"]), r["study"], int(r["seed"])): float(r["auprc"]) for r in by_seed}
    if len(original) != 390 or len(by_seed) != len(original):
        raise ValueError("Both original response studies are required")
    points = {k: {} for k in names}
    fixed = {}
    for r in rows:
        study, seed = r["study"], int(r["seed"])
        if (
            study not in names
            or seed not in range(65)
            or seed in points[study]
            or int(r["cases"]) != sizes[study]
            or (int(r["baseline"]), int(r["step"])) != (36662, 80000)
        ):
            raise ValueError("Unexpected response comparison")
        for key in ("d", "all"):
            a, b, d = (float(r[f"{key}_{field}"]) for field in ("before", "after", "change"))
            if not (0 <= a <= 1 and 0 <= b <= 1 and math.isclose(b - a, d, abs_tol=1e-12, rel_tol=0)):
                raise ValueError("Inconsistent paired gain")
        for k, field in ((36662, "before"), (80000, "after")):
            d, total = float(r[f"d_{field}"]), float(r[f"all_{field}"])
            abc = (4 * total - d) / 3
            if (
                original.get((k, study, seed)) != d
                or not -1e-12 <= abc <= 1 + 1e-12
                or not math.isclose(fixed.setdefault((k, study), abc), abc, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError("The fixed designs or D averages changed")
        points[study][seed] = r
    lines = [
        "",
        "### Le progrès du modèle dépend-il du réseau générateur de D ?",
        "",
        "Pour chacune des deux premières répétitions de chaque configuration, les quatre scénarios "
        "A, B, C et D ont le même poids. On garde les réponses de A, B et C et on remplace "
        "le générateur de D. Chaque tirage est identique aux deux étapes. La dernière colonne "
        "compte les tirages alternatifs pour lesquels l’AUPRC globale augmente entre les deux étapes.",
        "",
        "| Étude | Jeux par tirage | 80 000 étapes, tirage initial | 80 000 étapes, moyenne des 64 autres | "
        "Gain moyen depuis 36 662, autres tirages | Tirages en hausse |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for study, label in names.items():
        drawn = points[study]
        if set(drawn) != set(range(65)):
            raise ValueError("Missing paired response network")
        initial = float(drawn[0]["all_after"])
        alt = [float(drawn[i]["all_after"]) for i in range(1, 65)]
        delta = [float(drawn[i]["all_change"]) for i in range(1, 65)]
        lines.append(
            f"| {label} | {sizes[study]} | {num(initial, 4)} | {num(statistics.mean(alt), 4)} | "
            f"{num(statistics.mean(delta), 4)} | {sum(d > 0 for d in delta)} / 64 |"
        )
    lines.extend(
        [
            "",
            "Ces [comparaisons par tirage](verification/panels/design_D_paired.csv) partagent les mêmes "
            "données. Leur moyenne mesure la sensibilité au générateur sur ce sous-ensemble. "
            "Le résultat du tableau 1 conserve ses 7 200 jeux et son générateur initial.",
        ]
    )
    return lines


def recovery_draws(rows):
    """Keep the repeated responses distinct from independent feature samples."""
    data = {(int(r["n"]), int(r["seed"])): r for r in rows}
    sizes = (100, 300, 800) if any(n == 800 for n, _ in data) else (100, 300)
    if len(rows) != 65 * len(sizes) or set(data) != {(n, i) for n in sizes for i in range(65)}:
        raise ValueError("Incomplete design D sensitivity grid")
    lines = [
        "",
        "#### Scénario D · Effet du réseau qui génère la réponse",
        "",
        "Les poids du réseau qui simule les réponses du scénario D ne sont pas publiés. "
        "Nous avons conservé le modèle à 80 000 étapes, les colonnes, les variables actives et le "
        "bruit standardisé. Seul le réseau qui génère la réponse change. Chaque tirage est commun "
        "aux 36 jeux par taille, issus des deux premières répétitions.",
        "",
        "| Lignes | Sélections exactes du tirage initial | Taux initial | Moyenne des 64 autres taux | "
        "Étendue des autres taux |",
        "|---:|---:|---:|---:|---:|",
    ]
    for n in sizes:
        counts = []
        for i in range(65):
            r = data[n, i]
            count = int(r["exact"])
            if (
                int(r["cases"]) != 36
                or not 0 <= count <= 36
                or not math.isclose(float(r["rate"]), count / 36, abs_tol=1e-14, rel_tol=0)
            ):
                raise ValueError("Inconsistent design D exact support rate")
            counts.append(count)
        first, *others = counts
        lines.append(
            f"| {n} | {first} / 36 | {num(first / 36, 4)} | {num(statistics.mean(others) / 36, 4)} | "
            f"{num(min(others) / 36, 4)} à {num(max(others) / 36, 4)} |"
        )
    lines.extend(
        [
            "",
            "Les [65 tirages](verification/panels/design_D_recovery.csv) réutilisent les mêmes jeux. "
            "La dispersion décrit la sensibilité à ce choix. Le tirage initial reste celui du résultat "
            "principal sur 540 jeux par taille. "
            + (
                "Les 36 jeux de 800 lignes ont été évalués séparément avec les mêmes 65 générateurs."
                if 800 in sizes
                else "Ce contrôle ne couvre pas les jeux de 800 lignes."
            ),
        ]
    )
    return lines


def recovery_final(rows, primary):
    """Reconcile the exact counts with every direct entry in Tables 4, 11 and 18."""
    data = {r["group"]: r for r in rows}
    expected = {f"{d}-{n}" for d in ("A", "B", "C", "D", "L", "L10") for n in (100, 300, 800)}
    if len(rows) != 19 or set(data) != expected | {"all"}:
        raise ValueError("Unexpected groups in the full support comparison")
    points = {
        (r["table"], r["row"], r["metric"]): r
        for r in primary
        if r["statistic"] == "estimate" and r["table"] in ("4", "11", "18")
    }

    def check(key, value):
        row = points[key]
        if (
            row["available"] != "540"
            or row["expected"] != "540"
            or not math.isclose(float(row["measured"]), value, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Support summary disagrees with the primary report")

    for group in expected:
        r = data[group]
        design, n = group.split("-")
        if int(r["cases"]) != 540 or int(r["exact"]) - int(r["adapted_exact"]) != int(r["gained"]) - int(
            r["lost"]
        ):
            raise ValueError("Inconsistent exact support counts")
        for metric in ("exact", "fnr", "fpr"):
            value = int(r["exact"]) / 540 if metric == "exact" else float(r[metric])
            check(("18", group, "main-0_" + metric), value)
            if design in ("C", "D", "L10") and n != "100" and metric != "fpr":
                check(("4", group, "main-0_" + metric), value)
    all_cases, c = data["all"], data["C-800"]
    check(("11", "main-0", "exact_C800"), int(c["exact"]) / 540)
    fields = ("cases", "exact", "gained", "lost", "adapted_exact", "tied_cases", "inclusive_exact")
    if (
        any(int(all_cases[k]) != sum(int(data[g][k]) for g in expected) for k in fields)
        or sum(int(c[k]) for k in ("both", "one", "neither")) != 540
        or int(c["exact"]) > int(c["both"])
        or not math.isclose(
            (int(all_cases["gained"]) - int(all_cases["lost"])) / 9720,
            float(all_cases["difference"]),
            abs_tol=1e-12,
        )
    ):
        raise ValueError("Inconsistent totals for the support grid")
    return [
        "",
        "### Quelle différence observe-t-on sur les 9 720 mêmes jeux ?",
        "",
        f"Le standard à 80 000 mises à jour retrouve exactement les variables utiles dans "
        f"**{num(all_cases['exact'])} cas sur 9 720**, contre {num(all_cases['adapted_exact'])} "
        "pour la graine 0 adaptée à 4 000 mises à jour. "
        f"Le premier réussit seul dans {num(all_cases['gained'])} cas et le second dans "
        f"{num(all_cases['lost'])} cas. La différence vaut {num(100 * float(all_cases['difference']), 2)} "
        f"points de pourcentage [intervalle à 95 % de {num(100 * float(all_cases['lo']), 2)} à "
        f"{num(100 * float(all_cases['hi']), 2)}]. La durée et la taille des lots changent ensemble.",
        "",
        f"Sur les 540 jeux C à 800 lignes, le standard trouve la paire d’interaction dans "
        f"{num(c['both'])} cas. Il retrouve les six variables utiles sans erreur dans "
        f"**{num(c['exact'])} cas**, soit {num(int(c['exact']) / 540, 4)}. "
        "L’article donne 0,244 pour la graine 0 du tableau 11. "
        "Les [18 groupes des tableaux 4 et 18](verification/panels/standard_support.csv) "
        "détaillent les oublis, les fausses sélections et l’effet des probabilités égales à 0,5.",
    ]


def recovery_progress(rows, values):
    """Keep the repeated set decisions distinct from detection of the interaction alone."""
    data = {}
    measures = {"exact", "fnr", "fpr"}
    for r in rows:
        if r["study"] != "support" or r["group"] != "C-800" or r["metric"] not in measures:
            continue
        step, key, v = int(r["step"]), r["metric"], float(r["estimate"])
        part = data.setdefault(step, {})
        if int(r["cases"]) != 90 or key in part or not 0 <= v <= 1 or r["statistic"] != "mean":
            raise ValueError(f"Invalid Table 11 C-800 estimate at {step}/{key}")
        if key == "exact" and not math.isclose(90 * v, round(90 * v), rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Noninteger Table 11 C-800 count at {step}")
        part[key] = v
    if not data:
        return []
    ref = values["11", "main-0", "exact_C800"]
    if (
        4000 not in data
        or any(set(part) != measures for part in data.values())
        or ref["available"] != "90"
        or ref["expected"] != "540"
        or not math.isclose(float(ref["measured"]), data[4000]["exact"], abs_tol=1e-12)
    ):
        raise ValueError("Incomplete Table 11 C-800 panel or inconsistent reference")
    lines = [
        "",
        "### Le modèle retrouve-t-il les six variables utiles du scénario C à 800 lignes ?",
        "",
        "La sélection est exacte si les six variables utiles dépassent le seuil de 0,5 et si aucune "
        "autre ne le dépasse. Ces mesures portent sur les [mêmes 90 jeux](verification/panels/checkpoint_estimates.csv) "
        "à chaque étape, avec cinq répétitions dans chacune des 18 configurations. Les deux dernières "
        "colonnes donnent les taux moyens d’oubli parmi les variables utiles et de sélection parmi les "
        "variables inutiles.",
        "",
        "| Entraînement | Étapes | Sélections exactes | Taux exact | Oublis | Fausses sélections |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for step, part in sorted(data.items()):
        title = "Adapté" if step == 4000 else "Principal"
        lines.append(
            f"| {title} | {num(step)} | {round(90 * part['exact'])} / 90 | {num(part['exact'], 4)} "
            f"| {num(part['fnr'], 4)} | {num(part['fpr'], 5)} |"
        )
    lines.extend(
        [
            "",
            f"Pour la graine 0, le tableau 11 du papier donne {ref['published'].replace('.', ',')} sur "
            "540 jeux après 80 000 étapes. Les [écarts appariés](verification/panels/checkpoint_pairs.csv) "
            "portent sur les 90 jeux communs à nos mesures. Plusieurs étapes d’un même entraînement "
            "ne constituent qu’une seule graine.",
        ]
    )
    return lines


def interaction_progress(rows):
    """Keep the repeated checkpoint comparison distinct from the different trained priors."""
    data = {}
    settings = ["n=800,snr=5", "n=1000,snr=20"]
    for r in rows:
        if r["study"] != "sweep" or r["metric"] != "hit34" or r["group"] not in settings:
            continue
        step, key = int(r["step"]), r["group"]
        counts = data.setdefault(step, {})
        hits = 2 * int(r["cases"]) * float(r["estimate"])
        if (
            int(r["cases"]) != 20
            or key in counts
            or not 0 <= hits <= 40
            or not math.isclose(hits, round(hits), abs_tol=1e-10)
        ):
            raise ValueError(f"Invalid paired detection count at {step}/{key}")
        counts[key] = round(hits)
    if not data:
        return []
    if 4000 not in data or any(set(counts) != set(settings) for counts in data.values()):
        raise ValueError("Both interaction settings and the adapted reference are required")
    lines = [
        "",
        "### À quel moment le modèle standard détecte-t-il les interactions ?",
        "",
        "Chaque colonne reprend les mêmes 20 jeux de données à toutes les étapes. Pour chaque jeu, on "
        "compte les deux variables du terme sinusoïdal dont la probabilité d’inclusion dépasse 0,5. "
        "Le dénominateur de 40 correspond à 20 paires. Chaque paire reste groupée dans le calcul des "
        "[intervalles des écarts](verification/panels/checkpoint_pairs.csv).",
        "",
        "| Entraînement | Étapes | 800 lignes, signal/bruit 5 | 1 000 lignes, signal/bruit 20 |",
        "|---|---:|---:|---:|",
    ]
    for step, counts in sorted(data.items()):
        title = "Adapté" if step == 4000 else "Principal"
        lines.append(f"| {title} | {num(step)} | {counts[settings[0]]} / 40 | {counts[settings[1]]} / 40 |")
    lines.extend(
        [
            "",
            "La première ligne vient d’un entraînement distinct. Les autres lignes suivent les poids "
            "successifs du même réseau. L’article utilise 100 jeux par configuration.",
        ]
    )
    return lines


def final_sweep(cells, primary):
    """Keep the original-sized seed-zero row separate from the omega-specific networks."""
    from scripts.standard_sweep import threshold

    ref = {
        (r["metric"], r["statistic"]): r
        for r in primary
        if r["table"] == "6"
        and r["row"] == "main-0"
        and r["coverage"] == "complete"
        and r["reduced"] == "False"
    }
    if len(cells) != 60 or len(ref) != 7:
        raise ValueError("Check all 30 settings and the complete standard row in Table 6")
    for pair in ("12", "34"):
        estimates = threshold(cells, pair)
        for field, value in zip(("estimate", "lo", "hi"), estimates, strict=True):
            entry = ref.get(("t50_" + pair, field))
            if entry is None and value is None:
                continue
            if not entry or int(entry["available"]) != 3000 or value is None:
                raise ValueError("Inconsistent threshold coverage")
            measured = entry["measured"]
            if not (
                measured == str(value)
                or (
                    not isinstance(value, str)
                    and math.isclose(float(measured), value, rel_tol=0, abs_tol=1e-10)
                )
            ):
                raise ValueError("Inconsistent threshold estimate")
    lines = [
        "",
        "### Tableau 6 · Détection des interactions par le standard à 80 000 étapes",
        "",
        "Cette ligne utilise 3 000 jeux reconstruits, soit 100 répétitions des 30 configurations. "
        "Les 20 premières répétitions de chaque configuration font partie de ce total. On examine "
        "ici les variables x₃ et x₄ du terme sinusoïdal. Le tableau distingue le nombre de jeux où "
        "les deux variables sont retenues et la part de variables retrouvées parmi les 200 possibles.",
        "",
        "| Lignes | Signal/bruit | Aucune | Une seule | Les deux | Détections | Taux | Article |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, snr in ((800, 5), (1000, 20)):
        (r,) = [v for v in cells if int(v["n"]) == n and int(v["snr"]) == snr and str(v["pair"]) == "34"]
        row = ref[f"det_{n}", "estimate"]
        if int(row["available"]) != 100 or not math.isclose(
            float(r["proportion"]), float(row["measured"]), abs_tol=1e-14
        ):
            raise ValueError("Different headline detection rate")
        lines.append(
            f"| {num(n)} | {snr} | {r['neither']} | {r['one']} | {r['both']} | "
            f"{r['detected']} / 200 | {num(r['proportion'], 3)} | {row['published'].replace('.', ',')} |"
        )
    a = ref["auprc", "estimate"]
    if int(a["available"]) != 3000:
        raise ValueError("Incomplete Table 6 AUPRC")
    observed, published = [
        [ref["t50_34", key][column] for key in ("estimate", "lo", "hi")]
        for column in ("measured", "published")
    ]
    t, lo, hi = [num(x, 1) for x in observed]
    product = ref["t50_12", "estimate"]
    lines += [
        "",
        f"L’AUPRC moyenne est de **{num(a['measured'], 4)}** contre {num(a['published'], 3)} "
        "dans l’article. Le seuil d’information auquel la probabilité ajustée de détection atteint "
        f"50 % vaut **{t}** [{lo} à {hi}], contre {published[0]} [{published[1]} à {published[2]}]. "
        "Chaque rééchantillonnage garde les deux variables du même jeu ensemble. "
        f"Pour le produit x₁x₂, les seuils sont `{product['measured']}` dans nos calculs et "
        f"`{product['published']}` dans l’article.",
        "",
        "Les [effectifs par configuration](verification/panels/standard_sweep.csv) permettent de "
        "retrouver chaque taux. Les variations du poids d’interaction ω demandent des entraînements distincts.",
    ]
    return lines


def interaction_check(rows, scores, names, n, where, steps=2000):
    """Reconcile both detection columns with direct counts for the permuted predictors."""
    from scripts.omega_summary import interaction_totals

    total_hits, maximum = interaction_totals(rows, scores, names, n, steps)
    diagnostic = (
        f"Aucune des deux variables d’interaction ne dépasse le seuil pour les modèles testés. "
        f"La plus grande probabilité observée pour ces deux variables vaut {num(maximum, 4)}. "
        if not total_hits
        else ""
    )
    return [
        "",
        "Sur les deux configurations du tableau 6, à 800 lignes et un rapport signal sur bruit de 5, "
        "puis à 1 000 lignes avec un rapport de 20, chaque modèle utilise les mêmes "
        f"{num(2 * n)} jeux de données. {diagnostic}"
        f"Le [décompte par configuration]({where}/omega_conditions.csv) indique combien de jeux "
        "conduisent à sélectionner zéro, une ou deux des variables après permutation des colonnes.",
    ]


def compact_thresholds(names, results):
    if not results:
        return []

    def format_point(value, precision):
        if value == "not reached":
            return "non atteint"
        if isinstance(value, str) and value.startswith("<"):
            return "&lt; " + value[1:]
        return num(value, precision)

    if (names[0], 40000, "34") not in results:
        lines = [
            "",
            "#### Seuils de détection à 2 000 étapes",
            "",
            "Chaque seuil indique la quantité d’information nécessaire pour atteindre 50 % de "
            "détection sur la courbe ajustée. Un seuil plus bas correspond à une détection plus facile. "
            "« Non atteint » situe le seuil au-dessus de la plage testée. Le signe « &lt; » le situe en dessous.",
            "",
            "| Poids | Graine | x₁, x₂ | Article | x₃, x₄ | Article |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for name in names:
            row = [f"{int(name[6:8])} %", name[-1]]
            for pair in ("12", "34"):
                row.extend(
                    [
                        format_point(results[name, 2000, pair][0], 1),
                        format_point(results[name, "paper", pair], 0),
                    ]
                )
            lines.append("| " + " | ".join(row) + " |")
        return lines + [
            "",
            "Le [détail des 30 configurations](extended/omega_sweep_counts.csv) permet de retrouver "
            "ces seuils en comptant les deux décisions de chaque jeu ensemble.",
        ]

    lines = [
        "",
        "#### Quelle quantité d’information suffit pour détecter les interactions ?",
        "",
        "Le seuil correspond au niveau d’information où la courbe ajustée atteint 50 % de "
        "détection. Un seuil plus bas indique une détection plus facile. On compare les deux "
        "durées pour le produit de x₁ et x₂ et pour le terme sinusoïdal qui dépend de x₃ et x₄.",
        "",
        "| Poids | Graine | Paire | 2 000 étapes | 40 000 étapes et IC à 95 % | Article |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for name in names:
        for pair, label in [("12", "x₁, x₂"), ("34", "x₃, x₄")]:
            before = format_point(results[name, 2000, pair][0], 1)
            point, lo, hi = results[name, 40000, pair]
            after = format_point(point, 1)
            if lo is not None and hi is not None:
                after += f" [{num(lo, 1)} à {num(hi, 1)}]"
            paper = format_point(results[name, "paper", pair], 0)
            lines.append(f"| {int(name[6:8])} % | {name[-1]} | {label} | {before} | {after} | {paper} |")
    return lines + [
        "",
        "« Non atteint » signifie que le seuil dépasse la plage testée. Le signe « &lt; » "
        "indique un seuil en dessous de la grille. Les effectifs à [2 000 étapes]"
        "(extended/omega_sweep_counts.csv) et à [40 000 étapes](omega-compact/omega_sweep_counts.csv) "
        "distinguent zéro, une ou deux variables "
        "détectées dans chaque paire. Les intervalles reposent sur 2 000 rééchantillonnages "
        "de jeux entiers, ce qui conserve les deux décisions ensemble.",
    ]


def compact_effects(rows):
    """Distinguish changes of prior weight from changes of seed, at fixed duration."""
    if not rows:
        return []
    labels = {"auprc": "AUPRC", "det_800": "Détection (800, 5)", "det_1000": "Détection (1 000, 20)"}
    lines = [
        "",
        "#### Effet observé sur les mêmes jeux à 40 000 étapes",
        "",
        "Chaque ligne soustrait la première mesure de la seconde. À graine 0, on part du poids de 0 %. "
        "Pour un changement de graine, le poids reste fixe. La colonne de droite compte les jeux où "
        "la seconde mesure est plus élevée, identique ou plus faible.",
        "",
        "| Changement | Même matériel et précision | Mesure | Écart et IC à 95 % | Écart dans l’article | Hausse / égalité / baisse |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        name, metric = r["model"], r["metric"]
        weight = int(name[6:8])
        change = f"0 → {weight} %" if name[-1] == "0" else f"Graine 0 → 1 à {weight} %"
        hardware = "Oui" if r["same_hardware"] else "Non confirmé"
        delta = f"{num(r['estimate'], 4)} [{num(r['lo'], 4)} à {num(r['hi'], 4)}]"
        counts = " / ".join(num(r[k]) for k in ("higher", "equal", "lower"))
        lines.append(
            f"| {change} | {hardware} | {labels[metric]} | {delta} | {num(r['article'], 3)} | {counts} |"
        )
    return lines + [
        "",
        "Les [écarts appariés](omega-compact/omega_contrasts.csv) portent sur 3 000 jeux pour l’AUPRC "
        "et 100 par condition pour la détection. Chaque jeu garde ses deux décisions sur x₃ et x₄. "
        "Les intervalles individuels reposent sur 2 000 rééchantillonnages avec les réseaux fixés, "
        "sans correction pour comparaisons multiples. Ils ne mesurent pas la variabilité entre entraînements. "
        "Un changement de matériel peut aussi contribuer à l’écart. Les écarts de référence proviennent "
        "des chiffres arrondis du tableau 6.",
    ]


def comparison_compact(out, manifest):
    """Keep long small-batch trials independent of the nine short Table 6 fits."""
    from scripts.omega_summary import LONG, METRICS, duration_result, paired_results, threshold_results

    results = duration_result(out, manifest)
    if results is None:
        return []
    names, pairs, scores, conditions = results
    lines = [
        "",
        "### Tableau 6 · Que change un entraînement de 40 000 étapes en petits lots ?",
        "",
        f"**{len(names)} variantes sur 9** ont une comparaison complète. Chaque ligne utilise les "
        "mêmes 3 000 jeux de test à 2 000 et à 40 000 étapes. Les deux réseaux ont été entraînés "
        "séparément avec la même cible de 16 000 cellules. Les colonnes de détection concernent "
        "les variables x₃ et x₄ pour les couples de taille d’échantillon et de rapport signal sur bruit indiqués.",
        "",
        "| Poids | Graine | Entraînement à 40 000 | AUPRC à 2 000 | AUPRC à 40 000 | Article | Variation et IC à 95 % | "
        "Détection à 40 000 / article (800, 5) | Détection à 40 000 / article (1 000, 20) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        hardware = {pairs[name, metric].get("training_40000", "") for metric in METRICS}
        if len(hardware) != 1:
            raise ValueError("Inconsistent training hardware for a Table 6 network")
        cells = [f"{int(name[6:8])} %", name[-1], hardware.pop() or "—"]
        for metric in METRICS:
            trial = pairs[name, metric]
            row = scores["6", name, metric]
            a, b = float(trial["initial"]), float(trial["extended"])
            published = row["published"].replace(".", ",")
            if metric == "auprc":
                delta = f"{num(b - a, 4)} [{num(trial['lo'], 4)} à {num(trial['hi'], 4)}]"
                cells.extend([num(a, 4), num(b, 4), published, delta])
            else:
                cells.append(f"{num(b, 3)} / {published}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(interaction_check(conditions, scores, names, 100, LONG, 40000))
    lines.extend(
        [
            "",
            "Les [intervalles appariés](verification/panels/omega_training_pairs.csv) reposent sur 2 000 "
            "rééchantillonnages des jeux de test. Ils mesurent l’incertitude pour ces poids précis. "
            "Le calendrier d’apprentissage diffère entre les deux séries. Les colonnes de matériel et de "
            "précision du fichier apparié permettent de repérer les changements de GPU. Si le matériel "
            "change, on ne peut pas attribuer toute la variation à la durée. "
            "La [comparaison avec l’article](compare/index.html#prior) et le "
            "[rapport complet](omega-compact/index.html) détaillent les seuils de détection.",
        ]
    )
    lines.extend(compact_effects(paired_results(out, manifest, names, pairs, scores)))
    lines.extend(compact_thresholds(names, threshold_results(out, manifest, names, pairs)))
    return lines


def figure3_guide(out, manifest):
    """Describe the pooled curves separately from the two individual Table 6 cells."""
    from scripts.omega_curves import FILE, summaries
    from scripts.omega_summary import LONG, SHORT, verified

    specs = {s["report"]: s for s in manifest["secondary"]}
    lines, links = [], []
    for label, step in ((SHORT, 2000), (LONG, 40000)):
        if FILE not in specs.get("output/" + label, {}).get("report_sha256", {}):
            continue
        rows = verified(out, manifest, label, FILE)
        models = [r["model"] for r in verified(out, manifest, label, "omega_diagnostic.csv")]
        for point in summaries(rows, models, step):
            same = "En attente" if point["equal"] is None else f"{point['equal']} / 20"
            lines.append(
                f"| {num(step)} | {point['weight']} % | {point['seeds']} / {point['required']} | "
                f"{num(point['hits'])} / {num(point['slots'])} | "
                f"{num(point['inferred_paper_hits'])} / {num(point['paper_slots'])} | {same} |"
            )
        links.append(f"[{num(step)} étapes]({label}/{FILE})")
    if not lines:
        return []
    return [
        "",
        "### Figure 3 · Détection sur toute la grille du scénario C",
        "",
        "Le panneau de gauche regroupe les 30 configurations en 20 points selon le produit de la "
        "taille d’échantillon et du rapport signal sur bruit. Chaque jeu fournit deux décisions, "
        "une pour x₃ et une pour x₄. Les totaux ci-dessous réunissent tous les points de la courbe. "
        "Les colonnes du tableau 6 se limitent à deux configurations.",
        "",
        "| Étapes | Poids | Graines | Détections mesurées | Détections déduites du graphique | Points de même effectif détecté |",
        "|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "Les [effectifs de référence](../reference/figure3_counts.csv) sont reconstitués à partir "
        "des ordonnées du graphique et du nombre de décisions. On compare les nombres de détections "
        "uniquement quand toutes les graines prévues sont présentes. Un même nombre peut correspondre "
        "à des jeux différents. Les mesures à "
        + " et à ".join(links)
        + " conservent les deux valeurs de l’indice d’information, celle du graphique et celle du calcul analytique.",
    ]


def interaction_table(values, extended, out=None, manifest=None):
    """Report each of Table 6's nine weight and seed combinations on a common test panel."""
    jobs = [(w, seed) for w in (0, 1, 3, 12, 30) for seed in range(2 if w else 1)]
    labels = [f"omega-{w:02d}-{seed}" for w, seed in jobs]
    metrics = ("auprc", "det_1000")

    def complete(data, n):
        return all(
            (row := data.get(("6", name, metric)))
            and row["measured"] != ""
            and int(row["available"]) == (n if metric == "auprc" else n // 30)
            for name in labels
            for metric in metrics
        )

    if not complete(values, 600):
        return []
    use_full = complete(extended, 3000)
    chosen, n = (extended, 3000) if use_full else (values, 600)
    lines = [
        "",
        "### Quelle est l’influence de la fréquence des interactions ?",
        "",
        "Les neuf modèles du tableau 6 sont entraînés pendant 2 000 étapes sur les 40 000 prévues "
        "dans l’article. Le poids ω est la part des simulations consacrées aux interactions pures. "
        "Les six autres familles conservent leurs proportions relatives.",
        "",
        f"L’AUPRC mesure le classement sur {num(n)} cas par modèle. La détection mesure la fraction moyenne "
        f"des deux variables en interaction retenues au seuil de 0,5 sur les {num(n // 30)} cas "
        "à 1 000 lignes avec un rapport signal sur bruit de 20. Elle vaut 0,5 quand une seule des deux "
        "variables est retenue dans chaque cas.",
        "",
        "| Poids ω | Graine | AUPRC | Article | Détection | Article |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for (weight, seed), name in zip(jobs, labels, strict=True):
        cells = [f"{weight} %", str(seed)]
        for metric in metrics:
            row = chosen["6", name, metric]
            value = float(row["measured"])
            if (
                not 0 <= value <= 1
                or int(row["expected"]) != (3000 if metric == "auprc" else 100)
                or row["published"] != values["6", name, metric]["published"]
            ):
                raise ValueError(f"Inconsistent Table 6 result at {name}/{metric}")
            cells.extend((num(value, 4), row["published"].replace(".", ",")))
        lines.append("| " + " | ".join(cells) + " |")
    where = "extended" if use_full else "budget/report"
    if manifest is not None:
        spec = {r["report"]: r["report_sha256"] for r in (manifest, *manifest["secondary"])}
        digest = spec.get("output/" + where, {}).get("omega_conditions.csv")
        if digest:
            path = out / where / "omega_conditions.csv"
            if filehash(path) != digest:
                raise ValueError("Unverified interaction counts")
            lines.extend(interaction_check(read(path), chosen, labels, n // 30, where))
        if use_full and "output/omega-compact" not in spec:
            from scripts.omega_summary import threshold_results

            lines.extend(compact_thresholds(labels, threshold_results(out, manifest, labels)))
    lines.extend(
        [
            "",
            f"Les [contrastes appariés]({where}/omega_contrasts.csv) comparent les poids à graine fixée "
            "et les graines à poids fixé. Leur mesure de détection agrège les 30 configurations. "
            "Le [tableau complet](" + where + "/comparison.csv) détaille les autres mesures de l’article.",
        ]
    )
    return lines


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


def openml_change(rows):
    """Report within-case changes between the two complete OpenML measurements."""
    from scripts.openml_changes import MEASURES, SOURCES

    titles = {
        "auprc": "AUPRC",
        "fdp": "Part de fausses découvertes",
        "null_share": "Part de copies retenues",
        "rmse": "RMSE finale / intermédiaire",
    }
    data = {(r["study"], r["source"], r["metric"]): r for r in rows}
    studies = {s for s, _, _ in data}
    if (
        not studies
        or not studies.issubset(MEASURES)
        or len(data) != len(rows)
        or set(data) != {(s, src, m) for s in studies for src in ("all", *SOURCES) for m in MEASURES[s]}
    ):
        raise ValueError("Check all four OpenML sources and the aggregate")
    lines = [
        "",
        "### Que changent les dernières étapes sur OpenML ?",
        "",
        "Les mêmes données et découpages servent à évaluer les poids de la graine 0 à 36 662 et "
        "80 000 étapes. La colonne « Variation » donne la valeur finale moins la valeur intermédiaire. "
        "Pour la RMSE, elle donne le rapport des erreurs en moyenne géométrique. Un rapport inférieur "
        "à 1 indique une erreur plus faible à la fin de l’entraînement.",
        "",
        "| Tableau | Mesure | Cas | Variation et intervalle à 95 % | Baisses | Égalités | Hausses |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for study, metrics in MEASURES.items():
        if study not in studies:
            continue
        table = 12 if study == "known" else 13
        for metric in metrics:
            ratio = metric == "rmse"
            trans = math.log if ratio else float
            all_cases = data[study, "all", metric]
            parts = [data[study, src, metric] for src in SOURCES]
            counts = ("decreases", "ties", "increases")
            for src, n in {"all": 350, **SOURCES}.items():
                row = data[study, src, metric]
                if (
                    int(row["cases"]) != n * (4 if table == 12 else 1)
                    or row["earlier"] != "36662"
                    or row["later"] != "80000"
                    or row["contrast"] != ("ratio" if ratio else "difference")
                    or sum(int(row[k]) for k in counts) != int(row["cases"])
                    or any(int(row[k]) < 0 for k in counts)
                    or not float(row["lo"]) <= float(row["estimate"]) <= float(row["hi"])
                    or (ratio and float(row["lo"]) <= 0)
                ):
                    raise ValueError("Invalid OpenML comparison")
            value = sum(int(r["cases"]) * trans(float(r["estimate"])) for r in parts) / int(
                all_cases["cases"]
            )
            if not math.isclose(
                value, trans(float(all_cases["estimate"])), abs_tol=1e-12, rel_tol=0
            ) or any(sum(int(r[k]) for r in parts) != int(all_cases[k]) for k in counts):
                raise ValueError("OpenML totals disagree")
            p, lo, hi = [num(all_cases[k], 4) for k in ("estimate", "lo", "hi")]
            lines.append(
                f"| {table} | {titles[metric]} | {num(all_cases['cases'])} | {p} [{lo} à {hi}] | "
                f"{all_cases['decreases']} | {all_cases['ties']} | {all_cases['increases']} |"
            )
    return lines + [
        "",
        "Les [variations par jeu](verification/panels/openml_changes.csv) utilisent 2 000 rééchantillonnages "
        "appariés. Les intervalles décrivent ces découpages pour une seule trajectoire d’entraînement. "
        "Une hausse de l’AUPRC améliore le classement. Une baisse de la part de copies peut aussi "
        "refléter des sélections plus souvent vides.",
    ]


def response_overview(rows, primary):
    """Verify that the source-specific results recover the full mean log ratio."""
    titles = {
        4000: "Standard adapté",
        6000: "Grand adapté",
        36662: "Standard intermédiaire",
        80000: "Standard final",
    }
    data = {(int(r["step"]), r["source"]): r for r in rows}
    sources = {"superconduct": 100, "tecator": 50, "topo_2_1": 100, "us_crime": 100}
    steps = sorted({n for n, _ in data})
    if (
        not steps
        or len(data) != len(rows)
        or set(data) != {(n, src) for n in steps for src in ("all", *sources)}
    ):
        raise ValueError("Check each real-response model and its four data sources")
    repeated = {int(data[n, "all"]["historical_rechecks"]) for n in steps}
    if len(repeated) != 1:
        raise ValueError("Different TabPFN replay source")
    lines = [
        "",
        "### Tableau 13 · Sur quels jeux les prédictions sont-elles plus précises ?",
        "",
        f"Chaque modèle est testé sur les mêmes 350 découpages de quatre jeux OpenML. "
        f"Pour les {repeated.pop()} anciens résultats de TabPFN sans empreinte de test, une seconde "
        "exécution a retrouvé les mêmes erreurs et permis de vérifier les observations réservées au test. "
        "Chaque découpage est compté une seule fois. La prédiction est une moyenne sur 64 tirages. "
        "La sélection au seuil de 0,5 peut être vide même si cette moyenne utilise plusieurs variables.",
        "",
        "| Modèle | Étapes | RMSE inférieure à TabPFN | Sélection vide | RMSE / TabPFN et intervalle à 95 % |",
        "|---|---:|---:|---:|---:|",
    ]
    for step in steps:
        total = data[step, "all"]
        details = [data[step, name] for name in sources]
        for name, count in {"all": 350, **sources}.items():
            r = data[step, name]
            if (
                step not in titles
                or r["model"] != ("large" if step == 6000 else "main-0")
                or int(r["cases"]) != count
                or not 0 < float(r["lo"]) <= float(r["estimate"]) <= float(r["hi"])
                or any(
                    not 0 <= int(r[k]) <= count
                    for k in ("empty", "lower_rmse", "tied_rmse", "historical_rechecks")
                )
                or int(r["lower_rmse"]) + int(r["tied_rmse"]) > count
            ):
                raise ValueError("Invalid response panel")
        for k in ("lower_rmse", "tied_rmse", "empty", "historical_rechecks"):
            if sum(int(r[k]) for r in details) != int(total[k]):
                raise ValueError("Response counts disagree by data source")
        for k in ("selected", "nulls", "null_share", "estimate"):
            trans = math.log if k == "estimate" else float
            avg = sum(int(r["cases"]) * trans(float(r[k])) for r in details) / 350
            if not math.isclose(trans(float(total[k])), avg, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Response estimates disagree by data source")
        if step == 80000:
            ref = {
                (r["metric"], r["statistic"]): r
                for r in primary
                if r["table"] == "13" and r["row"] == "main-0" and r["coverage"] == "complete"
            }
            for key in ("selected", "nulls", "null_share", "estimate", "lo", "hi"):
                item = ref.get(("tab_ratio", key) if key in ("estimate", "lo", "hi") else (key, "estimate"))
                if not item or item["available"] != "350" or float(item["measured"]) != float(total[key]):
                    raise ValueError("Table 13 and the verified response samples differ")
        point, lo, hi = [num(total[s], 4) for s in ("estimate", "lo", "hi")]
        lines.append(
            f"| {titles[step]} | {num(step)} | {total['lower_rmse']} / 350 | {total['empty']} / 350 | "
            f"{point} [{lo} à {hi}] |"
        )
    lines += [
        "",
        "| Jeu de données | Découpages | " + " | ".join(f"{num(n)} étapes" for n in steps) + " |",
        "|---|---:|" + "---:|" * len(steps),
    ]
    for name, n in sources.items():
        ratios = " | ".join(num(data[k, name]["estimate"], 4) for k in steps)
        lines.append(f"| {name} | {n} | {ratios} |")
    lines += [
        "",
        "Les colonnes indiquent le rapport des erreurs pour chaque source. "
        "Les [valeurs par jeu](verification/panels/response_pairs.csv) incluent les erreurs, le nombre de "
        "variables retenues et les variables ajoutées par permutation. Les découpages d’une même source "
        "se recoupent. Ces intervalles décrivent les découpages testés à poids fixes.",
    ]
    return lines


def table9_panel(rows, pairs):
    """Keep condition-level summaries distinct from per-dataset ratio diagnostics."""
    from scripts.tab_prediction import REPEATS

    def key(r):
        return r["model"], int(r["step"]), int(r["replicates"])

    per_case = {key(r): r for r in pairs if r["group"] == "all" and r["measure"] == "bma_tab"}
    if not rows or len(rows) != len(per_case) or {key(r) for r in rows} != set(per_case):
        raise ValueError("Mismatched Table 9 coverage")
    result = [
        "",
        "### Tableau 9 · Prédiction par rapport à TabPFN",
        "",
        "Dans chacune des 144 configurations, on divise l’erreur quadratique moyenne sous racine "
        "(RMSE) de SelectPFN, moyennée sur les répétitions, par celle de TabPFN. La moyenne géométrique "
        "de ces 144 rapports est inférieure à 1 si SelectPFN prédit mieux dans l’ensemble. Le calcul "
        "utilise 64 tirages de sous-ensembles et huit composantes pour TabPFN. Le tableau indique "
        "combien de configurations dépassent un rapport de 1,05, ainsi que le rapport maximal.",
        "",
        "| Réseau | Étapes | Répétitions | Rapport et IC à 95 % | Au-dessus de 1,05 | Maximum |",
        "|---|---:|---:|---:|---:|---:|",
        "| Standard du papier | 80 000 | 50 | 0,946 [0,936 à 0,955] | 0 / 144 | 1,039 |",
        "| Grand du papier | 120 000 | 50 | 0,950 [0,936 à 0,963] | 7 / 144 | 1,229 |",
    ]
    for r in rows:
        model, step, reps = key(r)
        p = per_case[key(r)]
        x, lo, hi, worst = (float(r[k]) for k in ("bma_tab", "lo", "hi", "worst"))
        count = int(r["exceed"])
        if (
            reps not in REPEATS
            or int(r["cases"]) != 144 * reps
            or p["cases"] != r["cases"]
            or p["sha256"] != r["sha256"]
            or (reps == 1 and not math.isclose(x, float(p["estimate"]), rel_tol=1e-12))
            or int(r["denominator"]) != 144
            or not 0 <= count <= 144
            or (count > 0) != (worst > 1.05)
            or not (0 < x <= worst < math.inf and 0 < lo <= hi < math.inf)
            or r["full_training"] != str(model == "main-0" and step == 80000)
            or r["complete"] != str(r["full_training"] == "True" and reps == 50)
        ):
            raise ValueError("Unexpected Table 9 estimate")
        name = (
            "Grand adapté" if model == "large" else "Standard adapté" if step == 4000 else "Lots d’origine"
        )
        result.append(
            f"| {name} | {num(step)} | {reps} | {num(x, 4)} [{num(lo, 4)} à {num(hi, 4)}] | "
            f"{count} / 144 | {num(worst, 4)} |"
        )
    result.extend(
        [
            "",
            "Chaque extension contient les répétitions précédentes. Les intervalles reposent sur 2 000 "
            "rééchantillonnages des [144 configurations](verification/panels/table9_settings.csv). "
            "Avec peu de répétitions, les moyennes par configuration et leur maximum sont plus variables. "
            "Les [six mesures](verification/panels/table9_estimates.csv) comprennent aussi la comparaison "
            "sur les vraies variables et le score CRPS de la distribution prédictive. Le "
            "[diagnostic par jeu](verification/panels/tab_prediction_pairs.csv) fait séparément la moyenne "
            "géométrique des rapports individuels sur les mêmes données.",
        ]
    )
    return result


def table9_designs(rows, settings):
    """Compare two training schedules on the longest common prefix of the same TabPFN grid."""
    from scripts.prediction_groups import groups

    def key(r):
        return r["model"], int(r["step"]), int(r["replicates"])

    totals = {key(r): r for r in rows}
    if len(totals) != len(rows) or len(settings) != 144 * len(totals):
        raise ValueError("Check Table 9 settings against all summaries")
    grids = {k: [] for k in totals}
    for r in settings:
        if key(r) not in grids:
            raise ValueError("Unexpected Table 9 settings")
        grids[key(r)].append(r)
    checked = {
        k: {
            entry["level"]: entry
            for entry in groups(totals[k], cells)
            if entry["dimension"] in ("design", "all")
        }
        for k, cells in grids.items()
    }

    def repeats(step):
        return {n for m, k, n in checked if m == "main-0" and k == step}

    shared = repeats(4000) & repeats(80000)
    if not shared:
        return []
    n = max(shared)
    keys = [("main-0", step, n) for step in (4000, 80000)]
    if totals[keys[0]]["sha256"] == totals[keys[1]]["sha256"]:
        raise ValueError("Expected distinct Table 9 training checkpoints")
    reduced, standard = (checked[k] for k in keys)
    lines = [
        "",
        "#### Dans quels scénarios SelectPFN prédit-il mieux que TabPFN ?",
        "",
        f"Les deux réseaux de graine 0 utilisent les **{num(n * 144)} mêmes jeux** et les mêmes "
        "prédictions de TabPFN. Pour chaque réseau, on compte les configurations où son erreur moyenne "
        "est strictement inférieure à celle de TabPFN. Le rapport résume les erreurs relatives par "
        "moyenne géométrique sur les configurations.",
        "",
        "| Scénario | Jeux | Rapport à 4 000 étapes | Meilleur à 4 000 | "
        "Rapport à 80 000 étapes | Meilleur à 80 000 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("A", "B", "C", "D", "all"):
        a, b = reduced[label], standard[label]
        name = "Ensemble" if label == "all" else label
        lines.append(
            f"| {name} | {num(a['cases'])} | {num(a['ratio'], 4)} | {a['lower']} / {a['settings']} | "
            f"{num(b['ratio'], 4)} | {b['lower']} / {b['settings']} |"
        )
    return lines + [
        "",
        "Le modèle à 4 000 étapes utilise des lots réduits. L’autre suit le calendrier complet du "
        "papier. La taille des lots, la durée de l’entraînement et le matériel changent ensemble. "
        "Cette comparaison ne permet pas d’isoler l’effet de chacun.",
    ]


def prediction_training(rows):
    """Keep the direct comparison separate from the Table 9 TabPFN denominator."""
    from scripts.prediction_training import PAIRS, PER_REPEAT, REPS

    labels = {80000: "Standard Colab · 80 000", 4000: "Standard adapté · 4 000", 6000: "Grand adapté · 6 000"}
    by_pair = {(int(r["first"]), int(r["second"])): r for r in rows}
    if set(by_pair) != set(PAIRS) or len(rows) != len(PAIRS):
        raise ValueError("Missing or repeated prediction comparison")
    weights, ratios = {}, {}
    n = int(rows[0]["repeats"])
    m = n * PER_REPEAT
    data = []
    for (a, b) in PAIRS:
        r = by_pair[a, b]
        for prefix, stage in (("first", a), ("second", b)):
            h = r[prefix + "_weights"]
            if len(h) != 64 or weights.setdefault(stage, h) != h:
                raise ValueError("Check prediction network identities")
        x, low, high = map(float, [r["estimate"], r["lo"], r["hi"]])
        wins, ties, cases, same = [
            int(r[k]) for k in ("setting_wins", "setting_ties", "case_wins", "case_ties")
        ]
        if (
            n not in REPS
            or int(r["repeats"]) != n
            or int(r["settings"]) != PER_REPEAT
            or int(r["cases"]) != m
            or min(wins, ties, cases, same) < 0
            or wins + ties > PER_REPEAT
            or cases + same > m
            or not (0 < x < math.inf and 0 < low <= high < math.inf)
        ):
            raise ValueError("Invalid matched Table 9 estimates")
        ratios[a, b] = x
        data.append(
            f"| {labels[a]} | {labels[b]} | {num(x, 4)} [{num(low, 4)} à {num(high, 4)}] | "
            f"{wins} / {PER_REPEAT} | {num(cases)} / {num(m)} |"
        )
    if len(set(weights.values())) != 3 or not math.isclose(
        ratios[80000, 6000] * ratios[6000, 4000], ratios[80000, 4000], rel_tol=1e-12
    ):
        raise ValueError("Unmatched networks or ratios across the three training schedules")
    return [
        "",
        "### Tableau 9 · Comparaison directe des trois entraînements",
        "",
        f"Les trois réseaux ont prédit les réponses sur les **mêmes {num(m)} jeux**, soit {n} "
        "répétitions des 144 configurations. Le rapport divise l’erreur de prédiction du premier "
        "modèle par celle du second. Une valeur inférieure à 1 donne l’avantage au premier.",
        "",
        "| Premier modèle et étapes | Second modèle et étapes | Rapport des RMSE et IC à 95 % | "
        "Configurations gagnées | Jeux gagnés |",
        "|---|---|---:|---:|---:|",
        *data,
        "",
        "On calcule d’abord la moyenne des erreurs de chaque modèle dans une configuration, puis "
        "la moyenne géométrique des 144 rapports. Les intervalles reposent sur 2 000 rééchantillonnages "
        "des configurations. Les [comparaisons appariées](verification/panels/prediction_training.csv) "
        "complètent celles avec TabPFN. La taille du réseau, la durée de l’entraînement et les volumes "
        "simulés varient selon les essais. Ces résultats ne permettent pas d’isoler l’effet de la taille.",
    ]


def prediction_without_tabpfn(extended, primary, paired):
    """Keep the two standalone Table 9 metrics on all 7,200 cases when TabPFN is partial."""
    completed = []
    for rows, adapted in ((extended, True), (primary, False)):
        for model in ("main-0", "large"):
            metrics = {}
            for row in rows:
                if (
                    row["table"] != "9"
                    or row["row"] != model
                    or row["statistic"] != "estimate"
                    or row["metric"] not in ("mpm_oracle", "crps")
                    or row["coverage"] in ("missing", "partial")
                ):
                    continue
                metric = row["metric"]
                if (
                    metric in metrics
                    or row["coverage"] != ("reduced" if adapted else "complete")
                    or row["reduced"] != str(adapted)
                    or int(row["available"]) != 7200
                    or int(row["expected"]) != 7200
                    or not 0 < float(row["measured"]) < math.inf
                ):
                    raise ValueError(f"Inconsistent Table 9 standalone metric for {model}")
                metrics[metric] = row
            if not metrics:
                continue
            if set(metrics) != {"mpm_oracle", "crps"}:
                raise ValueError(f"Missing Table 9 standalone metric for {model}")
            steps = (
                (4000 if model == "main-0" else 6000)
                if adapted
                else (80000 if model == "main-0" else 120000)
            )
            for pair in paired:
                if (pair["model"], int(pair["step"]), int(pair["replicates"])) != (model, steps, 50):
                    continue
                if int(pair["cases"]) != 7200 or any(
                    not math.isclose(float(pair[k]), float(r["measured"]), rel_tol=1e-12)
                    for k, r in metrics.items()
                ):
                    raise ValueError(f"Different standalone and paired Table 9 metrics for {model}")
            name = "Standard" if model == "main-0" else "Grand réseau"
            folder = "extended" if adapted else "report"
            if adapted:
                name += " adapté"
            mpm, crps = metrics["mpm_oracle"], metrics["crps"]
            completed.append(
                f"| [{name}]({folder}/comparison.csv) | {num(steps)} | "
                f"{num(mpm['measured'], 4)} | {num(mpm['published'], 3)} | "
                f"{num(crps['measured'], 4)} | {num(crps['published'], 3)} |"
            )
    if not completed:
        return []
    return [
        "",
        "### Tableau 9 · Coût de la sélection et qualité de la distribution prédictive",
        "",
        "Ces deux mesures utilisent les **7 200 jeux** du test, soit 50 répétitions dans chacune des "
        "144 configurations. Elles se calculent avec SelectPFN seul. Le nombre de répétitions communes "
        "avec TabPFN figure dans la comparaison précédente.",
        "",
        "Le premier rapport compare l’erreur de prédiction avec les variables retenues au seuil de 0,5 "
        "(MPM) à celle obtenue en donnant les vraies variables au même réseau. Un rapport de 1,10 "
        "correspond à un surcroît d’erreur de 10 %. Le score CRPS compare la distribution prédite par "
        "le mélange de 64 sous-ensembles à la réponse observée. Une valeur plus faible est préférable "
        "pour les deux mesures.",
        "",
        "| Réseau | Étapes | RMSE MPM / vraies variables | Article | CRPS | Article |",
        "|---|---:|---:|---:|---:|---:|",
        *completed,
    ]


def prediction_panel(rows):
    from scripts.tab_prediction import REPEATS

    lines = []
    for r in rows:
        if r["group"] != "all" or r["measure"] != "bma_tab":
            continue
        cases, reps, step = (int(r[k]) for k in ("cases", "replicates", "step"))
        x, lo, hi = (float(r[k]) for k in ("estimate", "lo", "hi"))
        if reps not in REPEATS or cases != 144 * reps or not (0 < lo <= hi < math.inf and 0 < x < math.inf):
            raise ValueError("Inconsistent paired prediction summary")
        name = (
            "Grand adapté"
            if r["model"] == "large"
            else "Standard adapté"
            if step == 4000
            else "Lots d’origine"
        )
        lines.append(f"| {name} | {num(step)} | {num(cases)} | {num(x, 4)} | {num(lo, 4)} à {num(hi, 4)} |")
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
        "Chaque extension inclut les cas précédents. L’article utilise 50 répétitions par configuration. "
        "Les intervalles reposent sur 2 000 rééchantillonnages des jeux de données à poids fixes.",
    ]


def support_guide(rows):
    """Keep the one-repeat comparisons separate from each model's largest available sample."""
    data = [r for r in rows if r["group"] == "all"]
    if not data:
        return []
    largest = {}
    for r in data:
        key = r["model"], r["step"]
        largest[key] = max(largest.get(key, 0), int(r["replicates"]))
    lines = [
        "",
        "### Prédiction sur les six scénarios du tableau 19",
        "",
        "La référence par moindres carrés connaît les variables actives. Nous avons refait ses "
        "9 720 ajustements et vérifié les erreurs enregistrées. Les comparaisons utilisent les mêmes "
        "données d’entraînement et les mêmes 256 lignes de test par cas. Un rapport inférieur à 1 "
        "indique une erreur de prédiction plus faible pour SelectPFN.",
        "",
        "| Modèle | Étapes | Répétitions | Cas | RMSE SelectPFN / référence | Intervalle à 95 % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in data:
        model, step = r["model"], r["step"]
        repeats = int(r["replicates"])
        if repeats not in (1, largest[model, step]):
            continue
        if int(r["cases"]) != 324 * repeats or not math.isclose(
            float(r["bma_vs_ols"]), float(r["bma"]) / float(r["ols"]), rel_tol=1e-12
        ):
            raise ValueError("Check the matched Table 19 aggregate")
        kind = (
            "Grand adapté"
            if model == "large"
            else "Standard adapté"
            if step == "4000"
            else "Lots d’origine"
        )
        lines.append(
            f"| {kind} | {num(step)} | {num(repeats)} | {num(r['cases'])} | {num(r['bma_vs_ols'], 4)} | "
            f"{num(r['lo'], 4)} à {num(r['hi'], 4)} |"
        )
    lines.extend(
        [
            "",
            "Cette synthèse complémentaire présente la moyenne géométrique des rapports et "
            "un intervalle obtenu par 2 000 rééchantillonnages des cas appariés à poids fixes. "
            "Le [détail par scénario et nombre de lignes](verification/panels/support_prediction_pairs.csv) "
            "donne aussi les erreurs divisées par l’écart type du bruit, comme dans le tableau 19. "
            "L’article prévoit 30 répétitions par configuration.",
        ]
    )
    return lines


def support_training(rows, comparisons):
    """Reconcile the direct ratios with both models' separately aggregated Table 19 errors."""
    from scripts.support_prediction import REPEATS

    lookup = {
        (int(r["step"]), r["group"], int(r["replicates"])): r
        for r in rows
        if r["model"] == "main-0" and r["step"] in ("4000", "80000")
    }
    reps = max((k for s, g, k in lookup if s == 80000 and g == "all" and (4000, g, k) in lookup), default=0)
    if reps not in REPEATS or reps < 5 or len(comparisons) != 19:
        raise ValueError("Missing complete matched Table 19 grids")
    by_group = {c["group"]: c for c in comparisons}
    if set(by_group) != {g for s, g, k in lookup if s == 80000 and k == reps} or len(by_group) != 19:
        raise ValueError("Wrong set of Table 19 groups")
    for group, c in by_group.items():
        short, full = (lookup[s, group, reps] for s in (4000, 80000))
        if (
            int(c["replicates"]) != reps
            or int(c["cases"]) != (324 if group == "all" else 18) * reps
            or short["cases"] != c["cases"]
            or full["cases"] != c["cases"]
            or c["adapted"] != short["sha256"]
            or c["standard"] != full["sha256"]
            or c["adapted"] == c["standard"]
        ):
            raise ValueError("Different weights or cases in the direct Table 19 comparison")
        bma = float(full["bma"]) / float(short["bma"])
        known = float(full["oracle"]) / float(short["oracle"])
        for field, ratio in (("bma", bma), ("known", known), ("relative", bma / known)):
            if not math.isclose(float(c[field]), ratio, rel_tol=1e-12) or not (
                0 < float(c[field + "_lo"]) <= float(c[field + "_hi"]) < math.inf
            ):
                raise ValueError("Inconsistent paired Table 19 errors")
    c = by_group["all"]
    lines = [
        "",
        "#### Que change l’entraînement principal à données de test identiques ?",
        "",
        f"Les deux réseaux de graine 0 ont prédit les mêmes **{num(c['cases'])} cas** "
        f"du tableau 19 ({reps} répétitions sur 30 par configuration). Le rapport divise l’erreur "
        "du modèle à 80 000 étapes par celle du modèle adapté à 4 000 étapes. Un rapport inférieur "
        "à 1 favorise le modèle à 80 000 étapes.",
        "",
        "| Variables utilisées pour prédire | Rapport des RMSE | Intervalle à 95 % |",
        "|---|---:|---:|",
    ]
    for field, label in (
        ("bma", "Chaque réseau combine 64 sélections tirées selon ses probabilités"),
        ("known", "Les deux réseaux reçoivent les vraies variables actives"),
    ):
        lines.append(
            f"| {label} | {num(c[field], 4)} | {num(c[field + '_lo'], 4)} à {num(c[field + '_hi'], 4)} |"
        )
    lines.extend(
        [
            "",
            "La seconde ligne mesure l’écart qui subsiste quand les deux réseaux connaissent les "
            "variables utiles. La taille des lots et la durée de l’entraînement changent ensemble. "
            "Ces résultats ne permettent donc pas d’isoler l’effet de chacune. Les deux lignes "
            "utilisent les mêmes 2 000 rééchantillonnages appariés. "
            "Ce [contrôle complémentaire par scénario](verification/panels/support_prediction_training.csv) "
            "ne compte aucune nouvelle simulation.",
        ]
    )
    return lines


def gp_progress(rows, pairs):
    """Compare GP agreement on the same 2,000 tasks, in percentage points."""
    plan = {
        ("budget", "gp-25k"): 1250,
        ("budget", "gp-100k"): 5000,
        ("compact", "gp-25k"): 25000,
        ("compact", "gp-100k"): 100000,
    }
    data = {}
    for r in rows:
        key = r["profile"], r["method"]
        if int(r["task_count"]) != 2000 or key not in plan:
            continue
        if key in data or (int(r["step"]), int(r["target_cells"])) != (plan[key], 16000):
            raise ValueError("Inconsistent GP schedule for paired agreement")
        data[key] = float(r["agreement"])
    lines = [
        "",
        "Sur les 2 000 mêmes jeux, de combien varie l’accord exact ? Les écarts sont exprimés "
        "en points de pourcentage. Les intervalles à 95 % proviennent d’un rééchantillonnage "
        "des jeux par paires.",
        "",
        "| Comparaison | Étapes | Variation de l’accord | Intervalle à 95 % |",
        "|---|---:|---:|---:|",
    ]
    for left, right, label in [
        (("compact", "gp-25k"), ("budget", "gp-25k"), "Deux entraînements"),
        (("compact", "gp-100k"), ("budget", "gp-100k"), "Deux entraînements"),
        (("compact", "gp-100k"), ("compact", "gp-25k"), "Même entraînement"),
    ]:
        if left not in data or right not in data:
            continue
        matches = [
            p
            for p in pairs
            if p["metric"] == "agreement"
            and int(p["grid"]) == 2000
            and (p["profile"], p["method"]) == left
            and (p["reference_profile"], p["reference_method"]) == right
        ]
        if len(matches) != 1 or int(matches[0]["cases"]) != 2000:
            raise ValueError("Missing or repeated GP agreement comparison")
        diff, lo, hi, a, b = (
            float(matches[0][field]) for field in ("estimate", "lo", "hi", "value", "baseline_value")
        )
        if not (
            0 <= a <= 1
            and 0 <= b <= 1
            and -1 <= lo <= diff <= hi <= 1
            and math.isclose(a, data[left], abs_tol=1e-12)
            and math.isclose(b, data[right], abs_tol=1e-12)
            and math.isclose(diff, a - b, abs_tol=1e-12)
        ):
            raise ValueError("Paired GP agreement disagrees with the individual estimates")
        lines.append(
            f"| {label} | {num(plan[right])} → {num(plan[left])} | "
            f"{'+' if diff > 0 else ''}{num(diff * 100, 2)} | "
            f"[{num(lo * 100, 2)} à {num(hi * 100, 2)}] |"
        )
    return lines if len(lines) > 5 else []


def gp_table(rows, measured):
    """Reconcile the five estimates of each long GP stage against the standalone report."""
    data = {(r["row"], r["metric"], r["statistic"]): r for r in measured if r["table"] == "7"}
    labels = {
        "mae": "Erreur absolue des probabilités d’inclusion",
        "agreement": "Accord sur l’ensemble de variables",
        "unambiguous": "Accord hors des cas proches du seuil",
        "randomized": "Accord de la référence aléatoire",
        "nll_gap": "Surcroît de perte logarithmique",
    }
    stages = {"gp-25k": 25000, "gp-100k": 100000}
    compact = [r for r in rows if r["profile"] == "compact" and int(r["task_count"]) == 2000]
    if not compact or [r["method"] for r in compact] != list(stages)[: len(compact)]:
        raise ValueError("GP stages must start at 25,000 and follow one another")
    lines = [
        "",
        "#### Tableau 7 · Réseau standard avec des lots de 16 000 cellules",
        "",
        "Les étapes 25 000 et 100 000 correspondent à deux évaluations du même entraînement. "
        + (
            "Seule la première évaluation est disponible."
            if len(compact) == 1
            else "Les deux évaluations sont disponibles."
        ),
        "",
        "Les intervalles à 95 % portent sur les jeux de test. L’accord exige de retrouver exactement "
        "l’ensemble des variables dont la probabilité d’inclusion dépasse 0,5 dans la référence exacte. "
        "La mesure hors des cas proches du seuil garde les jeux où toutes les probabilités de référence "
        "s’écartent d’au moins 0,1 de ce seuil. La référence aléatoire redistribue les erreurs observées "
        "entre les variables et tire leurs signes au hasard.",
        "",
        "| Étapes | Mesure | Jeux | Mesure et intervalle | Article |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in compact:
        name = row["method"]
        if int(row["step"]) != stages[name] or int(row["target_cells"]) != 16000:
            raise ValueError("Different GP training schedule")
        for metric, label in labels.items():
            r = data[name, metric, "estimate"]
            n = int(row["unambiguous_cases"]) if metric == "unambiguous" else 2000
            if (
                r["reduced"] != "True"
                or r["coverage"] != "reduced"
                or int(r["available"]) != 2000
                or int(r["expected"]) != 2000
                or not math.isclose(float(r["measured"]), float(row[metric]), abs_tol=1e-12)
                or not 1 <= n <= 2000
            ):
                raise ValueError("Unpaired compact GP comparison")
            value, paper = num(r["measured"], 4), num(r["published"], 3)
            if metric != "nll_gap":
                lo, hi = [data[name, metric, k] for k in ("lo", "hi")]
                if any(v["reduced"] != "True" or not v["measured"] for v in (lo, hi)):
                    raise ValueError("Missing or different GP interval")
                value += f" [{num(lo['measured'], 4)} à {num(hi['measured'], 4)}]"
                paper += f" [{num(lo['published'], 3)} à {num(hi['published'], 3)}]"
            lines.append(f"| {num(row['step'])} | {label} | {num(n)} | {value} | {paper} |")
    counts = ("exact_cases", "missed_only", "extra_only", "both_errors")
    if any(field in row for field in counts for row in compact):
        lines += [
            "",
            "Chaque jeu de test compte une seule fois. Un oubli désigne une variable retenue par la "
            "référence exacte que le réseau écarte. Un ajout désigne le cas inverse. La référence "
            "est la sélection calculée par énumération, qui peut différer des variables actives de la simulation.",
            "",
            "| Étapes | Accord exact | Oublis seuls | Ajouts seuls | Oublis et ajouts | Total |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in compact:
            if not all(field in row for field in counts):
                raise ValueError("Missing GP set outcomes")
            fields = [int(row[k]) for k in counts]
            if (
                min(fields) < 0
                or sum(fields) != 2000
                or not math.isclose(fields[0] / 2000, float(row["agreement"]), abs_tol=1e-12)
            ):
                raise ValueError("GP set outcomes disagree with exact agreement")
            lines.append(f"| {num(row['step'])} | " + " | ".join(map(num, fields)) + " | 2 000 |")
    lines += [
        "",
        "La [comparaison avec l’article](compare/index.html#gp) et le [rapport du tableau 7](gp-compact/index.html) "
        "utilisent la même référence exacte que les "
        "[comparaisons appariées entre calendriers](verification/panels/gp_schedule_pairs.csv). "
        "Les lots réduits limitent le volume d’entraînement à chaque étape.",
    ]
    return lines


def budget_note(cloud):
    status = " et une session en cours" if cloud.get("active_at_observation") else ""
    stamp = datetime.fromisoformat(cloud["through"]).astimezone(timezone.utc).strftime("%d/%m/%Y à %H h %M")
    summary = (
        f"Au relevé du {stamp} UTC, le journal comptait {cloud['released_sessions']} sessions libérées{status}. "
        f"La durée des connexions et leurs tarifs donnent une consommation estimée de "
        f"**{num(cloud['connected_time_units'], 2)} unités** sur les {num(cloud['cap'])} autorisées. "
    )
    if cloud.get("unreconciled_display"):
        return summary + "L’écart avec le solde affiché reste à vérifier avant toute nouvelle dépense."
    # A timeout can be visible on the balance even if its exact duration is unknown.
    if "remaining_before_reserve" in cloud:
        counted = cloud["cap"] - cloud["remaining_before_reserve"]
        if counted - cloud["connected_time_units"] >= 0.005:
            summary += (
                f"Pour respecter le plafond, le calcul retient **{num(counted, 2)} unités** "
                "en tenant aussi compte de la variation du solde disponible. "
            )
    return summary + (
        f"Après une réserve de {num(cloud['reserve'])} unités, le [budget disponible](verification/a100/allowance.json) "
        f"est estimé à {num(cloud['available_after_reserve'], 2)} unités."
    )


def check_panels(proof, manifest):
    """Keep live training counters separate from the most recent validated test grids."""
    for name, digest in manifest["panels"]["files"].items():
        if Path(name).name != name or filehash(proof / "panels" / name) != digest:
            raise ValueError(f"Different evaluation file {name}")


def training_notebooks(out, step):
    """Identify the requested training schedule and flag the older separate branch."""
    notes = []
    if step < 80000:
        notes.append(
            f"3. Pour poursuivre le modèle principal à l’étape {num(step)} avec ses lots d’origine, "
            f"la commande `python -m scripts.l4_fit notebook {step}` prépare un carnet inactif "
            "à partir de la sauvegarde locale vérifiée."
        )
    else:
        notes.append(
            "3. L’entraînement du modèle standard est terminé. Les poids de l’étape 80 000 "
            "servent aux évaluations finales."
        )
    notes[-1] += (
        " Le [carnet à petits lots](colab/SelectPFN_Continue.ipynb) concerne la branche séparée "
        "issue de l’étape 48 067. Les poids sont archivés séparément des mesures."
    )
    if (out / "colab/omega").is_dir():
        from scripts.build_omega import cell

        identity, source = cell()
        book = Path("colab/omega") / f"SelectPFN-omega-L4-{identity[:12]}.ipynb"
        if (out / book).is_file():
            form = load(out / book)["cells"][-1]
            if form["outputs"] or form["execution_count"] is not None or "".join(form["source"]) != source:
                raise ValueError("Check the inactive Table 6 notebook")
            notes.append(
                f"4. Le [carnet L4 du tableau 6]({book}) entraîne les variantes dans l’ordre "
                "prévu avec le profil `compact`. Le nombre de modèles, la durée maximale et le "
                "plafond commun à la session sont réglables avant le lancement. Déconnectez le GPU "
                "après avoir récupéré les sauvegardes."
            )
    return notes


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
    check_panels(proof, manifest)
    precision = {r["report"]: r for r in read(proof / "precision_by_schedule.csv") if r["table"] == "all"}
    complete = precision["output/report"]
    reduced = precision["output/budget/report"]
    saved = {(r["profile"], r["model"]): r for r in read(proof / "verified_models.csv")}
    training = read(out / "budget/training.csv")
    plans = [r for r in training if r["profile"] == "budget"]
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
    for name in ("comparison.csv", "jobs.csv"):
        if filehash(out / "report" / name) != manifest["report_sha256"][name]:
            raise ValueError(f"Different primary report for {name}")
    primary_rows = read(out / "report/comparison.csv")
    primary = summarize_metrics(primary_rows)
    jobs = read(out / "report/jobs.csv")
    standard = scope(primary, jobs)
    write_csv(proof / "standard_scope.csv", standard)
    extended_coverage = read(out / "extended/coverage.csv") if "extended_results.csv" in files else []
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
        *standard_findings(
            primary_rows,
            jobs,
            standard,
            {
                table: read(proof / "panels" / name)
                for table, name in (("9", "table9_estimates.csv"), ("19", "support_prediction_pairs.csv"))
                if name in files
            },
        ),
        *training_guide(training, saved),
        *scope_note(standard, jobs, len(primary)),
        *interval_note(standard, out / "report"),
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
        *extension_guide(read(panel / "panel_coverage.csv"), extended_coverage),
        "",
        "Chaque entraînement adapté conserve les dimensions du réseau, les familles de simulations et les tailles maximales de tableaux. "
        "Il utilise 5 % des mises à jour avec une cible de 16 000 cellules par lot au lieu de 350 000. "
        "Le coût d’une mise à jour dépend des dimensions et du modèle.",
        *adapted_training(training, saved),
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
    if "main_intervals.csv" in files:
        guide.extend(main_report(read(proof / "panels/main_intervals.csv"), case_table, primary_rows))
    if "checkpoint_pairs.csv" in files and "full_main_contrasts.csv" in files:
        guide.extend(
            final_change(
                read(proof / "panels/checkpoint_pairs.csv"),
                read(proof / "panels/full_main_contrasts.csv"),
                case_table,
            )
        )
    if "main_designs.csv" in files:
        guide.extend(design_progress(read(proof / "panels/main_designs.csv"), case_table))
    if "design_D_sensitivity.csv" in files:
        if "design_D_by_weight.csv" not in files:
            raise ValueError("Missing design D weight audit")
        guide.extend(
            response_networks(
                read(proof / "panels/design_D_sensitivity.csv"),
                read(proof / "panels/design_D_by_weight.csv"),
            )
        )
    if "design_D_paired.csv" in files:
        guide.extend(
            response_change(
                read(proof / "panels/design_D_paired.csv"),
                read(proof / "panels/design_D_by_weight.csv"),
            )
        )
    guide.extend(low_report(primary_rows))
    if "standard_pairs.csv" in files:
        guide.extend(standard_comparisons(read(proof / "panels/standard_pairs.csv"), primary_rows))
    if "importance_pairs.csv" in files:
        guide.extend(
            importance_comparisons(read(proof / "panels/importance_pairs.csv"), primary_rows, comp)
        )
    if "permutation_ensemble.csv" in files:
        guide.extend(permutation_comparisons(read(proof / "panels/permutation_ensemble.csv")))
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
                "et désactive le régime d’effets faibles ainsi que l’omission de certains effets principaux. "
                "On soustrait son AUPRC à celle du modèle standard adapté "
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
    extended = {}
    sizes = [(720, "budget/report", comp)]
    if "extended_results.csv" in files:
        all_comparisons = read(out / "extended/comparison.csv")
        sizes.append((7200, "extended", all_comparisons))
        extended = {
            (r["table"], r["row"], r["metric"]): r
            for r in all_comparisons
            if r["statistic"] == "estimate" and r["kind"] == "performance"
        }
    for _, folder, _ in sizes:
        (proof_entry,) = [e for e in manifest["secondary"] if e["report"] == "output/" + folder]
        if filehash(out / folder / "comparison.csv") != proof_entry["report_sha256"]["comparison.csv"]:
            raise ValueError(f"Different comparison in {folder}")
    guide.extend(large_comparison(sizes))
    if "extended_results.csv" in files:
        guide.extend(seed_table(all_comparisons))
    checkpoints = (
        read(proof / "panels/checkpoint_estimates.csv") if "checkpoint_estimates.csv" in files else []
    )
    guide.extend(recovery_progress(checkpoints, values))
    if "standard_support.csv" in files:
        guide.extend(recovery_final(read(proof / "panels/standard_support.csv"), primary_rows))
        if "design_D_recovery.csv" in files:
            guide.extend(recovery_draws(read(proof / "panels/design_D_recovery.csv")))
    guide.extend(interaction_table(values, extended, out, manifest))
    guide.extend(comparison_compact(out, manifest))
    guide.extend(figure3_guide(out, manifest))
    guide.extend(interaction_progress(checkpoints))
    if "standard_sweep.csv" in files:
        guide.extend(final_sweep(read(proof / "panels/standard_sweep.csv"), primary_rows))
    guide.extend(knockoff_table(values, extended, out, manifest))
    guide.extend(calibration_table(out, manifest))
    if "extended_results.csv" in files:
        guide.extend(real_data(read(proof / "panels/extended_results.csv"), values))
    if "response_pairs.csv" in files:
        guide.extend(response_overview(read(proof / "panels/response_pairs.csv"), primary_rows))
    if "openml_changes.csv" in files:
        guide.extend(openml_change(read(proof / "panels/openml_changes.csv")))
    if "table9_estimates.csv" in files:
        if "table9_settings.csv" not in files or "tab_prediction_pairs.csv" not in files:
            raise ValueError("Missing Table 9 settings or matched pairs")
        prediction_rows = read(proof / "panels/table9_estimates.csv")
        guide.extend(
            table9_panel(
                prediction_rows,
                read(proof / "panels/tab_prediction_pairs.csv"),
            )
        )
        guide.extend(table9_designs(prediction_rows, read(proof / "panels/table9_settings.csv")))
        guide.extend(
            prediction_without_tabpfn(
                all_comparisons if "extended_results.csv" in files else [], primary_rows, prediction_rows
            )
        )
    elif "tab_prediction_pairs.csv" in files:
        guide.extend(prediction_panel(read(proof / "panels/tab_prediction_pairs.csv")))
    if "prediction_training.csv" in files:
        guide.extend(prediction_training(read(proof / "panels/prediction_training.csv")))
    if "support_prediction_pairs.csv" in files:
        matched_predictions = read(proof / "panels/support_prediction_pairs.csv")
        guide.extend(support_guide(matched_predictions))
        if "support_prediction_training.csv" in files:
            guide.extend(
                support_training(
                    matched_predictions, read(proof / "panels/support_prediction_training.csv")
                )
            )
    if "gp_schedules.csv" in files:
        guide.extend(
            [
                "",
                "### Processus gaussiens",
                "",
                "Le tableau 7 compare les probabilités d’inclusion à une référence calculée par énumération. "
                "L’erreur absolue moyenne doit être faible et l’accord sur l’ensemble des variables doit être élevé.",
                "",
                "| Modèle adapté sur 500 cas | Étapes dans l’article | Erreur moyenne | Article | Accord | Article |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for name, title, paper_step in [
            ("gp-25k", "Standard · 1 250 étapes", 25000),
            ("gp-100k", "Standard · 5 000 étapes", 100000),
            ("gp-large", "Grand · 4 000 étapes", 80000),
        ]:
            a, b = (values["7", name, m] for m in ("mae", "agreement"))
            if a["measured"] and b["measured"]:
                guide.append(
                    f"| {title} | {num(paper_step)} | {num(a['measured'], 4)} | {num(a['published'], 3)} | "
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
            for spec in manifest["secondary"]:
                if spec["report"] != "output/gp-compact":
                    continue
                path = out / "gp-compact/comparison.csv"
                if filehash(path) != spec["report_sha256"]["comparison.csv"]:
                    raise ValueError("Unverified GP comparison table")
                guide.extend(gp_table(expanded, read(path)))
                guide.extend(gp_progress(expanded, read(proof / "panels/gp_schedule_pairs.csv")))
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
            *training_notebooks(out, int(paper["step"])),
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
