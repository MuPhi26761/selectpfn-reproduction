"""Bound the displayed Holm results when some comparisons are unobserved.

The primary ledger requires every method for an adjusted p-value. Here we
only ask whether the *printed digits or inequality* could change. Keep the
bounds and their conclusions separate from all experimental result counts.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from scripts.rounding_audit import bounds
from scripts.standard_pairs import FILE, MODEL, STUDIES, methods
from selectpfn.aggregate import PAIRS, N
from selectpfn.report import write_csv

ROOT = Path("output/verification")
REF = Path("reference/targets.csv")


def envelopes(log_values, family_size):
    """Universal bounds on log10(adjusted p) for the observed tests.

    With k known raw p-values (ordered increasingly), the smallest possible
    multiplier for the i-th known value is k-i+1 and the largest is m-i+1.
    In between, unknown values cannot raise the running maximum above the
    upper envelope: each is at most the next known value, with multiplier
    no larger than m minus the number of earlier known tests. Both extremes
    are attained by inserting all unknowns at 0 and at 1 respectively.
    """
    k = len(log_values)
    if type(family_size) is not int or not 1 <= k <= family_size:
        raise ValueError("Check number of known and planned tests")
    if any(not math.isfinite(p) or p > 0 for p in log_values.values()):
        raise ValueError("Expected finite nonpositive base-ten log probabilities")
    low = high = -math.inf
    result = {}
    for i, label in enumerate(sorted(log_values, key=log_values.get)):
        p = log_values[label]
        low = min(0.0, max(low, p + math.log10(k - i)))
        high = min(0.0, max(high, p + math.log10(family_size - i)))
        result[label] = low, high
    return result


def display_status(interval, printed):
    """Leave boundaries unresolved rather than assuming a rounding tie rule."""
    low, high = interval
    if not (math.isfinite(low) and low <= high <= 0):
        raise ValueError("Invalid log probability interval")
    a, b = bounds(printed)
    left = float(a.log10()) if a > 0 else -math.inf
    right = float(b.log10())
    # Avoid display claims close to a floating-point boundary.
    gap = 1e-8
    if low > left + gap and high < right - gap:
        return "forced_match"
    if high < left - gap or low > right + gap:
        return "forced_difference"
    return "undetermined"


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def study_rows(study, measured, targets):
    t = STUDIES[study]
    family = {f"{a}-vs-{b}" for a, b in PAIRS[t]}
    reference = {
        r["row"]: r["published"]
        for r in targets
        if int(r["table"]) == t and r["metric"] == "holm" and r["statistic"] == "estimate"
    }
    if set(reference) != family or len(family) != len(PAIRS[t]):
        raise ValueError("Published and registered Holm families differ")
    if len(measured) != len(methods(study)) or {r["reference"] for r in measured} != set(methods(study)):
        raise ValueError("Missing or repeated full-grid comparison")
    logs = {}
    for r in measured:
        p = float(r["log10_p"])
        if (
            int(r["table"]) != t
            or r["study"] != study
            or int(r["step"]) != 80000
            or int(r["cases"]) != N[study]
            or sum(int(r[k]) for k in ("wins", "ties", "losses")) != N[study]
            or not math.isfinite(p)
            or p > 0
            or not math.isclose(10**p, float(r["wilcoxon_p"]), rel_tol=2e-10, abs_tol=1e-305)
        ):
            raise ValueError("Expected full paired tests from the final model")
        logs[f"{MODEL}-vs-{r['reference']}"] = p
    limits = envelopes(logs, len(family))
    for key in sorted(k for k in family if k.startswith(MODEL + "-vs-")):
        printed = reference[key]
        lo, hi = limits.get(key, ("", ""))
        yield dict(
            table=t,
            row=key,
            family=len(family),
            known_p=len(logs),
            published_holm=printed,
            log10_raw=logs.get(key, ""),
            log10_holm_lower=lo,
            log10_holm_upper=hi,
            display=display_status(limits[key], printed) if key in limits else "raw_missing",
        )


def report(rows):
    labels = {
        "forced_match": "Même affichage",
        "forced_difference": "Affichage différent",
        "undetermined": "Indéterminé",
        "raw_missing": "Test incomplet",
    }
    counts = {k: sum(row["display"] == k for row in rows) for k in labels}
    lines = [
        "# Que peut-on établir sur les corrections de Holm ?",
        "",
        "Les tableaux 15 et 20 appliquent la correction de Holm à 27 et 8 comparaisons. "
        "Pour le standard à 80 000 étapes, nous disposons de douze tests complets sur "
        "[7 200 jeux](../main-80000/standard_pairs.csv) et de trois tests complets sur "
        "[2 400 jeux](../low-80000/standard_pairs.csv). Les autres tests restent libres "
        "de prendre n’importe quelle valeur entre 0 et 1.",
        "",
        f"Les bornes imposent **{counts['forced_match']} affichages identiques** et "
        f"**{counts['forced_difference']} différents** de ceux de l’article. "
        f"Pour {counts['raw_missing']} comparaisons, le test brut est incomplet. "
        "Les familles restent ouvertes. Ces déductions ne comptent pas dans le nombre "
        "de résultats expérimentaux entièrement reproduits.",
        "",
        "Les bornes sont exprimées en logarithmes décimaux. Une borne supérieure de −310 "
        "signifie que la probabilité ajustée ne peut pas dépasser 10⁻³¹⁰. "
        "L’arrondi montré ici intervient après la comparaison aux seuils publiés.",
        "",
        "| Tableau | Comparaison du standard avec | Article | Borne basse | Borne haute | Conclusion |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        low, high = [
            "—" if r[k] == "" else f"{r[k]:.2f}".replace(".", ",")
            for k in ("log10_holm_lower", "log10_holm_upper")
        ]
        lines.append(
            f"| {r['table']} | {r['row'].split('-vs-')[-1]} | `{r['published_holm']}` | "
            f"{low} | {high} | {labels[r['display']]} |"
        )
    return "\n".join(
        lines
        + [
            "",
            "## Calcul des bornes",
            "",
            "Pour une famille de taille *m*, on trie les *k* probabilités brutes connues dans l’ordre croissant. "
            "Pour la valeur de rang *i*, en commençant à 1, le multiplicateur est compris entre "
            "*k − i + 1* et *m − i + 1*. On prend le maximum cumulé de chaque série de produits, plafonné à 1. "
            "Un test inconnu placé avant une valeur connue ne peut excéder le produit de cette prochaine "
            "valeur par son multiplicateur maximal. Les deux extrêmes correspondent à toutes les valeurs "
            "inconnues fixées à 0 ou à 1.",
            "",
            "La [table numérique](bounds.csv) conserve les logarithmes avant arrondi, y compris pour les "
            "très petites probabilités que le calcul en double précision écrit comme zéro. "
            "La commande `python -m scripts.standard_bounds` refait cette vérification sans entraînement.",
            "",
        ]
    )


def main():
    targets = read(REF)
    rows = []
    for study in STUDIES:
        measured = read(ROOT / f"{study}-80000" / FILE)
        rows.extend(study_rows(study, measured, targets))
    out = ROOT / "holm-80000"
    out.mkdir(exist_ok=True)
    write_csv(out / "bounds.csv", rows)
    (out / "README.md").write_text(report(rows))


if __name__ == "__main__":
    main()
