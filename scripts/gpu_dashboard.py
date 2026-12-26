"""Offline, French-language GPU performance report. Uses only verified measurements."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path

from scripts import a100_report, gpu_history
from scripts.a100_recovery import device, filenames, read
from scripts.a100_report import name, num, percent, pool
from scripts.budget_dashboard import STYLE
from scripts.gpu_forecast import forecast

EXTRA = """
h1 {max-width:900px} header p{margin:7px 0 15px}
.compare{display:grid;grid-template-columns:minmax(200px,1.2fr) minmax(180px,2fr) 110px;
  padding:10px 0;gap:16px;align-items:center;border-bottom:1px solid var(--rule)}
.compare:last-child{border:0} .compare small{display:block;color:var(--muted)}
.compare strong{font-size:14px}.metric{text-align:right;font-variant-numeric:tabular-nums}
.rail{display:block;position:relative;height:23px;border-radius:3px;background:var(--fog)}
.fill{height:100%;border-radius:3px;background:#768e99}
.pick .fill{background:#04786c}.bad .fill{background:#bf805c}
.ref{height:31px;top:-4px;width:2px;background:#143948;position:absolute}
#remaining{font-size:19px;display:block;margin:10px 0}
.view label{display:flex;gap:8px;align-items:center;cursor:pointer}
.view{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
[hidden]{display:none!important}
#cost{font-weight:600} input[type=range]{width:210px;max-width:100%;accent-color:#04786c}
@media(max-width:690px){.compare{grid-template-columns:1fr 92px;gap:4px}
.compare .rail{grid-row:2;grid-column:1 / span 2;margin:6px 0}.metric{grid-row:1;grid-column:2}}
@media print{.view label,.controls{display:none}.box{display:block}}
"""

JS = """
const byId = id => document.getElementById(id);
const toggle = byId("valid");
function filterRows(){
  for(const el of document.querySelectorAll(".compare.bad")) el.hidden = toggle.checked;
}
toggle.addEventListener("change", filterRows);
const scenario=byId("scenario");
if(scenario){
 const fmt=new Intl.NumberFormat("fr-FR",{maximumFractionDigits:2,minimumFractionDigits:2});
 function revise(){
   const factor=1+byId("margin").valueAsNumber/100;
   const rate=byId("price").valueAsNumber;
   const overhead=byId("idle").valueAsNumber;
   byId("safety").textContent=byId("margin").value+" %";
   const h=Number(scenario.dataset.hours)*factor;
   const allocation=h+Math.ceil(h)*overhead/60;
   byId("remaining").textContent= !Number.isFinite(rate)||!Number.isFinite(overhead)||rate<=0||overhead<0?
      "Vérifier le tarif et la durée des transferts." :
      fmt.format(allocation)+" h estimées · "+fmt.format(allocation*rate)+" unités";
 }
 for(const k of ["margin","price","idle"])byId(k).addEventListener("input",revise);
 revise();
}
"""


def card(label, value, detail):
    return f'<div class="card">{label}<b>{value}</b><span>{detail}</span></div>'


def comparison(rows, choice, gpu):
    completed = [r for r in rows if r["status"] == "checked"]
    reference = next(r["rate"] for r in completed if r["option"] == "auto")
    scale = 1.04 * max(r["rate"] for r in completed)
    line = 100 * reference / scale
    parts = []
    for r in sorted(completed, key=lambda r: -r["rate"]):
        label = escape(name(r["option"], gpu))
        chosen = r["option"] == choice
        style = "pick" if chosen else "bad" if not r["eligible"] else ""
        note = (
            "Candidat retenu pour la validation"
            if chosen
            else "Seuils numériques respectés"
            if r["eligible"]
            else "Hors tolérance numérique"
        )
        parts.append(f"""<div class="compare {style}"><div><strong>{label}</strong><small>{note}</small></div>
        <div class="rail" aria-hidden="true"><div class="fill" style="width:{100 * r["rate"] / scale:.3f}%"></div><i class="ref" style="left:{line:.3f}%"></i></div>
        <div class="metric"><strong>{num(r["rate"])} / h</strong><small>× {num(r["speedup"], 3)}</small></div></div>""")
    return "".join(parts)


def render(audit, saved, projection, price, parity=None, production=()):
    gpu = device(audit["gpu"])
    probe, final = filenames(gpu)
    flow = audit.get("flow")
    stage = saved["last"]["step"]
    candidate = audit["candidate"]
    rows = audit["rows"]
    base = next(r for r in rows if r["option"] == "auto")
    intro = (
        "Les deux passages GPU sont contrôlés. La validation avec génération des données reste à terminer."
    )
    if flow:
        selection = flow["selected"]
        who = escape(name(selection["variant"], gpu))
        intro = f"{who} avec {selection['workers']} processus et {selection['prefetch']} lots anticipés par processus."
        if selection["speedup"] > 1:
            intro += (
                " Le débit augmente de "
                + percent(selection["speedup"] - 1)
                + " en validation avec chargement des données."
            )
        else:
            intro += " Le réglage de référence reste le meilleur choix selon les critères fixés avant les essais."
    parts = [
        f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SelectPFN · Mesures sur {gpu}</title><style>{STYLE}{EXTRA}</style></head>
    <body><header><div><div class="eyebrow">SelectPFN · Modèle principal · 350 000 cellules par mise à jour</div>
    <h1>Entraînement sur {escape(audit["gpu"]["name"])}</h1><p>{intro}</p>
    <nav><a href="#mesures">Mesures</a><a href="#protocole">Protocole</a><a href="README.md">Rapport détaillé</a><a href="../../BILAN.md">Bilan du projet</a></nav></div></header>
    <main><div class="grid">"""
    ]
    parts.append(
        card(
            "Étapes de production vérifiées",
            f"{num(stage)} / 80 000",
            f"{num(saved['last']['tasks'])} tâches simulées",
        )
    )
    parts.append(
        card(
            "Référence sur lots préparés",
            f"{num(base['rate'])} / h",
            "36 lots, deux passages en ordre inverse",
        )
    )
    if flow:
        stats = pool(flow["trials"], selection)
        parts.append(
            card(
                "Validation avec chargement",
                f"{num(stats['steps_h'])} / h",
                f"{num(stats['s_step'], 3)} s par étape en phase 2",
            )
        )
    else:
        parts.append(
            card("Débit avec chargement", "En attente", "Les essais utilisent des copies temporaires")
        )
    parts.append("</div>")
    if projection and stage < 80000:
        assert projection["step"] == stage and projection["rate"] == price
        p2 = "validation sur 48 et 64 étapes" if projection["from_flow"] else "production enregistrée"
        p3 = (
            "extrapolation d’après les lots préparés"
            if projection["third_extrapolated"]
            else "production enregistrée"
        )
        parts.append(f"""<section id="scenario" data-hours="{projection["training_hours"]}"><h2>Temps restant pour ce modèle</h2>
        <p>Les {num(projection["remaining"])} mises à jour restantes représentent environ <b>{num(projection["training_hours"], 2)} h</b> de calcul avant les transferts.
        Le calcul utilise {num(projection["phase2_s"], 3)} s par étape en phase 2 ({p2}) et {num(projection["phase3_s"], 3)} s en phase 3 ({p3}).</p>
        <div class="box controls"><h3>Estimer le coût avec une marge</h3><div class="fields">
        <label>Tarif en unités/h<br><input id="price" type="number" min="0.01" step="0.01" value="{price:g}"></label>
        <label>Minutes de transfert par heure entamée<br><input id="idle" type="number" min="0" value="2"></label>
        <label>Marge sur le temps de calcul · <span id="safety">15 %</span><br><input id="margin" type="range" min="0" max="50" step="1" value="15"></label></div>
        <output id="remaining" aria-live="polite">{num(projection["buffered_hours"], 2)} h estimées · {num(projection["buffered_units"], 2)} unités</output>
        <p class="note">Simulation locale. Elle exclut la file d’attente, les autres modèles et les évaluations. Elle ne pilote aucune session Colab.</p></div></section>""")
    parts.append("""<section id="mesures"><h2>Débit mesuré sur les mêmes lots</h2>
    <div class="view"><p class="note">Le trait indique le débit de référence. Les barres montrent des étapes par heure.</p>
    <label><input type="checkbox" id="valid"> Masquer les variantes hors tolérance numérique</label></div>
    <div class="box">""")
    parts.append(comparison(rows, candidate, gpu))
    parts.append("</div>")
    for r in rows:
        if r["status"] != "checked":
            label = escape(name(r["option"], gpu))
            parts.append(f'<p class="note">{label} · essai incomplet, exclu du classement.</p>')
    if flow:
        parts.append(
            '<h2>Effet du chargement des données</h2><div class="scroll"><table><thead><tr><th>Variante</th><th>Processus</th><th>Anticipation</th><th>Étapes/h</th><th>Attente</th><th>Écart des poids</th><th>Validation</th></tr></thead><tbody>'
        )
        keys = ("variant", "workers", "prefetch")
        for key in dict.fromkeys(tuple(t[k] for k in keys) for t in flow["trials"]):
            config = dict(zip(keys, key, strict=True))
            s = pool(flow["trials"], config)
            selected = all(selection[k] == config[k] for k in keys)
            label = "Retenu" if selected else "Conforme" if s["passed"] and s["n"] == 2 else "Écarté"
            cls = ' class="ok"' if selected else ""
            parts.append(f"""<tr{cls}><td>{escape(name(key[0], gpu))}</td><td>{key[1]}</td><td>{key[2]}</td><td>{num(s["steps_h"])}</td>
            <td>{percent(s["wait"])}</td><td>{percent(s["delta"], 3)}</td><td>{label}</td></tr>""")
        parts.append(
            '</tbody></table></div><p class="note">Deux fenêtres qui se recouvrent, de 48 et 64 étapes après amorçage. L’écart des poids est rapporté au déplacement de la référence. Un gain de 2,5 % au total et une amélioration dans chaque fenêtre sont nécessaires.</p>'
        )
    if production:
        parts.append(gpu_history.section(production))
    if parity:
        note = escape(a100_report.input_note(parity, audit))
        parts.append(f"""</section><section id="donnees"><h2>Données régénérées sur deux machines</h2>
        <p>{note}</p>
        <p class="hint">Les variantes sur le GPU utilisent toutes les mêmes lots.
        <a href="input-parity.json">Écarts par lot et par composante</a></p>""")
    parts.append(f"""</section><section id="protocole"><h2>Ce que mesure la comparaison</h2>
    <p>Chaque variante repart de la sauvegarde de l’étape 48 067 avec le même état d’AdamW. Les lots couvrent les deux phases restantes. Douze contrôles numériques incluent quatre tables de grande dimension. Les essais sont écartés de la trajectoire principale.</p>
    <p class="hint">Le débit des lots préparés exclut la création des tâches. Le changement de GPU, de précision et de phase empêche d’attribuer à l’abonnement seul les différences entre les sessions.</p></section>
    <footer><a href="measures.csv">Mesures CSV</a> · <a href="{probe}">Données brutes</a> · <a href="audit.json">Contrôles</a>""")
    if flow:
        parts.append(f' · <a href="{final}">Validation</a>')
    if projection:
        parts.append(' · <a href="forecast.json">Calcul des durées</a>')
    parts.append(f"</footer></main><script>{JS}</script></body></html>")
    return "".join(parts)


def build(output, price):
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Use the observed GPU price")
    root = output / "verification"
    dest = root / "a100"
    a100_report.report(output)
    checked = read(dest / "audit.json")
    saved = read(max(root.glob("colab-main-0-paper-*.json"), key=lambda p: int(p.stem.split("-")[-1])))
    projection = forecast(root, price) if "flow" in checked else None
    if projection:
        (dest / "forecast.json").write_text(json.dumps(projection, indent=2, allow_nan=False) + "\n")
    parity = dest / "input-parity.json"
    production = gpu_history.save(root, saved["last"]["step"], device(checked["gpu"]), price)
    text = render(checked, saved, projection, price, read(parity) if parity.is_file() else None, production)
    (dest / "index.html").write_text(text)
    print("GPU report", checked["gpu"]["name"], saved["last"]["step"], projection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--output", type=Path, default=Path("output"))
    options = parser.parse_args()
    build(options.output, options.rate)
