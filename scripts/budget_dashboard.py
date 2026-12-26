"""Build the offline index for one verified, resource-limited analysis."""

from __future__ import annotations

import csv
from html import escape

from scripts.budget_pages import BASE, PANEL, SEED_TITLES, read, section_rows, seed_rows, table
from scripts.package import checksum

STYLE = """
:root {--ink:#102d38;--muted:#486169;--teal:#04786c;--fog:#edf4f2;--rust:#a04a21;--rule:#d9e5e4}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f7faf8;font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main,header>div{max-width:1120px;padding:0 32px;margin:auto}header{background:#102f3a;color:#fff;padding:38px 0 35px}
h1,h2{font-family:Georgia,serif;font-weight:500;letter-spacing:-.025em;line-height:1.17}h1{font-size:clamp(33px,5vw,51px);margin:12px 0 12px}h2{font-size:30px;margin:30px 0 10px}
h3{font-size:16px;margin:0 0 6px}header p{font-size:17px;color:#d9eae8;max-width:790px}
.eyebrow{font-size:11px;letter-spacing:.15em;font-weight:750;text-transform:uppercase;color:#9adecb}
a{color:#006d62;font-weight:570;text-decoration-thickness:1px;text-underline-offset:3px}
nav{display:flex;flex-wrap:wrap;gap:9px;margin:19px 0 0}nav a{color:white;text-decoration:none;font-size:14px;border:1px solid #6c888c;border-radius:5px;padding:7px 13px}
nav a:first-child{background:#bcf0dd;color:#123034;border-color:transparent}nav a:hover,nav a:focus{background:#fff;color:#102d38}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:22px}
.card,.box,.scroll{background:white;border:1px solid var(--rule);border-radius:9px}
.card{padding:18px 21px}.card b{font-weight:600;font-size:27px;display:block;line-height:1.56;font-variant-numeric:tabular-nums}
.card span,.note{color:var(--muted);font-size:13px}.note{max-width:870px}
progress{width:100%;height:8px;border-radius:5px;border:0;background:var(--fog);accent-color:var(--teal)}progress::-webkit-progress-bar{background:var(--fog);border-radius:6px}progress::-webkit-progress-value{background:var(--teal);border-radius:6px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}
th,td{padding:11px 15px;border-bottom:1px solid var(--rule);font-variant-numeric:tabular-nums;text-align:right}
th:first-child,td:first-child,th.left,td.left{text-align:left}
th{background:#e5efed;color:#2d5252;font-weight:650}
tr:last-child td{border-bottom:none}tbody tr:hover{background:#f2f8f6}.ok{color:var(--teal);font-weight:650}.gap{color:var(--rust)}
label{display:block;font-size:13px;font-weight:600}input,select{font:inherit;padding:8px 9px;border:1px solid #aac1c2;border-radius:5px;background:white;color:var(--ink);max-width:100%;margin:5px 0}
input[type=number]{width:105px} .box{padding:17px 22px;margin:19px 0}.fields{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin:10px 0}
output{color:#006457;font-weight:650} .hint{border-left:3px solid var(--teal);padding:4px 15px;margin:15px 0;color:var(--muted);max-width:930px}
details{margin:20px 0}summary{cursor:pointer;font-weight:650}summary+div{margin-top:10px}footer{border-top:1px solid var(--rule);margin-top:28px;padding:18px 0 35px}
@media(max-width:740px){main,header>div{padding:0 15px}.grid{grid-template-columns:1fr;gap:9px}.card{padding:13px 16px}.card b{font-size:22px}.fields{gap:8px}th,td{padding:9px 12px}}
@media print{.scroll{overflow:visible}nav,.fields,.box{display:none}table{font-size:10px}th,td{padding:4px}tr,.card{break-inside:avoid}header{background:#fff;color:#102f3a;padding:10px 0}header p,.eyebrow{color:#29454b}}
"""

JS = """
const el = id => document.getElementById(id);
function minutesFor(units, rate, connected, reserve) {
  const values = [units,rate,connected,reserve];
  if(values.some(x=>!Number.isFinite(x)||x<0)||rate===0||reserve<1) return null;
  return Math.max(0,Math.floor(60*units/rate-connected-reserve));
}
function update(){
  const time=minutesFor(...['units','rate','used','reserve'].map(id=>el(id).valueAsNumber));
  el('plan').textContent=time===null?'Enter valid amounts and a positive rate.':time===0?'No training time remains in this example.':
       time.toLocaleString('en-US')+' whole minutes available for work after the reserve.';
  const target=Number(el('model').selectedOptions[0].dataset.target);
  const done=el('step').valueAsNumber;
  const pace=el('pace').valueAsNumber;
  const result=el('projection');
  el('step').max=target;
  result.textContent='';
  if(time===null||time===0)return;
  if(!Number.isInteger(done)||done<0||done>target){
    result.textContent='Enter a saved update between 0 and '+target+'.';
  }else if(done===target){
    result.textContent='Training is complete. Reserve time for evaluation.';
  }else if(!Number.isFinite(pace)||pace<=0){
    result.textContent='Enter seconds per update from the running Colab log to estimate progress.';
  }else{
    const count=Math.min(target-done,Math.floor(time*60/pace));
    const cost=(target-done)*pace*el('rate').valueAsNumber/3600;
    result.textContent='At this speed, about '+count.toLocaleString('en-US')+
        ' more updates would fit, reaching '+(done+count).toLocaleString('en-US')+
        ' of '+target.toLocaleString('en-US')+'. Finishing training from the saved update would use about '+
        cost.toFixed(2)+' units before overhead.';
  }
}
function filterRows(){
  const query=el('query').value.toLowerCase().trim();
  const state=el('state').value;
  let n=0;
  for(const row of document.querySelectorAll('#jobs tbody tr')){
    row.hidden=!(row.textContent.toLowerCase().includes(query)&&(!state||row.dataset.state===state));
    n+=!row.hidden;
  }
  el('shown').textContent=n+' jobs shown';
}
for(const id of ['units','rate','used','reserve','step','pace','model'])el(id).addEventListener('input',update);
for(const id of ['query','state'])el(id).addEventListener('input',filterRows);
update();filterRows();
"""


def online(label, done, target, detail):
    return (
        f'<div class="card"><h3>{label}</h3><b>{done:,} / {target:,}</b>'
        f'<progress value="{done}" max="{target}" aria-label="{label}"></progress>'
        f"<span>{detail}</span></div>"
    )


def html_table(headers, rows, ident="", left=()):
    def cells(row, tag):
        return "".join(
            "<" + tag + (' class="left"' if i in left else "") + ">" + escape(str(x)) + "</" + tag + ">"
            for i, x in enumerate(row)
        )

    body = []
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Invalid table width")
        attr = f' data-state="{escape(row[-1])}"' if ident else ""
        body.append(f"<tr{attr}>" + cells(row, "td") + "</tr>")
    attr = f' id="{ident}"' if ident else ""
    return (
        '<div class="scroll"><table'
        + attr
        + "><thead><tr>"
        + cells(headers, "th")
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def comparisons():
    wanted = [
        (1, "main-0", "auprc", "Main AUPRC"),
        (1, "large", "auprc", "Large AUPRC"),
        (1, "main-0", "fdp", "Main false discovery proportion"),
        (3, "main-0", "auprc", "Low-dimensional AUPRC"),
        (4, "C-800", "main-0_exact", "Exact support on C at n = 800"),
        (4, "D-800", "main-0_exact", "Exact support on D at n = 800"),
        (5, "ablation", "auprc", "Ablation AUPRC"),
        (7, "gp-25k", "agreement", "GP agreement after 1,250 updates"),
        (7, "gp-100k", "agreement", "GP agreement after 5,000 updates"),
        (7, "gp-large", "agreement", "Large GP agreement"),
        (8, "main-0", "ece", "Expected calibration error"),
        (9, "main-0", "bma_tab", "Prediction RMSE / TabPFN"),
        (10, "small-exact-knockoff", "fdr_10", "Knockoff FDR, small support at 10%"),
        (11, "mean", "auprc", "Three-seed AUPRC"),
        (12, "main-0", "auprc", "Real predictors AUPRC"),
        (13, "main-0", "tab_ratio", "Real-response RMSE / TabPFN"),
    ]
    rows = {
        (int(r["table"]), r["row"], r["metric"]): r
        for r in table("comparison.csv")
        if r["statistic"] == "estimate"
    }
    out = []
    for t, m, k, title in wanted:
        r = rows[t, m, k]
        if not r["measured"]:
            continue
        if r["status"] in ("match", "different"):
            raise ValueError("A reduced training result was counted as full")
        v = float(r["measured"])
        out.append(
            [
                title,
                t,
                f"{int(r['available']) // (3 if t == 11 else 1):,}",
                r["published"],
                f"{v:.4f}",
                f"{v - float(r['published']):+.4f}",
            ]
        )
    return out


def by_shape():
    """Contrast selection frequency and power so that an empty fit remains visible."""
    series = {}
    for item in table("panel_estimates.csv"):
        if item["study"] == "main" and item["group"].startswith("n="):
            key = item["method"], item["group"], item["cases"]
            series.setdefault(key, {})[item["metric"]] = float(item["estimate"])
    groups = {}
    for (model, shape, count), values in series.items():
        groups.setdefault(model, []).append(
            [
                shape,
                count,
                f"{values['auprc']:.3f}",
                f"{values['tpr']:.1%}",
                f"{values['fdp']:.1%}",
                f"{values['no_selection']:.1%}",
                f"{values['selected']:.2f}",
            ]
        )
    if not groups:
        return []
    parts = [
        "<h2>How table size affects selection</h2>",
        "<p>A low false discovery proportion can result from selecting very few predictors. "
        "An empty selection contributes zero to both the false discovery proportion and power. "
        "The complete benchmark covers six combinations of training rows (n) and predictors (p).</p>",
    ]
    for i, (model, rows) in enumerate(groups.items()):
        parts.extend(
            [
                ("<details open>" if not i else "<details>") + "<summary>" + escape(model) + "</summary>",
                html_table(
                    ["Table size", "Cases", "AUPRC", "Power", "Mean FDP", "None selected", "Mean selected"],
                    rows,
                ),
                "</details>",
            ]
        )
    parts.append(
        '<p class="note">This exploratory breakdown conditions on each fitted model. '
        'The <a href="report/panel_estimates.csv">estimates and intervals</a> include every observed combination.</p>'
    )
    return parts


def device_table(summary):
    splits = {
        (item["key"], item["split"])
        for values in summary["studies"].values()
        for item in values["rounding_checks"]
    }
    labels = {
        "main": ("Main", "AUPRC"),
        "low": ("Low-dimensional", "AUPRC"),
        "support": ("Support", "Exact recovery"),
        "known": ("Real predictors", "AUPRC"),
        "sweep": ("Interaction sweep", "AUPRC"),
        "response": ("Real responses", "RMSE"),
        "prediction": ("Main prediction", "RMSE"),
        "support_predict": ("Support prediction", "RMSE / noise"),
        "calibration": ("Calibration", "Calibration error"),
    }
    rows = []
    for study, a in summary["studies"].items():
        rows.append(
            [
                *labels[study],
                f"{a['matched']:,}",
                f"{a['local']:.4f}",
                f"{a['colab']:.4f}",
                f"{a['unchanged_selection'] / a['matched']:.1%}",
                f"{a['mean_probability_change']:.4f}",
            ]
        )
    return [
        "<h2>Independent Colab check</h2>",
        f"<p>The {escape(summary['hardware'])} trained main-0 from scratch for {summary['updates']:,} updates "
        f"on {summary['tasks']:,} simulated tasks in {summary['training_seconds'] / 60:.1f} training minutes. "
        f"Colab used {escape(summary['training_precision'].upper())} for training and "
        f"{escape(summary['inference_precision'].upper())} for evaluation. The Mac used BF16 on MLX. "
        "The runs share a training schedule and evaluation cases. Their model weights are kept separate.</p>",
        html_table(
            ["Study", "Outcome", "Pairs", "Mac", "Colab", "Same selection", "Mean |ΔPIP|"], rows, left=(1,)
        ),
        '<p class="note">The RMSE columns use geometric means. Same selection requires identical sets of '
        "predictors above 0.5. The last column averages absolute changes in inclusion probability across all "
        "case–predictor pairs. Calibration tasks match by ID and discrete metadata. "
        f"{summary['calibration_metadata']['snr_differences']} signal-to-noise values differ at floating-point precision. "
        f"Verified rounding differences occurred in {len(splits)} distinct splits in the other studies. "
        "Hardware, numerical precision and microbatch sizes vary together. "
        '<a href="report/panel_summary.json">Machine-readable comparison</a></p>',
    ]


def build():
    proof = BASE.parent / "verification"
    manifest = read(proof / "record_manifest.json")
    (group,) = [s for s in manifest["secondary"] if s["report"] == PANEL.as_posix()]
    for name, sha in group["report_sha256"].items():
        if checksum(PANEL / name) != sha:
            raise ValueError(f"Unverified budget file {name}")
    info = read(PANEL / "panel_summary.json")
    inventory = table("panel_coverage.csv")
    design = read(BASE / "design.json")
    runs = read(proof / "models-budget.json")["runs"]
    finished = sum(v["complete"] for v in runs.values())
    updates = sum(v["last"]["step"] for v in runs.values())
    m, c = info["model"], info["control"]
    head = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SelectPFN · Compute budget and results</title><style>{STYLE}</style></head><body><header><div>
<div class="eyebrow">SelectPFN &nbsp; / &nbsp; Independent study &nbsp; / &nbsp; arXiv 2610.21950v1</div>
<h1>Reproduction under a compute limit</h1>
<p>The adapted runs keep the original architectures, training seeds and range of dataset sizes. Smaller batches and fewer updates change how much each model learns.</p>
<nav><a href="../../SelectPFN_Budget.ipynb" download>Download Colab notebook</a>
<a href="../compare/index.html">Compare schedules</a><a href="report/index.html">Adapted tables</a><a href="../report/index.html">Original schedules</a><a href="../pdf/SelectPFN-independent.pdf">Research report</a></nav></div></header>
<main><div class="grid">{online("Training schedules", finished, 17, f"{updates:,} verified updates out of 52,000")}
{online("Neural evaluations", m["observed"], m["planned"], f"{m['complete']} of {m['jobs']} jobs complete")}
{online("Comparison records", c["observed"], c["planned"], f"{c['complete']} of {c['jobs']} jobs complete")}</div>"""
    parts = [head]
    if (proof / "budget_usage.json").is_file():
        account = read(proof / "budget_usage.json")
        stamp = escape(account["through"][:16].replace("T", " "))
        active = (
            "A runtime was still connected."
            if account["active_at_observation"]
            else "All recorded runtimes had ended."
        )
        message = (
            f"The resource panel reported no available units after a previous reading of "
            f"{account['last_positive_display']} units. That discontinuity is unexplained. "
            "Further paid work is on hold. Colab reported no active session."
            if account.get("unreconciled_display")
            else f"The displayed balance fell by {account['display_change']:.2f} units. "
            f"Using the larger figure leaves {account['remaining_before_reserve']:.2f} of the {account['cap']:g} authorized units, "
            f"including a reserve of {account['reserve']:g}. {active}"
        )
        if account.get("balance_adjustment") and not account.get("unreconciled_display"):
            message = (
                f"The display changed between disconnected sessions. Excluding the recorded balance "
                f"adjustment, the cumulative decrease was {account['display_change']:.2f} units. "
                f"The larger of the time estimate and the adjusted decrease leaves "
                f"{account['remaining_before_reserve']:.2f} units under the original limit of "
                f"{account['cap']:g}, including the reserve of {account['reserve']:g}. {active}"
            )
        parts.append(
            f'<p class="hint"><strong>Colab through {stamp} UTC</strong><br>'
            f"Recorded connection times imply {account['connected_time_units']:.2f} compute units. "
            f"{message} "
            '<a href="../verification/budget_usage.json">Recorded estimate</a></p>'
        )
    if "shared_numerics" in info:
        shared = info["shared_numerics"]
        total = sum(row["records"] for row in shared.values())
        parts.append(
            f"<p>The adapted tables also reuse {total:,} records from {len(shared)} unchanged numerical studies. "
            "These are the full toy problem, Gaussian moments, prior audit and public matrix checks. "
            "They are counted once in the original-scale inventory and excluded from the reduced job totals.</p>"
        )
    new = comparisons()
    if new:
        parts.extend(
            [
                "<h2>What changed in the estimates</h2>",
                '<p>Each change is the adapted estimate minus the published point estimate. The table links to the <a href="report/comparison.csv">full numerical comparison</a>. The two columns differ in training budget and sample size.</p>',
                html_table(["Outcome", "Table", "Cases", "Paper", "Adapted", "Change"], new),
                '<p class="note">For AUPRC and support recovery, larger is better. For error metrics, lower is better. Ratios compare predictive error to TabPFN, with one indicating equal error. The three-seed row counts observations across seeds.</p>',
            ]
        )
    if (PANEL / "adapted_coverage.csv").is_file():
        coverage = table("adapted_coverage.csv")
        totals = [
            sum(int(a["points_observed"]) for a in coverage if a["section"] == part)
            for part in ("table", "figure", "text")
        ]
        extra = next(a for a in coverage if a["section"] == "table" and a["number"] == "6")
        parts += [
            "<h2>Results available under the reduced budget</h2>",
            f"<p>The runs produced {totals[0]} of 848 table estimates, {totals[1]} of 190 figure points "
            f"and {totals[2]} of 156 additional claims. These are measurements. "
            "See the adapted tables for the difference from each published value.</p>",
            "<details><summary>Table and figure coverage</summary>",
            html_table(
                ["Location", "Study", "Estimates", "Uncertainty", "Counts"],
                section_rows(),
                "sections",
                left=(1,),
            ),
            '<p class="note">Each fraction shows obtained versus reported entries. Uncertainty includes '
            "individual interval bounds, standard errors and seed standard deviations. "
            f"In Table 6, {extra['thresholds_outside_grid']} detection thresholds fall outside the fitted grid, "
            f"leaving {extra['unavailable_bounds']} bounds without a finite comparison. "
            "Table 14 defines the training distribution. "
            '<a href="report/adapted_coverage.csv">Download coverage</a></p></details>',
        ]
    if "seed_selection" in info:
        se = info["seed_selection"]
        parts += [
            "<h2>How much the training seed changes the results</h2>",
            f"<p>The three runs selected identical sets on {se['agree']} of {se['datasets']} datasets. "
            f"All three sets were empty on {se['all_empty']} datasets. "
            f"At least one model exactly recovered the active variables on {se['any_exact']} datasets, "
            f"and all three did so on {se['all_exact']}.</p>",
            html_table(
                ["Outcome", "Cases", "Seed 0", "Seed 1", "Seed 2", "Mean", "Seed SD", "95% case interval"],
                seed_rows(),
                "seeds",
            ),
            '<p class="note">Cases count unique datasets across seeds. Seed SD describes variation among '
            "the three fits. The intervals resample whole datasets 2,000 times within each setting. "
            "The three fits stay together. Calibration pools the variables across datasets and has no "
            'case interval here. <a href="report/training_seeds.csv">Seed comparison</a></p>',
        ]
        for a in table("training_seeds.csv"):
            if a.get("upper_95_any_fit"):
                parts.append(
                    f'<p class="hint"><strong>{escape(SEED_TITLES[a["metric"]])}</strong><br>'
                    f"All {int(a['datasets'])} datasets had zero successes, so every bootstrap sample also gives zero. "
                    "The one-sided 95% upper bound for success by any of the three fits on a new dataset from "
                    f"the same mix of settings is {float(a['upper_95_any_fit']):.2%}.</p>"
                )
    if info["contrasts"]:
        rows = []
        for a in table("paired_effects.csv"):
            if (
                a["metric"] == "auprc"
                and a["group"] == "all"
                and a["study"] == "main"
                and a["method"] in ("main-0", "large")
                and a["lo"]
            ):
                rows.append(
                    [
                        a["method"],
                        a["reference"],
                        a["pairs"],
                        *(f"{float(a[k]):+.4f}" for k in ("estimate", "lo", "hi")),
                    ]
                )
        if rows:
            parts += [
                "<h2>Paired differences on the main benchmark</h2><p>Methods share the same cases. The estimate subtracts the reference AUPRC from the model AUPRC. Positive values favor the model.</p>",
                html_table(
                    ["Model", "Reference", "Pairs", "Estimate", "Lower 95%", "Upper 95%"], rows, left=(1,)
                ),
                '<p class="note">The descriptive intervals use 2,000 resamples of whole pairs. They condition on trained weights. <a href="report/paired_effects.csv">All paired results</a> · <a href="report/panel_estimates.csv">Estimates by study</a></p>',
            ]
    if info["estimates"]:
        from scripts import checkpoint_dashboard

        parts.append(checkpoint_dashboard.build(manifest))
        if any(s["report"] == "output/extended" for s in manifest["secondary"]):
            rows = table("panel_coverage.csv")
            extended = read(BASE.parent / "verification/record_manifest.json")
            if "extended_results.csv" in extended["panels"]["files"]:
                with (proof / "panels/extended_results.csv").open() as file:
                    n = len({(r["study"], r["method"]) for r in csv.DictReader(file)})
                target = sum(r["role"] == "model" and int(r["paper"]) > int(r["target"]) for r in rows)
                parts.append(
                    f'<h3>Using all replicates from the paper</h3><p>{n} of {target} evaluations with reduced test counts have also run at the original sample size, with weights held fixed. The sign check already uses all 20 cases. <a href="../extended/index.html">Expanded tables and figures</a> · <a href="../verification/panels/extended_results.csv">Changes by sample size</a></p>'
                )
        parts.extend(by_shape())
    if "colab" in info:
        parts.extend(device_table(info["colab"]))
    parts.append("<h2>How training was adapted</h2>")
    settings = []
    for p, title, cap in (
        ("paper", "Original", "350,000"),
        ("budget", "Adapted", "16,000"),
        ("short", "Earlier pilot", "4,096"),
    ):
        a = design["profiles"][p]
        settings.append([title, cap, f"{a['updates']:,}", f"{a['tasks']:,}", f"{a['cells']:,}"])
    parts.append(
        html_table(
            ["Training plan", "Cells per update¹", "Updates", "Simulated tasks", "Total input cells"],
            settings,
        )
    )
    parts.append("""<p class="note">¹ The target can be exceeded by one large table. Counts use the scheduled task shapes, including paired knockoff columns. The number of cells cannot be converted directly to Colab units.</p>
<p class="hint">The balanced panel uses the first fixed replicates from every setting, including both knockoff constructions. Predictions still use 64 subset draws. The adapted estimates stay outside the original study’s numerical match counts.</p>
<details><summary>Verified training checkpoints</summary>""")
    with (BASE / "training.csv").open() as f:
        rows = []
        choices = []
        for d in csv.DictReader(f):
            if d["profile"] != "budget":
                continue
            model = d["model"]
            choices.append(f'<option data-target="{int(d["updates"])}">{escape(model)}</option>')
            entry = runs.get(model, {})
            a = entry.get("last", {})
            # Finished archives keep the milestone weights without a redundant optimizer state.
            saved = max(entry.get("states", {}).values(), key=lambda s: s["step"], default={})
            if a and saved.get("step") != a["step"]:
                raise ValueError(f"Stale training record for {model}")
            history = saved.get("history", [])
            devices = dict.fromkeys(h["device"].upper() for h in history)
            rows.append(
                [
                    model,
                    d["seed"],
                    d["width"],
                    d["layers"],
                    f"{a.get('step', 0):,}",
                    f"{int(d['updates']):,}",
                    f"{a.get('tasks', 0):,}",
                    " / ".join(devices) or "—",
                    f"{a['seconds'] / 60:,.1f}" if a else "—",
                ]
            )
    parts.extend(
        [
            html_table(
                [
                    "Run",
                    "Seed",
                    "Width",
                    "Layers",
                    "Saved updates",
                    "Planned",
                    "Tasks",
                    "Backend",
                    "Train min",
                ],
                rows,
            ),
            '<p class="note">Minutes come from the saved training logs, including work before a resume. Jobs can overlap. CPU and MLX timings describe the local Mac and cannot predict Colab charges.</p>',
            "</details><h2>Coverage by experiment</h2><p>Each row counts one method on one study. A case shared across methods contributes once to each method. GP labels refer to the original table. The adapted schedule uses 1,250 and 5,000 steps.</p>",
            """<div class="fields"><label>Find a study or method<br><input id="query" type="search" placeholder="e.g. support"></label><label>Progress<br><select id="state"><option value="">All</option><option>Complete</option><option>Partial</option><option>Pending</option></select></label><span class="note" aria-live="polite" id="shown"></span></div>""",
        ]
    )
    cases = []
    for row in inventory:
        n, t = int(row["observed"]), int(row["target"])
        cases.append(
            [
                row["study"],
                row["method"],
                row["role"],
                row["ensemble"] or "—",
                f"{n:,}",
                f"{t:,}",
                f"{int(row['paper']):,}",
                "Complete" if n == t else "Partial" if n else "Pending",
            ]
        )
    parts.append(
        html_table(
            ["Study", "Method", "Role", "Ensemble", "Observed", "Adapted", "Paper", "Status"],
            cases,
            "jobs",
            left=(1, 2),
        )
    )
    parts.append(
        """<p class="note">The importance comparisons use one repetition per setting. Their ensemble size is recorded for every completed case. <a href="report/panel_coverage.csv">Detailed provenance</a> · <a href="panels.csv">Preselected case lists and hashes</a> · <a href="training.csv">Model specifications</a></p>
<div class="box"><h3>Plan a Colab session</h3><p class="note">This example is local. Enter the units you still want to use on this runtime and the rate shown by Colab. The calculator cannot see your balance or stop billing.</p>
<div class="fields"><label>Units allocated<br><input type="number" id="units" min="0" step="0.01" value="1.5"></label>
<label>Units per hour<br><input type="number" id="rate" min="0.01" step="0.01" value="1.32"></label>
<label>Minutes connected<br><input type="number" id="used" min="0" value="2"></label>
<label>Minutes for export<br><input type="number" id="reserve" min="1" value="8"></label></div>
<output id="plan" aria-live="polite"></output>
<div class="fields"><label>Adapted run<br><select id="model">"""
        + "".join(choices)
        + """</select></label>
<label>Saved update<br><input type="number" id="step" min="0" step="1" value="0"></label>
<label>Seconds per update<br><input type="number" id="pace" min="0" step="any" placeholder="s/step"></label></div>
<output id="projection" aria-live="polite"></output>
<p class="note">Use a recent speed for this model and device. Larger tables later in training can slow the run. The estimate excludes setup, checkpoint transfers and evaluation.</p>
<p class="note">Training stops between updates. Leave time for the final case and your download. Disconnect and delete your Colab runtime once the snapshot has been verified.</p></div>
<footer><a href="../../METHODOLOGY.md">Methods</a> · <a href="../verification/REPRODUCTION.md">Audit</a> · <a href="../verification/colab_usage.csv">Colab sessions</a> · <a href="report/summary.json">Counts by status</a></footer>
</main>"""
    )
    parts.append("<script>" + JS + "</script></body></html>")
    dest = BASE / "index.html"
    dest.write_text("\n".join(parts))
    print(dest, len(cases), "jobs", len(new), "headline outcomes")


if __name__ == "__main__":
    build()
