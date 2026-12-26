"""Offline explorer for measured checkpoints, without fitting through unobserved steps."""

from __future__ import annotations

import json

from scripts import checkpoint_pages as pages
from scripts.package import checksum

STUDIES = {
    "main": "Main simulation",
    "main_full": "Main simulation, full grid",
    "low": "Low dimensional",
    "support": "Support recovery",
    "sweep": "Interactions",
    "known": "Real predictors",
    "response": "Real responses",
    "prediction": "Prediction",
    "support_predict": "Support prediction",
    "calibration": "Calibration",
}
METRIC = {
    "auprc": "AUPRC",
    "auroc": "AUROC",
    "tpr": "True positive rate",
    "fdp": "False discovery proportion",
    "exact": "Exact support",
    "hit12": "Main-effect hit rate",
    "hit34": "Interaction hit rate",
    "fnr": "False negative rate",
    "fpr": "False positive rate",
    "bma_rmse": "Model average RMSE",
    "mpm_rmse": "Median model RMSE",
    "oracle_rmse": "Oracle RMSE",
    "ratio_noise": "Error / noise",
    "oracle_noise": "Oracle error / noise",
    "rmse": "RMSE",
    "null_share": "Share of selected nulls",
    "selected": "Variables selected",
    "nulls": "Null variables selected",
    "crps": "CRPS",
    "ece": "Expected calibration error",
    "deviation": "Maximum bin deviation",
}

TEMPLATE = """
<section aria-labelledby="exp-title">
<h2 id="exp-title">How much does longer training help?</h2>
<p>The first row is the independent 4,000-update fit. The remaining rows use saved weights from a single Colab run. All evaluations below use the same local BF16 inference code.</p>
<div class="fields">
<label>Test cases<br><select id="exp-study"></select></label>
<label>Measure<br><select id="exp-metric"></select></label>
</div>
<div class="scroll">
<table id="exp-table"><thead><tr><th>Updates</th><th>Training cells (bn)</th><th>Test cases</th><th id="exp-key">Score</th>
<th>Estimate</th><th id="exp-effect">Change</th><th>Paired 95% interval</th></tr></thead>
<tbody></tbody></table>
</div>
<p class="hint" id="exp-annotation" aria-live="polite"></p>
<p class="note">Each interval uses 2,000 resamples of matched cases with fixed model weights. Pooled calibration scores have no interval here. Different training schedules, devices and numerical precision can all affect the comparison. The full grid repeats the original 720 cases and adds 6,480.</p>
<p>@@LINKS@@</p>
</section>
<script type="application/json" id="exp-data">@@DATA@@</script>
<script>
(()=>{
 const d=JSON.parse(document.getElementById("exp-data").textContent);
 const get=id=>document.getElementById("exp-"+id);
 const study=get("study"), metric=get("metric");
 const options=(node,data)=>{node.replaceChildren();for (const [k,v] of Object.entries(data))node.add(new Option(v,k));};
 const fmt=v=>v.toLocaleString("en-US");
 options(study,d.studies);
 function render(){
    const selection=study.value,key=metric.value;
    const vals=d.values[selection][key];
    const body=get("table").tBodies[0];body.replaceChildren();
    const ratio=vals[1].effect==="ratio";
    get("key").textContent=d.metrics[key];
    get("effect").textContent=(ratio?"Ratio":"Change")+" vs 4,000";
    const max=Math.max(1,...vals.map(point=>point.score));
    for(const [i,p] of vals.entries()){
       const row=body.insertRow();
       row.insertCell().textContent=fmt(p.step)+(i===0?" · Reduced":p.step===80000?" · Final":" · Interim");
       row.insertCell().textContent=(p.cells/1e9).toFixed(3);
       row.insertCell().textContent=fmt(p.n);
       const cell=row.insertCell();
       const bar=document.createElement("div");
       bar.style.cssText="background:#edf4f2;height:10px;border-radius:2px;width:100%;min-width:105px;";
       const fill=document.createElement("div");
       fill.style.cssText="height:10px;border-radius:2px;background:"+(i===0?"#a04a21":"#04786c")+";width:"+(100*p.score/max)+"%";
       bar.append(fill);cell.append(bar);
       row.insertCell().textContent=p.score.toFixed(5);
       row.insertCell().textContent=i===0?"—":(!ratio&&p.delta>0?"+":"")+p.delta.toFixed(5);
       row.insertCell().textContent=i===0?"—":(p.lo===null?"Pooled":"["+p.lo.toFixed(5)+", "+p.hi.toFixed(5)+"]");
    }
    const last=vals.at(-1);
    let msg="At "+fmt(last.step)+" updates, "+d.metrics[key]+" is "+last.score.toFixed(5)+" on "+fmt(last.n)+" matched cases. ";
    if(ratio)msg+="A ratio below one favors the longer fit. ";
    if(["main","main_full"].includes(selection))msg+="Table 1 reports "+d.paper[key]+" on 7,200 cases after 80,000 updates.";
    get("annotation").textContent=msg;
 }
 function change(){
   const old=metric.value;
   const labels=Object.fromEntries(Object.keys(d.values[study.value]).map(k=>[k,d.metrics[k]]));
   options(metric,labels);
   if(labels[old])metric.value=old;
   render();
 }
 study.addEventListener("change",change);metric.addEventListener("change",render);change();
})();
</script>"""


def data(full):
    counts = {(r["study"], int(r["step"])): int(r["cells"]) for r in pages.records("checkpoint_cases")}
    pairs = [
        r for r in pages.records("checkpoint_pairs") if r["group"] == "all" and r["baseline"] == "4000"
    ]
    if full:
        for r in pages.records("full_main_contrasts"):
            if r["baseline"] != "main-0" or not r["method"].startswith("paper-"):
                continue
            pairs.append(
                {**r, "study": "main_full", "step": r["method"].split("-")[1], "effect": "difference"}
            )
    out = {}
    for a in pairs:
        s, m = a["study"], a["metric"]
        k = int(a["step"])
        source = "main" if s == "main_full" else s
        n = int(a["cases"])
        values = out.setdefault(s, {}).setdefault(m, [])
        baseline = float(a["baseline_value"])
        if not values:
            values.append(dict(score=baseline, step=4000, n=n, cells=counts[source, 4000]))
        if values[0]["n"] != n or values[0]["score"] != baseline or values[-1]["step"] >= k:
            raise ValueError("Unmatched or unordered checkpoint measurements")
        values.append(
            dict(
                step=k,
                n=n,
                cells=counts[source, k],
                score=float(a["value"]),
                delta=float(a["estimate"]),
                effect=a["effect"],
                lo=float(a["lo"]) if a["lo"] else None,
                hi=float(a["hi"]) if a["hi"] else None,
            )
        )
    paper = pages.reference()
    if any(m not in METRIC for entries in out.values() for m in entries) or not set(out["main"]) <= set(
        paper
    ):
        raise ValueError("A measured outcome is missing its description or source")
    studies = {
        s: f"{label} · {next(iter(out[s].values()))[0]['n']:,}" for s, label in STUDIES.items() if s in out
    }
    return dict(values=out, metrics=METRIC, studies=studies, paper=paper)


def build(manifest):
    checked = (manifest.get("panels") or {}).get("files", {})
    if "checkpoint_pairs.csv" not in checked:
        return ""
    full = "full_main_contrasts.csv" in checked
    files = {
        "checkpoint_estimates": "Point estimates",
        "checkpoint_pairs": "Paired changes",
        "checkpoint_cases": "Inputs",
    }
    if full:
        files.update(full_main_grid="Full grid", full_main_contrasts="Full comparisons")
    links = []
    for stem, label in files.items():
        file = stem + ".csv"
        if checksum(pages.PANELS / file) != checked[file]:
            raise ValueError("The raw-record replay must verify every linked panel")
        links.append(f'<a href="../verification/panels/{file}">{label}</a>')
    blob = json.dumps(data(full), allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.replace("@@DATA@@", blob).replace("@@LINKS@@", " · ".join(links))
