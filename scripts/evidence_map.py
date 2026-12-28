"""Align every published quantity with the corresponding independent analyses.

One reference row supports several alternative analyses. Keep those columns
separate, including uncertainty, denominators and nonnumeric decisions.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from selectpfn.report import write_csv

SCHEDULES = {
    "output/budget/report": ("adapted", "Adapted"),
    "output/extended": ("expanded", "Expanded"),
    "output/interim": ("intermediate", "Step 36,662"),
    "output/report": ("original", "Original plan"),
    "output/gp-compact": ("compact_gp", "GP · small batches"),
    "output/omega-compact": ("compact_omega", "Prior · small batches"),
    "output/short": ("pilot", "Pilot"),
}


def records(folder, name):
    with (folder / name).open(newline="") as f:
        return list(csv.DictReader(f))


def entries(folder):
    for r in records(folder, "comparison.csv"):
        key = "Table " + r["table"], r["row"], r["metric"], r["statistic"]
        yield (
            (*key, r["kind"], r["published"], ""),
            (r["measured"], r["status"], r["available"], r["expected"], r["printed_match"], ""),
        )
    for r in records(folder, "markers.csv"):
        for stat in ("y", "lo", "hi"):
            y = r["paper_" + stat]
            if not y:
                continue
            key = "Figure " + r["figure"], r["panel"], r["series"], stat
            yield (
                (*key, "plot", y, r["paper_x"]),
                (r["measured_" + stat], r["coverage"], "", "", "", r["measured_x"]),
            )
    for r in records(folder, "prose.csv"):
        yield (
            ("Text", r["source"], r["quantity"], "estimate", "text", r["published"], ""),
            (r["measured"], r["status"], "", "", "", ""),
        )


def align(folders):
    headers = ("section", "row", "metric", "statistic", "kind", "published", "published_x")
    fields = ("value", "status", "n", "expected", "printed_match", "x")
    out = {}
    for name, (slug, _) in SCHEDULES.items():
        if name not in folders:
            continue
        seen = set()
        first = not out
        for key, values in entries(folders[name]):
            if key in seen:
                raise ValueError(f"Duplicate reference {key}")
            seen.add(key)
            if first:
                out[key] = dict(zip(headers, key, strict=True))
            if key not in out:
                raise ValueError(f"Different reference quantity in {name} at {key}")
            out[key].update({slug + "_" + k: v for k, v in zip(fields, values, strict=True)})
        if not seen or set(out) != seen:
            raise ValueError(f"Inconsistent reference inventory in {name}")
    if not out:
        raise ValueError("No recognized reports")
    return list(out.values())


def build(folders, dest):
    rows = align(folders)
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "results.csv", rows)
    labels = [v for k, v in SCHEDULES.items() if k in folders]
    data = json.dumps({"rows": rows, "labels": labels}, ensure_ascii=False, separators=(",", ":"))
    page = VIEWER.replace("@@CONTENT@@", data.replace("<", r"\u003c"))
    (dest / "index.html").write_text(page)
    return len(rows)


def release(out):
    folders = {n: out.parent / n for n in SCHEDULES if (out.parent / n / "comparison.csv").is_file()}
    return build(folders, out / "compare")


VIEWER = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SelectPFN · All measurements</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#153747;background:#f5f8f7;font:15px/1.47 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{background:#123548;color:#fff;padding:26px 4vw}main{padding:18px 4vw 36px}b{font-weight:630}
h1{margin:8px 0;font-size:clamp(25px,3vw,39px);font-weight:630;line-height:1.14;letter-spacing:-.03em}
header p{margin:7px 0;color:#dbe7ea;max-width:870px}a{color:#006257;font-weight:600}
header a{color:#bcf1e4}.eyebrow{font-size:12px;color:#a6e4d4;letter-spacing:.1em;text-transform:uppercase}
form{display:flex;flex-wrap:wrap;align-items:end;gap:10px 16px;margin:12px 0}
label{font-weight:600;font-size:13px}select,input,button{font:inherit;font-weight:450;color:inherit;padding:9px 11px;border:1px solid #a5b9c0;border-radius:6px;background:white}
select,input{display:block;margin-top:4px;max-width:80vw}button{cursor:pointer}button:hover{background:#e5f2ef}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:14px;margin:14px 0;font-size:14px}
.table{background:white;overflow:auto;max-height:66vh;border:1px solid #ccdcdf;border-radius:7px}
table{border-collapse:separate;border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px 13px;text-align:right;border-bottom:1px solid #dbe4e7;min-width:123px;vertical-align:top}
th{background:#e1eeef;position:sticky;top:0;z-index:2;font-size:13px}
th:first-child,td:first-child{text-align:left;min-width:221px;max-width:300px;overflow-wrap:anywhere;position:sticky;left:0;background:#f6faf9}
th:first-child{z-index:3;background:#e1eeef}td:nth-child(2){background:#f8f5ef}td:nth-child(3){color:#006257;font-weight:600}
tr:hover td{background:#eef7f6}small{display:block;font-size:12px;color:#536b74;font-weight:450}
p{max-width:1050px}details{padding:8px 0;max-width:1050px}summary{font-weight:600;cursor:pointer}
@media(max-width:650px){header{padding:20px 4vw}th,td{padding:8px;font-size:13px;min-width:90px}td:first-child,th:first-child{min-width:136px;max-width:140px}small{font-size:11px}.table{max-height:60vh}}
</style>
<header><div class="eyebrow">SelectPFN &nbsp; / &nbsp; Independent reproduction &nbsp; / &nbsp; arXiv 2610.21950v1</div>
<h1>Compare the reported and measured results</h1>
<p>Each row follows one number across experiments. Start with a table, or search for a method. The same controls can appear under more than one schedule.</p>
<a href="results.csv" download>Download all values and sample counts</a>
<nav id="shortcuts" aria-label="Measured schedules"></nav></header>
<main>
<details><summary>Training schedules and how to read the numbers</summary>
<p><b>Adapted</b> uses 5% of the updates and 16,000 input cells per batch as a target. <b>Expanded</b> tests these weights on the original sample counts where complete. <b>Step 36,662</b> uses an intermediate main model trained with full batches. <b>Original plan</b> requires the paper's training schedule and includes available baselines. <b>Pilot</b> caps training table dimensions.</p>
<p>Columns marked <b>small batches</b> retain the published update counts with a target of 16,000 cells. The GP study evaluates the same network at 25,000 and 100,000 updates. The prior study tests the Table 6 networks at 40,000 updates each. These columns appear as complete test grids become available.</p>
<p>The second line for table entries gives the number of cases used and expected where available. Partial denotes incomplete coverage at the paper’s scale. Reduced denotes a changed schedule. Hardware measurements depend on the device. A dash means no value was computed. Thresholds beyond the grid can lack intervals. Table 14 specifies the prior and has no numerical outcomes.</p>
<p>Figure coordinates come from the paper’s vector plots. The second line reports the horizontal position. The filter for numerical agreement applies to tables at the printed precision or stated inequality. It does not imply identical training, inputs or unrounded values. The CSV includes full precision and separate coverage flags for every analysis.</p></details>
<form id="controls"><label>Section<select id="section"><option value="">All sections</option></select></label>
<label>Search<input id="query" type="search" placeholder="Method or metric"></label>
<label>Entries<select id="kind"><option value="">All entries</option><option value="estimate">Table estimates</option>
<option value="interval">Table uncertainty</option><option value="count">Counts</option>
<option value="plot">Plot coordinates</option><option value="text">Text and appendix</option></select></label>
<label>Focused schedule<select id="focus"></select></label>
<label>Show<select id="filter"><option value="">All outcomes</option><option value="yes">Measured</option><option value="no">Missing</option><option value="agree">Meets printed value</option><option value="diff">Differs from printed value</option></select></label>
<button id="reset" type="reset">Clear</button></form>
<div class="bar"><b id="summary" aria-live="polite"></b><span>Focused schedule shown in green</span></div>
<div class="table" id="scroll"><table><thead></thead><tbody></tbody></table></div>
<p><small>Table intervals occupy separate rows. Figures list the central vertical coordinate and each available endpoint. Values are shown to six significant digits. Hover over a value to view its saved precision.</small></p></main>
<script id="data" type="application/json">@@CONTENT@@</script>
<script>
const {rows,labels}=JSON.parse(document.getElementById("data").textContent);
const el=id=>document.getElementById(id);
for(const s of new Set(rows.map(r=>r.section)))el("section").add(new Option(s,s));
for(const [k,label] of labels)el("focus").add(new Option(label,k));
el("section").value="Table 1";
const shortcuts = [
 ["main","original","Table 1","main-0","Standard model · Table 1"],
 ["prior","compact_omega","Table 6","omega-","Prior weights · Table 6"],
 ["gp","compact_gp","Table 7","gp-","GP posterior · Table 7"]
].filter(([,key,section,q])=>labels.some(([k])=>k===key) &&
 rows.some(r=>r.section===section&&r.row.startsWith(q)&&r.kind==="performance"&&r[key+"_value"]!==""));
for(const [id,,,,caption] of shortcuts){
 const a=document.createElement("a");a.href="#"+id;a.textContent=caption;
 a.style.cssText="display:inline-block;margin:12px 20px 0 0";el("shortcuts").append(a);
}
function selectView(){
 const target=shortcuts.find(([id])=>"#"+id===location.hash);
 if(!target)return;
 const [,key,section,q]=target;
 el("focus").value=key;el("section").value=section;el("query").value=q;
 el("kind").value="estimate";el("filter").value="yes";render();
}
window.addEventListener("hashchange",selectView);
el("shortcuts").addEventListener("click",event=>{
 if(event.target.hash===location.hash)selectView();
});
function cell(tr,value,small,heading=false,title=""){
 const td=document.createElement(heading?"th":"td");td.textContent=value;
 if(title)td.title=title;
 if(small){const note=document.createElement("small");note.textContent=small;td.append(note);}
 tr.append(td);
}
function fmt(v){return v===""?"—":!Number.isFinite(Number(v))?v:String(Number(Number(v).toPrecision(6)))}
function render(){
 const selected=el("focus").value,k=selected+"_",s=el("section").value,q=el("query").value.toLowerCase().trim(),kind=el("kind").value,f=el("filter").value;
 const order=labels.filter(([key])=>key===selected).concat(labels.filter(([key])=>key!==selected));
 const head=document.createElement("tr");cell(head,"Quantity","",true);cell(head,"Paper","",true);
 for(const [,l] of order)cell(head,l,"",true);
 document.querySelector("thead").replaceChildren(head);
 const body=document.createDocumentFragment();let hits=0,observed=0;
 for(const r of rows){
  if(s&&r.section!==s)continue;
  const type=r.kind!=="performance"?r.kind:r.statistic==="estimate"?"estimate":"interval";
  if(kind&&kind!==type)continue;
  if(q&&!q.split(/\s+/).every(t=>[r.row,r.metric,r.statistic,r.section].join(" ").toLowerCase().includes(t)))continue;
  const value=r[k+"value"],match=r[k+"printed_match"];
  if((f==="yes"&&!value)||(f==="no"&&value)||(f==="agree"&&match!=="True")||(f==="diff"&&match!=="False"))continue;
  hits++;if(value)observed++;
  const line=document.createElement("tr");
  cell(line,r.row+" · "+r.metric,r.section+" · "+r.statistic);
  cell(line,r.kind==="plot"?fmt(r.published):r.published,r.published_x?"x "+fmt(r.published_x):"",false,r.published);
  for(const [key] of order){
   const v=r[key+"_value"],n=r[key+"_n"],expected=r[key+"_expected"],x=r[key+"_x"];
   const cnt=n!==""?n+(expected!==""?"/"+expected:"")+" · ":"";
   const sub=(x!==""?"x "+fmt(x)+" · ":"")+cnt+r[key+"_status"];
   cell(line,fmt(v),sub,false,v);
  }
  body.append(line);
 }
 document.querySelector("tbody").replaceChildren(body);el("summary").textContent=observed.toLocaleString("en-US")+" measured / "+hits.toLocaleString("en-US")+" entries shown";
 el("scroll").scrollTop=0;
}
el("controls").addEventListener("input",render);
el("controls").addEventListener("submit",e=>e.preventDefault());
el("controls").addEventListener("reset",()=>setTimeout(render,0));render();selectView();
</script></html>"""


if __name__ == "__main__":
    print("Aligned reference entries", release(Path("output")))

