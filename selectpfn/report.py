"""Compare measured values with the independently extracted arXiv v1 ledger."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

from .aggregate import Ledger
from .comparability import collect_witnesses, evidence_list


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def printed(target, value):
    """Match only the precision or inequality actually printed by the author."""
    if value is None:
        return "", False, None
    if isinstance(value, str):
        return value, value == target, None
    if target.startswith("<"):
        ok = float(value) < float(target[1:])
        return (target if ok else f"{value:.8g}"), ok, None
    if target == "not reached":
        return f"{value:.8g}", False, None
    mantissa = target.lower().split("e")[0]
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    kind = "e" if "e" in target.lower() else "f"
    s = format(value, f".{decimals}{kind}")
    return s, float(s) == float(target), float(value) - float(target)


def compare(ledger, ref):
    rows = []
    with (ref / "targets.csv").open(newline="") as fp:
        for goal in csv.DictReader(fp):
            ident = (int(goal["table"]), goal["row"], goal["metric"], goal["statistic"])
            result = ledger.entries.get(ident, {})
            value = result.get("measured")
            s, ok, err = printed(goal["published"], value)
            coverage = result.get("coverage", "missing")
            result_type = (
                "count"
                if goal["metric"] in ("pairs", "count") or goal["statistic"] == "denominator"
                else "performance"
            )
            status = coverage if coverage != "complete" else ("match" if ok else "different")
            rows.append(
                dict(
                    **goal,
                    measured=value,
                    display=s,
                    difference=err,
                    available=result.get("n"),
                    expected=result.get("expected"),
                    coverage=coverage,
                    reduced=result.get("reduced"),
                    printed_match=ok if value is not None else None,
                    kind=result_type,
                    status=status,
                )
            )
    return rows


STYLE = """
:root{color-scheme:light;--text:#142f3e;--muted:#526773;--teal:#086756;--bg:#f4f6f7;--line:#dce4e7}
*{box-sizing:border-box} body{margin:0;color:var(--text);background:var(--bg);font:15px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1170px;margin:auto;padding:32px 4vw 100px}
header{background:#123548;color:white;padding:36px 4vw}header>div{max-width:1030px;margin:auto}header p{max-width:790px;color:#d9e8ed}
h1{font-size:clamp(28px,4.2vw,46px);font-weight:620;letter-spacing:-.03em;line-height:1.13;margin:14px 0}
h2{font-size:22px;letter-spacing:-.025em;margin:28px 0 10px}h3{font-size:17px}
p{max-width:880px}small,.muted{color:var(--muted)}b{font-weight:620}a{color:var(--teal);text-underline-offset:3px}
section,details,.card{background:white;border:1px solid var(--line);border-radius:8px;margin:9px 0;padding:16px 21px}
summary{cursor:pointer;display:flex;align-items:baseline;gap:14px;font-weight:600;list-style-type:none}summary::before{content:'+';font-size:17px;color:var(--teal)}details[open] summary::before{content:'−'}summary small{margin-left:auto;font-weight:400;text-align:right}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}.card{display:grid;gap:3px}.card b{font-size:28px}.linkrow{display:flex;flex-wrap:wrap;gap:20px;margin-top:1.7em}
.scroll{overflow:auto;margin-top:10px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #e8edef;padding:7px 8px}td:first-child,th:first-child{text-align:left}
th{background:#f0f5f6;font-weight:560}tr:hover td{background:#f5faf9}td.l,th.l{text-align:left}.tag{padding:3px 7px;border-radius:4px;background:#edf1f3;color:#526773;font-weight:500}.match{background:#ddf3e9;color:#076145}.different{background:#fbe5db;color:#934928}.reduced,.partial{background:#fff3d4;color:#7e560d}img{width:100%;height:auto}.eyebrow{letter-spacing:.13em;font-size:12px;text-transform:uppercase;font-weight:600;color:#9ad5c8}code{font-size:90%}
@media print{body{background:white}header{color:var(--text);background:white}header p{color:var(--text)}details{break-before:page}.scroll{overflow:visible}table{font-size:9px}td,th{padding:3px}}
.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:end;background:#e6eef1;padding:14px 16px;border-radius:8px;margin:18px 0}
.toolbar label{font-size:12px;font-weight:600;display:flex;flex-direction:column;gap:4px}
.toolbar select,.toolbar input,.toolbar button{font:inherit;font-weight:450;font-size:14px;min-height:36px;border-radius:4px;border:1px solid #aac2cc;color:var(--text);padding:4px 11px;background:white}
.toolbar button{cursor:pointer;background:var(--teal);color:white;border-color:var(--teal)}
.toolbar input{width:min(230px,75vw)}.toolbar output{margin-left:auto;line-height:36px;font-size:14px;font-variant-numeric:tabular-nums}
.toolbar [type=search]:focus,button:focus,select:focus,summary:focus-visible{outline:2px solid #176a9b;outline-offset:3px}
.jump{display:flex;gap:18px;flex-wrap:wrap;margin:0 0 14px;padding:0 0 15px;border-bottom:1px solid var(--line);font-size:14px}
[hidden]{display:none!important}.targets .scroll{max-height:68vh}.targets th{position:sticky;top:0;box-shadow:0 1px #e2e8ea}
@media(max-width:600px){section,details{padding:12px}summary{gap:7px;line-height:1.35}summary small{font-size:11px;max-width:45%}.toolbar output{margin-left:0}}
@media print{.toolbar,.jump{display:none}.targets .scroll{max-height:none}.targets th{position:static}}
"""
FILTERS = """
<div class="toolbar" id="filters" hidden>
  <label>Search table, row or metric<input id="search" type="search" placeholder="e.g. hsic, auprc, omega"></label>
  <label>Status<select id="status"><option value="">All statuses</option>
    <option value="match">Match</option><option value="different">Different</option>
    <option value="partial">Partial</option><option value="reduced">Reduced</option>
    <option value="missing">Missing</option><option value="excess">Excess</option>
  </select></label>
  <label>Entry type<select id="kind"><option value="">All entries</option>
    <option value="performance">Performance</option><option value="count">Counts</option>
  </select></label>
  <label>Statistic<select id="stat"><option value="">All statistics</option>
    <option value="estimate">Estimates</option><option value="lo">Lower limits</option>
    <option value="hi">Upper limits</option><option value="se">Standard errors</option>
    <option value="sd">Standard deviations</option><option value="denominator">Denominators</option>
  </select></label>
  <button id="clear" type="button">Reset</button><output aria-live="polite" id="visible"></output>
</div>
"""
INTERACTION = r"""
<script>
(() => {
    const el = (id) => document.getElementById(id);
    const fields = ['search','status','kind','stat'].map(el);
    const groups = [...document.querySelectorAll('details.targets')].map(parent => ({
        parent,
        label:parent.querySelector('summary').firstChild.textContent.toLowerCase(),
        rows:[...parent.querySelectorAll('tr[data-kind]')].map(tr => ({
            tr,
            text:[...tr.cells].slice(0,3).map(c=>c.textContent.toLowerCase()).join(' ')
        }))
    }));
    const refresh = () => {
        const [q,status,kind,stat] = fields.map(x=>x.value.trim().toLowerCase());
        const active=!!(q||status||kind||stat);
        const terms=q.split(/\s+/);
        let total=0;
        for(const group of groups){
            let shown=0;
            for(const {tr,text} of group.rows) {
                const match = (!status||tr.dataset.status===status) &&
                    (!kind||tr.dataset.kind===kind) &&
                    (!stat||tr.cells[2].textContent===stat) &&
                    terms.every(term=>text.includes(term)||group.label.includes(term));
                tr.hidden=!match;
                if(match) shown+=1;
            }
            total+=shown;
            group.parent.hidden=active&&shown===0;
            group.parent.open=active&&shown>0;
            group.parent.querySelector('.found').textContent=active?shown+' shown · ':'';
        }
        el('specification').hidden=active;
        el('visible').textContent=total.toLocaleString('en-US')+' entries';
    };
    fields.forEach(x=>x.addEventListener('input',refresh));
    el('clear').addEventListener('click',()=>{ fields.forEach(x=>x.value='');refresh();el('search').focus(); });
    el('filters').hidden=false;
    refresh();
    const openTarget=()=>{
        const d=el(location.hash.slice(1));
        if(d && d.tagName==='DETAILS')d.open=true;
    };
    openTarget();
    window.addEventListener('hashchange',openTarget);
})();
</script>
"""


def html(out, rows, data, titles):
    counts = Counter(r["status"] for r in rows)
    metrics = [r for r in rows if r["kind"] == "performance"]
    matched = sum(r["status"] == "match" for r in metrics)
    complete = matched + sum(r["status"] == "different" for r in metrics)
    total_records = sum(v["records"] for v in data.status.values())

    def t(s):
        return escape(str(s))

    def tag(s):
        return '<span class="tag ' + t(s) + '">' + t(s) + "</span>"

    def fmt(x):
        return "—" if x is None else format(x, ".5g") if isinstance(x, float) else t(x)

    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>SelectPFN • Experimental comparison</title><style>" + STYLE + "</style><body><header><div>",
        '<div class="eyebrow">Independent reproduction &nbsp; / &nbsp; arXiv 2610.21950v1</div>',
        "<h1>SelectPFN experiment ledger</h1>",
        "<p>Each row compares a new measurement with the value printed in the paper. Records may share a dataset across methods, seeds and tables. The paper’s original plots and their digitized values are excluded from the new measurements.</p></div></header><main>",
    ]
    links = [("tables", "Search all tables")]
    if data.status:
        links.append(("runs", "Run coverage"))
    if data.details.get("toy"):
        links.append(("toy", "Prior sensitivity"))
    if list((out / "figures").glob("figure-*.svg")):
        links.append(("plots", "Figures"))
    page.append(
        '<nav class="jump">' + "".join(f'<a href="#{ref}">{title}</a>' for ref, title in links) + "</nav>"
    )
    page.append('<div class="cards">')
    for num, label in [
        (total_records, "Raw records"),
        (len(rows), "Published entries"),
        (complete, "Full metric entries"),
        (matched, "Metric matches"),
        (counts["missing"], "Unmeasured entries"),
    ]:
        page.append(f'<div class="card"><small>{label}</small><b>{num:,}</b></div>')
    page.append("</div>")
    page.append(
        "<p><b>Reading the comparison</b> &nbsp; Full metric entries exclude dataset counts and denominators. A match means agreement at the printed precision on a complete grid. The original seed hash and design D weights are unavailable. A match cannot establish identical raw results.</p>"
    )
    page.append(
        '<p class="muted">Partial rows use fewer observations than specified. Reduced rows use a smaller training budget or evaluation setting. Both remain outside the match count. A dash means no estimate is available. Interval endpoints, standard errors and repeated cells are tracked separately.</p>'
    )
    page.append(
        '<div class="linkrow"><a href="comparison.csv">Tables</a><a href="prose.csv">Text and appendix</a><a href="markers.csv">Figure points</a><a href="coverage.csv">Run coverage</a><a href="jobs.csv">All experiments</a><a href="training_plan.csv">Training plan</a><a href="details.json">Numerical checks</a><a href="summary.json">Status counts</a></div>'
    )
    if data.status:
        page.append(
            '<h2 id="runs">Run coverage</h2><details><summary>Independent evaluations<small>Across all available result shards</small></summary><div class="scroll"><table><tr><th>Study</th><th class="l">Method</th><th>Recorded</th><th>Expected</th><th>Training step</th><th>Schedule</th><th>Coverage</th></tr>'
        )
        for key, z in sorted(data.status.items()):
            flag = (
                "partial"
                if z["records"] < z["expected"]
                else "excess"
                if z["records"] > z["expected"]
                else "reduced"
                if z["reduced"]
                else "complete"
            )
            schedule = "Reduced" if z["reduced"] else "Full" if z["step"] else "—"
            page.append(
                f'<tr><td>{t(key[0])}</td><td class="l">{t(key[1])}</td><td>{z["records"]:,}</td><td>{z["expected"]:,}</td><td>{fmt(z["step"])}</td><td>{schedule}</td><td>{tag(flag)}</td></tr>'
            )
        page.append("</table></div></details>")
    toy = data.details.get("toy")
    if toy:
        page.append(
            f'<h2 id="toy">Appendix B.5 • Prior sensitivity</h2><section><p>Enumerated all {toy["structures"]} structures on {toy["count"]:,} simulated datasets. The unreported interior noise grid, kernel variances and seeds were specified independently.</p>'
        )
        page.append(
            '<div class="scroll"><table><tr><th>Log inverse weight</th><th>New threshold</th><th>Ratio</th></tr>'
        )
        for x, y, z in zip(toy["L"], toy["threshold"], toy["ratio"]):
            page.append(f"<tr><td>{x:.4f}</td><td>{fmt(y)}</td><td>{fmt(z)}</td></tr>")
        page.append(
            f"</table></div><p>RMSE of the square-root fit was {fmt(toy['heuristic_rmse'])}. The free line gave {fmt(toy['straight_rmse'])}. The fraction of spurious odds below one half was {toy['spurious_below_half']:.4f}.</p></section>"
        )
    figures = sorted((out / "figures").glob("figure-*.svg"))
    if figures:
        page.append('<h2 id="plots">Figures</h2>')
        for f in figures:
            page.append(
                f'<section><img loading="lazy" src="figures/{t(f.name)}" alt="{t(f.stem)} comparison"></section>'
            )
    hashes = "Paired comparisons require matching dataset fingerprints."
    witnesses = getattr(data, "rounding_witnesses", [])
    if witnesses:
        hashes = (
            f"Paired comparisons include {len(witnesses)} verified rounding differences across platforms. "
            'Both dataset checksums were reconstructed. <a href="rounding_witnesses.json">View the affected entries</a>.'
        )
    family_note = "Holm-adjusted values appear once a whole comparison family is available."
    if data.family_panel in ("core", "balanced"):
        family_note += (
            f" Here the {data.family_panel} panel keeps all hypotheses and allows fewer cases. "
            "Original sample sizes remain the reference for full replication."
        )
    page.append(
        f'<h2 id="tables">Table-by-table results</h2><p>Percentile intervals use {data.draws:,} dataset bootstrap resamples. Table 9 resamples settings. {hashes} {family_note}</p>'
    )
    page.append(FILTERS)
    for item in titles:
        num = item["table"]
        group = [r for r in rows if int(r["table"]) == num]
        if num == 14:
            page.append(
                '<details id="specification"><summary>14 &nbsp; Training prior<small>Specification only</small></summary><p>The distributions are implemented in prior.py. The independent generation and training code uses values from the specification. This table has no measured outcomes.</p></details>'
            )
            continue
        c = Counter(r["status"] for r in group)
        nm = sum(r["status"] == "match" and r["kind"] == "performance" for r in group)
        page.append(
            f'<details class="targets" id="t{num}"><summary>{num} &nbsp; {t(item["label"])} <small><span class="found"></span>{len(group) - c["missing"]} of {len(group)} available · {nm} metric matches</small></summary>'
        )
        page.append(
            '<div class="scroll"><table><tr><th>Row</th><th class="l">Metric</th><th>Statistic</th><th>Paper</th><th>New</th><th>Difference</th><th>Coverage</th><th>Status</th></tr>'
        )
        for r in group:
            progress = f"{r['available']:,} / {r['expected']:,}" if r["available"] is not None else "—"
            page.append(
                f'<tr data-kind="{t(r["kind"])}" data-status="{t(r["status"])}"><td>{t(r["row"])}</td><td class="l">{t(r["metric"])}</td><td>{t(r["statistic"])}</td><td>{t(r["published"])}</td><td title="{fmt(r["measured"])}">{t(r["display"] or "—")}</td><td>{fmt(r["difference"])}</td><td>{progress}</td><td>{tag(r["status"])}</td></tr>'
            )
        page.append("</table></div></details>")
    page.append(
        '<p class="muted">Differences use unrounded new estimates and the printed reference values. Inequalities are checked directly. See the accompanying methodology for the assumptions behind this reconstruction.</p></main>'
        + INTERACTION
        + "</body></html>"
    )
    (out / "index.html").write_text("\n".join(page))


def build(
    root="results",
    out="output/report",
    reference="reference",
    draws=2000,
    bins=10,
    figures=True,
    controls_root=None,
    verify_rounding=False,
    family_panel=None,
):
    if draws < 1 or bins < 1:
        raise ValueError("Positive draws and bins required")
    ref, out = Path(reference), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    from .checklist import job_inventory, job_summary, training_plan
    from .supplement import additional
    from .supplement import figures as plot_data

    with collect_witnesses(verify_rounding) as proofs:
        data = Ledger(root, draws, bins, controls_root=controls_root, family_panel=family_panel).calculate()
        rows = compare(data, ref)
        prose = additional(data, ref, printed)
        points = plot_data(data, ref)
        if figures:
            from .figures import plot

            plot(data, ref, out)
        data.rounding_witnesses = evidence_list(proofs)
    dump(out / "rounding_witnesses.json", data.rounding_witnesses)
    write_csv(out / "prose.csv", prose)
    write_csv(out / "markers.csv", points)
    titles = json.loads((ref / "tables.json").read_text())
    summary = dict(
        entries=len(rows),
        rounding_witnesses=len(data.rounding_witnesses),
        statuses=dict(Counter(r["status"] for r in rows)),
        bootstrap=draws,
        bins=bins,
        counts=dict(Counter(r["status"] for r in rows if r["kind"] == "count")),
        metrics=dict(Counter(r["status"] for r in rows if r["kind"] == "performance")),
        by_table={
            str(i): dict(Counter(r["status"] for r in rows if int(r["table"]) == i)) for i in range(1, 21)
        },
    )
    write_csv(out / "comparison.csv", rows)
    summary["prose"] = dict(Counter(r["status"] for r in prose))
    summary["figures"] = dict(Counter(r["coverage"] for r in points))
    jobs = list(job_inventory(data.status))
    summary["experiments"] = job_summary(jobs)
    write_csv(out / "jobs.csv", jobs)
    write_csv(out / "training_plan.csv", list(training_plan()))
    coverage = list(data.status.values())
    if coverage:
        write_csv(out / "coverage.csv", coverage)
    else:
        (out / "coverage.csv").write_text("study,method,records,expected\n")
    dump(out / "summary.json", summary)
    dump(out / "details.json", data.details)
    html(out, rows, data, titles)
    print("Comparison", summary["statuses"], "performance only", summary["metrics"])
    print(out / "index.html")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="results")
    p.add_argument(
        "--verify-rounding",
        action="store_true",
        help="Verify adjacent-bin dataset discrepancies by digest replay.",
    )
    p.add_argument(
        "--controls-root",
        help="Optional separate directory containing only shared baseline and numerical records.",
    )
    p.add_argument("--out", default="output/report")
    p.add_argument("--reference", default="reference")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--bins", type=int, default=10)
    p.add_argument(
        "--family-panel",
        choices=("core", "balanced", "paper"),
        help="Compute Holm corrections when all keys in this predeclared panel are present.",
    )
    p.add_argument("--no-figures", dest="figures", action="store_false")
    build(**vars(p.parse_args()))
