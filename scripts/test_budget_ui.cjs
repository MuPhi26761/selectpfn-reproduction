// Smoke-test our own generated dashboard in a local JS DOM.
const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {JSDOM,VirtualConsole}=require(require.resolve("jsdom",{
  paths:[path.resolve("tmp/report-check"),process.cwd()]}));
const root=path.resolve(process.argv[2]||"output/budget");
const raw=JSON.parse(fs.readFileSync(path.join(root,"report/panel_summary.json"),"utf8"));
const issues=[],log=new VirtualConsole();
log.on("jsdomError",e=>issues.push(e.message));
const dom=new JSDOM(fs.readFileSync(path.join(root,"index.html"),"utf8"),{
   virtualConsole:log,runScripts:"dangerously",url:"https://panel.invalid/index.html"});
const {document,Event}=dom.window;
const $=q=>document.querySelector(q);
const all=Array.from(document.querySelectorAll("#jobs tbody tr"));
const inventory=JSON.parse(fs.readFileSync(path.join(root,"../verification/models-budget.json"),"utf8")).runs;
if($("#exp-study")){
  const data=JSON.parse($("#exp-data").textContent);
  const select=(id,value)=>{
    $(id).value=value;
    $(id).dispatchEvent(new Event("change",{bubbles:true}));
  };
  for(const [study,measures] of Object.entries(data.values)){
    select("#exp-study",study);
    for(const [metric,expected] of Object.entries(measures)){
      select("#exp-metric",metric);
      const rows=[...document.querySelectorAll("#exp-table tbody tr")];
      assert.equal(rows.length,expected.length);
      assert.equal(rows[0].cells[5].textContent,"—");
      for(const [i,row] of rows.entries()){
        assert.equal(row.cells[4].textContent,expected[i].score.toFixed(5));
        assert.equal(Number(row.cells[2].textContent.replaceAll(",","")),expected[i].n);
        if(i)assert.equal(Number(row.cells[5].textContent),Number(expected[i].delta.toFixed(5)));
      }
      assert.ok($("#exp-annotation").textContent.includes(expected.at(-1).score.toFixed(5)));
    }
  }
}
const saved=Array.from(document.querySelectorAll("details tbody tr")).filter(r=>inventory[r.cells[0].textContent]);
assert.equal(saved.length,Object.keys(inventory).length);
if(raw.seed_selection){
  const seeds=Array.from(document.querySelectorAll("#seeds tbody tr"));
  assert.equal(seeds.length,raw.seed_metrics);
  assert.equal(Number(seeds[0].cells[1].textContent.replaceAll(",","")),raw.seed_selection.datasets);
  assert.ok(raw.seed_selection.agree>=raw.seed_selection.all_empty);
}
if(document.querySelector("#sections")){
  const sections=Array.from(document.querySelectorAll("#sections tbody tr"));
  assert.equal(sections.length,27);
  assert.equal(sections.slice(0,20).reduce((v,row)=>v+Number(row.cells[2].textContent.split("/")[1]||0),0),848);
  assert.equal(sections.slice(20,26).reduce((v,row)=>v+Number(row.cells[2].textContent.split("/")[1]),0),190);
}
for(const row of saved){
  const run=inventory[row.cells[0].textContent];
  const state=Object.values(run.states).find(s=>s.step===run.last.step);
  const devices=Array.from(new Set(state.history.map(h=>h.device.toUpperCase()))).join(" / ");
  assert.equal(row.cells[7].textContent,devices);
  assert.ok(Math.abs(Number(row.cells[8].textContent.replaceAll(",",""))-run.last.seconds/60)<=0.051);
}
const visible=()=>all.filter(x=>!x.hidden).length;
const edit=(id,text)=>{
  const e=$("#"+id);
  e.value=text;
  e.dispatchEvent(new Event("input",{bubbles:true}));
};
assert.equal(all.length,raw.model.jobs+raw.control.jobs);
assert.equal(visible(),all.length);
assert.equal($("#shown").textContent,all.length+" jobs shown");
edit("query","KnockOff");
assert.equal(visible(),4); // Three paired statistics plus the exact sign check
edit("query","unmatched record");
assert.equal(visible(),0);
edit("query","");
edit("state","Complete");
assert.equal(visible(),raw.model.complete+raw.control.complete);
edit("state","");
assert.equal(visible(),all.length);
const first=$("#plan").textContent;
assert.match(first,/^58 whole/);
edit("units", "0.01");
assert.match($("#plan").textContent,/No training time/);
edit("rate","0");
assert.match($("#plan").textContent,/valid amounts/);
edit("rate","1.32");edit("units","1.5");
assert.equal($("#plan").textContent,first);
assert.equal($("#model").options.length,17);
const projection=()=>$("#projection").textContent;
assert.match(projection(),/Enter seconds per update/);
edit("pace","2");
assert.match(projection(),/1,740 of 4,000.*2\.93 units/);
edit("step","3900");
assert.match(projection(),/100 more updates.*4,000 of 4,000.*0\.07 units/);
edit("model","omega-03-1");
assert.match(projection(),/between 0 and 2000/);
edit("step","2000");
assert.match(projection(),/Training is complete/);
edit("model","large");
assert.match(projection(),/3,740 of 6,000/);
edit("rate","0");
assert.equal(projection(),"");
const summaryLink = document.querySelector('a[href="../verification/a100/allowance.json"]');
assert.ok(summaryLink, "Expected a portable estimate");
assert.ok(!document.querySelector('a[href$="/budget_usage.json"],a[href$="/colab_usage.csv"]'));
for(const a of document.querySelectorAll("a")){
  const target=path.resolve(root,a.getAttribute("href"));
  assert.ok(target.startsWith(process.cwd()+path.sep)&&fs.existsSync(target),target);
}
assert.deepEqual(issues,[]);
console.log(JSON.stringify({jobs:all.length,complete:raw.model.complete+raw.control.complete,
  checkpoints:saved.length,filter_cases:4,allowance_checks:4,projection_checks:8,links:document.querySelectorAll("a").length,issues},null,2));
dom.window.close();
