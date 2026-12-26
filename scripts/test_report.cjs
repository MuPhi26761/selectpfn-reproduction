// Run against our own generated offline HTML only. No external resources are fetched.
const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const {JSDOM, VirtualConsole}=require(require.resolve("jsdom",{
  paths:[path.resolve("tmp/report-check"),process.cwd()]}));
const root=path.resolve(process.argv[2]||"output/report");
const summary=JSON.parse(fs.readFileSync(path.join(root,"summary.json"),"utf8"));
const issues=[];
const log=new VirtualConsole();
log.on("jsdomError",err=>issues.push(err.message));
const dom=new JSDOM(fs.readFileSync(path.join(root,"index.html"),"utf8"),{
  virtualConsole:log,runScripts:"dangerously",url:"https://report.invalid/index.html#t16"});
const {document,Event}=dom.window;
const $=sel=>document.querySelector(sel);
const $$=sel=>Array.from(document.querySelectorAll(sel));
const all=$$("tr[data-kind]");
const visible=()=>all.filter(r=>!r.hidden);
const filter=(id,val)=>{
  const field=$("#"+id);
  field.value=val;
  field.dispatchEvent(new Event('input',{bubbles:true}));
};
assert.deepEqual(issues,[]);
assert.equal($("#t16").open,true);
assert.equal($("#filters").hidden,false);
assert.equal(all.length,summary.entries);
assert.equal(visible().length,1465);
assert.equal($$("details.targets").length,19);
for (const [status,n] of Object.entries(summary.statuses)){
  filter("status",status);
  assert.equal(visible().length,n);
  assert.ok(visible().every(r=>r.dataset.status===status));
  for (const [kind,obj] of [["performance",summary.metrics],["count",summary.counts]]) {
    filter("kind",kind);
    assert.equal(visible().length,obj[status]||0);
  }
  filter("kind","");
}
$("#clear").click();
filter("search","HSIC   auprc");
assert.ok(visible().length>0);
assert.ok(visible().every(r=>r.textContent.includes("hsic")&&
  (r.textContent.includes("auprc")||r.closest("details").id==="t16")));
assert.ok(visible().some(r=>r.closest("details").id==="t16"));
filter("stat","estimate");
assert.ok(visible().every(r=>r.cells[2].textContent==="estimate"));
const narrowed=visible().length;
filter("search","unmatched-sentinel");
assert.equal(visible().length,0);
assert.equal($("#visible").textContent,"0 entries");
$("#clear").click();
assert.equal(visible().length,1465);
assert.ok($$("details.targets").every(g=>!g.hidden&&!g.open));
assert.ok(!$("#specification").hidden);
const imgs=$$("img");
for (const a of $$("a[href],img[src]")){
  const url=a.getAttribute("href")||a.getAttribute("src");
  if (url.startsWith("#"))assert.ok($(url),url);
  else if (!url.startsWith("http"))assert.ok(fs.existsSync(path.resolve(root,url)),url);
}
assert.deepEqual(issues,[]);
console.log(JSON.stringify({entries:all.length,groups:19,images:imgs.length,hsic_estimates:narrowed,
  status:true,kind:true,reset:true,search:true,links:true,errors:issues},null,2));
dom.window.close();
