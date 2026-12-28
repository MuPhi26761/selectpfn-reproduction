// Verify filtering, missing values, schedule selection and text handling offline.
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const {JSDOM,VirtualConsole}=require(require.resolve("jsdom",{
  paths:[path.resolve("tmp/report-check"),process.cwd()]}));
const issues=[],log=new VirtualConsole();
log.on("jsdomError",e=>issues.push(e.message));
const dom=new JSDOM(fs.readFileSync("output/compare/index.html","utf8"),{
  virtualConsole:log,runScripts:"dangerously",url:"https://local.invalid/index.html"});
const {document,Event}=dom.window;
const el=id=>document.getElementById(id),tbl=()=>[...document.querySelectorAll("tbody tr")];
const change=(id,v)=>{el(id).value=v;el(id).dispatchEvent(new Event("input",{bubbles:true}));};
const {rows,labels}=JSON.parse(el("data").textContent);
assert.equal(rows.length,1929);
const expected=JSON.parse(fs.readFileSync("output/verification/record_manifest.json","utf8"));
assert.equal(labels.length,1+expected.secondary.length);
for(const [folder,key,section,method] of [
  ["output/gp-compact","compact_gp","Table 7","gp-25k"],
  ["output/omega-compact","compact_omega","Table 6",null]
]){
  const present=expected.secondary.some(r=>r.report===folder);
  assert.equal(labels.some(([k])=>k===key),present);
  if(present){
    const values=rows.filter(r=>r.section===section&&r.statistic==="estimate"&&r[key+"_value"]!=="");
    assert.ok(values.length>=5);
    assert.ok(values.every(r=>r[key+"_status"]==="reduced"&&r[key+"_n"]===r[key+"_expected"]));
    if(method)assert.ok(values.some(r=>r.row===method));
  }
}
assert.equal(tbl().length,rows.filter(r=>r.section==="Table 1").length);
change("kind","estimate");
change("query","main-0 auprc");
assert.equal(tbl().length,1);
assert.equal(tbl()[0].cells[1].textContent,"0.754");
const r=rows.find(t=>t.section==="Table 1"&&t.row==="main-0"&&t.metric==="auprc"&&t.statistic==="estimate");
for(const [key,caption] of labels){
  change("focus",key);
  assert.equal(document.querySelectorAll("th")[2].textContent,caption);
  assert.equal(tbl()[0].cells[2].title,r[key+"_value"]);
}
change("focus","adapted");change("query","");change("section","");
for(const f of ["agree","diff","yes","no"]){
  change("filter",f);
  const refs=rows.filter(t=>t.kind==="performance"&&t.statistic==="estimate"&&(
    f==="agree"?t.adapted_printed_match==="True":f==="diff"?t.adapted_printed_match==="False":
    f==="yes"?t.adapted_value!=="":t.adapted_value===""));
  assert.equal(tbl().length,refs.length);
}
change("kind","plot");change("filter","");
assert.equal(tbl().length,308);
change("section","Figure 3");
assert.equal(tbl().length,118);
change("query","unlikely <script>");
assert.equal(tbl().length,0);
for(const link of document.querySelectorAll("#shortcuts a")){
  dom.window.location.hash=link.hash;
  dom.window.dispatchEvent(new Event("hashchange"));
  const [section,key]=({"#main":["Table 1","original"],"#gp":["Table 7","compact_gp"],
    "#prior":["Table 6","compact_omega"]})[link.hash];
  assert.equal(el("section").value,section);
  assert.equal(el("focus").value,key);
  assert.ok(tbl().length>0 && tbl().every(line=>line.cells[2].title!==""));
}
assert.deepEqual(issues,[]);
console.log(JSON.stringify({schedules:labels.length,entries:rows.length,filter_checks:4,issues},null,2));
dom.window.close();
