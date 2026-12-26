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
assert.equal(labels.length,5);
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
assert.deepEqual(issues,[]);
console.log(JSON.stringify({schedules:labels.length,entries:rows.length,filter_checks:4,issues},null,2));
dom.window.close();
