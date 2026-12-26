// Verify the offline performance comparison and time calculator.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const {JSDOM,VirtualConsole} = require(require.resolve("jsdom",{
  paths:[path.resolve("tmp/report-check"), process.cwd()]}));
const filename = process.argv[2] || "output/verification/a100/index.html";
const issues = [];
const log = new VirtualConsole();
log.on("jsdomError", e => issues.push(e.message));
const page = new JSDOM(fs.readFileSync(filename, "utf8"), {runScripts:"dangerously",virtualConsole:log});
const {document,Event} = page.window;
const id = key => document.getElementById(key);
const rows = [...document.querySelectorAll(".compare")];
assert(rows.length && rows.filter(r=>r.classList.contains("pick")).length===1);
assert(!rows.some(r=>r.hidden));
id("valid").click();
for(const r of rows)assert.equal(r.hidden,r.classList.contains("bad"));
id("valid").click();
assert(!rows.some(r=>r.hidden));
if(id("scenario")){
 const change = (k,v)=>{id(k).value=v;id(k).dispatchEvent(new Event("input"));};
 const initial = id("remaining").textContent;
 assert(initial.includes("unités"));
 change("price","0"); assert(id("remaining").textContent.includes("Vérifier"));
 change("price","3");change("margin","25");change("idle","0");
 assert.equal(id("safety").textContent,"25 %");
 const hours = Number(id("scenario").dataset.hours)*1.25;
 const fmt=new Intl.NumberFormat("fr-FR",{minimumFractionDigits:2,maximumFractionDigits:2});
 assert(id("remaining").textContent.includes(fmt.format(3*hours)+" unités"));
}
assert.deepEqual(issues,[]);
console.log("GPU comparison tested",rows.length,"variants",id("scenario")?"with projection":"without projection");
page.window.close();
