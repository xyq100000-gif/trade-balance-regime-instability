// Exercise the offline file, export and all views. Requires Playwright and Edge or Chrome.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const root = path.resolve(__dirname,"..");
const target = pathToFileURL(path.join(root,"index.html")).href;
const dir = path.resolve(process.argv[2] || "runs/qa-"+Date.now());
fs.mkdirSync(dir,{recursive:true});
const options={headless:true,args:["--disable-background-networking","--disable-gpu"]};
if(process.env.BROWSER_PATH)options.executablePath=process.env.BROWSER_PATH;
else options.channel="msedge";
async function run(){
 const b=await chromium.launch(options);
 try{
   const p=await b.newPage({acceptDownloads:true});
   p.setDefaultTimeout(4000);
   const errors=[];
   p.on("pageerror",e=>errors.push(e.message));
   p.on("request",r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   p.on("console",e=>{if(e.type()==="error")errors.push(e.text())});
   let tests=0;
   const view=async id=>{
      await p.locator('button[data-page="'+id+'"]').click();
      await p.locator('button[data-page="'+id+'"][aria-current]').waitFor();
   };
   const check=async()=>{
     const s=await p.evaluate(()=>({overflow:document.documentElement.scrollWidth-innerWidth,invalid:/undefined|NaN|Infinity|__PAYLOAD__|\[object Object\]/.test(document.body.innerText),missing:!document.querySelector("h1")||![...document.querySelectorAll("main h2")].length,controls:[...document.querySelectorAll("button,select")].filter(e=>e.offsetWidth&&e.getBoundingClientRect().right>innerWidth+1).length}));
     assert.deepEqual(s,{overflow:0,invalid:false,missing:false,controls:0});
     assert.deepEqual(errors,[]);
     tests++;
   };
   const download=async(selector,name)=>{
      const pending=p.waitForEvent("download");
      await p.locator(selector).click();
      const d=await pending;
      const out=path.join(dir,name);
      await d.saveAs(out);assert(fs.statSync(out).size>30);return out;
   };
   for(const width of [1360,1024,768,390,320]){
     await p.setViewportSize({width,height:1000});
     await p.goto(target);await p.reload();
     if(errors.length)throw Error(errors.join(" | "));
     const keys=await p.locator("nav button").evaluateAll(a=>a.map(b=>b.dataset.page));
     assert(keys.length>=3);
     for(const lang of ["en","zh"]){
        if(lang==="zh")await p.locator("#lang").click();
        for(const k of keys){
           await view(k);await check();
           if([1360,390].includes(width)){
              await p.screenshot({path:path.join(dir,[width,lang,k].join("-")+".png"),fullPage:true});
           }
           if(width===1360&&lang==="en"){
              if(await p.locator("#export").count()){
                 const csv=await download("#export",k+".csv");
                 const s=fs.readFileSync(csv,"utf8");
                 assert(!s.includes("undefined")&&!s.includes("[object Object]"));
                 assert(s.trim().split("\n").length>1);
              }
           }
        }
     }
   }
   await p.setViewportSize({width:1270,height:980});await p.goto(target);await p.reload();
   for(const k of await p.locator("nav button").evaluateAll(a=>a.map(b=>b.dataset.page))){
     await view(k);
     const controls=await p.evaluate(()=>[...document.querySelectorAll("main button[data-key]:not(:disabled),main select[data-key] option")].map(el=>[el.dataset.key||el.parentElement.dataset.key,el.dataset.val||el.value,el.tagName==="OPTION"]));
     for(const [key,v,select] of controls){
        if(select)await p.locator('select[data-key="'+key+'"]').selectOption(v);
        else{
           const a=p.locator('button[data-key="'+key+'"][data-val="'+v+'"]');
           if(await a.count()&&await a.isEnabled())await a.click();
        }
        await check();
     }
   }
   const counts=await p.evaluate(()=>{
      const expect=(ok,message)=>{if(!ok)throw Error(message)};
      let visible=0;
      cn=false;
      state.page='deadline';
      for(const r of D.deadlines){
         Object.assign(state,{day:r.day,model:r.model,target:r.target});
         refresh();
         const d=document.querySelector('.tick.current');
         expect(d.innerText.includes(r.cutoff)&&d.querySelector('strong').innerText===fmt(r.updated),'Incorrect dated decision');
         expect(document.querySelector('[data-key=target]').value===r.target,'Month drift');
         const m=document.querySelector('.tip').innerText;
         expect(m.includes(fmt(Math.abs(r.history-r.first))+' → '+fmt(Math.abs(r.updated-r.first))),'Incorrect error');
         visible++;
      }
      state.page='dispatch';
      let checks=0;
      for(const r of D.notice.filter(r=>r.sample==='omit')){
         Object.assign(state,{day:r.day,model:r.model,omit:r.year});
         refresh();
         expect(document.querySelector('.panel:last-child .selected').innerText.includes(fmt(r.reduction_pct,1)+'%'),'Year sensitivity');
         checks++;
      }
      return [visible,checks];
   });
   assert.deepEqual(counts,[564,48]);
   console.log("Checked all 564 displayed decisions and 48 omitted-year scores.");
   assert.deepEqual(errors,[]);
   console.log("Passed",tests,"view/control checks, two languages, five widths and CSV export. No external requests.");
 }finally{await b.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
