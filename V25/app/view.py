"""Make an offline, portable result viewer from one completed V25 solve."""
import json
from pathlib import Path


def render(folder: Path) -> Path:
    def read(name):
        return json.loads((folder / name).read_bytes())

    summary, choices = read("summary.json"), read("choices.json")
    anchor, routes = read("anchor.json"), read("picks/final/route.json")
    final = {r["netname"]: r for r in routes}
    regs = {r["index"]: r["nets"] for r in read("regions.json")}
    info = read("run.json") if (folder / "run.json").exists() else {}
    data = dict(s=summary, c=choices, info=info, plan=choices.get("plan", summary.get("plan", [])),
                a=anchor, b=[final[r["netname"]] for r in anchor], regs=regs)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    result = folder / "result.html"
    result.write_text(PAGE.replace("##RUN##", payload), encoding="utf8")
    return result


PAGE = r"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>V25 배선 결과</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#1b3045;font:14px/1.6 "Malgun Gothic",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:auto;padding:22px}h1,h2,figure,p{margin:0}h1{font-size:24px}h2{font-size:17px}
header,.line,.controls,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px 18px}header,.line{justify-content:space-between}
section{margin:14px 0;background:white;border:1px solid #d5dfe7;border-radius:14px;padding:16px 20px}
.muted,footer{color:#53687c;font-size:13px}.stats,.plots{display:grid;gap:15px;grid-template-columns:repeat(4,minmax(0,1fr))}
.stats strong{display:block;font-size:clamp(18px,2vw,25px);font-weight:600}.stats div:last-child,#saved{color:#007358}
.rule{border-top:1px solid #dde5ec;margin-top:12px;padding-top:10px}.plots{grid-template-columns:1fr 1fr;margin-top:10px}
select{font:inherit;padding:5px;border:1px solid #b9c8d5;border-radius:6px;background:white;color:#1b3045;max-width:100%}
.controls{margin:12px 0}.legend{gap:12px;font-weight:600;font-size:13px}canvas{display:block;width:100%;height:clamp(235px,30vw,360px)}
figure{background:#f8fafc;border:1px solid #dfe7ee;border-radius:8px;overflow:hidden;min-width:0}figcaption{padding:8px 12px;background:#edf3f8;font-weight:600}
#actions{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:5px}#actions span{font-size:13px}
#detail{margin-top:9px}.controls label{display:flex;align-items:center;gap:6px}footer{padding-bottom:15px}
@media(max-width:700px){main{padding:10px}section{padding:12px}.stats{grid-template-columns:1fr 1fr;gap:10px}.plots{grid-template-columns:1fr}h1{font-size:20px}}
</style>
<main>
<header><h1 id="title">V25 배선 결과</h1><div class="muted" id="mode"></div></header>
<section>
<div class="line"><h2>배선 비용</h2><b id="saved"></b></div>
<div class="stats rule" id="stats"></div>
<div class="muted rule">배선 길이 합계(µm) + 25 × 꺾임 수 · 낮을수록 유리 · 초기 복구 해와 V24 경로는 저장된 입력 사용</div>
</section>
<section><div class="line"><h2>영역별 선택</h2><span class="muted" id="time"></span></div>
<div id="actions"></div></section>
<section><div class="line"><h2>초기 복구 해와 최종 배선 비교</h2><div class="legend" id="legend"></div></div>
<div class="controls">
<label>범위 <select id="scope"></select></label>
<label>층 <select id="layer"><option value="">모든 층</option></select></label>
<label>전선 <select id="net"></select></label>
</div>
<div class="plots"><figure><figcaption id="cap0"></figcaption><canvas id="plot0" aria-label="초기 복구 배선도"></canvas></figure>
<figure><figcaption id="cap1"></figcaption><canvas id="plot1" aria-label="최종 결합 배선도"></canvas></figure></div>
<p class="muted" id="detail" aria-live="polite"></p>
</section>
<footer>두 도면은 같은 좌표 범위로 표시합니다. 전선 하나를 선택하면 해당 경로를 확대합니다. 변경 수는 초기 복구 해와 최종 해를 비교한 값으로, V24에서 바뀐 경로도 포함합니다.</footer>
</main>
<script>
"use strict";
const {s,c,info,plan,a,b,regs}=##RUN##;
const $=id=>document.getElementById(id), put=(id,value)=>$(id).textContent=value;
const money=n=>n.toLocaleString("ko-KR",{minimumFractionDigits:2, maximumFractionDigits:2});
const modes={gnn:"GNN",both:"GNN + Qwen3-8B",qwen:"Qwen3-8B",rule:"규칙 기반",fixedB:"C4 고정 규칙"};
put("title","V25 배선 결과 · "+s.id);
put("mode",[c.device,modes[c.mode]||c.mode,["gnn","both","qwen"].includes(c.mode)&&c.round?c.round+"차 가중치":"",
 Number.isFinite(info.elapsed_s)?"총 "+info.elapsed_s.toFixed(2)+"초":"",info.verification==="geometry + integer audit passed"?"이중 검산 통과":""].filter(Boolean).join("  /  "));
const saved=s.v24-s.combined;
put("saved",Math.abs(saved)<1e-6?"V24와 비용 동일":"V24 대비 "+money(Math.abs(saved))+(saved>0?" 절감":" 증가")+" ("+Math.abs(100*saved/s.v24).toFixed(4)+"%)");
for(const [k,t] of [["anchor","초기 복구"],["v24","V24"],["primary","V25 국소 탐색 최저"],["combined","V25 최종 결합"]]){
 const d=document.createElement("div"),v=document.createElement("strong");v.textContent=money(s[k]);d.append(t,v);$("stats").append(d)}
const times=[["영역 선택",c.region_stage_s],["Qwen 준비",c.load_s],["Qwen 추론",c.qwen_s],["배선·재조합",s.actions_and_blend_s]];
put("time",times.filter(x=>Number.isFinite(x[1])).map(([t,n])=>t+" "+n.toFixed(2)+"초").join(" · "));
const layers={m1:"#1862ba",m2:"#008269",m3:"#be5506",m4:"#8745bc"},keys=Object.keys(layers);
for(const l of keys){
 const t=document.createElement("span");t.style.color=layers[l];t.textContent="━ "+l.toUpperCase();$("legend").append(t);
 $("layer").add(new Option(l.toUpperCase(),l))}
const all=a.map((r,i)=>i),diff=(x,y)=>JSON.stringify(x)!==JSON.stringify(y);
const changed=all.filter(i=>keys.some(k=>diff(a[i][k],b[i][k]))),moved=all.filter(i=>diff(a[i].m1[0],b[i].m1[0]));
const groups=[all],scope=$("scope"),layer=$("layer"),net=$("net");scope.add(new Option("전체 "+all.length+"개","0"));
function addGroup(t,ids){if(ids.length)scope.add(new Option(t+" "+ids.length+"개",String(groups.push(ids)-1)))}
addGroup("경로 변경",changed);addGroup("C4 변경",moved);
for(const [i,act] of plan){
 const area="영역 "+i, label={A:"유지",B:"C4 고정 재배선",C:"C4 변경 허용"}[act],row=s.rows.find(r=>r.i===i);
 const el=document.createElement("span");el.textContent=area+" · "+label+(row?" → 비용 "+money(row.objective):"");$("actions").append(el);addGroup(area,regs[i])}
function cost(r){return keys.reduce((z,k)=>z+25*(r[k].length-2)+r[k].slice(1).reduce((sum,[x,y],j)=>sum+Math.hypot(x-r[k][j][0],y-r[k][j][1]),0),0)}
function draw(){
 const single=net.value!=="",ids=single?[Number(net.value)]:groups[+scope.value],active=layer.value?[layer.value]:keys;
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 for(const rows of [a,b])for(const i of ids)for(const k of keys)for(const [x,y] of rows[i][k]){
  x0=Math.min(x,x0);x1=Math.max(x,x1);y0=Math.min(y,y0);y1=Math.max(y,y1)}
 for(const [j,rows] of [a,b].entries()){
  const cv=$("plot"+j),w=cv.clientWidth,h=cv.clientHeight,dpr=Math.min(devicePixelRatio||1,3);
  cv.width=w*dpr;cv.height=h*dpr;const ctx=cv.getContext("2d");ctx.scale(dpr,dpr);
  const scale=Math.min((w-36)/Math.max(1,x1-x0),(h-36)/Math.max(1,y1-y0)),X=x=>w/2+(x-(x0+x1)/2)*scale,Y=y=>h/2-(y-(y0+y1)/2)*scale;
  ctx.lineWidth=single?4:ids.length>100?1.35:2.4;ctx.lineCap="round";ctx.lineJoin="round";
  for(const k of active)for(const i of ids){
   const pts=rows[i][k];ctx.globalAlpha=ids.length>100?.77:1;ctx.strokeStyle=layers[k];ctx.beginPath();
   for(const [x,y] of pts)ctx.lineTo(X(x),Y(y));ctx.stroke();
   if(single)for(const [x,y] of [pts[0],pts.at(-1)]){ctx.fillStyle=layers[k];ctx.beginPath();ctx.arc(X(x),Y(y),4,0,Math.PI*2);ctx.fill()}}
  put("cap"+j,(j?"V25 최종 결합":"초기 복구")+(single?"  ·  전선 비용 "+money(cost(rows[ids[0]])):""))}
 const i=ids[0];put("detail",single?a[i].netname+"  ·  C4 좌표(µm)  ("+a[i].m1[0].join(", ")+") → ("+b[i].m1[0].join(", ")+")  ·  비용 변화 "+money(cost(b[i])-cost(a[i])):
 "표시 중 "+ids.length+"개  ·  전체에서 경로 변경 "+changed.length+"개, 이 중 C4 변경 "+moved.length+"개")}
function nets(){net.replaceChildren(new Option("모두 보기",""));for(const i of groups[+scope.value])net.add(new Option(a[i].netname+(changed.includes(i)?" · 변경":""),i));draw()}
scope.onchange=nets;layer.onchange=net.onchange=draw;window.addEventListener("resize",draw);nets();
</script></html>"""
