"""Build a self-contained local receipt index with clickable panel evidence."""

import json
import sys
from pathlib import Path

HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>19 · 小票总金额</title>
<style>
body{font:15px/1.55 system-ui,sans-serif;background:#f4f4ef;color:#142926;margin:0 auto;padding:18px;max-width:1340px}
header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}h2,p{margin:6px 0}button,select,input{font:inherit;border:1px solid #b0bdb6;background:white;padding:5px 9px;border-radius:6px}
article{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:14px}section{background:white;border-radius:10px;padding:14px;min-width:0}
canvas{width:100%;display:block}#crop{background:#fafaf8}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:left;border-bottom:1px solid #e0e6e3;padding:4px;word-break:break-word;max-width:165px}
.ok{color:#006448}.bad{color:#b33525}.muted{color:#596962;font-size:14px}b{color:#93430a}
@media(max-width:800px){article{grid-template-columns:1fr}}</style>
<header><h2>19　小票总金额</h2><span>347 张 · 2 个位置 · 42 组回答</span></header>
<nav><select id="phase"><option value="0">原位</option><option value="1">平移</option></select>
<select id="filter"><option value="">全部小票</option><option value="one_neighbor">单邻格修好 Top 和 R-res 同错</option><option value="free_AB">双邻格修好同错</option><option value="one_digit">单直接格修好同错</option><option value="two_digit">双直接格修好同错</option><option value="gap_robust">缺口 · 两套补位均严格</option><option value="free_robust">自由 · 两套补位均严格</option><option value="direct_robust">补回 · 两套补位均严格</option><option value="omitted">Top 未选 D/E</option><option value="clear">同值框左边落在 D/E 列且避开 A/B</option></select>
<button id="back">上张</button><button id="next">下张</button><span id="pos"></span>
<label>页码 <input id="page" type="number" min="0" max="346" style="width:66px"></label>
<label><input type="checkbox" id="show">显示 Top 256</label></nav>
<article id="body"><section><div id="meta"></div><canvas id="img" width="1024" height="1024"></canvas>
<p class="muted">橙色 A/B 为预测金额左邻，青色 D/E 为直接候选。蓝色虚线是评分后找到的同值独立文本框，可能有重复或缺失。绿色阴影是普通选格。页码从 0 开始。</p></section>
<section><canvas id="crop" width="960" height="360"></canvas><p id="note"></p><table id="table"></table>
<p class="muted">每组均使用来自同一张图的向量。AB 留两格，AF、AG 只留 A，BF、BG 只留 B，FG 两格都删。绿字为数值命中，红字为未命中。选框与同值框均不能证明实际笔画范围。</p></section></article>
<script>
const data=DATA, el=k=>document.getElementById(k);let list=[],i=0,version=0;
function refresh(){list=data.filter(r=>r.h==el('phase').value&&(!el('filter').value||r.tags.includes(el('filter').value)));i=0;paint()}
function paint(){let r=list[i],v=++version;el('body').style.display=r?'':'none';el('pos').textContent=list.length?(i+1)+' / '+list.length:'无符合项';if(!r)return;
el('page').value=r.page;location.hash=r.page+'-'+r.h;
el('meta').textContent='第 '+r.page+' 页　标准金额 '+r.gold+'　平移 '+r.shift.join(', ')+' px　'+({label:'字段词定位',price:'金额形态定位',fallback:'固定位置兜底'})[r.mode];
el('note').textContent='单格取 '+(r.near?'B / E':'A / D')+'　普通 Top 已选 '+(r.cells.map((k,j)=>r.top.includes(k)?'ABDE'[j]:'').join('')||'无')+'　同值框 '+r.boxes.length+' 个';
const t=el('table');t.replaceChildren();
function line(names,keys){let tr=t.insertRow();names.forEach((s,j)=>{let td=tr.insertCell(),a=keys&&keys[j];td.textContent=a?r.answers[a]||'∅':s;td.className=a?r.hits[a]?'ok':'bad':''})}
line(['普通 Top','单邻格','单直接格','双邻格','双直接格','两远格']);line(Array(6).fill(''),['top','one_neighbor','one_digit','free_AB','two_digit','two_far']);
line(['R-res','题面升清','完整','VisionZip']);line(Array(4).fill(''),['rres','question118','full','vz']);
line(['背景','AB','AF','AG','BF','BG','FG']);for(let [ctx,name] of [['gap','缺口'],['direct','补回'],['free','自由']])for(let k of ['rank','alt'])line([name+(k=='rank'?'①':'②'),'','','','','',''],[null,ctx+'_AB',...['AF','AG','BF','BG','FG'].map(a=>ctx+'_'+k+'_'+a)]);
const pic=new Image();pic.onload=()=>{if(v!==version)return;let c=el('img').getContext('2d');c.drawImage(pic,0,0);
if(el('show').checked){c.fillStyle='#009a5338';for(let k of r.top)c.fillRect(k%32*32,Math.floor(k/32)*32,32,32)}
c.lineWidth=1.5;c.strokeStyle='#304bee';c.setLineDash([4,3]);for(let [x,y,z,w] of r.boxes)c.strokeRect(x,y,z-x,w-y);c.setLineDash([]);
r.cells.forEach((k,j)=>{c.strokeStyle=j<2?'#e16b00':'#009395';c.strokeRect(k%32*32,Math.floor(k/32)*32,32,32)});
let k=r.cells[3],x=Math.min(704,Math.max(0,k%32*32-170)),y=Math.min(904,Math.max(0,Math.floor(k/32)*32-60));
let m=el('crop').getContext('2d');m.imageSmoothingEnabled=false;m.drawImage(el('img'),x,y,320,120,0,0,960,360)};pic.src=r.file}
el('filter').onchange=el('phase').onchange=refresh;el('show').onchange=paint;
el('next').onclick=()=>{if(list.length)i=(i+1)%list.length;paint()};el('back').onclick=()=>{if(list.length)i=(i+list.length-1)%list.length;paint()};
function jump(p,h){el('filter').value='';el('phase').value=h;refresh();i=Math.max(0,Math.min(346,p));paint()}
el('page').onchange=e=>jump(+e.target.value,el('phase').value);let hash=location.hash.slice(1).split('-');jump(+hash[0]||0,+hash[1]||0)
</script></html>"""
out = Path(sys.argv[1])
rows = json.loads((out / "review_data.json").read_text())
(out / "review.html").write_text(
    HTML.replace(
        "DATA", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c")
    )
)
