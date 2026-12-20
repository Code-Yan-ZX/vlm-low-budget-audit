"""Portable matrix and receipt-level reader for the high-pressure condition."""

from pathlib import Path
import csv
import json
import sys
from study import load, save, digest

HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>21 · 字段数与视觉预算</title>
<style>
*{box-sizing:border-box}body{max-width:1380px;margin:auto;background:#f4f5f1;color:#172f38;padding:20px;font:15px/1.5 system-ui,sans-serif}
h1,h2,p{margin:4px 0 10px}h1{font-size:24px}h2{font-size:18px}header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
section{background:white;padding:16px;border-radius:12px;margin:12px 0}select,button,input{font:inherit;border:1px solid #c4d4d5;border-radius:6px;background:white;padding:5px 8px;color:inherit}button{cursor:pointer}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e5eae7;text-align:left;padding:6px;overflow-wrap:anywhere}
#grid td,#grid th{text-align:center;padding:9px;border:3px solid white}#grid td{font-size:18px;border-radius:9px;cursor:pointer}
#grid td.active{outline:2px solid #183d47;outline-offset:-2px}small,.note{color:#566c72;font-size:13px}
aside,article{display:grid;gap:16px;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}article{grid-template-columns:minmax(0,.87fr) minmax(0,1.13fr)}
canvas{width:100%;display:block}#a td{max-width:135px}#a td:first-child{width:25%}.good{color:#0b6e58}.bad{color:#b3371a}#a tr.sel{background:#e7f3ee}#a tr{cursor:pointer}.header{font-weight:600}
@media(max-width:900px){article,aside{grid-template-columns:100%}body{padding:10px}td{font-size:13px}}
</style><h1>21　字段数与视觉预算</h1>
<p>347 个小票背景 · 每个候选字段都问两遍 · 每对交换前后四答都对才通过</p>
<section><aside><div><nav><select id="rule"></select><select id="base"></select></nav>
<table id="grid"></table><small>点击任一格查看条件。对比时为百分点差，蓝绿色表示左侧规则更高，橙色表示更低。</small></div>
<div><h2 id="title"></h2><table id="info"></table></div></aside></section>
<section><h2>16 字段 × 64 格　逐题查看</h2>
<nav><select id="filter"><option value="all">全部 2,776 对</option><option value="win">跨界切换修复</option><option value="loss">跨界切换损害</option><option value="bind">固定兼顾全对，优先金额全错</option></select>
<button id="prev">上一对</button><button id="next">下一对</button><span id="counter"></span>
<label>背景编号 <input type="number" id="src" min="0" max="346" style="width:72px"></label>
<select id="q"></select><select id="h"><option value="0">交换前</option><option value="1">交换后</option><option value="mask">遮挡定位图</option></select>
</nav>
<article><div><p id="area"></p><canvas width="1024" height="1024" id="img"></canvas>
<small>蓝绿色为实际选区，橙框标出所问金额的候选框。浅线是 32 像素网格。点击右表策略切换选区。</small></div>
<div><p id="meta"></p><table id="a"></table><p class="note">上方主实验与下方事后对照分批解码，固定策略复跑有少量不同。跨界切换复用事后两臂回答。金额中心上下各 9 像素跨越网格行界时优先所问行，其他情况沿用固定轮转。</p><p id="counts"></p></div></article></section>
<script>
const {matrix,rows}=DATA, el=k=>document.getElementById(k);
const names={ask:'优先所问金额',compact:'固定兼顾名称与金额',cover:'固定优先所有金额',focus:'金额优先后兼顾',wrong:'反选搭档金额',split:'总共平分 12 格',top:'原图 Top',top_ask:'原图排名 + 正选',top_cover:'原图排名 + 覆盖',native:'预算内原生整图',plus:'升清整图',full:'完整 1K'};
let n=16,k=64,tags={ask:'优先所问金额',compact:'固定兼顾',cover:'固定优先金额',focus:'金额优先后兼顾',fixed:'固定兼顾复跑',own:'优先所问整行',partner:'优先搭档整行',gate:'跨界切换'};
const pc=x=>(100*x).toFixed(2);for(let a of ['rule','base']){if(a=='base')el(a).add(new Option('显示全对率',''));for(let key in names)el(a).add(new Option(names[key],key))}
el('base').value='compact';
function matrixDraw(){let r=el('rule').value,b=el('base').value,g=el('grid');g.innerHTML='<tr><th>字段数</th><th>64 格</th><th>128 格</th><th>256 格</th></tr>';
for(let i of [2,4,8,16]){let tr=g.insertRow();tr.insertCell().textContent=i;for(let j of [64,128,256]){let td=tr.insertCell(),x=matrix[i+'_'+j].counts,v=x[r].fraction-(b?x[b].fraction:0);
td.textContent=(b&&v>0?'+':'')+pc(v)+(b?'':'%');td.style.background=v<0?'rgba(223,101,46,'+(.08+Math.abs(v)*.62)+')':'rgba(35,158,139,'+(.06+v*.53)+')';if(i==n&&j==k)td.className='active';td.onclick=()=>{n=i;k=j;matrixDraw()}}}
el('title').textContent=n+' 个字段 · '+k+' 个 Token · '+(347*n/2)+' 对';
let c=matrix[n+'_'+k].counts;el('info').innerHTML='<tr><th>策略</th><th>四答全对</th><th>全对率</th><th>逐答准确率</th></tr>';
for(let a of new Set([r,b,'ask','compact','cover','native','plus','full'])){if(!a)continue;let tr=el('info').insertRow();for(let s of [names[a],c[a].pairs,pc(c[a].fraction)+'%',pc(c[a].hits/(694*n))+'%'])tr.insertCell().textContent=s}
}
el('rule').onchange=el('base').onchange=matrixDraw;matrixDraw();
let pos=0,items=[],version=0,selected='gate';function build(){let f=el('filter').value;items=[];for(let s=0;s<rows.length;s++)for(let t=0;t<16;t+=2){let r=rows[s];let hits=a=>r.qa.slice(t,t+2).reduce((acc,q)=>acc+q[a][0][1]+q[a][1][1],0);
if(f=='all'||(f=='win'&&hits('gate')==4&&hits('fixed')<4)||(f=='loss'&&hits('fixed')==4&&hits('gate')<4)||(f=='bind'&&hits('compact')==4&&hits('cover')==0))items.push([s,t])}
pos=0;draw(true)}
function draw(reset){if(!items.length)return;let [s,t]=items[pos],r=rows[s],ver=++version;el('src').value=s;el('counter').textContent=(pos+1)+' / '+items.length;
if(reset){el('q').replaceChildren();for(let q of [t,t+1])el('q').add(new Option(r.labels[q],q))}
let q=+el('q').value,h=el('h').value;location.hash=s+'-'+t;
let a=el('a');a.replaceChildren();function line(label,values,key){let tr=a.insertRow();tr.insertCell().textContent=label;for(let [s,hit] of values){let cell=tr.insertCell();cell.textContent=s;cell.className=hit==null?'header':hit?'good':'bad'}
if(key){if(key==selected)tr.className='sel';tr.onclick=()=>{selected=key;draw(false)}}}
line('字段',[t,t+1,t,t+1].map((v,j)=>[(j<2?'原 ':'换 ')+r.labels[v]]));line('标准金额',[t,t+1,t+1,t].map(v=>[r.values[v]]));
for(let key in tags){if(key=='fixed')line('事后顺序对照',[]);line(tags[key],[r.qa[t][key][0],r.qa[t+1][key][0],r.qa[t][key][1],r.qa[t+1][key][1]],key)}
el('area').textContent=tags[selected]+'　'+r.labels[q]+'　'+(r.cross[q]?'跨行界':'单行内');
el('meta').textContent='第 '+s+' 张 · 字号 '+r.size+' · 行距 '+r.step+' px';
let img=new Image();img.onload=()=>{if(ver!=version)return;let c=el('img').getContext('2d');c.drawImage(img,0,0);c.lineWidth=1;c.strokeStyle='#23323a1f';for(let i=0;i<32;i++)for(let j=0;j<32;j++)c.strokeRect(i*32,j*32,32,32);
let ids=r.sel[q][selected=='gate'?r.cross[q]?'own':'fixed':selected];c.fillStyle='#00ad9766';for(let id of ids)c.fillRect(id%32*32,Math.floor(id/32)*32,32,32);let [x,y,z,b]=r.boxes[q];c.lineWidth=3;c.strokeStyle='#e17720';c.strokeRect(x,y,z-x,b-y);
el('counts').textContent='预留与补足合计 '+ids.length+' 格。原始图、交换图与定位图使用同一组选区。'};img.src=r.images[h].file}
el('next').onclick=()=>{pos=(pos+1)%items.length;draw(true)};el('prev').onclick=()=>{pos=(pos+items.length-1)%items.length;draw(true)};
el('filter').onchange=build;el('q').onchange=el('h').onchange=()=>draw(false);el('src').onchange=e=>jump(+e.target.value,0);
function jump(s,q){el('filter').value='all';build();pos=Math.min(items.length-1,Math.max(0,Math.round(s)*8+Math.floor(q/2)));draw(true)}
let start=location.hash.slice(1).split('-');jump(+start[0]||0,+start[1]||0)
</script></html>"""


def build(out, extra):
    rows = []
    for p in load(extra / "panel.json"):
        if p["n"] != 16:
            continue
        r = {k: p[k] for k in ("images", "boxes", "labels", "values", "size", "step")}
        r["sel"] = p["plans"]["64"]
        r["cross"] = [
            (pt["center"][1] - 9) // 32 != (pt["center"][1] + 8) // 32
            for pt in p["points"]
        ]
        r["qa"] = [{} for _ in range(16)]
        rows.append(r)
    with (out / "choices.jsonl").open() as stream:
        for line in stream:
            z = json.loads(line)
            if z["phase"] or z["page"] % 4 != 3:
                continue
            r = rows[z["page"] // 4]
            for q, s in enumerate(z["plans"]):
                for a in ["ask", "compact", "cover", "focus"]:
                    r["sel"][q][a] = s[a + "_64"]
    for d in (out, extra):
        with (d / "answers.csv").open() as f:
            for s in csv.DictReader(f):
                if s["fields"] != "16" or not s["arm"].endswith("_64"):
                    continue
                r = rows[int(s["source"])]
                q, h = int(s["target"]), int(s["dy"])
                a = s["arm"][:-3]
                if a not in r["sel"][q]:
                    continue
                r["qa"][q].setdefault(a, [None, None])[h] = [s["answer"], int(s["hit"])]
    for r in rows:
        for q, t in enumerate(r["qa"]):
            assert len(t) == 7 and all(all(v) for v in t.values())
            t["gate"] = t["own" if r["cross"][q] else "fixed"]
    payload = dict(rows=rows, matrix=load(out / "paired.json")["cells"])
    (out / "review.html").write_text(
        HTML.replace(
            "DATA", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
        )
    )
    save(
        out / "postcheck.json",
        dict(
            scripts={
                f: digest(Path(__file__).with_name(f))
                for f in [
                    "audit_pressure.py",
                    "audit_pressure_order.py",
                    "view_pressure.py",
                ]
            },
            main={
                f: digest(out / f)
                for f in ["summary.json", "audit.json", "review.html"]
            },
            order={f: digest(extra / f) for f in ["summary.json", "geometry.json"]},
        ),
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
