"""Offline review of prompts, paired answers, redactions and selected regions."""

import sys
import json
from pathlib import Path
from study import save, load, digest

HTML = """<!doctype html><html lang="zh"><meta charset="UTF-8"><title>20 · 总额与小计</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1460px;font:15px/1.55 system-ui,sans-serif;padding:18px;color:#172e35;background:#f2f5f4}
header,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:0 0 12px}
h2,p{margin:3px 0}article{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:16px}
section{background:white;border-radius:12px;padding:16px;min-width:0}
button,input,select{font:inherit;padding:5px;border:1px solid #b7c2c1;border-radius:5px;background:white;color:inherit}
button{cursor:pointer;padding:5px 12px}button:hover{background:#e1ebed}
canvas{width:100%;display:block}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:4px;border-bottom:1px solid #e0e5e6;text-align:left;max-width:155px;overflow-wrap:anywhere}
td+td{max-width:100px}tr:nth-child(2),tr:nth-child(3),tr:nth-child(5){background:#f1f6f5}
.small{color:#546e74;font-size:14px}.good{color:#096845}.bad{color:#b83226}.cross{color:#993c92;background:#fcf1f9}
#zooms{display:grid;grid-template-columns:1fr 1fr;gap:8px}#zooms div{text-align:center;background:#f4f7f8}
@media(max-width:890px){article{grid-template-columns:100%}}
</style>
<header><h2>20　同页两问与金额交换</h2><span>真实交换 59 条　半合成 347 条</span></header>
<nav><select id="kind"><option value="0">原票</option><option value="1">半合成</option></select>
<select id="filter"><option value="swap">可交换</option><option value="all">全量</option><option value="mirror">正选全对，反选四次全串行</option><option value="w">正选胜过固定双行</option><option value="l">正选输给固定双行</option><option value="miss">至少一处预留未触及金额框</option><option value="benefit">原图排名加预留修好四答</option></select>
<button id="prev">上一张</button><button id="next">下一张</button><span id="pos"></span>
<label>源页 <input type="number" id="num" min="0" max="346" style="width:72px"></label></nav>
<article id="wrap"><section><nav><select id="phase"><option value="0">交换前</option><option value="1">交换后</option><option value="mask">定位时遮挡图</option></select>
<select id="region"><option value="0">总额预留</option><option value="1">小计预留</option><option value="2">两行平分</option><option value="3">双行并集</option><option value="4">隐藏选区</option></select><label><input type="checkbox" id="box" checked>标注金额框</label></nav>
<p id="meta"></p><canvas width="1024" height="1024" id="canvas"></canvas>
<p class="small">蓝绿色为预留格，橙色为总额框，紫色为小计框。虚线框仅用于事后核查。定位时不显示金额。页面编号从 0 开始。</p></section>
<section><div id="zooms"><div>交换前<canvas width="660" height="225" id="before"></canvas></div><div>交换后<canvas width="660" height="225" id="after"></canvas></div></div>
<table id="table"></table>
<p class="small">绿色为命中，紫底为误读成对方金额，红色为其他错误。灰色无可用标签。上方局部依次显示总额行和小计行。原图排名各臂在未遮挡图上补足，定位仍只用遮挡图。</p>
<p class="small" id="qa"></p></section></article>
<script>
let data=DATA,el=k=>document.getElementById(k),list=[],idx=0,epoch=0;
const names={ask:'按问题选行',reverse:'反选另一行',split:'固定平分',both:'固定保留两行',blind:'遮挡图排名',label:'只保字段名',joint:'字段名与金额',locked:'固定244 · 正选',locked_reverse:'固定244 · 反选',locked_split:'固定244 · 平分',top:'普通 Top',top_ask:'原图排名 + 正选',top_reverse:'原图排名 + 反选',top_split:'原图排名 + 平分',vz:'VisionZip',rres:'R-res',question118:'题面升清',full:'完整模型'};
function filter(r){if(r.kind!=el('kind').value)return false;let k=el('filter').value;if(k=='all')return true;if(!r.images['1'])return false;
let ok=a=>r.arms[a].every(x=>x[1]);return {swap:true,mirror:r.mirror,w:ok('ask')&&!ok('both'),l:!ok('ask')&&ok('both'),miss:!r.flags.both_touch,benefit:!ok('top')&&ok('top_ask')}[k]}
function refresh(){idx=0;list=data.filter(filter);paint()}
function paint(){let r=list[idx],ep=++epoch;el('pos').textContent=list.length?(idx+1)+' / '+list.length:'无符合页';el('wrap').style.display=r?'':'none';if(!r)return;
let swap=!!r.images['1'];el('phase').options[1].disabled=!swap;if(!swap&&el('phase').value=='1')el('phase').value='0';
location.hash=r.source+'-'+r.kind;el('num').value=r.source;
el('meta').textContent='第 '+r.source+' 页　'+r.points.map((p,j)=>(j?'小计':'总额')+(p[3]?'已识别':'用兜底位置')).join('　');
el('qa').textContent=r.questions.join('　');let t=el('table');t.replaceChildren();
function line(title,items){let tr=t.insertRow();tr.insertCell().textContent=title;for(let j=0;j<4;j++){let cell=tr.insertCell(),v=items[j];cell.textContent=v?v[0]??'—':'—';if(v)cell.className=v[1]==null?'small':v[1]?'good':v[2]?'cross':'bad'}}
line('读数',[['原总额'],['原小计'],['换后总额'],['换后小计']]);line('标准',r.values.concat(swap?[r.values[1],r.values[0]]:[]).map(x=>[x]));
for(let [a,s] of Object.entries(names))line(s,r.arms[a]);
let img=new Image();img.onload=()=>{if(epoch!=ep)return;let c=el('canvas').getContext('2d');c.drawImage(img,0,0);
let reg=[...r.regions,r.shared,[...new Set(r.regions.flat())],[]][+el('region').value];c.fillStyle='#009ca444';c.strokeStyle='#00878a';c.lineWidth=1;
for(let k of reg){let x=k%32*32,y=Math.floor(k/32)*32;c.fillRect(x,y,32,32);c.strokeRect(x,y,32,32)}
if(el('box').checked){c.setLineDash([4,3]);r.boxes.forEach((b,j)=>{if(!b)return;let [x,y,z,w]=b;c.strokeStyle=j?'#9c2399':'#e25e00';c.lineWidth=2;c.strokeRect(x,y,z-x,w-y)});c.setLineDash([])}};img.src=r.images[el('phase').value].file;
for(let h of [0,1]){let c=el(h?'after':'before').getContext('2d');c.clearRect(0,0,660,225);if(h&&!swap)continue;let v=new Image();v.onload=()=>{if(epoch!=ep)return;for(let q of [0,1]){let b=r.boxes[q],x=b?b[2]:r.points[q][0]+40,y=b?(b[1]+b[3])/2:r.points[q][1];c.drawImage(v,Math.max(0,x-405),y-36,440,72,0,q*114,660,108)}};v.src=r.images[h].file}}
function jump(i,h){el('kind').value=h;el('filter').value=data[347*h+i].images['1']?'swap':'all';list=data.filter(filter);idx=list.findIndex(r=>r.source==i);paint()}
el('filter').onchange=el('kind').onchange=refresh;el('phase').onchange=el('region').onchange=el('box').onchange=paint;
el('prev').onclick=()=>{if(list.length)idx=(idx+list.length-1)%list.length;paint()};el('next').onclick=()=>{if(list.length)idx=(idx+1)%list.length;paint()};
el('num').onchange=e=>jump(Math.min(346,Math.max(0,Math.round(+e.target.value))),+el('kind').value);
let hash=location.hash.slice(1).split('-');jump(hash[0]?+hash[0]:304,+hash[1]||0)
</script></html>"""
out = Path(sys.argv[1])
rows = load(out / "review_data.json")
from audit_realrem import amount  # noqa: E402

for r, p in zip(rows, load(out / "panel.json"), strict=True):
    r["questions"] = p["questions"]
    for a, items in r["arms"].items():
        for i, v in enumerate(items):
            other = r["values"][1 ^ (i % 2) ^ (i // 2)]
            v.append(other is not None and amount(v[0]) == amount(other))
    r["mirror"] = all(v[1] for v in r["arms"]["ask"]) and all(
        v[2] for v in r["arms"]["reverse"]
    )
(out / "review.html").write_text(
    HTML.replace(
        "DATA", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c")
    )
)
save(
    out / "postcheck.json",
    dict(
        scripts={
            f: digest(Path(__file__).with_name(f))
            for f in [
                "audit_receipt_pair.py",
                "follow_receipt_pair.py",
                "view_receipt_pair.py",
            ]
        },
        outputs={
            f: digest(out / f)
            for f in [
                "summary.json",
                "paired.json",
                "audit.json",
                "review_data.json",
                "follow.json",
                "review.html",
            ]
        },
    ),
)
