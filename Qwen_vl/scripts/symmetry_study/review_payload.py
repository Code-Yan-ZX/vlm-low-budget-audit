"""Build a local, all-pair reader from the sealed predictions and panel."""

import json
import sys
from pathlib import Path

from study import correct, ledger, verify
from payload import changed

out = Path(sys.argv[1]).resolve()
pages = verify(out)
idx = ledger(out, 1408)
cards = []
for p in pages:
    i = p["page"]
    for t, s in enumerate(p["slots"]):
        values = [p["numbers"][s], p["edits"][t]["gold"]]
        z = idx[2 * i, t, 0, "vz"]
        cells = list(changed(out, p, t))
        add = z["adds"]["near"]
        assert not set(cells).intersection(add)
        names = [
            "near",
            "near_swap",
            "near_sham",
            "ring",
            "vz",
            "direct",
            "direct_swap",
        ]
        answers = [
            [idx[2 * i + j, t, 0, a]["prediction"] for j in (0, 1)] for a in names
        ]
        valid = all(correct(answers[0][j], [values[j]]) for j in (0, 1))
        strict = valid and all(correct(answers[1][j], [values[1 - j]]) for j in (0, 1))
        cards.append(
            dict(
                page=i,
                target=t,
                question=p["questions"][t],
                values=values,
                files=[p["images"]["0"]["file"], p["edits"][t]["file"]],
                answers=answers,
                add=add,
                cells=cells,
                valid=valid,
                strict=strict,
            )
        )
assert (
    len(cards),
    sum(c["valid"] for c in cards),
    sum(c["strict"] for c in cards),
) == (64, 31, 7)
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>两格互换 · 64 对原答</title><style>
body{font:16px/1.6 system-ui,sans-serif;margin:auto;max-width:1440px;padding:24px;color:#172840;background:#fafbf9}
h1{font-size:26px;margin:0} h2{font-size:18px} select,button{font:inherit;padding:5px;margin:6px 4px;border:1px solid #aab9c9;border-radius:5px;background:white}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}canvas{width:100%;background:white;outline:1px solid #ccd6df}
table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{padding:5px 10px;border-bottom:1px solid #ced8de;text-align:left;overflow-wrap:anywhere;white-space:pre-wrap}tr:nth-child(3){background:#ddf2eb}
p{margin:8px auto}.blue{color:#095dba}.red{color:#c24426} small{color:#566778}
</style><h1>两格互换能否传递一个数字</h1>
<p>32 页共 64 对。原图和改字图分别作接收图，只有两格换成另一图同一位置的编码向量。31 对在互换前双正确，其中 7 对互换后双向跟随供体。</p>
<select id="group"><option>全部 64 对</option><option>严格双向 7 对</option><option>原本双对但未双向 24 对</option><option>原本未双对 33 对</option></select>
<button id="prev">上一对</button><select id="pick"></select><button id="next">下一对</button>
<h2 id="question"></h2><table id="answers"></table>
<p><b class="blue">蓝框</b>标出被替换的两格，<b class="red">红框</b>标出含改动像素的格子。坐标来自原始 32×32 网格。左右两图分别对应表中 X、Y。</p>
<main><canvas width="1024" height="1024"></canvas><canvas width="1024" height="1024"></canvas></main>
<small>第十一组 · 零起算页号和题号 · 预设干预与原始生成 · 同题两方向共用选区 · 蓝框内像素在两图上完全相同</small>
<script>
const data=DATA, $=id=>document.getElementById(id),pick=$('pick');
const labels=['原值','原格接收','仅换两格','等量扰动','再排一圈','原 VZ','直接对照','直接对照互换'];
let serial=0;
function show(){
 const c=data[Number(pick.value)],id=++serial;
 $('question').textContent=c.question+'　'+(c.strict?'双向跟随供体':c.valid?'原本双对，未双向跟随':'原本未双对');
 let table=$('answers');table.replaceChildren();
 [['条件','接收图 X','接收图 Y'],...[c.values,...c.answers].map((r,i)=>[labels[i],...r])].forEach((row,j)=>{
 let tr=table.insertRow();row.forEach(v=>{let el=document.createElement(j?'td':'th');el.textContent=v;tr.append(el)})});
 document.querySelectorAll('canvas').forEach((canvas,j)=>{
 const ctx=canvas.getContext('2d'),im=new Image();ctx.clearRect(0,0,1024,1024);
 im.onload=()=>{if(serial!==id)return;ctx.drawImage(im,0,0);
 for(const [cells,color] of [[c.cells,'#db4a21'],[c.add,'#006dec']]){
 ctx.lineWidth=3;ctx.strokeStyle=color;for(const k of cells)ctx.strokeRect(k%32*32+1.5,Math.floor(k/32)*32+1.5,29,29)}};
 im.src=c.files[j]});
}
function rebuild(){pick.replaceChildren();data.forEach((c,i)=>{
 if([true,c.strict,c.valid&&!c.strict,!c.valid][$('group').selectedIndex])pick.add(new Option('页 '+c.page+' · 题 '+c.target,i))});show()}
$('prev').onclick=()=>{pick.selectedIndex=(pick.selectedIndex+pick.length-1)%pick.length;show()};
$('next').onclick=()=>{pick.selectedIndex=(pick.selectedIndex+1)%pick.length;show()};
pick.onchange=show;$('group').onchange=rebuild;rebuild();
</script></html>"""
(out / "review.html").write_text(
    html.replace("DATA", json.dumps(cards).replace("</", "<\\/"))
)
