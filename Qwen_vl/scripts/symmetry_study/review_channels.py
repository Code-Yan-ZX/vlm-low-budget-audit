"""Build a local reader with all questions, native crops and exact outputs."""

import csv
import json
import sys
from pathlib import Path

from verify_stage import read, sha, key

TEMPLATE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>字段定位与数值传递 · 第十三组</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1150px;background:#f5f5ef;color:#192f3a;padding:28px;font:16px/1.5 system-ui,sans-serif}
h1{font-size:clamp(22px,4vw,32px);margin:0}h2{font-size:18px}p{color:#54666b;margin:8px 0}small{font-size:13px;color:#566b70}
button,select{background:white;padding:8px;border:1px solid #bac5c7;border-radius:5px;font:inherit;cursor:pointer;max-width:100%}
button:hover{background:#cdebdc}nav{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{background:white;padding:18px;border:1px solid #e1e5dd;border-radius:12px;min-width:0}
table{width:100%;border-collapse:collapse;font-size:14px;margin:12px 0}
td,th{padding:6px 4px;text-align:left;border-bottom:1px solid #e3e7e7;overflow-wrap:anywhere}td:not(:first-child){font:15px ui-monospace,monospace}
.ok{color:#126246;background:#e2f3e7}.rev{color:#8e4407;background:#fff0d7}
svg{display:block;width:100%;background:#fff}.pic{border:1px solid #dee5e4;margin-top:10px;padding:6px}
a{color:#14699b}summary{cursor:pointer}#question{padding:6px 0;font-size:19px;font-weight:600}
@media(max-width:820px){.grid{grid-template-columns:1fr}body{padding:12px}article{padding:12px}}
</style>
<h1>选对了行，能读出对应的数字吗？</h1>
<p id="intro"></p>
<nav><select id="filter" aria-label="筛选"><option value="all">全部题对</option><option value="choose">两次选行正确</option><option value="route">两次定位读数正确</option><option value="value">缺位时两次传值成功</option><option value="thin_transfer">稀疏时双向改答</option><option value="swap">目标区完整时双向改答</option><option value="miss">选行对但未双向读对</option></select>
<button id="prev">上一题</button><select id="case" aria-label="页面与目标"></select><button id="next">下一题</button></nav>
<div id="question"></div><p id="meta"></p>
<div class="grid"><article><h2>01　只让选格决定读哪行</h2>
<p>在上面两版中找名字，选中格用蓝框标出。解码只用下面的无名页，选格图的数字没有进入解码。</p>
<div id="loc"></div><div id="lt"></div></article>
<article><h2>02　只让两格补回被擦掉的数字</h2>
<p>前两版只向接收页提供蓝框两格的编码向量。橙框标出待测位。画面展示原图局部，实际干预发生在编码后。</p>
<div id="val"></div><div id="vt"></div></article></div>
<article style="margin-top:16px"><h2>固定两格，答案还会随其余位置变化吗？</h2>
<p>纵向读同一列，选中两格完全相同。横向读同一行，其余 254 格完全相同。格内为模型实际回答。</p><div class="grid" id="cross"></div><p id="support"></p></article>
<article style="margin-top:16px"><h2>完整问题与整图参照</h2><div id="base"></div><p id="links"></p>
<small>绿色为命中本版，浅橙色为命中另一版。互换行仍按接收页着色，严格互换成功要求原答双绿、互换双橙。所有编号从零开始。被擦掉的内容按页内原位置留白。</small></article>
<script>
const data=DATASET;
const el=id=>document.getElementById(id), select=el('case');
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const total=k=>data.filter(d=>d[k]).length;
el('intro').textContent='64 个题对中，选行双对 '+total('choose')+' 对，无名页读数双对 '+total('route')+' 对，缺位传值双对 '+total('value')+' 对，稀疏时双向改答 '+total('thin_transfer')+' 对。';
function show(){
 const d=data[Number(select.value)], p=d.panel,z=d.policy, t=d.t;
 const x=Math.floor(p.slots[0]/9)*320+32;
 const y=i=>128+p.slots[i]%9*96;
 const crop=(tag,desc,add,rows,edit=[])=>{
  const rect=(k,color)=>'<rect x="'+(k%32*32+1)+'" y="'+(Math.floor(k/32)*32+1)+'" width="30" height="30" fill="'+color+'" fill-opacity=".11" stroke="'+color+'" stroke-width="2"/>';
  return '<div class="pic"><small>'+desc+'</small>'+rows.map(i=>'<svg viewBox="'+x+' '+(y(i)-38)+' 320 76" aria-label="原图局部"><image href="'+p.images[tag].file+'" width="1024" height="1024"/>'+add.map(k=>rect(k,'#1377c4')).join('')+edit.map(k=>rect(k,'#dc710a')).join('')+'</svg>').join('')+'</div>';
 };
 const order=[0,1].sort((i,j)=>y(i)-y(j));
 el('question').textContent=p.questions[t];
 el('meta').textContent='父页 '+p.page+' · 题 '+t+' · '+p.font+' px · '+(p.page<16?'相邻行':'间隔多行')+' · 原题两格 '+z.adds.value.join('、');
 el('loc').innerHTML=crop('D0','D0　未交换名称',z.route[0],order)+crop('D1','D1　仅交换名称',z.route[1],order)+crop('B','B　接收页，两个名称已擦除',[],order);
 el('val').innerHTML=crop('0','X　原值',z.adds.value,[t],z.adds.direct)+crop('Y','Y　更改一位',z.adds.value,[t],z.adds.direct)+crop('M','M　接收页，待测位已擦除',z.adds.value,[t],z.adds.direct);
 function table(title,group,ref=false){
  return '<table><tr><th>条件</th>'+title.map(v=>'<th>'+v+'</th>').join('')+'</tr><tr><td>预期读数</td>'+d.answers[group[0][0]].map(r=>'<td>'+r[1]+'</td>').join('')+'</tr>'+group.map(([k,v])=>'<tr><td>'+v+'</td>'+d.answers[k].map(r=>'<td class="'+(r[2]?'ok':(!ref&&r[3]?'rev':''))+'">'+esc(r[0])+'</td>').join('')+'</tr>').join('')+'</table>';
 }
 el('lt').innerHTML='<p>选中物理行依次为 '+z.rows.map(i=>i===order[0]?'上行':'下行').join('、')+'</p>'+table(['D0','D1'],[['route','问题选格'],['coords','固定均值向量'],['forced','已知正确行'],['conflict','保留原名称'],['identity','每行一格换向量'],['identity_q','原行两格换向量'],['labels','完整名称区移植']]);
 el('vt').innerHTML=table(['X','Y'],[['value','原题两格'],['sham','等剂量扰动'],['coin','随机一侧'],['rest','未选两格'],['edge','改字同侧'],['vertical','改字上下'],['direct','直接补笔画'],['rich','目标区完整'],['swap','目标区完整时互换'],['roll','目标区完整时扰动'],['thin','稀疏上下文'],['thin_swap','稀疏时互换']]);
 el('base').innerHTML=table(['X','交换名称 S','改数 Y'],[['full','完整输入'],['rres','R-res'],['question118','题面升清'],['vz','VisionZip']],true);
 const matrix=(label,a,b)=>'<div><strong>'+label+'</strong><table><tr><th>向量来源</th><th>两格 X</th><th>两格 Y</th></tr>'+[[a,b],[b,a]].map((names,j)=>'<tr><td>其余 '+['X','Y'][j]+'</td>'+names.map(n=>'<td>'+esc(d.answers[n][j][0])+'</td>').join('')+'</tr>').join('')+'</table></div>';
 el('cross').innerHTML=matrix('保留完整目标区','rich','swap')+matrix('仅按重要度保留','thin','thin_swap');
 const kept=z.cores.thin;
 el('support').textContent='稀疏条件中，本题两个改字格保留了 '+z.adds.direct.filter(k=>kept.includes(k)).length+' 个。两题合计四个改字格保留了 '+d.total_kept+' 个。';
 el('links').innerHTML='查看整页　'+Object.entries(p.images).map(([k,r])=>'<a target="_blank" href="'+r.file+'">'+(k==='0'?'X':k)+'</a>').join('　');
 history.replaceState(null,'','#'+select.value);
}
function fill(){
 const k=el('filter').value;
 select.replaceChildren();
 data.forEach((d,i)=>{if(k==='all'||d[k])select.add(new Option('页 '+d.panel.page+' · 题 '+d.t+' · '+d.panel.names[d.panel.slots[d.t]],i))});
 if(!select.length){el('filter').value='all';return fill()}
 show();
}
for(const o of el('filter').options)if(o.value!=='all'&&!total(o.value))o.disabled=true;
el('filter').onchange=fill;select.onchange=show;
for(const [id,inc] of [['prev',-1],['next',1]])el(id).onclick=()=>{select.selectedIndex=(select.selectedIndex+inc+select.length)%select.length;show()};
const first=location.hash?Number(location.hash.slice(1)):data.findIndex(d=>d.thin_transfer&&d.choose);fill();if(first>=0&&first<64){select.value=first;show()}
</script></html>"""


def build(out):
    summary = read(out / "summary.json")
    for f, h in summary["sha256"].items():
        assert sha(out / f) == h
    pages = read(out / "panel.json")
    choices = [json.loads(s) for s in (out / "choices.jsonl").read_text().splitlines()]
    with (out / "answers.csv").open(newline="") as stream:
        idx = {key(r): r for r in csv.DictReader(stream)}
    cards = []
    for i, p in enumerate(pages):
        for t in range(2):
            answers = {}
            for a in summary["arms"]:
                answers[a] = []
                for j in range(3):
                    if (i, t, j, a) in idx:
                        s = idx[i, t, j, a]
                        answers[a].append(
                            [s["answer"], s["gold"], int(s["hit"]), int(s["reverse"])]
                        )
            d = summary["detail"]
            flags = {
                k: [i, t] in d["endpoints"][k]["cases"]
                for k in ("choose", "route", "value")
            }
            cards.append(
                dict(
                    panel=p,
                    total_kept=sum(
                        k in choices[i]["policies"][t]["cores"]["thin"]
                        for z in choices[i]["policies"]
                        for k in z["adds"]["direct"]
                    ),
                    t=t,
                    policy=choices[i]["policies"][t],
                    answers=answers,
                    swap=[i, t] in d["strict_swap_cases"]["swap_strict"],
                    thin_transfer=[i, t] in d["strict_swap_cases"]["thin_swap_strict"],
                    miss=flags["choose"] and not flags["route"],
                    **flags,
                )
            )
    assert (
        len(cards) == 64
        and sum(len(v) for card in cards for v in card["answers"].values()) == 3200
    )
    (out / "review.html").write_text(
        TEMPLATE.replace("DATASET", json.dumps(cards).replace("</", "<\\/"))
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
