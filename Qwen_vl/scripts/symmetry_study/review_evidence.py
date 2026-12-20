"""Read-only offline viewer for the fixed-coordinate partner experiment."""

import json
import csv
import sys
from pathlib import Path
from verify_stage import read, sha, key

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一坐标，谁在保护首位数字？</title>
<style>
*{box-sizing:border-box}body{max-width:1200px;margin:26px auto;padding:0 16px;background:#f5f5ef;color:#19313a;font:16px/1.55 system-ui,sans-serif}
h1,h2,h3,p{margin:0 0 8px}h1{font-size:clamp(22px,3vw,34px)}h2{font-size:21px}h3{font-size:16px}p,small{color:#51666c}
section{background:white;border:1px solid #d9e1df;border-radius:12px;padding:16px;margin:14px 0;overflow:auto}
.grid,.stats{display:grid;grid-template-columns:1fr 1fr;gap:20px}.stats{grid-template-columns:repeat(4,1fr);gap:14px}.stats div{border-left:3px solid #206a79;padding-left:12px}.stats b{display:block;font-size:24px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0;align-items:center}
button,select{font:inherit;color:inherit;background:white;padding:6px 10px;border:1px solid #9fb8bc;border-radius:6px;cursor:pointer;max-width:100%}
button:hover,button.active{background:#183d46;color:white}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:7px 10px;font-size:15px;border-bottom:1px solid #dee6e7}th{white-space:nowrap}
td span{white-space:nowrap;padding:1px 5px;border-radius:4px;display:inline-block;max-width:240px;overflow:auto;vertical-align:middle;font-variant-numeric:tabular-nums}
.R{background:#e0f3ed;color:#075344}.D{background:#ffeed8;color:#8f3b06}.U,.V{background:#e9e7fc;color:#4e3da2}
svg{display:block;width:100%;max-width:465px;margin:auto}a{color:#226780}tr.sel{background:#f0f5fa}.grid>div{min-width:0}
@media(max-width:780px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}td,th{font-size:14px;padding:5px}section{padding:10px}}
</style>
<h1>固定 AB，改变 A 的数值证据</h1>
<p>同一页只改一个首位数字，X 和 Y 轮流作为接收页。下表每一列都固定 B 和其余 254 格的向量，沿列向下只换 A。</p>
<nav><select id="phase" aria-label="位置"><option>原位</option><option>只移数字</option><option selected>整页左移 8 像素</option><option>只移数字，锁定其余向量</option><option>整页移动，锁定其余向量</option></select></nav>
<section><h2>B 能在多少页带动首位改答？</h2><div class="stats" id="stats"></div><small>分母为 256 张父页。要求自然原答和对应 A 条件下的原答均双对，换 B 后两方向均精确答出供体值。</small></section>
<nav><button id="prev">上一页</button><select id="page" aria-label="父页"></select><button id="next">下一页</button><button id="example">第 2 页 · 四种首位</button><select id="cases" aria-label="同页反转"></select></nav>
<section><h2 id="q"></h2><div id="pics" class="grid"></div><small id="info"></small></section>
<section><h2>逐次回答</h2><p>每格依次列出以 X、Y 为接收页的回答。<span class="R">绿色为接收值</span>，<span class="D">橙色为供体值</span>，<span class="U">紫色为额外数字</span>。灰白为其他答案。</p>
<div id="table"></div><p id="tip"></p></section>
<script>
const D=DATA,el=id=>document.getElementById(id),page=el('page'),phase=el('phase'),examples=el('cases');
const sources={R:'保留首位',M:'擦去首位',L:'擦去末位',H:'等幅扰动（擦首位）',D:'换成供体',S:'等幅扰动（换供体）',U:'额外数字 U',V:'额外数字 V'};
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
D.pages.forEach((p,i)=>page.add(new Option('页 '+i+' · '+p.name,i)));page.value=2;
function render(){
 const i=+page.value,h=phase.selectedIndex,j=h>2?h-2:h,p=D.pages[i],r=p.rows[h],v=p.values,stats=D.stats[h];
 el('stats').innerHTML=['R','M','L','H'].map(a=>'<div>A '+sources[a]+'<b>'+stats.t[a]+' / 256</b></div>').join('');
 examples.replaceChildren(new Option('维持原值 → 跟随供体的 '+stats.examples.length+' 页',''));
 stats.examples.forEach(n=>examples.add(new Option('页 '+n+' · '+D.pages[n].name,n)));
 el('q').textContent=p.question+'　'+v[0]+' ↔ '+v[1];
 el('pics').innerHTML=['x','y'].map((k,n)=>{
 const url=p.files[j+k],x=p.xy[0],y=p.xy[1];
 return '<div><a target="_blank" href="'+url+'">打开原图 '+k.toUpperCase()+'</a><svg viewBox="'+(x-10)+' '+(y-40)+' 332 80"><image href="'+url+'" width="1024" height="1024"/>'+['A','B'].map((t,z)=>'<rect x="'+(x+161)+'" y="'+(y-31+32*z)+'" width="30" height="30" fill="#14698b" fill-opacity=".08" stroke="#14698b"/><text x="'+(x+171)+'" y="'+(y-11+32*z)+'" font-size="14" fill="#14698b">'+t+'</text>').join('')+'</svg></div>'}).join('');
 el('info').textContent='框内字母为示意，原图两格全白。'+(h>2?'其余 254 格的向量恢复为对应接收页的原位值。':'其余 254 格的向量取自当前接收页。');
 const cell=(a,b)=>'<td>'+r[a+b].map((ans,m)=>{const n=v.indexOf(ans);return '<span class="'+(n<0?'other':n===m?'R':n<2?'D':n===2?'U':'V')+'">'+esc(ans||'∅')+'</span>'}).join(' / ')+'</td>';
 el('table').innerHTML='<table><tr><th>A 的来源</th><th>B 保留原值</th><th>B 换成供体</th><th>B 擦去首位</th><th>B 等幅扰动</th></tr>'+Object.keys(sources).map(a=>'<tr class="'+(a==='M'?'sel':'')+'"><th>'+sources[a]+(a==='U'?' '+v[2]:a==='V'?' '+v[3]:'')+'</th>'+['R','D','M','S'].map(b=>cell(a,b)).join('')+'</tr>').join('')+'</table>';
 el('tip').textContent='先看 B 换成供体这一列的前两行，再看 B 擦去首位这一列的最后两行。擦去指用缺少该位的整图重新编码，只移植指定位置的表示。';
}
phase.onchange=page.onchange=render;
el('prev').onclick=()=>{page.selectedIndex=(+page.value+255)%256;render()};
el('next').onclick=()=>{page.selectedIndex=(+page.value+1)%256;render()};
el('example').onclick=()=>{page.value=2;phase.selectedIndex=2;render()};
examples.onchange=()=>{if(examples.value!==''){page.value=examples.value;render()}};render()
</script></html>"""


def build(out):
    summary = read(out / "summary.json")
    for f in ("answers.csv", "cases.json", "freeze.json"):
        assert sha(out / f) == summary["sha256"][f]
    assert sha(out / "panel.json") == read(out / "freeze.json")["panel_sha256"]
    with (out / "answers.csv").open(newline="") as f:
        idx = {key(r): r["answer"] for r in csv.DictReader(f)}
    data = dict(pages=[], stats=[])
    for name in ("O", "N", "W", "Nstar", "Wstar"):
        d = summary["detail"][name]
        data["stats"].append(
            dict(
                t={k: z["t"] for k, z in d["states"].items()},
                examples=d["release_pages"],
            )
        )
    for p in read(out / "panel.json"):
        i = p["page"]
        rows = [
            {
                a + b: [idx[i, h, j, f"a{a}_b{b}"] for j in (0, 1)]
                for a in "RDMLUVHS"
                for b in "RDMS"
            }
            for h in range(5)
        ]
        data["pages"].append(
            dict(
                name=p["names"][p["slots"][0]],
                question=p["questions"][0],
                xy=p["xy"],
                values=p["values"],
                files={k: v["file"] for k, v in p["images"].items()},
                rows=rows,
            )
        )
    (out / "review.html").write_text(
        HTML.replace("D=DATA,", "D=" + json.dumps(data).replace("</", "<\\/") + ",")
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
