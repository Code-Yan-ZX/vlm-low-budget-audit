"""Build an offline browser for exact-budget removal outcomes."""

import csv
import json
from pathlib import Path
import sys
from verify_stage import read, sha, key

HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>删除 A、B 后，数字还在吗？</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;background:#f5f5ee;color:#15323c;margin:24px auto 70px;max-width:1150px;padding:0 16px}
h1,h2,p{margin:0 0 9px}h1{font-size:clamp(24px,3vw,33px)}h2{font-size:20px}
p,small{color:#486169}nav{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:14px 0}
section{border:1px solid #dae3df;background:white;border-radius:12px;padding:16px;margin:14px 0;overflow:auto}
select,button{cursor:pointer;border:1px solid #a7bdbd;padding:7px 10px;max-width:100%;border-radius:6px;font:inherit;background:white;color:inherit}button:hover,.active{background:#124658;color:white}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.grid>div{min-width:0}
.chart{display:grid;grid-template-columns:84px 1fr 68px;align-items:center;gap:10px;margin:9px 0;font-size:15px}
.track{height:15px;background:#eff1ec;border-radius:2px}.track b{height:100%;display:block;background:#237985}.track b.loss{background:#bb632d}
.big{font-size:28px;display:block;font-weight:650;letter-spacing:-.5px}.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;align-content:center}.metrics>div{padding-left:12px;border-left:3px solid #b8cac5}
table{border-collapse:collapse;width:100%;font-size:15px}td,th{text-align:left;border-bottom:1px solid #e0e7e3;padding:7px 12px;overflow-wrap:anywhere}th{white-space:nowrap}td{font-variant-numeric:tabular-nums}.ok{color:#006352;background:#e5f4ef}.bad{color:#8c3605;background:#fff0db}
svg{display:block;width:100%;max-width:465px;margin:auto}a{color:#1c6685}tr.cur th{background:#e7f3f6}td button{font-size:14px;padding:3px 7px}
@media(max-width:770px){.grid{grid-template-columns:1fr}.metrics{margin:5px 0}.big{font-size:23px}td,th{padding:5px}section{padding:10px}}
</style>
<h1>单删还能读，双删会怎样？</h1>
<p>256 张新合成页，每页两个首位数字版本。每次保留同图的 256 个原生视觉位置。移除一个白格，就补入一个真实候选格。</p>
<nav><select id="phase" aria-label="位置"><option>原位</option><option>仅数字左移 8 像素</option><option selected>整页左移 8 像素</option></select>
<select id="ctx" aria-label="背景"><option value="gap">排除首位变化格</option><option value="direct">补回首位变化格</option><option value="free">其余位置自由排名</option></select>
<select id="fill" aria-label="补位规则"><option value="rank">顺位补格</option><option value="alt">备用补格</option></select><label><input id="blur" type="checkbox"> 轻微模糊</label></nav>
<section><div class="grid"><div id="bars"></div><div class="metrics" id="metrics"></div></div>
<small>单删准确率取两种补位的平均。额外损失为双删损失减两项单删损失。统计要求两版在 AB 和全部单删中都正确，双删至少一版错误。</small></section>
<nav><button id="prev">上一页</button><select id="page" aria-label="页"></select><button id="next">下一页</button><select id="subset" aria-label="仅双删出错的页"></select>
<button id="p1">页 1 · 只剩后四位</button><button id="p139">页 139 · 排名漏选</button></nav>
<section><h2 id="q"></h2><div class="grid" id="pics"></div><p>蓝框为保留的 A、B，灰框为已删位置。首位实际变化格中，绿色表示保留，橙色表示缺失。字母与颜色为叠加标记。</p>
<div id="tab"></div><small>点击组合查看保留区域。F、G 是本图补位格，编号按 32 × 32 网格从左到右、从上到下，自 0 开始。底部列出正常输入参照。</small></section>
<script>
const data=DATA,el=id=>document.getElementById(id),page=el('page'),sub=el('subset'),esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const phases=['O','N','W','O_blur','N_blur','W_blur'],codes=['AB','AF','AG','BF','BG','FG'];
let pick='FG';
data.pages.forEach((p,i)=>page.add(new Option('页 '+i+' · '+p.name,i)));page.value=1;
function render(){
 const h=el('phase').selectedIndex+3*el('blur').checked, c=el('ctx').value, t=c+'_'+el('fill').value, i=+page.value;
 const s=data.summary[phases[h]][t],p=data.pages[i],g=p.rows[h],vals=p.values,phase=h%3;
 const pct=x=>(100*x).toFixed(2)+'%',pp=x=>(100*x).toFixed(2)+' pp';
 el('bars').innerHTML=Object.keys(s.hits).map((a,n)=>'<div class="chart"><span>'+['保留 AB','只留 A','只留 B','双删'][n]+'</span><div class="track"><b class="'+(n===3?'loss':'')+'" style="width:'+pct(s.hits[a]/512)+'"></b></div><strong>'+pct(s.hits[a]/512)+'</strong></div>').join('');
 el('metrics').innerHTML=[['双删损失',pp(s.loss.ci[0])],['额外损失',pp(s.interaction[0])],['仅双删出错的页',s.protected.length+' / 256'],['其中两版都错',s.both_wrong.length+' 页']].map(x=>'<div>'+x[0]+'<span class="big">'+x[1]+'</span></div>').join('');
 sub.replaceChildren(new Option('仅双删出错 · '+s.protected.length+' 页',''));
 s.protected.forEach(n=>sub.add(new Option('页 '+n+' · '+data.pages[n].name,n)));
 el('q').textContent=p.question+'　'+vals.join(' ↔ ');
 const meta=p.plans[phase];
 el('pics').innerHTML=vals.map((v,j)=>{
 const url=p.files[h+('xy'[j])], m=meta[j], xy=p.xy;
 const box=(n,color,letter)=>{const x=n%32*32,y=Math.floor(n/32)*32;return '<rect x="'+(x+1)+'" y="'+(y+1)+'" width="30" height="30" stroke="'+color+'" stroke-width="1.5" fill="'+color+'" fill-opacity=".09"/><text x="'+(x+11)+'" y="'+(y+21)+'" font-size="13" fill="'+color+'">'+letter+'</text>'};
 const kept=m[t][pick];
 return '<div><a href="'+url+'" target="_blank">'+['原图 X','编辑图 Y'][j]+'</a>　Top 256 中的 AB　'+m.top+'　展示 '+pick+'<svg viewBox="'+(xy[0]-10)+' '+(xy[1]-41)+' 330 82"><image href="'+url+'" width="1024" height="1024"/>'+['A','B'].map(a=>box(p.cells[a],pick.includes(a)?'#197092':'#9ca9ab',a)).join('')+p.edits[h].map(n=>box(n,kept.includes(n)?'#0b8559':'#d0670c','')).join('')+'</svg><small>F / G 为 '+m[t].fg.join(' / ')+'</small></div>'
 }).join('');
 const result=arm=>g[arm].map((v,j)=>'<td class="'+(v===vals[j]?'ok':'bad')+'">'+esc(v||'∅')+'</td>').join('');
 el('tab').innerHTML='<table><tr><th>保留组合</th><th>X 的回答</th><th>Y 的回答</th><th>操作</th></tr>'+codes.map((k,n)=>'<tr class="'+(pick===k?'cur':'')+'"><th>'+k+' · '+['保留两格','只留 A','只留 A','只留 B','只留 B','双删'][n]+'</th>'+result(k==='AB'?c+'_AB':t+'_'+k)+'<td><button data-code="'+k+'" class="'+(pick===k?'active':'')+'">查看</button></td></tr>').join('')+Object.entries({top:'普通 Top 256',rres:'R-res 256',question118:'题面升清 289',vz:'VisionZip 256',full:'完整模型'}).map(([k,n])=>'<tr><th>'+n+'</th>'+result(k)+'<td></td></tr>').join('')+'</table>';
 for(const b of document.querySelectorAll('[data-code]'))b.onclick=()=>{pick=b.dataset.code;render()};
}
for(const k of ['page','phase','blur','ctx','fill'])el(k).onchange=render;
sub.onchange=()=>{if(sub.value!==''){page.value=sub.value;render()}};
for(const [id,step] of [['next',1],['prev',-1]])el(id).onclick=()=>{page.value=(+page.value+step+256)%256;render()};
for(const [n,c] of [[1,'gap'],[139,'free']])el('p'+n).onclick=()=>{page.value=n;el('phase').selectedIndex=2;el('blur').checked=false;el('ctx').value=c;el('fill').value='rank';pick='FG';render()};
render();
</script></html>"""


def build(out):
    summary = read(out / "summary.json")
    for f in ("freeze.json", "choices.jsonl", "answers.csv"):
        assert sha(out / f) == summary["sha256"][f]
    assert sha(out / "panel.json") == read(out / "freeze.json")["panel_sha256"]
    data = dict(summary=summary["detail"]["phase"], pages=[])
    with (out / "answers.csv").open(newline="") as f:
        idx = {key(r): r["answer"] for r in csv.DictReader(f)}
    with (out / "choices.jsonl").open() as stream:
        for i, p in enumerate(read(out / "panel.json")):
            plans = []
            cells = p["cells"]
            ab = {cells["A"], cells["B"]}
            for h in range(3):
                plans.append([])
                for j in (0, 1):
                    c = json.loads(next(stream))
                    q = c["selections"]
                    item = dict(
                        top="".join(k for k in "AB" if cells[k] in q["top"]) or "均未选"
                    )
                    for group in ("gap", "direct", "free"):
                        core = set(q[group + "_AB"]) - ab
                        for mode in ("rank", "alt"):
                            label = group + "_" + mode
                            z = item[label] = {}
                            for code in ("AB", "AF", "AG", "BF", "BG", "FG"):
                                arm = (
                                    group + "_AB"
                                    if code == "AB"
                                    else label + "_" + code
                                )
                                z[code] = sorted(
                                    set(q[arm]) & set().union(*p["edits"].values())
                                )
                            z["fg"] = [
                                next(iter(set(q[label + "_A" + k]) - core - ab))
                                for k in "FG"
                            ]
                    plans[-1].append(item)
            rows = [
                {
                    a: [idx[i, h, j, a] for j in (0, 1)]
                    for a in [*q, "full", "rres", "question118", "vz"]
                }
                for h in range(6)
            ]
            data["pages"].append(
                dict(
                    rows=rows,
                    plans=plans,
                    cells=cells,
                    xy=p["xy"],
                    files={k: v["file"] for k, v in p["images"].items()},
                    edits=p["edits"],
                    values=p["values"],
                    question=p["questions"][0],
                    name=p["names"][p["slots"][0]],
                )
            )
    (out / "review.html").write_text(
        HTML.replace(
            "data=DATA,", "data=" + json.dumps(data).replace("</", "<\\/") + ","
        )
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
