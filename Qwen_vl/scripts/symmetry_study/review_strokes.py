"""Render all observed responses with native image coordinates, without a server."""

import json
from pathlib import Path
import sys
from verify_stage import read, sha

HTML = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>上格和下格 · 直接笔画与邻格互换</title>
<style>
body{font:16px/1.54 system-ui,sans-serif;margin:28px auto 70px;max-width:1100px;color:#172e39;background:#f4f5f1;padding:0 15px}*{box-sizing:border-box}
h1{font-size:clamp(23px,3.5vw,33px);margin:0 0 6px}h2{font-size:18px;margin:0 0 10px}p{margin:6px 0;color:#465d67}small{color:#496171}
.card{padding:18px;border-radius:10px;background:white;border:1px solid #d7dfde;margin-top:15px;overflow:auto}
nav{display:flex;gap:9px;flex-wrap:wrap;margin:18px 0}select,button{padding:7px 10px;font:inherit;max-width:100%;background:white;color:inherit;border:1px solid #a5b9bf;border-radius:6px;cursor:pointer}button:hover{background:#e0edf4}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.pic{padding:10px;border:1px solid #dae1e3;border-radius:5px}svg{width:100%;display:block}
td,th{font-size:15px;text-align:left;padding:9px 7px;border-bottom:1px solid #dee4e3}td.num{font:16px ui-monospace,monospace;max-width:180px;overflow-wrap:anywhere}th{white-space:nowrap}table{width:100%;border-collapse:collapse}.strict{color:#914409;background:#fff0d5}.stay{background:#e3f3ed;color:#165342}.muted{color:#6c7780}
@media(max-width:720px){.two{grid-template-columns:auto}body{margin-top:12px}.card{padding:11px}td,th{font-size:13px}}
</style>
<h1>直接保留哪一格，会改变答案吗？</h1>
<p id="intro"></p>
<nav><select id="filter" aria-label="样本筛选"><option value="all">全部样本</option><option value="old">两道旧题</option><option value="new">仅新题</option><option value="any">新题有双向改答</option><option value="none">新题零档双向改答</option><option value="asym">新题上下结果不同</option><option value="fail">新题零档原答未双对</option></select>
<button id="prev">上一题</button><select id="case" aria-label="问题"></select><button id="next">下一题</button></nav>
<section class="card"><h2 id="title"></h2><p id="meta"></p><div class="two" id="pictures"></div><p id="legend"></p></section>
<section class="card"><h2>交换问题选出的两个纯白格</h2><p>每一行只在 256 个位置中改变直接格和替补格。横向比较原答与互换，原版和编辑版分别简写为 X、Y。</p><div id="q"></div><p id="effect"></p></section>
<section class="card"><h2>改用同行剩余两个纯白格</h2><div id="r"></div></section>
<section class="card"><h2>实测参照</h2><div id="ref"></div><p id="cal"></p></section>
<script>
const D=DATASET, levels=['none','upper','lower','both'], names=['不留','仅上','仅下','全留'];
const el=s=>document.getElementById(s),esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const pick=el('case'), f=el('filter');
function allow(d,k){const g=d.groups; if(k==='all')return true;if(k==='old')return d.page<2;if(d.page<2)return false;
 return k==='new'||(k==='any'&&levels.some(l=>g[l+'_q'].strict))||(k==='none'&&g.none_q.strict)||(k==='asym'&&g.upper_q.strict!==g.lower_q.strict)||(k==='fail'&&!g.none_q.both)}
el('intro').textContent='新题 64 对。按不留、仅上、仅下、全留的顺序，问题两格双向改答分别为 '+levels.map(l=>D.filter(d=>d.page>=2&&d.groups[l+'_q'].strict).length).join('、')+' 对。另列两道已见题。';
for(const o of f.options)if(!D.some(d=>allow(d,o.value)))o.disabled=true;
function show(){
 const d=D[+pick.value],z=d.z;
 el('title').textContent=(d.page<2?'已见诊断 · 原页 '+d.old:'新页 '+d.page)+' / 题 '+d.target+'　'+d.question;
 el('meta').textContent='五位数 '+d.values.join(' → ')+'　·　'+(d.digit?'改末位':'改首位')+'　·　按重要度原本会选「'+names[levels.indexOf(d.original)]+'」';
 const box=(n,color)=>'<rect x="'+(n%32*32+1)+'" y="'+(Math.floor(n/32)*32+1)+'" width="30" height="30" fill="'+color+'" fill-opacity=".08" stroke="'+color+'" stroke-width="1.6"/>';
 el('pictures').innerHTML=d.img.map((url,j)=>'<div class="pic"><small>'+['X　原图','Y　仅改一位'][j]+'</small><svg viewBox="'+d.x+' '+(d.y-42)+' 320 84"><image href="'+url+'" width="1024" height="1024"/>'+z.r.map(n=>box(n,'#9ca9af')).join('')+z.q.map(n=>box(n,'#1175be')).join('')+z.direct.map(n=>box(n,'#de7c14')).join('')+'</svg></div>').join('');
 el('legend').textContent='蓝框为问题选格 '+z.q.join('、')+'，灰框为另外两格。橙框内上、下格分别为 '+z.direct.join('、')+'，不保留时各自换成 '+z.fillers.join('、')+'。';
 for(const m of ['q','r']){
 el(m).innerHTML='<table><tr><th>保留</th><th>X 原答</th><th>Y 原答</th><th>X 收 Y</th><th>Y 收 X</th><th>两次互换</th><th>分数移动</th></tr>'+levels.map((l,i)=>{
 const a=d.groups[l+'_'+m],status=a.strict?'跟着两格':a.stay?'跟着原页':a.both?'混合':'原答未双对';
 return '<tr><th>'+names[i]+'</th>'+a.responses.map(v=>'<td class="num">'+esc(v)+'</td>').join('')+'<td class="'+(a.strict?'strict':a.stay?'stay':'muted')+'">'+status+'</td><td class="num">'+a.move.toFixed(2)+'</td></tr>'
 }).join('')+'</table>'}
 el('effect').textContent='使用正确数字前缀，分数移动表示互换后模型对供体数字相对原数字的偏好变化，取两方向平均。正值表示更偏向供体，未必改变自由回答。四档等量扰动的移动为 '+levels.map(l=>d.groups[l+'_q'].noise.toFixed(2)).join('、')+'。';
 el('ref').innerHTML='<table><tr><th>条件</th><th>X</th><th>Y</th></tr>'+Object.entries(d.refs).map(([k,v])=>'<tr><td>'+k+'</td>'+v.map(x=>'<td class="num">'+esc(x)+'</td>').join('')+'</tr>').join('')+'</table>';
 el('cal').textContent='全留时，直接互换两个笔画格后的回答依次为 '+d.groups.direct.responses.slice(2).join('、')+'。';
 history.replaceState(null,'','#'+pick.value);
}
function refresh(){pick.replaceChildren();D.forEach((d,i)=>{if(allow(d,f.value))pick.add(new Option((d.page<2?'旧题 ':'新页 '+d.page+' · '+d.target+'　')+d.name,i))});show()}
f.onchange=refresh;pick.onchange=show;
for(const [k,n] of [['prev',-1],['next',1]])el(k).onclick=()=>{pick.selectedIndex=(pick.selectedIndex+n+pick.length)%pick.length;show()};
const initial=location.hash?+location.hash.slice(1):1;refresh();if(initial>=0&&initial<D.length){pick.value=initial;show()}
</script></html>"""


def build(out):
    for f, h in read(out / "summary.json")["sha256"].items():
        assert sha(out / f) == h
    pages = read(out / "panel.json")
    choices = [
        json.loads(line) for line in (out / "choices.jsonl").read_text().splitlines()
    ]
    cases = read(out / "cases.json")
    idx = {
        (r["page"], r["target"], r["dy"], r["arm"]): r["prediction"]
        for r in map(json.loads, (out / "predictions.jsonl").read_text().splitlines())
    }
    for item in cases:
        i, t = item["page"], item["target"]
        p = pages[i]
        z = choices[i]["plans"][str(t)]
        item.update(
            old=p.get("old_page"),
            z={k: z[k] for k in ("q", "r", "direct", "fillers")},
            img=[p["images"][k]["file"] for k in ("0", "single" + str(t))],
            x=p["slots"][t] // 9 * 320 + 32,
            y=p["slots"][t] % 9 * 96 + 128,
            question=p["questions"][t],
            refs={
                k: [idx[i, t, j, k] for j in (0, 1)]
                for k in ("full", "rres", "question118", "vz")
            },
        )
    assert len(cases) == 66
    (out / "review.html").write_text(
        HTML.replace("DATASET", json.dumps(cases).replace("</", "<\\/"))
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
