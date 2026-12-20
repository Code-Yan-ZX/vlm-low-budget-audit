"""Self-contained local dashboard logic with native image crops and the complete raw ledger."""

from pathlib import Path
import sys
import csv
import json
from verify_stage import read, sha, key

TEMPLATE = """<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定 254 格 · 数字移动与搭档效应</title>
<style>
*{box-sizing:border-box}body{max-width:1150px;margin:28px auto 70px;padding:0 18px;background:#f5f5f1;color:#18313a;font:16px/1.5 system-ui,sans-serif}
h1,h2,h3,p{margin:0 0 9px}h1{font-size:clamp(23px,3vw,34px)}h2{font-size:19px}h3{font-size:16px}p,small{color:#506670}
section{background:white;border:1px solid #dbe0dd;border-radius:10px;padding:18px;margin:14px 0;overflow:auto}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid section{min-width:0;margin:0}
nav{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:15px 0}
button,select{padding:7px 10px;border:1px solid #b1bfc1;background:white;color:inherit;border-radius:6px;cursor:pointer;font:inherit;max-width:100%}
button:hover,button.active{background:#173e46;color:white}
table{width:100%;border-collapse:collapse}th,td{padding:7px 5px;border-bottom:1px solid #e1e7e4;text-align:left;font-size:14px}
td{font-variant-numeric:tabular-nums;overflow-wrap:anywhere}th{white-space:nowrap}.good{color:#8e420b;background:#fff0d6}.keep{color:#05624d;background:#e1f3ec}
svg{display:block;width:100%}a{color:#215492}.stat{display:grid;grid-template-columns:80px minmax(0,1fr) 84px;gap:9px;align-items:center;margin:8px 0;font-size:14px}.track{height:13px;background:#eff2f2;border-radius:3px}.track b{display:block;height:100%;border-radius:3px}.stat strong{text-align:right;white-space:nowrap}
@media(max-width:790px){.grid{grid-template-columns:minmax(0,1fr)}nav{gap:6px}button,select{font-size:14px}body{padding:0 10px}section{padding:12px}td,th{font-size:13px}}
.grid{grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.grid section{padding:12px}body{max-width:1310px}
small{display:block}.stat{grid-template-columns:75px minmax(0,1fr) 76px}
@media(max-width:980px){.grid{grid-template-columns:minmax(0,1fr)}}
</style>
<h1>只移数字，还是整页移动？</h1>
<p>256 张新父页，每次保留同一组 254 个位置和两个白格。原答两版都对，互换后又都精确输出对方的五位数，才计为严格传值。</p>
<section><h2>固定 BC，改首位时只换 B，改末位时只换 C</h2><div id="bars" class="grid"></div><small>每行分母为 256。切换下方的锁定选项可查看另外 254 个位置恢复原位向量后的结果。</small></section>
<nav><button id="prev">上一页</button><select aria-label="父页" id="page"></select><button id="next">下一页</button><button id="f">改首位</button><button id="l">改末位</button><select id="pair" aria-label="组合"></select><label><input type="checkbox" id="lock"> 同时锁定 254 格向量</label></nav>
<nav><button id="eg">页 26 · 搭档效应</button><select id="examples" aria-label="严格案例"></select></nav>
<h2 id="q"></h2><p id="note"></p>
<p>数字左侧的上、下格分别是 A、B，右侧是 C、D。蓝框为保留的白格，橙框为直接改字格。图片展示邻格表示的来源。</p>
<div class="grid"><section id="v0"></section><section id="v1"></section><section id="v2"></section></div>
<section><h2>在同一页换搭档</h2><p>点击表中组合，查看上方回答。每组依次展示双换和两种单换。若左侧同时保留 A 和 B 会怎样？比较 AB、AC、BC 三行。</p><div id="tbl"></div></section>
<script>
const D=DATA; const codes=['AB','AC','AD','BC','BD','CD'],el=id=>document.getElementById(id),pick=el('page'),pair=el('pair');
let end='f'; const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function outcome(d,k,j){
 const g=d.ans[k], x=d.gold;
 if(g[0]!==x[0]||g[1]!==x[1])return '原答未双对';
 const a=g[j],b=g[j+1];
 return a===x[1]&&b===x[0]?'跟替换格':a===x[0]&&b===x[1]?'跟原页':'混合';
}
function cell(d,k,j){const label=outcome(d,k,j);return '<td class="'+(label==='跟替换格'?'good':label==='跟原页'?'keep':'')+'">'+label+'</td>'}

const labels=['原位','只移目标数字','整页移动'],lock=el('lock'),samples=el('examples');
D.forEach((p,i)=>pick.add(new Option('页 '+i+' · '+p.name,i)));
codes.forEach(k=>pair.add(new Option('组合 '+k,k)));pick.value=26;pair.value='AB';
function render(){
 const hs=lock.checked?[0,3,4]:[0,1,2], avail=lock.checked?['AB','AC','BC']:codes;
 for(const opt of pair.options)opt.disabled=!avail.includes(opt.value);
 if(!avail.includes(pair.value))pair.value='BC';
 const p=D[+pick.value],k=pair.value,ds=hs.map(h=>p.rows[h][end]);
 el('bars').innerHTML=hs.map((h,b)=>'<div><h3>'+labels[b]+'</h3>'+['f','l'].map(e=>{
 const n=D.filter(p=>outcome(p.rows[h][e],'BC',e==='f'?4:6)==='跟替换格').length;
 return '<div class="stat"><span>'+ (e==='f'?'改首位':'改末位')+'</span><div class="track"><b style="width:'+n/256*100+'%;background:'+(e==='f'?'#236596':'#c87527')+'"></b></div><strong>'+n+' / 256</strong></div>'
 }).join('')+'</div>').join('');
 el('q').textContent=p.question+'　'+ds[0].gold.join(' ↔ ');
 el('note').textContent=lock.checked?'254 格使用各自原位的编码向量，只有两个白格来自移动后的图像。此处测了 AB、AC、BC。':'固定 254 个坐标，各自使用当前图像的编码向量。移动距离为向左 8 像素。';
 for(const e of ['f','l'])el(e).classList.toggle('active',end===e);
 for(const h of [0,1,2]){
  const d=ds[h],a=d.ans[k],box=(n,color)=>'<rect x="'+(32*(n%32)+1)+'" y="'+(32*Math.floor(n/32)+1)+'" width="30" height="30" fill="'+color+'" fill-opacity=".09" stroke="'+color+'" stroke-width="1.6"/>';
  const picture=(tag,label)=>'<svg viewBox="'+(p.xy[0]-8)+' '+(p.xy[1]-39)+' 334 78"><image href="'+p.files[h+tag]+'" width="1024" height="1024"/>'+Object.entries(p.cells).map(([c,n])=>box(n,k.includes(c)?'#1774ae':'#aab4b9')).join('')+d.edits.map(n=>box(n,'#d7761b')).join('')+'</svg>';

  el('v'+h).innerHTML='<h2>'+labels[h]+'</h2>'+picture('x')+picture(end)+'<table><tr><th>操作</th><th>原图 X</th><th>编辑图 Y</th><th>判读</th></tr>'+['原答','换两格','只换 '+k[0],'只换 '+k[1],'扰动'].map((label,j)=>'<tr><th>'+label+'</th><td>'+esc(a[2*j])+'</td><td>'+esc(a[2*j+1])+'</td>'+(j?cell(d,k,2*j):'<td>—</td>')+'</tr>').join('')+'</table><a href="'+p.files[h+'x']+'" target="_blank">原图</a>　<a href="'+p.files[h+end]+'" target="_blank">编辑图</a>';
 }
 el('tbl').innerHTML='<table><tr><th>组合</th>'+['原位','仅数字','整页'].map(s=>['双换','第 1 格','第 2 格'].map(t=>'<th>'+s+' · '+t+'</th>').join('')).join('')+'</tr>'+avail.map(c=>'<tr><td><button data-c="'+c+'" class="'+(c===k?'active':'')+'">'+c+'</button></td>'+ds.map(d=>[2,4,6].map(j=>cell(d,c,j)).join('')).join('')+'</tr>').join('')+'</table>';
 for(const btn of document.querySelectorAll('[data-c]'))btn.onclick=()=>{pair.value=btn.dataset.c;render()};
}
samples.add(new Option('跳到整页移动的严格搭档案例',''));
D.forEach((p,i)=>{const d=p.rows[2].f;if(outcome(d,'AB',2)==='跟替换格'&&[4,6].every(j=>outcome(d,'AB',j)==='跟原页')&&['AC','BC'].every(c=>outcome(d,c,4)==='跟替换格'))samples.add(new Option('页 '+i+' · '+p.name,i))});
pick.onchange=pair.onchange=lock.onchange=render;
function jump(i){pick.value=i;end='f';lock.checked=false;pair.value='AB';render()}
el('eg').onclick=()=>jump(26);samples.onchange=()=>{if(samples.value!=='')jump(samples.value);samples.value=''};
for(const e of ['f','l'])el(e).onclick=()=>{end=e;render()};
for(const [k,n] of [['prev',-1],['next',1]])el(k).onclick=()=>{pick.selectedIndex=(pick.selectedIndex+n+256)%256;render()};render();
</script></html>"""


def build(out):
    s = read(out / "summary.json")
    for f in ("answers.csv", "cases.json", "freeze.json"):
        assert sha(out / f) == s["sha256"][f]
    with (out / "answers.csv").open(newline="") as stream:
        idx = {key(r): r for r in csv.DictReader(stream)}
    data = []
    pages = read(out / "panel.json")
    for p in pages:
        t = p["slots"][0]
        data.append(
            dict(
                name=p["names"][t],
                question=p["questions"][0],
                xy=p["xy"],
                cells=p["cells"],
                files={a: b["file"] for a, b in p["images"].items()},
                rows=[{} for _ in range(5)],
            )
        )
    for r in read(out / "cases.json"):
        i, h, tag = r["page"], r["phase"], r["edit"]

        def pair(a):
            return [idx[i, h, j, tag + "_" + a]["answer"] for j in (0, 1)]

        gold = [idx[i, h, j, tag + "_BC"]["gold"] for j in (0, 1)]
        ans = {}
        for k, v in r["pairs"].items():
            ans[k] = sum(
                (
                    pair(k + suffix)
                    for suffix in ("", "_swap", "_" + k[0], "_" + k[1], "_sham")
                ),
                [],
            )
            assert (ans[k][:2] == gold) == bool(v["both"])
            for n, name in enumerate(("strict", "one", "two", "sham"), 1):
                assert (
                    ans[k][:2] == gold and ans[k][2 * n : 2 * n + 2] == gold[::-1]
                ) == bool(v[name])
        data[i]["rows"][h][tag] = dict(
            gold=gold,
            edits=pages[i]["edits"][h if h < 3 else h - 2][tag],
            ans=ans,
            pos=pair("positive_swap") if h < 3 else [],
        )
    (out / "review.html").write_text(
        TEMPLATE.replace("DATA;", json.dumps(data).replace("</", "<\\/") + ";")
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    build(out)
