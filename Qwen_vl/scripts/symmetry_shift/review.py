"""Build an offline case viewer from the sealed panel and scored answers."""
import csv
import json
import sys
from html import escape
from pathlib import Path

from design import ARMS, SHIFTS, digest

LABELS = dict(full='完整模型',rres='整图 512',question118='升清 544',visionzip='VisionZip',
              digits='补数字',label='补名称',random='随机补')
STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1240px;padding:32px 3%;font:15px/1.55 system-ui,sans-serif;
color:#183344;background:#f3f6f7}header{font-size:13px;letter-spacing:.08em;color:#4b6b77}h1{margin:8px 0}
table{width:100%;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{max-width:210px;overflow-wrap:anywhere;padding:8px;border-bottom:1px solid #e1e8eb;text-align:center;white-space:nowrap}
th{font-size:13px;color:#526371}tr td:first-child{text-align:left}summary{cursor:pointer;padding:12px}
details{background:white;border-radius:8px;margin:9px auto;border:1px solid #dce6e9}
p{color:#3c5766}a{color:#095c98;text-decoration:none}small{color:#486475}
td.wrong{min-width:82px;white-space:normal}.correct{color:#15695b}.wrong{color:#9f3924;background:#fff0ea}section{overflow:auto}
figure{margin:0;min-width:276px;flex:1 0 30%}figcaption{font-size:13px;text-align:center}
.row{display:flex;gap:8px;flex-wrap:wrap}.case{padding:14px;border-top:1px solid #dce6e9}
b{color:#103a56}.key{color:#036a70}.accent{color:#9d4700}summary span{margin-left:22px}
svg{width:100%;display:block}label{cursor:pointer;display:inline-block;margin:4px 18px 4px 0}
body:has(#hide:checked) .marks{display:none}body:has(#changes:checked) details.stable{display:none}
"""


def picture(p,slot,r,dy):
    x = 54+476*p['column']
    y = p['boxes'][slot][0][1]+dy-12
    src = p['images'][str(dy)]['file']
    pieces = [f'<figure><a href="{src}"><svg viewBox="{x} {y} 440 64" role="img" aria-label="向下移动 {dy} 像素">',
              f'<image href="{src}" x="0" y="0" width="1024" height="1024"/>','<g class="marks">']
    for i in range(y//32,(y+63)//32+1):
        for j in range(x//32,(x+439)//32+1):
            idx = i*32+j
            rect = f'<rect x="{j*32}" y="{i*32}" width="32" height="32"'
            if idx in r['visionzip']['dominant']:
                pieces.append(rect+' fill="#0b9586" fill-opacity=".24"/>')
            pieces.append(rect+' fill="none" stroke="#5f7282" stroke-opacity=".4" stroke-width=".65"/>')
            if idx in r['digits']['add'][:r['digits']['direct']]:
                pieces.append(rect+' fill="none" stroke="#db6900" stroke-width="2"/>')
    pieces.append(f'</g></svg></a><figcaption>↓ {dy} px　<a href="{src}">查看整图 ↗</a></figcaption></figure>')
    return ''.join(pieces)


def main(out):
    report = json.loads((out/'summary.json').read_text())
    for name in ('answers.csv','predictions.jsonl','freeze.json'):
        assert digest(out/name)==report['sha256'][name]
    pages = json.loads((out/'panel.json').read_text())
    raw = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    preds = {(r['page'],r['target'],r['dy'],r['arm']):r for r in raw}
    with (out/'answers.csv').open() as f:
        idx = {(int(r['page']),int(r['target']),int(r['dy']),r['arm']):r for r in csv.DictReader(f)}
    html = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>位置与视觉格子 · 逐题复核</title><style>{STYLE}</style><body>',
            '<header>路线 A　/　QWEN3-VL-8B　/　2026-12-16</header><h1>同一个数字，换个位置还能读对吗？</h1>',
            '<p>32 张新合成表格，每页两个问题。每列位移下有 64 题。相邻翻转按 0 与 16、16 与 32 两对分别计数，整格翻转比较 0 与 32。翻转只看对错是否改变。</p>',
            '<section><table><tr><th>条件<th>原位<th>下移 16<th>下移 32<th>正确率<th>相邻翻转<th>整格翻转<th>三次全对</tr>']
    for a in ARMS:
        s = report['arms'][a]
        html.append(f'<tr><td>{LABELS[a]}'+''.join(f'<td>{v}/64' for v in s['by_dy'])+
                    f'<td>{s["hits"]/192:.1%}<td>{sum(s["adjacent"])}/128<td>{s["whole"]}/64<td>{s["all3"]}/64</tr>')
    html.extend(['</table></section><h2>逐页核对</h2>',
                 '<p>两条记录按题目分别展示。<b class="key">青色</b>标出原 VisionZip 直接保留格，<b class="accent">橙框</b>标出补数字时额外直接保留的目标格。点击局部图查看完整输入。✓ 与 × 表示回答对错。三个干预均使用已知位置。</p>',
                 '<label><input type="checkbox" id="changes"> 只看 VisionZip 对错翻转页</label><label><input type="checkbox" id="hide"> 隐藏网格与标记</label>'])
    for p in pages:
        i = p['page']
        bits = [[int(idx[i,t,d,'visionzip']['hit']) for d in SHIFTS] for t in (0,1)]
        hits = {a:sum(int(idx[i,t,d,a]['hit']) for t in (0,1) for d in SHIFTS) for a in ARMS}
        change = any(len(set(b))>1 for b in bits)
        html.append(f'<details class="{"flip" if change else "stable"}"><summary><b>第 {i:02} 页　字号 {p["font"]}</b>'+
                    ''.join(f'<span>{LABELS[a]} {hits[a]}/6</span>' for a in ARMS[3:])+
                    ('<span class="accent">有翻转</span>' if change else '')+'</summary>')
        for t,slot in enumerate(p['slots']):
            html.append(f'<div class="case"><b>{escape(p["questions"][t])}　正确值 {p["numbers"][slot]}</b><div class="row">')
            for d in SHIFTS:
                html.append(picture(p,slot,{a:preds[i,t,d,a] for a in ARMS},d))
            html.append('</div><section><table><tr><th>位移'+''.join(f'<th>{LABELS[a]}' for a in ARMS)+'<th>数字笔画覆盖<br>原始 → 补数字</tr>')
            for d in SHIFTS:
                html.append(f'<tr><td>{d} px')
                for a in ARMS:
                    row = idx[i,t,d,a]
                    good = int(row['hit'])
                    html.append(f'<td class="{"correct" if good else "wrong"}">{"✓" if good else "×"} {escape(row["answer"]) or "（空）"}</td>')
                cov = [float(idx[i,t,d,a]['number_ink']) for a in ('visionzip','digits')]
                html.append(f'<td>{cov[0]:.0%} → {cov[1]:.0%}</tr>')
            html.append('</table></section></div>')
        html.append('</details>')
    (out/'review.html').write_text('\n'.join(html)+'</body></html>')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
