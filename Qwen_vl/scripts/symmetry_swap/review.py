"""Local, script-free page review. All numeric judgments come from score.py."""
import csv
from html import escape
import json
from pathlib import Path
import sys

from panel import digest

LABELS = dict(full="完整", visionzip="VisionZip", rres="整图 512", question118="升清 544")
VERSIONS = dict(X="原版", V="换数", R="换行", RV="两者都换")
STYLE = """
*{box-sizing:border-box} body{margin:auto;max-width:1190px;padding:3vw;background:#f6f7fa;color:#192e40;
font:15px/1.6 system-ui,sans-serif}header{font-size:13px;letter-spacing:.06em;color:#466375}h1{font-size:28px}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:center;border-bottom:1px solid #e5e9eb;white-space:nowrap}
th{color:#456479;font-size:13px}td:first-child{text-align:left}details{margin:10px 0;padding:12px 18px;
background:white;border:1px solid #dee4e9;border-radius:9px;overflow:auto}summary{cursor:pointer}
a{color:#2366a4;text-decoration:none}.crop{background-repeat:no-repeat;width:116px;height:40px;display:inline-block;
vertical-align:middle}.bad{color:#972e1a;background:#ffede5;font-weight:600}.ok{color:#126553}
p{color:#42586a}tr.start{border-top:2px solid #cad6de}small{color:#677e8e}b{margin-right:14px}
"""


def main(out):
    report = json.loads((out/"summary.json").read_text())
    for name in ("predictions.jsonl","pages.csv"):
        assert digest(out/name) == report["sha256"][name]
    data = json.loads((out/"panel.json").read_text())
    raw = [json.loads(s) for s in (out/"predictions.jsonl").read_text().splitlines()]
    preds = {(r["page"],r["variant"],r["target"],r["arm"]):r["prediction"] for r in raw}
    with (out/"pages.csv").open() as f:
        scores = {(int(r["page"]),r["arm"]):r for r in csv.DictReader(f)}
    html = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>四版交换 · 逐页核对</title><style>{STYLE}</style><body>',
            '<header>路线 A　/　QWEN3-VL-8B　/　2026-12-15</header><h1>交换两行以后，错答留在哪里？</h1>',
            '<p>32 张合成表格，每张四个版本，每版问两题。始终按名称查数字。若四版始终只有上方答对，P 为 +1，只有下方答对则为 −1。全对和全错都可能得到 0。</p>',
            '<table><tr><th>推理条件<th>正确题数<th>八题全对页<th>八题全错页<th>平均 |P|<th>严格位置页</tr>']
    for arm, label in LABELS.items():
        r = report["all"][arm]
        html.append(f'<tr><td>{label}<td>{r["hits"]}/256<td>{r["all8"]}<td>{r["none"]}<td>{r["absP"][0]:.3f}<td>{r["strict"]["P"]}</tr>')
    html.append('</table><p>展开任一页查看原始答复。每版按实际上下位置排列，点击版本查看整图。橙色 × 表示错误。页号与原始账本一致。</p>')
    for p in data:
        i = p["page"]
        labels = [p["names"][s] for s in p["slots"]]
        summary = "　".join(f'{label} {scores[i,arm]["hits"]}/8' for arm,label in LABELS.items())
        v = scores[i,"visionzip"]
        html.append(f'<details id="page{i}"><summary><b>{i:02}　{" / ".join(labels)}</b> 字号 {p["font"]}　{summary}　<small>VisionZip P = {float(v["P"]):+.2f}</small></summary>')
        html.append('<table><tr><th>版本<th>位置<th>图中标签与数字<th>正确值' + ''.join(f'<th>{n}' for n in LABELS.values()) + '</tr>')
        for j, (tag, title) in enumerate(VERSIONS.items()):
            url = p["images"][tag]["file"]
            for pos, slot in enumerate(p["slots"]):
                target = pos ^ int("R" in tag)
                gold = p["numbers"][p["slots"][target ^ int("V" in tag)]]
                name = f'<td rowspan="2"><a href="{url}">{title} ↗</a>' if not pos else ""
                cells = ''.join(f'<span class="crop" style="background-image:url({url});background-position:-{x}px -{y}px"></span>' for x,y,_,_ in p["boxes"][slot])
                html.append(f'<tr class="{"start" if not pos else ""}">{name}<td>{"上下"[pos]}<td>{cells}<td>{gold}')
                for arm in LABELS:
                    ok = scores[i,arm]["bits"][2*j+target] == "1"
                    text = escape(preds[i,tag,target,arm]) or "（空）"
                    html.append(f'<td class="{"ok" if ok else "bad"}">{"✓" if ok else "×"} {text}</td>')
                html.append('</tr>')
        html.append('</table></details>')
    (out/"review.html").write_text("\n".join(html) + "</body></html>")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
