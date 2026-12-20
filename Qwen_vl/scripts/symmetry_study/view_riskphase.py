"""Self-contained phase explorer and a portable aggregate chart. No source images."""

from pathlib import Path
import json
import sys
from study import load


def render(out):
    data = load(out / "effects.json")
    replay = load(out / "audit.json")["replay"]["allrisk"]
    seq = list(range(16, 32)) + list(range(16))

    def rates(r):
        return [100 * n / r["n"] for n in r["correct"]]

    pts = [rates(data["phase"][j]) for j in seq]
    for j, pt in enumerate(pts):
        pt.append(pt[2] if 8 <= j <= 24 else pt[3])
    names = [
        "只护所问跨界行",
        "各行保底再补跨界",
        "优先全部跨界行",
        "固定轮转",
        "每问都前置",
        "改护另一跨界行",
        "原生 64",
        "原生 81",
        "两套共享选区 · 事后",
    ]
    palette = {3: "#366497", 0: "#c05126", 8: "#007969"}

    def x(j):
        return 86 + j * 30

    def y(value):
        return 448 - (value - 40) * 4.25

    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 553" width="1100" height="553" style="font-family:Noto Sans CJK SC,Microsoft YaHei,sans-serif" role="img" aria-label="逐像素相位与单字段两版正确率"><rect width="1100" height="553" fill="#fbfbf8" rx="14"/>'
    ]

    def label(a, b, t, size=15, fill="#213347", anchor="start", bold=400):
        s.append(
            f'<text x="{a}" y="{b}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{bold}">{t}</text>'
        )

    label(42, 45, "同一字段移过网格边界，哪种选区读得准？", 26, bold=700)
    label(
        42,
        77,
        "每点 5,552 个字段，原版和交换版均答对才计入。横轴按中心离最近一条网格行界的距离对齐。",
        16,
    )
    for a, (k, col) in zip([86, 298, 589], palette.items()):
        s.append(f'<path d="M {a} 112 h 32" stroke="{col}" stroke-width="4"/>')
        label(a + 43, 118, names[k], 16, col, bold=600)
    s.append('<rect x="311" y="144" width="510" height="305" fill="#f2e8d8"/>')
    label(566, 166, "名义跨界范围  −8 至 +8 px", 14, "#885e28", "middle", 600)
    for value in range(40, 101, 10):
        b = y(value)
        s.append(f'<path d="M71 {b}H1031" stroke="#d5dadd"/>')
        label(62, b + 5, str(value) + "%", 14, "#4d6073", "end")
    s.append(
        '<path d="M566 174V448" stroke="#897253" stroke-width="1.4" stroke-dasharray="5 4"/>'
    )
    for j in range(32):
        if j % 2 == 0 or j == 31:
            label(x(j), 473, str(j - 16), 14, anchor="middle")
    for k in (8, 0, 3):
        col = palette[k]
        line = " ".join(f"{x(j)},{y(pt[k]):.2f}" for j, pt in enumerate(pts))
        dash = 'stroke-dasharray="6 4"' if k == 3 else ""
        s.append(
            f'<polyline points="{line}" fill="none" stroke="{col}" stroke-linejoin="round" stroke-width="3" {dash}/>'
        )
        for j, pt in enumerate(pts):
            if k != 3 and not 8 <= j <= 24:
                continue
            s.append(
                f'<circle cx="{x(j)}" cy="{y(pt[k]):.2f}" r="3.5" fill="{col}" stroke="#fff" stroke-width="1"/>'
            )
    label(
        42,
        516,
        "负值在行界上方，正值在下方。阴影外三条曲线重合。两套共享选区的结果来自事后重放。",
        15,
        "#425569",
    )
    s.append("</svg>")
    svg = "\n".join(s)
    (out / "phase.svg").write_text(svg)
    pairs = rates(data["pairs"]) + [100 * replay["correct"] / replay["n"]]
    rows = []
    for i in (3, 1, 2, 0, 4, 5, 6, 7, 8):
        cells = [
            pairs[i],
            rates(data["cross"])[i if i != 8 else 2],
            rates(data["inside"])[i if i != 8 else 3],
        ]
        rows.append(
            "<tr><td>"
            + names[i]
            + "</td>"
            + "".join(f"<td>{v:.2f}%</td>" for v in cells)
            + "</tr>"
        )
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>跨界保护 · 逐像素复核</title>
<style>body{margin:0 auto;max-width:1100px;padding:2vw 4vw 6vw;color:#20344b;background:#fff;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}svg{display:block;width:100%;height:auto}small{color:#007969;letter-spacing:1px;font-weight:700}h1{font-size:clamp(24px,3vw,36px);margin:10px 0}p{max-width:65em}input{width:87%;margin:12px 6.5%;accent-color:#007969}output{display:block;padding:16px 20px;background:#e7f4f0;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #d9e1e7}td:first-child,th:first-child{text-align:left}tbody tr:last-child{background:#e7f4f0}tr:hover{background:#f7f2e9}h2{margin:30px 0 8px;font-size:21px}</style>
<small>第 22 组　 /　 347 页　 /　 32 个相位　 /　 16 字段　 /　 每问 64 格</small>
<h1>只护所问跨界行，整体未稳定超过固定轮转</h1>
<p>四答全对率差 +1.17 个百分点，源页配对 95% 区间为 −0.30 到 +2.67。下图按单个字段拆开，用滑块或方向键逐像素查看。每个位置都覆盖全部源页。</p>"""
        + svg
        + """
<input aria-label="距离网格边界的像素数" type="range" min="-16" max="15" value="1" id="sel"><output id="read"></output>
<h2>交换金额前后，哪些字段获益？</h2><table><thead><tr><th>选区规则</th><th>两字段四答</th><th>跨界两答</th><th>未跨界两答</th></tr></thead><tbody>"""
        + "".join(rows)
        + """</tbody></table>
<p>最后一行是看过结果后提出的规则。跨界时复用优先全部跨界行的回答，其余复用固定轮转。每次给语言模型 64 个视觉格，同页两套选区的并集平均为 93.46 格。原生 81 作为额外整图参照。</p>
<script>const pts="""
        + json.dumps(pts)
        + """;const sel=document.getElementById('sel'),read=document.getElementById('read');function update(){let d=Number(sel.value),v=pts[d+16],f=i=>v[i].toFixed(2)+'%';read.textContent=d+' px　'+(Math.abs(d)<=8?'跨界':'未跨界')+'　｜　固定轮转 '+f(3)+'　　只护所问跨界行 '+f(0)+'　　两套共享选区 '+f(8)+'　　每行保底再补跨界 '+f(1)}sel.oninput=update;update()</script></html>"""
    )
    (out / "review.html").write_text(html)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
