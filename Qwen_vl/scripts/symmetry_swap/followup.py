"""Post hoc only. Contrast positions with number identity and inspect matched moves."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from panel import SEED, digest


def main(out):
    summary = json.loads((out/"summary.json").read_text())
    for f in ("pages.csv","predictions.jsonl"):
        assert digest(out/f) == summary["sha256"][f]
    pages = json.loads((out/"panel.json").read_text())
    with (out/"pages.csv").open() as f:
        scores = [r for r in csv.DictReader(f) if r["arm"] == "visionzip"]
    rng = np.random.default_rng(SEED)
    fonts = np.array([int(r["font"]) for r in scores])
    draws = np.hstack([rng.choice(np.flatnonzero(fonts==k), (10000,8)) for k in sorted(set(fonts))])
    result = {}
    for key in ("N", "F"):
        d = np.array([abs(float(r["P"])) - abs(float(r[key])) for r in scores])
        result["absP_minus_abs"+key] = [d.mean(), *np.percentile(d[draws].mean(1), [2.5,97.5])]

    # Raster cells are 32x32. Count foreground pixels in each text box whose
    # containing cell is retained as a dominant (unmerged) token.
    rows = {}
    for r in map(json.loads, (out/"predictions.jsonl").read_text().splitlines()):
        if r["arm"] != "visionzip":
            continue
        i, tag, t = r["page"], r["variant"], r["target"]
        p = pages[i]
        pos = t ^ int("R" in tag)
        hit = scores[i]["bits"][2*("X","V","R","RV").index(tag)+t] == "1"
        with Image.open(out/p["images"][tag]["file"]) as im:
            coverage = []
            for rect in p["boxes"][p["slots"][pos]]:
                x,y,_,_ = rect
                dy,dx = np.where(np.asarray(im.crop(rect).convert("L")) < 128)
                ids = ((dy+y)//32)*32 + (dx+x)//32
                coverage.append(float(np.isin(ids, r["dominant"]).mean()))
        rows[i,tag,t] = (hit, *coverage)
    pairs = []
    for i in range(len(pages)):
        for tag in ("X","V"):
            for t in (0,1):
                alt = "R" if tag=="X" else "RV"
                first, second = rows[i,tag,t], rows[i,alt,t]
                if first[0] == second[0]:
                    continue
                win, lose = (first,second) if first[0] else (second,first)
                pairs.append(dict(page=i,field=t,versions=f"{tag}/{alt}",
                                  correct=tag if first[0] else alt,
                                  label_delta=win[1]-lose[1],number_delta=win[2]-lose[2]))
    with (out/"discordant.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["page","field","versions","correct","label_delta","number_delta"])
        writer.writeheader()
        writer.writerows(pairs)
    result.update(discordant=len(pairs), parents=len(set(r["page"] for r in pairs)))
    for key in ("label_delta","number_delta"):
        v = np.array([r[key] for r in pairs])
        result[key] = dict(higher=int(sum(v>0)),same=int(sum(v==0)),lower=int(sum(v<0)),
                           mean=float(v.mean()) if len(v) else None)
    (out/"posthoc.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
