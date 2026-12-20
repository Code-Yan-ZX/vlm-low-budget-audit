"""Generate and seal the four-way row exchange panel before inference."""
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
SEED = 20261215
NAMES = """APPLE BERRY CEDAR DAISY EAGLE FLAME GRAPE HONEY IVORY JUICE
KNIFE LEMON MANGO NIGHT OCEAN PEACH QUEEN RIVER STONE TIGER
UNCLE VIOLA WHEAT YOUTH ZEBRA BREAD CLOUD DREAM EARTH FRUIT
GLASS HORSE LIGHT MAPLE NORTH OLIVE PIANO RADIO SUGAR TABLE
WATER BRICK GRASS BEACH CHAIR FIELD HEART METAL MOUSE PAPER""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_page(i, rng, out):
    size = (14, 18, 22, 26)[i % 4]
    col = (i // 4) % 2
    names = rng.sample(NAMES, 40)
    nums = list(map(str, rng.sample(range(10000, 100000), 40)))
    slots = [col * 20 + rng.randrange(start, start+10) for start in (0, 10)]
    font = ImageFont.truetype(str(FONT), size)
    im = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(im)
    draw.text((64, 42), "ITEM REGISTER", font=ImageFont.truetype(str(FONT), 30), fill="black")
    boxes = []
    for c in range(2):
        x = 54 + 476*c
        draw.rectangle((x, 110, x+439, 150), "#253749")
        for dx, title in ((25, "ITEM"), (287, "NUMBER")):
            draw.text((x+dx, 130), title, font=ImageFont.truetype(str(FONT), 19), anchor="lm", fill="white")
        for j in range(20):
            y = 151 + 41*j
            k = 20*c + j
            draw.line((x, y+40, x+439, y+40), "#c6ced7")
            tiles = []
            for dx, word in ((25, names[k]), (287, nums[k])):
                draw.text((x+dx, y+20), word, font=font, anchor="lm", fill="#171717")
                tiles.append((x+dx-4, y, x+dx+112, y+40))
            boxes.append(tiles)
    images = {}
    for tag in ("X", "V", "R", "RV"):
        variant = im.copy()
        for t in range(2):
            for part in range(2):
                swap = ("R" in tag) ^ (part == 1 and "V" in tag)
                src = boxes[slots[t ^ swap]][part]
                dst = boxes[slots[t]][part]
                variant.paste(im.crop(src), dst)
        path = out / "images" / f"{i:02d}_{tag}.png"
        variant.save(path)
        images[tag] = dict(file=str(path.relative_to(out)), sha256=digest(path))
    assert len({v['sha256'] for v in images.values()}) == 4
    return dict(page=i, font=size, column=col, slots=slots, names=names, numbers=nums,
                boxes=boxes, images=images, questions=[f"What is the number for {names[s]}?" for s in slots])


def main(out):
    (out / "images").mkdir(parents=True)
    rng = random.Random(SEED)
    assert len(set(NAMES)) == len(NAMES) and all(len(s)==5 for s in NAMES)
    pages = [make_page(i, rng, out) for i in range(32)]
    (out / "panel.json").write_text(json.dumps(pages, indent=2))
    paths = [*HERE.glob("*.py"), ROOT/"AGENTS.md", ROOT/"docs/RESEARCH_CURRENT.md",
             ROOT/"docs/SYMMETRY_ROADMAP.md", ROOT/"docs/symmetry_swap_protocol_20261215.md"]
    paths += [HERE.parent / f for f in ("binding_oracle/runtime.py", "binding_oracle/run.py",
              "binding_oracle/binding_selectors.py", "binding_oracle/analyze.py",
              "cf_mining/cf_mine.py", "discovery/common.py", "rres_auto_roi/locator.py",
              "../model/native_qwen3.py", "../VLMEvalKit/vlmeval/config.py",
              "../VLMEvalKit/vlmeval/vlm/qwen3_vl/model_fixed_res.py")]
    hashes = {}
    for p in paths:
        rel = p.resolve().relative_to(ROOT)
        copy = out / "snapshot" / rel
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, copy)
        hashes[str(rel)] = digest(copy)
    manifest = dict(seed=SEED, panel_sha256=digest(out/"panel.json"), font_sha256=digest(FONT),
                    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                    snapshot=hashes)
    (out/"freeze.json").write_text(json.dumps(manifest, indent=2))
    print(len(pages), manifest["panel_sha256"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
