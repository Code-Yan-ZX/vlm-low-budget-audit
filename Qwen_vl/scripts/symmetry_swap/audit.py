"""Check all page transformations independently of model answers."""
import json
import sys
from pathlib import Path
from PIL import Image
from panel import digest


def audit(out):
    seal = json.loads((out/"freeze.json").read_text())
    assert digest(out/"panel.json") == seal["panel_sha256"]
    pages = json.loads((out/"panel.json").read_text())
    assert len(pages) == 32
    seen = set()
    for p in pages:
        assert len(set(p["numbers"])) == len(set(p["names"])) == 40
        a, b = p["slots"]
        assert a//20 == b//20 and a < b
        assert p["questions"] == [f'What is the number for {p["names"][i]}?' for i in (a,b)]
        tiles = [p["boxes"][i][j] for i in (a,b) for j in (0,1)]
        for tag, perm in (("X",[0,1,2,3]), ("V",[0,3,2,1]), ("R",[2,3,0,1]), ("RV",[2,1,0,3])):
            record = p["images"][tag]
            path = out/record["file"]
            assert digest(path) == record["sha256"] and record["sha256"] not in seen
            seen.add(record["sha256"])
            im = Image.open(path).convert("RGB")
            assert im.size == (1024,1024)
            content = [im.crop(t).tobytes() for t in tiles]
            for t in tiles:
                im.paste("white", t)
            if tag == "X":
                base, background = content, im.tobytes()
            assert content == [base[k] for k in perm] and im.tobytes() == background
    print(f"Verified {len(pages)} parents, {len(seen)} images, unchanged background and exact cell permutations.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
