"""Freeze the ScreenSpot-Pro roster, task geometry and input hashes (CPU)."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.screenspot_phase import common as C  # noqa: E402

from PIL import Image  # noqa: E402


def build(run: Path, convention: str = "processed_dual"):
    if convention not in C.CONVENTIONS:
        raise SystemExit(f"unknown convention {convention!r}; have {C.CONVENTIONS}")
    panel_path = run / "panel.json"
    if panel_path.exists():
        raise FileExistsError(panel_path)
    run.mkdir(parents=True, exist_ok=True)
    ann_dir = C.DATA / "annotations"
    tasks = {}
    for path in sorted(ann_dir.glob("*.json")):
        for row in C.read_json(path):
            tid = row["id"]
            image = C.DATA / "images" / row["img_filename"]
            if not image.exists():
                continue
            x1, y1, x2, y2 = row["bbox"]
            w, h = row["img_size"]
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h) or not str(row["instruction"]).strip():
                continue
            tasks[tid] = {
                "id": tid, "image_path": str(image), "bbox": [x1, y1, x2, y2],
                "original_wh": [w, h], "instruction": str(row["instruction"]).strip(),
                "application": row.get("application"), "platform": row.get("platform"),
                "ui_type": row.get("ui_type"), "parent": image.name,
            }
    if len(tasks) < 900:
        raise RuntimeError(f"only {len(tasks)} valid ScreenSpot-Pro tasks; dataset incomplete?")
    # verify decodable headers on the roster later; census now
    roster = sorted(tasks)[0:0] + C.stable_order(list(tasks), "q3-ssv2-roster")[:C.ROSTER_N]
    for tid in roster:
        with Image.open(tasks[tid]["image_path"]) as im:
            im.verify()
    by_platform = Counter(tasks[t]["platform"] for t in roster)
    by_app = Counter(tasks[t]["application"] for t in roster)
    C.save_json(run / "tasks.json", tasks)
    C.save_json(panel_path, {
        "revision": C.REVISION, "tasks_all": len(tasks), "roster": roster,
        "roster_n": len(roster), "budgets_whole": list(C.BUDGETS),
        "budgets_roi": list(C.ROI_BUDGETS), "roi_global": C.ROI_GLOBAL, "margin": C.MARGIN,
        "max_new_tokens": C.MAX_NEW_TOKENS, "convention": convention,
        "prompts": {k: v for k, v in zip(("whole", "roi"), C.PROMPTS[convention])},
        "gates": roster[:C.GATE_N], "deadline_seconds": C.DEADLINE_SECONDS,
        "bootstrap": {"seed": C.BOOT_SEED, "draws": C.BOOT_DRAWS},
        "composition": {"platform": dict(by_platform), "applications": len(by_app),
                        "ui_type": dict(Counter(tasks[t]["ui_type"] for t in roster))},
        "sha256": {"prereg": C.sha256_file(C.PREREG),
                   "annotations_concat": __import__("hashlib").sha256(
                       b"".join(p.read_bytes() for p in sorted(ann_dir.glob("*.json")))).hexdigest(),
                   "model_config": C.sha256_file(Path(
                       "/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/"
                       "snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/config.json"))},
    })
    snapshot = run / "snapshot"
    snapshot.mkdir(exist_ok=True)
    shutil.copy2(C.PREREG, snapshot / C.PREREG.name)
    amendment = C.REPO / "docs/screenspot_resolution_phase_amendment_20261210.md"
    if amendment.exists():
        shutil.copy2(amendment, snapshot / amendment.name)
    C.save_json(run / "status.json", {"stage": "prepared", "roster": len(roster)})
    print(f"prepared {len(roster)}/{len(tasks)} tasks; platforms={dict(by_platform)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(C.RUN))
    parser.add_argument("--convention", default="processed_dual", choices=C.CONVENTIONS)
    args = parser.parse_args()
    build(Path(args.run), args.convention)
