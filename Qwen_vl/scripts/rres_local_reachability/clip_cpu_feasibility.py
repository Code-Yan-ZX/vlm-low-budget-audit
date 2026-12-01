"""CPU-only CLIP feasibility; labels and held-out confirmation are never read."""

import hashlib
import json
import os
from pathlib import Path
import statistics
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
from PIL import Image
import torch

from scripts.rres_region_retrieval.selector import Selector, selector_dependency_files

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "outputs/rres_keep_where/run_20261127/data/manifest.json"
OUT = ROOT / "outputs/rres_local_reachability/clip_cpu_feasibility_20261127"
REGIONS = ((.24, .24, .76, .76), (0., 0., .52, .52), (.48, 0., 1., .52),
           (0., .48, .52, 1.), (.48, .48, 1., 1.))


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def main():
    if torch.cuda.is_available():
        raise RuntimeError("GPU must be unavailable")
    torch.set_num_threads(2)
    items = [item for item in json.loads(MANIFEST.read_text())["items"] if item["role"] == "fit"][:8]
    if len(items) != 8:
        raise RuntimeError("Expected exactly eight existing fit images")
    paths = selector_dependency_files()
    dependencies = [{"path": str(path), "sha256": sha(path)} for path in paths]
    start = time.perf_counter()
    selector = Selector("cpu")
    load_s = time.perf_counter() - start
    rows = []
    for index, item in enumerate(items):
        start = time.perf_counter()
        with Image.open(item["image_path"]) as image:
            rgb = image.convert("RGB")
            _, h, w = item["geometry"]["rres20"]["grid"]
            context = rgb.resize((w * 14, h * 14), Image.Resampling.BICUBIC)
        boxes = [tuple(round(v * (context.width if axis % 2 == 0 else context.height))
                       for axis, v in enumerate(region)) for region in REGIONS]
        scores = selector.semantic_scores(context, item["question"], boxes)
        elapsed_ms = (time.perf_counter() - start) * 1000
        permuted = selector.semantic_scores(context, items[(index + 1) % len(items)]["question"], boxes)
        rows.append({"id": item["id"], "warmup": index < 2, "elapsed_ms": elapsed_ms,
                     "same_question_scores": scores, "permuted_question_scores": permuted,
                     "same_top": int(np.argmax(scores)), "permuted_top": int(np.argmax(permuted)),
                     "boxes": boxes, "grid": [1, h, w]})
    timed = [row for row in rows if not row["warmup"]]
    result = {"manifest_sha256": sha(MANIFEST), "script_sha256": sha(Path(__file__)),
              "protocol_sha256": sha(ROOT.parent / "docs/rres_clip_cpu_feasibility_20261127.md"),
              "dependencies": dependencies, "model_load_s": load_s, "cpu_threads": torch.get_num_threads(),
              "torch_version": torch.__version__, "n_timed": len(timed),
              "timed_median_ms": statistics.median(row["elapsed_ms"] for row in timed),
              "timed_range_ms": [min(row["elapsed_ms"] for row in timed), max(row["elapsed_ms"] for row in timed)],
              "question_swap_changes_top": sum(row["same_top"] != row["permuted_top"] for row in rows),
              "rows": rows}
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("model_load_s", "timed_median_ms", "timed_range_ms",
                                                   "question_swap_changes_top")}))


if __name__ == "__main__":
    main()
