"""Create the predeclared brighter source contrast while preserving the native raster."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_natural_boundary.panel import PILOT_MINIMUM
from scripts.rres_repair.common import UPSTREAM, read, save, sha


def copy_verified(source, destination, record):
    path = source / record["path"]
    if sha(path) != record["sha256"]:
        raise ValueError(f"The original prepared raster changed: {path}")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if list(rgb.size) != record["wh"] or sha256(rgb.tobytes()).hexdigest() != record["rgb_sha256"]:
        raise ValueError(f"The original raster RGB changed: {path}")
    dest = destination / record["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return rgb


def prepare(manifest, existing_panel, run):
    initial = read(existing_panel)
    if (initial["candidate_manifest_sha256"] != sha(manifest)
            or len(initial["pairs"]) >= PILOT_MINIMUM or (existing_panel.parent / "requests.jsonl").exists()):
        raise ValueError("The expanded-grid fallback requires an outcome-blind overlap shortfall")
    if (run / "data").exists():
        raise FileExistsError(f"Preserving the earlier expanded-grid data at {run}")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    run.mkdir(parents=True, exist_ok=True)
    payload = read(manifest)
    with TemporaryDirectory(prefix=".expanded-data-", dir=run) as scratch:
        data = Path(scratch) / "data"
        data.mkdir()
        for item in payload["items"]:
            views = item["views"]
            low = copy_verified(manifest.parent, data, views["native"])
            raw = copy_verified(manifest.parent, data, item["raw"])
            requested = 2 * views["native"]["requested_pixels"]
            height, width = smart_resize(raw.height, raw.width, factor=28, min_pixels=requested, max_pixels=requested)
            if height * width <= views["source"]["wh"][0] * views["source"]["wh"][1]:
                raise ValueError(f"The expanded contrast is not larger than the initial grid: {item['id']}")
            for name, source in (("same_pixels", low), ("source", raw)):
                path = Path(views[name]["path"])
                output = data / path
                image = source.resize((width, height), Image.Resampling.BICUBIC)
                image.save(output, format="PNG")
                views[name] = {"path": str(path), "wh": [width, height], "grid": [1, height // 14, width // 14],
                               "requested_pixels": requested, "k": height * width // 784, "sha256": sha(output),
                               "rgb_sha256": sha256(image.tobytes()).hexdigest()}
        payload["expanded_grid"] = {"candidate_manifest": str(manifest), "candidate_manifest_sha256": sha(manifest),
                                    "initial_panel_sha256": sha(existing_panel), "requested_area_ratio": 2.0,
                                    "implementation_sha256": sha(__file__), "unmodified_native_and_raw": True}
        save(data / "manifest.json", payload)
        data.rename(run / "data")
    return run / "data/manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--initial-panel", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.candidate_manifest.resolve(), args.initial_panel.resolve(), args.run_dir.resolve()), flush=True)
