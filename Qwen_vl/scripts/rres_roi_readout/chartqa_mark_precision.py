"""Measure direct-answer precision with author boxes and actual stock R-res rasters."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from shutil import copy2
import subprocess
import time

from PIL import Image


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parents[2] / "docs/rres_chartqa_mark_precision_prereg_20261203.md"
HAWK_PYTHON = "/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python"
SCALE = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}


def number(label):
    text = str(label).strip().replace(",", "").replace("−", "-")
    text = text.strip(" $£€¥%")
    scale = SCALE.get(text[-1].lower(), 1)
    magnitude = Decimal(text[:-1] if scale != 1 else text)
    return magnitude * scale, Decimal(10) ** min(0, magnitude.as_tuple().exponent) * scale


def projected_positions(row, source_wh, low_wh):
    horizontal = row["direction"] == "right"
    if not horizontal and row["direction"] != "up":
        raise ValueError(f"Unknown positive-axis direction: {row['direction']}")
    dimension = 0 if horizontal else 1
    start, length = ("x", "w") if horizontal else ("y", "h")
    signed_scale = (1 if horizontal else -1) * low_wh[dimension] / source_wh[dimension]
    ticks = [(signed_scale * (tick["bbox"][start] + tick["bbox"][length] / 2),
              float(number(tick["value"])[0])) for tick in row["tick_rows"]]
    mark = row["mark_bbox"]
    edge = signed_scale * (mark[start] + (mark[length] if horizontal else 0))
    return ticks, edge


def quantization_range(ticks, mark, radius):
    from scipy.optimize import linprog

    # For nonnegative slope m, p ± radius implies m(p-radius)+b ≤ value ≤ m(p+radius)+b.
    constraints, limits = [], []
    for pixel, truth in ticks:
        constraints.extend(((pixel - radius, 1), (-pixel - radius, -1)))
        limits.extend((truth, -truth))
    opts = {"A_ub": constraints, "b_ub": limits, "bounds": ((0, None), (None, None))}
    lower = linprog((mark - radius, 1), **opts)
    upper = linprog((-mark - radius, -1), **opts)
    return {"radius_px": radius, "solver_status": [lower.status, upper.status],
            "value_range": [float(lower.fun), float(-upper.fun)] if lower.success and upper.success else None}


def measure_geometry(row, source_wh, low_wh):
    import numpy as np

    truth, source_step = number(row["answer"])
    step = float(source_step)
    answer = float(truth)
    ticks, mark = projected_positions(row, source_wh, low_wh)
    discrete = [(math.floor(pixel + 0.5), value) for pixel, value in ticks]
    observed_mark = math.floor(mark + 0.5)
    if len({p for p, _ in discrete}) < 3 or len({v for _, v in discrete}) < 3:
        raise ValueError("The pilot requires three numeric ticks at distinct low-grid positions")
    axis = np.asarray(discrete, dtype=float)
    slope, intercept = np.linalg.lstsq(np.column_stack((axis[:, 0], np.ones(len(axis)))), axis[:, 1], rcond=None)[0]
    point = float(slope * observed_mark + intercept)
    geometry = []
    for radius in (0.5, 1.0):
        measured = quantization_range(discrete, observed_mark, radius)
        span = measured["value_range"]
        if span is not None:
            midpoint = sum(span) / 2
            rounded = round(midpoint / step) * step
            lo, hi = span
            stable = lo > rounded - step / 2 + 1e-9 and hi < rounded + step / 2 - 1e-9
            chartqa_tolerance = 0.05 * abs(answer)
            measured.update(rounded_answer_from_pixels=rounded if stable else None,
                            stable=stable, exact_stable=stable and abs(rounded - answer) < 1e-9,
                            entirely_within_official_band=(lo >= answer - chartqa_tolerance and
                                                          hi <= answer + chartqa_tolerance),
                            contains_author_answer=lo - 1e-9 <= answer <= hi + 1e-9)
        geometry.append(measured)
    return {"continuous_tick_projections": ticks, "continuous_mark_projection": mark, "integer_ticks": discrete,
            "integer_mark_projection": observed_mark, "rounding_step": step, "least_squares_point": point,
            "least_squares_rounded_match": abs(round(point / step) * step - answer) < 1e-9,
            "intervals": geometry}


def render(request, out):
    from qwen_vl_utils import fetch_image, smart_resize
    from scripts.rres_keep_where.runner import geometry
    import torch

    results = []
    for name, source in json.loads(request.read_text()):
        with Image.open(source) as raw:
            image = raw.convert("RGB")
        config = geometry(image.size, smart_resize)["rres20"]
        output = fetch_image({"image": image, "min_pixels": config["pixels"], "max_pixels": config["pixels"]})
        expected = (config["grid"][2] * 14, config["grid"][1] * 14)
        if output.size != expected:
            raise ValueError(f"Stock R-res grid mismatch: {output.size} vs {expected}")
        path = out / f"{name}.png"
        output.save(path)
        results.append({"stem": name, "path": str(path), "source_wh": image.size, "low_wh": output.size,
                        "geometry": config, "file_sha256": digest(path)})
    if torch.cuda.is_initialized():
        raise RuntimeError("The renderer must remain CPU only")
    write(out / "assets.json", results)
    implementation = {Path(fetch_image.__code__.co_filename), Path(geometry.__code__.co_filename)}
    write(out / "dependencies.json", [{"path": str(p), "sha256": digest(p)} for p in sorted(implementation)])


def digest(path):
    with Path(path).open("rb") as reader:
        result = hashlib.sha256()
        for block in iter(lambda: reader.read(2 ** 20), b""):
            result.update(block)
    return result.hexdigest()


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run(roster, out, geometry_only):
    data = json.loads(roster.read_text())
    rows = data["items"]
    if len(rows) > 24 or len(rows) != len({r["stem"] for r in rows}):
        raise ValueError("The frozen panel allows at most 24 distinct charts")
    out.mkdir(parents=True)
    rasters = out / "rres20"
    rasters.mkdir()
    runtime = out / "runtime"
    runtime.mkdir()
    frozen_code = Path(copy2(__file__, runtime))
    write(out / "status.json", {"stage": "rendering", "expected": len(rows)})
    frozen_roster = Path(copy2(roster, runtime))
    frozen_protocol = Path(copy2(PROTOCOL, runtime))
    sources = [frozen_protocol]
    for row in rows:
        for kind in ("image", "annotation"):
            src = Path(row[f"{kind}_path"])
            if digest(src) != row[f"{kind}_sha256"]:
                raise ValueError(f"Frozen {kind} hash failed: {src}")
            sources.append(src)
    request = out / "render_request.json"
    write(request, [(r["stem"], r["image_path"]) for r in rows])
    with (out / "renderer.log").open("w") as log:
        subprocess.run([HAWK_PYTHON, "-B", str(frozen_code), "render", str(request), str(rasters)],
                       check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, stdout=log, stderr=log)
    assets = {row["stem"]: row for row in json.loads((rasters / "assets.json").read_text())}
    renderer_deps = json.loads((rasters / "dependencies.json").read_text())
    for dep in renderer_deps:
        if digest(dep["path"]) != dep["sha256"]:
            raise ValueError(f"Renderer dependency changed: {dep['path']}")
    if not geometry_only:
        import importlib.util

        ocr_path = Path(copy2(HERE / "chartqa_mark_precision_ocr.py", runtime))
        module = importlib.util.spec_from_file_location("chartqa_mark_precision_ocr", ocr_path)
        ocr_api = importlib.util.module_from_spec(module)
        module.loader.exec_module(ocr_api)
        reader = ocr_api.load_reader()
        sources.extend(ocr_api.dependency_paths(reader))
    cases, counts = [], Counter()
    start = time.perf_counter()
    for row in rows:
        asset = assets[row["stem"]]
        if asset["low_wh"] != row["rres20_pixels_wh"] or asset["source_wh"] != row["source_size_wh"]:
            raise ValueError(f"Rendered geometry differs from frozen dimensions: {row['stem']}")
        measured = measure_geometry(row, asset["source_wh"], asset["low_wh"])
        case = {"registered": row, "raster": asset, "geometry": measured}
        counts["author_chart"] += 1
        for interval in measured["intervals"]:
            prefix = f"{interval['radius_px']:g}px"
            counts[f"{prefix}_feasible"] += bool(interval["value_range"])
            counts[f"{prefix}_exact_stable"] += interval.get("exact_stable", False)
            counts[f"{prefix}_within_official_band"] += interval.get("entirely_within_official_band", False)
            counts[f"{prefix}_contains_author_answer"] += interval.get("contains_author_answer", False)
        if not geometry_only:
            with Image.open(row["image_path"]) as raw, Image.open(asset["path"]) as low:
                optical = ocr_api.measure_ocr(raw.convert("RGB"), low.convert("RGB"), row, reader)
            case["ocr"] = optical
            counts[optical["qualification"]] += 1
            if optical["qualification"] == "candidate_native_label_low_miss":
                counts["provisional_joint_opportunities"] += measured["intervals"][0].get("exact_stable", False)
        cases.append(case)
    report = out / "report.json"
    write(report, {"stage": "geometry_only" if geometry_only else "complete_pending_label_audit",
                   "scope": "author-box and true-tick CPU pilot", "roster_sha256": digest(frozen_roster),
                   "counts": dict(counts), "analysis_seconds": time.perf_counter() - start, "cases": cases})
    verifier = [*sources, *(Path(dep["path"]) for dep in renderer_deps), frozen_code, frozen_roster, report, request,
                rasters / "assets.json", rasters / "dependencies.json",
                *(Path(asset["path"]) for asset in assets.values())]
    write(out / "freeze.json", {"files": [{"path": str(p), "sha256": digest(p)} for p in verifier]})
    write(out / "status.json", {"stage": "complete", "geometry_only": geometry_only, "expected": len(rows),
                                "completed": len(cases), "counts": dict(counts)})


if __name__ == "__main__":
    # Keep both runtime stages at the same CLI so the actual renderer can use the frozen copy.
    parser = ArgumentParser()
    parser.add_argument("action", choices=("run", "render"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    if args.action == "render":
        render(args.source, args.out)
    else:
        run(args.source.resolve(), args.out.resolve(), args.geometry_only)
