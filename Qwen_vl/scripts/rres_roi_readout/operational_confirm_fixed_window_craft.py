"""Compare frozen PP-OCR and CRAFT on matched local rasters and a shared selector."""

from argparse import ArgumentParser
from hashlib import md5, sha256
from pathlib import Path
from tarfile import open as open_tar
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

import locator
import operational_confirm_local_window_diagnostic as local
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout.operational_locator_cc import reach


ARCHIVE_SHA = "8dc6a1c703a89ed56308ef742d26ebd45c656248cbbbda6e7fe60e569f873e65"
MODEL_MD5 = "2f8227d2def4037cdb3b34389dcf9ec1"
SOURCE_SHA = "1c20356483964c7c80ccf86f2a0957cfed47768e9bbc99b9ff2eb47cb9cb1448"
PANEL_SHA = "d88b1496417f1717da2618a385f753e4e7662ac1b076258e05e703759fae2726"
MANIFEST_SHA = "224594c0dd6a6289786d635742b5d5d9d91f998270338f22cb76e74c18de7674"
SIZES = (320, 384)
DETECTORS = ("ppocr", "craft")
CRITERIA = {"main": (.99, 8), "sensitivity": (.95, 12)}


def load_craft(package, weights, runtime):
    if sha(package) != SOURCE_SHA or sha(weights) != ARCHIVE_SHA:
        raise ValueError("Unexpected official EasyOCR source or detector archive")
    base = runtime / "craft_release"
    for directory in (base, base / "model"):
        directory.mkdir()
        (directory / "__init__.py").touch()
    names = ("craft.py", "craft_utils.py", "imgproc.py", "model/modules.py")
    with open_tar(package) as archive:
        for name in names:
            (base / name).write_bytes(archive.extractfile(f"EasyOCR-1.7.2/easyocr/{name}").read())
    with ZipFile(weights) as archive:
        packed = archive.read("craft_mlt_25k.pth")
    if md5(packed).hexdigest() != MODEL_MD5:
        raise ValueError("The checkpoint differs from the EasyOCR v1.7.2 published checksum")
    checkpoint = runtime.parent / "assets/craft_mlt_25k.pth"
    checkpoint.write_bytes(packed)

    from craft_release.craft import CRAFT
    from craft_release.craft_utils import getDetBoxes_core
    from craft_release.imgproc import normalizeMeanVariance

    started = perf_counter()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CRAFT(pretrained=False)
    model.load_state_dict({name.removeprefix("module."): value for name, value in state.items()})
    model.eval()
    return (model, getDetBoxes_core, normalizeMeanVariance), checkpoint, 1000 * (perf_counter() - started)


def craft_components(craft, preview):
    model, det_boxes, normalize = craft
    height, width = preview.shape[:2]
    tensor = torch.from_numpy(np.ascontiguousarray(normalize(preview).transpose(2, 0, 1)[None]))
    with torch.inference_mode():
        y, _ = model(tensor)
    out = y[0].numpy()
    if out.shape != (height // 2, width // 2, 2) or not np.isfinite(out).all():
        raise ValueError(f"Unexpected CRAFT score map shape: {out.shape}")
    text = out[:, :, 0]
    boxes, labels, ids = det_boxes(text, out[:, :, 1], .7, .4, .4)
    spans = []
    for points, label in zip(boxes, ids, strict=True):
        x0, y0 = np.maximum(0, points.min(axis=0) * 2)
        x1, y1 = np.minimum((width, height), points.max(axis=0) * 2)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = labels == label
        area = float((x1 - x0) * (y1 - y0))
        spans.append({"pixel_box": [float(x0), float(y0), float(x1), float(y1)],
                      "confidence": float(np.clip(text[mask].max(), 0, 1)),
                      "fill": min(1., 4 * int(mask.sum()) / area)})
    spans.sort(key=lambda row: (-row["confidence"], -row["fill"], row["pixel_box"]))
    return spans[:64]


def evaluate_window(image, window, edge, common, global_wh, hints, detector, craft, arm):
    started = perf_counter()
    view = local.prepare_preview(image.crop(window), detector.cv2, edge)
    view_wh = (view.shape[1], view.shape[0])
    detected = local.components(detector, view) if arm == "ppocr" else craft_components(craft, view)
    mapped = [local.project_component(span, window, view_wh, image.size, global_wh, 1) for span in detected]
    ranked = locator._candidate_scores([*common, *mapped], global_wh, hints)
    selected, reason, margin = locator._decide(ranked)
    elapsed = 1000 * (perf_counter() - started)
    return {"preview_wh": view_wh, "preview_rgb_sha256": sha256(view.tobytes()).hexdigest(), "ranked": ranked,
            "selected": selected, "reason": reason, "margin": margin, "elapsed_ms": elapsed}


def predict(manifest, panel, source, archive, out):
    if sha(manifest) != MANIFEST_SHA or sha(panel) != PANEL_SHA:
        raise ValueError("Expected the 15-parent, 40-window historical panel")
    by_id = {row["id"]: row for row in read(manifest)["items"]}
    # Do not pass gold words or boxes into the detector.
    inputs = [(row["id"], [item["window"]["source_box"] for item in row["target_covering_fixed_windows"]])
              for row in read(panel)["rows"]]
    if len(inputs) != 15 or sum(len(windows) for _, windows in inputs) != 40:
        raise ValueError("Expected the exact 15 parents and 40 already frozen windows")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    started = perf_counter()
    ppocr = locator.Locator()
    ppocr_load_ms = 1000 * (perf_counter() - started)
    craft, checkpoint, craft_load_ms = load_craft(source, archive, out / "runtime")
    status(out, "predicting", parents=15, local_windows=40, detectors=DETECTORS)

    rows = []
    for parent_i, (uid, windows) in enumerate(inputs):
        parent = by_id[uid]
        raw = parent["raw"]
        encoded, image, decode_ms = local.open_image(manifest.parent / raw["path"])
        if sha256(encoded).hexdigest() != raw["sha256"] or sha256(image.tobytes()).hexdigest() != raw["rgb_sha256"]:
            raise ValueError(f"Frozen source changed: {uid}")
        hints = locator.question_hints(parent["question"])
        started = perf_counter()
        preview = local.prepare_preview(image, ppocr.cv2, 384)
        common = local.components(ppocr, preview)
        global_ms = 1000 * (perf_counter() - started)
        global_wh = (preview.shape[1], preview.shape[0])
        if parent_i == 0:
            for edge in SIZES:
                for arm in DETECTORS:
                    evaluate_window(image, windows[0], edge, common, global_wh, hints, ppocr, craft, arm)
        scans = []
        for window_i, window in enumerate(windows):
            by_size = {}
            for edge in SIZES:
                trials = {arm: [] for arm in DETECTORS}
                for repeat in range(2):
                    pair = DETECTORS if (parent_i + window_i + repeat) % 2 == 0 else DETECTORS[::-1]
                    for arm in pair:
                        trials[arm].append(evaluate_window(image, window, edge, common, global_wh, hints, ppocr, craft, arm))
                if len({x["preview_rgb_sha256"] for trial in trials.values() for x in trial}) != 1:
                    raise ValueError(f"Local RGB differs between detector arms: {uid}/{window}/{edge}")
                for arm, values in trials.items():
                    a, b = ({k: v for k, v in value.items() if k != "elapsed_ms"} for value in values)
                    if a != b:
                        raise ValueError(f"Repeat changed the detector output: {uid}/{window}/{edge}/{arm}")
                by_size[str(edge)] = {arm: {**trial[0], "repeat_ms": [value["elapsed_ms"] for value in trial]}
                                      for arm, trial in trials.items()}
            scans.append({"window_xyxy": window, "by_edge": by_size})
        rows.append({"id": uid, "original_wh": image.size, "decode_ms": decode_ms, "global384_ms": global_ms,
                     "scans": scans})
    if torch.cuda.is_initialized():
        raise RuntimeError("A CPU diagnostic must keep CUDA uninitialized")
    artifact = out / "predictions.json"
    save(artifact, {"rows": rows, "ppocr": ppocr.metadata, "numpy_version": np.__version__, "torch_version": torch.__version__,
                    "load_ms": {"ppocr": ppocr_load_ms, "craft": craft_load_ms}, "craft_weights_sha256": sha(checkpoint),
                    "threads": {"torch": torch.get_num_threads(), "ort": ppocr.metadata["cpu_threads"]}})
    files = [manifest, panel, source, archive, artifact, checkpoint, Path(ppocr.metadata["model_path"]),
             *(p for p in (out / "runtime").rglob("*") if p.is_file())]
    save(out / "prediction_freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in sorted(files)]})
    return read(artifact)["rows"], files


def measure(proposal, target, wh, criterion):
    min_coverage, min_height = criterion
    usable = []
    for index, rank in enumerate(proposal["ranked"], 1):
        coverage, height = reach(rank["roi"], target, wh)
        if rank.get("tile_index") is not None and coverage >= min_coverage and height >= min_height:
            usable.append(index)
    coverage, height = reach(proposal["selected"], target, wh)
    return {"usable_local_ranks": usable, "selected_usable": coverage >= min_coverage and height >= min_height}


def score(predictions, historical, panel):
    gold = {r["id"]: r["target_bbox"] for r in read(historical)["rows"]}
    previous = {r["id"]: r for r in read(panel)["rows"]}
    records = []
    for parent in predictions:
        uid, wh = parent["id"], parent["original_wh"]
        for scan, old in zip(parent["scans"], previous[uid]["target_covering_fixed_windows"], strict=True):
            if scan["window_xyxy"] != old["window"]["source_box"]:
                raise ValueError(f"Frozen windows changed: {uid}")
            for edge, variants in scan["by_edge"].items():
                row = {"id": uid, "window_xyxy": scan["window_xyxy"], "edge": int(edge), "arms": {}}
                for name, proposal in variants.items():
                    row["arms"][name] = {key: measure(proposal, gold[uid], wh, rule) for key, rule in CRITERIA.items()}
                    row["arms"][name]["local_cpu_ms"] = float(np.median(proposal["repeat_ms"]))
                ref, actual = old["scores"][edge], row["arms"]["ppocr"]["main"]
                if ([x["rank"] for x in ref["usable"]] != actual["usable_local_ranks"]
                        or ref["selected_usable"] != actual["selected_usable"]):
                    raise ValueError(f"PP-OCR geometry does not match the prior exact window result: {uid}/{edge}")
                records.append(row)
    return records


def summarize(records):
    result = {}
    for edge in SIZES:
        subset = [row for row in records if row["edge"] == edge]
        methods = {}
        for arm in DETECTORS:
            times = [row["arms"][arm]["local_cpu_ms"] for row in subset]
            scored = {key: {
                "candidate_parents": sorted({row["id"] for row in subset if row["arms"][arm][key]["usable_local_ranks"]}),
                "selected_parents": sorted({row["id"] for row in subset if row["arms"][arm][key]["selected_usable"]}),
                "candidate_windows": sum(bool(row["arms"][arm][key]["usable_local_ranks"]) for row in subset),
                "selected_windows": sum(row["arms"][arm][key]["selected_usable"] for row in subset),
            } for key in CRITERIA}
            methods[arm] = {**scored, "median_cpu_ms": float(np.median(times)), "p95_cpu_ms": float(np.quantile(times, .95))}
        current, alt = ({*methods[arm]["main"]["candidate_parents"]} for arm in DETECTORS)
        d = [row["arms"]["craft"]["local_cpu_ms"] - row["arms"]["ppocr"]["local_cpu_ms"] for row in subset]
        result[str(edge)] = {"methods": methods, "windows": len(subset), "craft_gained_parents": sorted(alt - current),
                             "craft_lost_parents": sorted(current - alt), "net_parents": len(alt) - len(current),
                             "median_paired_cpu_delta_ms": float(np.median(d))}
    return result


def main(manifest, panel, prior_report, source, archive, out):
    predictions, files = predict(manifest, panel, source, archive, out)
    records = score(predictions, prior_report, panel)
    summaries = summarize(records)
    high = summaries["384"]
    advance = high["net_parents"] >= 2
    cpu_swap = advance and high["methods"]["craft"]["median_cpu_ms"] <= high["methods"]["ppocr"]["median_cpu_ms"]
    report = out / "report.json"
    save(report, {"status": "complete", "scope": "known-window development diagnostic, no added VLM QA",
                  "gpu_requests": 0, "training": False, "parents": 15, "fixed_windows": 40, "ppocr_window_replays": len(records),
                  "summaries": summaries, "rows": records, "decision": {"independent_candidate_worth_testing": advance,
                                                                         "replace_cpu_path": cpu_swap},
                  "shared_cpu_ms_median": {f: float(np.median([row[f] for row in predictions]))
                                           for f in ("decode_ms", "global384_ms")}})
    files.extend((out / "prediction_freeze.json", prior_report, report))
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in sorted(files)]})
    status(out, "complete", parents=15, windows=40, freeze_sha256=verify_freeze(out))
    print(report, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("manifest", "window_panel", "prior_report", "source_archive", "checkpoint_archive", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    main(*(path.resolve(strict=True) for path in vars(args).values()))
