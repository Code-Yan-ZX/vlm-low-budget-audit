"""Run and score fixed-budget stock requests on constructed photo collisions."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import traceback

from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_natural_boundary.worker import render
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_same_pixel_external import worker as external


ARMS = ("low6", "low8", "source6", "source8")
PROMPT = "What single digit is printed on the gray label? Give only the digit."
PARENTS, AREA, K = 4, 50176, 64
GRID = [1, 16, 16]
EXPECTED = {"qa": PARENTS * len(ARMS)}
TEXT_LAYOUT = ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256", "prompt_tokens", "text_prompt_tokens",
               "prefill_cache_length_before", "prefill_cache_length")
LIVE_LAYOUT = (*TEXT_LAYOUT, "receiver_grid_thw", "visual_k", "image_slots", "prefill_position_ids_sha256",
               "prefill_cache_position_sha256", "next_decode_position_ids_sha256", "rope_deltas_sha256")


def prepare(manifest):
    rows = read(manifest)["items"]
    if (len(rows) != PARENTS or len({row["id"] for row in rows}) != PARENTS
            or len({row["parent"] for row in rows}) != PARENTS):
        raise ValueError("Expected the four frozen constructed photo parents")
    items = []
    for row in rows:
        uid = row["id"]
        if not uid or not row["parent"] or row["prompt"] != PROMPT or set(row["views"]) != set(ARMS):
            raise ValueError(f"Unexpected collision identity, task or four-arm roster: {uid}")
        roi = row["roi_normalized_xyxy"]
        if (len(roi) != 4 or not all(math.isfinite(x) for x in roi)
                or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError(f"Invalid shared normalized ROI: {uid}")
        views = {}
        for arm in ARMS:
            view, _ = load_input(manifest.parent, row["views"][arm], materialized=True)
            grid, k, area = budget(view)
            if (view["wh"] != [224, 224] or view["grid"] != GRID or grid != GRID or k != K
                    or area != AREA or view["requested_pixels"] != AREA):
                raise ValueError(f"Expected the matched 64-token crop raster: {uid}/{arm}")
            views[arm] = {**view, "k": k, "area": area}
        a, b, c, d = (views[arm] for arm in ARMS)
        if (a["sha256"] != b["sha256"] or a["rgb_sha256"] != b["rgb_sha256"]
                or c["sha256"] == d["sha256"] or c["rgb_sha256"] == d["rgb_sha256"]):
            raise ValueError(f"Expected byte-identical low siblings and distinct source siblings: {uid}")
        items.append({"id": uid, "parent": row["parent"], "prompt": row["prompt"], "views": views,
                      "roi_normalized_xyxy": roi, "source_roi_xyxy": row["source_roi_xyxy"]})
    return items


def cpu_inputs(items):
    processor = crossover.load_cpu_processor(MODEL, UPSTREAM)
    from qwen_vl_utils import process_vision_info
    import torch

    receipts = {}
    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    for item in items:
        inputs = {}
        for arm, view in item["views"].items():
            batch = crossover.pack(processor, process_vision_info, view, item["prompt"])
            ids = batch.input_ids
            length = ids.shape[1]
            if (ids.shape[0] != 1 or int(ids.eq(image_token).sum()) != K
                    or not bool((batch.attention_mask == 1).all())):
                raise ValueError(f"Invalid fixed image/text placeholders or padding: {item['id']}/{arm}")
            inputs[arm] = {"pixel_sha256": view["rgb_sha256"], "packed_pixels_sha256": tensor_sha(batch.pixel_values.bfloat16(), torch),
                           "pixel_values_shape": list(batch.pixel_values.shape), "grid_thw": batch.image_grid_thw.tolist(),
                           "input_ids_sha256": tensor_sha(ids, torch), "prompt_sha256": crossover.digest_text(item["prompt"]),
                           "rendered_prompt_sha256": crossover.digest_text(render(processor, view["path"], item["prompt"], AREA)),
                           "prompt_tokens": length, "text_prompt_tokens": length - K, "prefill_cache_length_before": 0,
                           "prefill_cache_length": length}
        low6, low8, source6, source8 = (inputs[arm] for arm in ARMS)
        if (low6 != low8 or source6["packed_pixels_sha256"] == source8["packed_pixels_sha256"]
                or any(not all(crossover.compare(low6, row, TEXT_LAYOUT).values()) for row in inputs.values())):
            raise ValueError(f"Expected exact low pack identity, distinct source packs and one text layout: {item['id']}")
        receipts[item["id"]] = inputs
    return receipts


def request_key(item, arm):
    return f"{item['id']}:{arm}"


def call(study, run, item, arm):
    row = {"id": item["id"], "parent": item["parent"], "arm": arm, "view": arm, "kind": "qa"}
    request = {"id": request_key(item, arm), "prompt": item["prompt"], "views": {"A": item["views"][arm]},
               "maps": {"AA": list(range(K))}}
    try:
        row.update(study.invoke(request, "AA_stock", "qa"))
        sections = ("reference_checks", "interface_checks", "external_checks", "runtime_integrity")
        if any(not row[key] or not all(row[key].values()) for key in sections):
            failures = [f"{key}.{name}" for key in sections for name, passed in row[key].items() if not passed]
            raise RuntimeError(f"Stock collision request failed at {item['id']}/{arm}: {failures}")
        row["status"] = "complete"
    except BaseException as error:
        row.update(status="failed", error=repr(error))
        append(run / "requests.jsonl", row)
        raise
    append(run / "requests.jsonl", row)


def score_pair(item, rows):
    low6, low8, source6, source8 = (rows[arm] for arm in ARMS)
    low_replay = crossover.compare(low6, low8, external.NOOP_FIELDS)
    layout = {arm: crossover.compare(low6, row, LIVE_LAYOUT) for arm, row in rows.items()}
    source_correct = {"6": source6["answer"].strip() == "6", "8": source8["answer"].strip() == "8"}
    low_correct = {"6": low6["answer"].strip() == "6", "8": low8["answer"].strip() == "8"}
    exact_collision = all(low_replay.values())
    valid_layout = all(all(checks.values()) for checks in layout.values())
    both_source = all(source_correct.values())
    return {"id": item["id"], "parent": item["parent"], "source_roi_xyxy": item["source_roi_xyxy"],
            "roi_normalized_xyxy": item["roi_normalized_xyxy"],
            "answers": {arm: row["answer"] for arm, row in rows.items()},
            "token_ids": {arm: row["token_ids"] for arm, row in rows.items()},
            "low_exact_replay": exact_collision, "low_replay_checks": low_replay,
            "layout_identity": valid_layout, "layout_checks": layout, "low_exact_correct": low_correct,
            "source_exact_correct": source_correct, "both_source_exact": both_source,
            "low_can_distinguish_siblings": low6["token_ids"] != low8["token_ids"],
            "source_features_distinct": source6["donor_features_sha256"] != source8["donor_features_sha256"],
            "strict_source_acquisition_witness": exact_collision and valid_layout and both_source and not all(low_correct.values())}


def report(run, items, setup):
    terminal = read(run / "status.json")
    preflight_path = run / "worker_preflight.json"
    preflight = read(preflight_path)
    if (terminal["stage"] != "complete" or terminal["counts"] != EXPECTED
            or terminal["manifest_sha256"] != setup["manifest_sha256"] or terminal["completed_parents"] != PARENTS
            or preflight["manifest_sha256"] != setup["manifest_sha256"] or preflight["expected_counts"] != EXPECTED
            or terminal["worker_preflight_sha256"] != sha(preflight_path)):
        raise ValueError("Expected the complete frozen execution before scoring")
    roster = {item["id"]: item for item in items}
    rows = {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["id"], row["arm"])
            uid, arm = key
            if (key in rows or uid not in roster or arm not in ARMS or row["status"] != "complete"
                    or row["kind"] != "qa" or row["truncated"] or row["parent"] != roster[uid]["parent"]
                    or row["vision_calls"] != 1 or row["visual_k"] != K or row["receiver_grid_thw"] != [GRID]
                    or row["prefill_cache_length_before"] != 0
                    or any(not row[field] or not all(row[field].values()) for field in
                           ("reference_checks", "interface_checks", "external_checks", "runtime_integrity"))):
                raise ValueError(f"Unqualified collision request: {key}")
            cpu = preflight["inputs"][uid][arm]
            raster = roster[uid]["views"][arm]
            if (row["receiver_source_sha256"] != raster["sha256"] or row["receiver_rgb_sha256"] != cpu["pixel_sha256"]
                    or row["receiver_packed_sha256"] != cpu["packed_pixels_sha256"]
                    or row["receiver_pixel_values_shape"] != cpu["pixel_values_shape"]
                    or not all(crossover.compare(row, cpu, TEXT_LAYOUT).values())):
                raise ValueError(f"Collision request differs from stock CPU ingress: {key}")
            rows[key] = row
    if rows.keys() != {(item["id"], arm) for item in items for arm in ARMS}:
        raise ValueError("The collision ledger differs from the frozen four-pair roster")
    results = [score_pair(item, {arm: rows[item["id"], arm] for arm in ARMS}) for item in items]
    low_count = sum(pair["low_exact_replay"] for pair in results)
    layouts = sum(pair["layout_identity"] for pair in results)
    source_count = sum(pair["both_source_exact"] for pair in results)
    witnesses = sum(pair["strict_source_acquisition_witness"] for pair in results)
    report = {"protocol": "fixed-budget constructed-on-photo collision acquisition", "manifest_sha256": setup["manifest_sha256"],
              "requests_sha256": sha(run / "requests.jsonl"), "parents": PARENTS, "counts": EXPECTED, "visual_k": K,
              "status": "complete" if low_count == layouts == PARENTS else "hold_input_or_replay_identity",
              "low_exact_replay_parents": low_count, "matched_layout_parents": layouts, "source_both_correct_parents": source_count,
              "strict_source_acquisition_witnesses": witnesses, "items": results}
    save(run / "analysis/report.json", report)
    if report["status"] != "complete":
        raise RuntimeError("Observed low sibling or fixed layout did not replay exactly")
    print(f"Low siblings replay {low_count}/{PARENTS}, both source labels exact {source_count}/{PARENTS}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=420)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items = prepare(manifest)
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items), "arms": list(ARMS),
             "expected_counts": EXPECTED, "max_new_tokens": crossover.CAP, "actual_visual_k": K, "actual_pixels": AREA,
             "seconds": args.seconds}
    if args.report_only:
        report(run, items, setup)
        return
    run.mkdir(parents=True, exist_ok=True)
    preflight_file = run / "worker_preflight.json"
    if args.preflight:
        if preflight_file.exists():
            raise FileExistsError(f"Preserving existing CPU witnesses: {preflight_file}")
        inputs = cpu_inputs(items)
        save(preflight_file, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"Stock CPU ingress verified for all {EXPECTED['qa']} four-way collision rasters", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated inference run: {run}")
    frozen = read(preflight_file)
    if any(frozen[key] != value for key, value in setup.items()):
        raise ValueError("The collision run no longer matches its frozen CPU preflight")
    receipts = {request_key(item, arm): {"A": frozen["inputs"][item["id"]][arm]} for item in items for arm in ARMS}
    setup["worker_preflight_sha256"] = sha(preflight_file)
    status(run, "loading", **setup, counts={"qa": 0})
    done = 0
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", engine.metadata)
        study = external.Study(engine, run, receipts, args.seconds)
        status(run, "running", **setup, counts={"qa": done}, completed_parents=0)
        for number, item in enumerate(items, 1):
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                call(study, run, item, arm)
                done += 1
            status(run, "running", **setup, counts={"qa": done}, completed_parents=number)
        status(run, "complete", **setup, counts={"qa": done}, completed_parents=len(items))
    except BaseException as error:
        status(run, "failed", **setup, counts={"qa": done}, completed_parents=done // len(ARMS),
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
