"""Run and score the fixed-budget noncollision foil on the same four photo parents."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import traceback

from scripts.rres_budget_boundary import collision_worker as collision
from scripts.rres_natural_boundary.worker import render
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status


ARMS, EXPECTED = collision.ARMS, collision.EXPECTED
PARENTS, AREA, K, GRID = collision.PARENTS, collision.AREA, collision.K, collision.GRID
crossover, external = collision.crossover, collision.external


def prepare(manifest):
    data = read(manifest)
    rows = data["items"]
    if (data["schema"] != 1 or data["stage"] != "matched_noncrop_collision_foil" or len(rows) != PARENTS
            or len({row["id"] for row in rows}) != PARENTS or len({row["parent"] for row in rows}) != PARENTS):
        raise ValueError("Expected the four frozen matched noncollision parents")
    items = []
    for row in rows:
        uid, roi = row["id"], row["roi_normalized_xyxy"]
        if (not uid or not row["parent"] or row["prompt"] != collision.PROMPT or set(row["views"]) != set(ARMS)
                or len(roi) != 4 or not all(math.isfinite(x) for x in roi)
                or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
            raise ValueError(f"Unexpected foil identity, question, or shared ROI: {uid}")
        views = {}
        for arm in ARMS:
            view, _ = load_input(manifest.parent, row["views"][arm], materialized=True)
            grid, k, area = budget(view)
            if (view["wh"] != [224, 224] or view["grid"] != grid or grid != GRID or k != K or area != AREA
                    or view["requested_pixels"] != AREA or view["actual_pixels"] != AREA):
                raise ValueError(f"Expected the shared 224×224, 64-token ROI: {uid}/{arm}")
            views[arm] = {**view, "k": k, "area": area}
        for tier in ("low", "source"):
            if any(views[f"{tier}6"][key] == views[f"{tier}8"][key] for key in ("sha256", "rgb_sha256")):
                raise ValueError(f"The foil {tier} siblings must have distinct RGB rasters: {uid}")
        items.append({"id": uid, "parent": row["parent"], "prompt": row["prompt"], "views": views,
                      "roi_normalized_xyxy": roi, "source_roi_xyxy": row["source_roi_xyxy"],
                      "producer_cpu_receipts": row["pinned_cpu_receipts"]})
    return items


def cpu_inputs(items):
    processor = crossover.load_cpu_processor(MODEL, UPSTREAM)
    from qwen_vl_utils import process_vision_info
    import torch

    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    receipts = {}
    for item in items:
        inputs = {}
        for arm, view in item["views"].items():
            packet = crossover.pack(processor, process_vision_info, view, item["prompt"])
            ids = packet.input_ids
            length = ids.shape[1]
            actual = {"k": int(ids.eq(image_token).sum()), "rgb_sha256": view["rgb_sha256"],
                      "bf16_pack_sha256": tensor_sha(packet.pixel_values.bfloat16(), torch),
                      "input_ids_sha256": tensor_sha(ids, torch),
                      "attention_mask_sha256": tensor_sha(packet.attention_mask, torch)}
            if (ids.shape[0] != 1 or actual["k"] != K or not bool((packet.attention_mask == 1).all())
                    or actual != item["producer_cpu_receipts"][arm]):
                raise ValueError(f"Worker and producer stock CPU ingress differ: {item['id']}/{arm}")
            inputs[arm] = {"pixel_sha256": actual["rgb_sha256"], "packed_pixels_sha256": actual["bf16_pack_sha256"],
                           "pixel_values_shape": list(packet.pixel_values.shape), "grid_thw": packet.image_grid_thw.tolist(),
                           "input_ids_sha256": actual["input_ids_sha256"], "attention_mask_sha256": actual["attention_mask_sha256"],
                           "prompt_sha256": crossover.digest_text(item["prompt"]),
                           "rendered_prompt_sha256": crossover.digest_text(render(processor, view["path"], item["prompt"], AREA)),
                           "prompt_tokens": length, "text_prompt_tokens": length - K, "prefill_cache_length_before": 0,
                           "prefill_cache_length": length}
        for tier in ("low", "source"):
            if inputs[f"{tier}6"]["packed_pixels_sha256"] == inputs[f"{tier}8"]["packed_pixels_sha256"]:
                raise ValueError(f"Foil {tier} siblings collapse at native BF16 ingress: {item['id']}")
        text = (*collision.TEXT_LAYOUT, "attention_mask_sha256")
        if not all(all(crossover.compare(inputs["low6"], row, text).values()) for row in inputs.values()):
            raise ValueError(f"Foil inputs changed the shared prompt or text layout: {item['id']}")
        receipts[item["id"]] = inputs
    return receipts


def score_pair(item, rows):
    layout = {arm: crossover.compare(rows["low6"], row, collision.LIVE_LAYOUT) for arm, row in rows.items()}
    result = {"id": item["id"], "parent": item["parent"], "source_roi_xyxy": item["source_roi_xyxy"],
              "roi_normalized_xyxy": item["roi_normalized_xyxy"], "answers": {arm: row["answer"] for arm, row in rows.items()},
              "token_ids": {arm: row["token_ids"] for arm, row in rows.items()},
              "layout_identity": all(all(checks.values()) for checks in layout.values()), "layout_checks": layout}
    for tier in ("low", "source"):
        left, right = (rows[f"{tier}{digit}"] for digit in "68")
        correct = {"6": left["answer"].strip() == "6", "8": right["answer"].strip() == "8"}
        result.update({f"{tier}_exact_correct": correct, f"both_{tier}_exact": all(correct.values()),
                       f"{tier}_actual_bf16_inputs_distinct": left["receiver_packed_sha256"] != right["receiver_packed_sha256"],
                       f"{tier}_features_distinct": left["donor_features_sha256"] != right["donor_features_sha256"],
                       f"{tier}_first_logits_distinct": left["first_logits_sha256"] != right["first_logits_sha256"],
                       f"{tier}_output_token_ids_distinct": left["token_ids"] != right["token_ids"]})
    return result


def report(run, items, setup):
    terminal, preflight_path = read(run / "status.json"), run / "worker_preflight.json"
    preflight = read(preflight_path)
    if (terminal["stage"] != "complete" or terminal["counts"] != EXPECTED or terminal["completed_parents"] != PARENTS
            or preflight["expected_counts"] != EXPECTED
            or terminal["manifest_sha256"] != setup["manifest_sha256"] or preflight["manifest_sha256"] != setup["manifest_sha256"]
            or terminal["worker_preflight_sha256"] != sha(preflight_path)):
        raise ValueError("Expected the completed frozen foil panel")
    roster = {item["id"]: item for item in items}
    rows = {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm = key = (row["id"], row["arm"])
            if (key in rows or uid not in roster or arm not in ARMS or row["kind"] != "qa" or row["status"] != "complete"
                    or row["truncated"] or row["parent"] != roster[uid]["parent"] or row["visual_k"] != K
                    or row["receiver_grid_thw"] != [GRID] or row["vision_calls"] != 1 or row["prefill_cache_length_before"] != 0
                    or any(not row[section] or not all(row[section].values()) for section in
                           ("reference_checks", "interface_checks", "external_checks", "runtime_integrity"))):
                raise ValueError(f"Unqualified native foil request: {key}")
            cpu, view = preflight["inputs"][uid][arm], roster[uid]["views"][arm]
            if (row["receiver_source_sha256"] != view["sha256"] or row["receiver_rgb_sha256"] != cpu["pixel_sha256"]
                    or row["receiver_packed_sha256"] != cpu["packed_pixels_sha256"]
                    or row["receiver_pixel_values_shape"] != cpu["pixel_values_shape"]
                    or not all(crossover.compare(row, cpu, collision.TEXT_LAYOUT).values())):
                raise ValueError(f"Observed foil input differs from the archived CPU pack: {key}")
            rows[key] = row
    if rows.keys() != {(item["id"], arm) for item in items for arm in ARMS}:
        raise ValueError("The foil ledger does not cover all four arms for every parent")
    pairs = [score_pair(item, {arm: rows[item["id"], arm] for arm in ARMS}) for item in items]
    layouts = sum(pair["layout_identity"] for pair in pairs)
    valid = layouts == PARENTS and all(pair[f"{tier}_actual_bf16_inputs_distinct"] for pair in pairs for tier in ("low", "source"))
    stats = {f"{tier}_both_correct_parents": sum(pair[f"both_{tier}_exact"] for pair in pairs) for tier in ("low", "source")}
    diagnostics = {f"{tier}_{field}_parents": sum(pair[f"{tier}_{field}"] for pair in pairs) for tier in ("low", "source")
                   for field in ("actual_bf16_inputs_distinct", "features_distinct", "first_logits_distinct", "output_token_ids_distinct")}
    save(run / "analysis/report.json", {"protocol": "fixed-budget matched noncollision foil", "manifest_sha256": setup["manifest_sha256"],
                                         "requests_sha256": sha(run / "requests.jsonl"), "parents": PARENTS, "counts": EXPECTED,
                                         "visual_k": K, "status": "complete" if valid else "hold_input_or_layout_identity",
                                         "matched_layout_parents": layouts, **stats, **diagnostics, "items": pairs})
    if not valid:
        raise RuntimeError("Foil layout or distinct-input contract failed")
    print(f"Foil both low labels exact {stats['low_both_correct_parents']}/{PARENTS}, both source labels exact "
          f"{stats['source_both_correct_parents']}/{PARENTS}", flush=True)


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
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": PARENTS, "arms": list(ARMS),
             "expected_counts": EXPECTED, "max_new_tokens": crossover.CAP, "actual_visual_k": K, "actual_pixels": AREA,
             "seconds": args.seconds}
    if args.report_only:
        report(run, items, setup)
        return
    run.mkdir(parents=True, exist_ok=True)
    preflight_path = run / "worker_preflight.json"
    if args.preflight:
        if preflight_path.exists():
            raise FileExistsError(f"Preserving existing processor witnesses: {preflight_path}")
        inputs = cpu_inputs(items)
        save(preflight_path, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print("Foil CPU preflight passed 16 native packs and four distinct low BF16 sibling pairs", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated inference run: {run}")
    preflight = read(preflight_path)
    if any(preflight[key] != value for key, value in setup.items()):
        raise ValueError("The foil run differs from the archived preflight")
    receipts = {collision.request_key(item, arm): {"A": preflight["inputs"][item["id"]][arm]} for item in items for arm in ARMS}
    setup["worker_preflight_sha256"] = sha(preflight_path)
    status(run, "loading", **setup, counts={"qa": 0})
    done = 0
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", engine.metadata)
        study = external.Study(engine, run, receipts, args.seconds)
        status(run, "running", **setup, counts={"qa": 0}, completed_parents=0)
        for number, item in enumerate(items, 1):
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                collision.call(study, run, item, arm)
                done += 1
            status(run, "running", **setup, counts={"qa": done}, completed_parents=number)
        status(run, "complete", **setup, counts={"qa": done}, completed_parents=len(items))
    except BaseException as error:
        status(run, "failed", **setup, counts={"qa": done}, completed_parents=done // len(ARMS),
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
