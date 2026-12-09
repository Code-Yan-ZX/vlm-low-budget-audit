"""Prepare, run, and score the eight fixed multi-glyph collision pairs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from PIL import Image

from scripts.rres_budget_boundary import collision_worker as collision
from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_same_pixel_external import worker as external


QWEN_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = QWEN_ROOT / "outputs/rres_patch_source/cpu_multiglyph_collision_20261202"
PREPARED = QWEN_ROOT / "outputs/rres_natural_roi/cpu_multiglyph_crops_20261202"
PROMPT = "Transcribe the single character printed on the gray label. Return only that character."
ARMS = ("low_a", "low_b", "source_a", "source_b")
FAMILIES = (("0", "8"), ("3", "9"), ("B", "E"), ("1", "7"))
PARENTS = 8
EXPECTED = {"qa": PARENTS * len(ARMS)}
MIN_SOURCE_BOTH = 6
AREA, K, GRID = collision.AREA, collision.K, collision.GRID
TEXT_LAYOUT, LIVE_LAYOUT = collision.TEXT_LAYOUT, collision.LIVE_LAYOUT
BICUBIC = Image.Resampling.BICUBIC


def rgb_sha(image):
    return sha256(image.tobytes()).hexdigest()


def rgb_read(path, want):
    with Image.open(path) as image:
        if image.mode != "RGB" or rgb_sha(image) != want:
            raise ValueError(f"Original collision artifact changed: {path}")
        return image.copy()


def roi_for(row):
    left, top, right, bottom = row["common_plaque_xyxy_inclusive"]
    right, bottom = right + 1, bottom + 1
    side = max(right - left, bottom - top)
    x0, y0 = (right + left - side) // 2, (top + bottom - side) // 2
    x1, y1 = x0 + side, y0 + side
    a, b, c, d = row["shared_source_ocr_crop_xyxy"]
    w, h = row["source_wh"]
    if not (0 <= x0 <= min(a, left) < max(c, right) <= x1 <= w
            and 0 <= y0 <= min(b, top) < max(d, bottom) <= y1 <= h):
        raise ValueError(f"Source ROI does not cover the fixed glyph crop and plaque: {row['id']}")
    box = (x0, y0, x1, y1)
    normalized = [v / axis for v, axis in zip(box, (w, h, w, h), strict=True)]
    low_w, low_h = row["native_wh"]
    low_box = [v * axis for v, axis in zip(normalized, (low_w, low_h, low_w, low_h), strict=True)]
    return box, normalized, low_box


def save_crop(stage, uid, arm, image, box):
    result = image.resize((224, 224), BICUBIC, box=tuple(box))
    path = stage / "images" / uid / f"{arm}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)
    return {"path": str(path.relative_to(stage)), "wh": [224, 224], "grid": GRID, "requested_pixels": AREA,
            "sha256": sha(path), "rgb_sha256": rgb_sha(result)}


def verify_views(views, uid):
    a, b, c, d = (views[arm] for arm in ARMS)
    if (a["sha256"] != b["sha256"] or a["rgb_sha256"] != b["rgb_sha256"]
            or c["sha256"] == d["sha256"] or c["rgb_sha256"] == d["rgb_sha256"]):
        raise ValueError(f"Expected exact low ROI identity and distinct source ROI pixels: {uid}")


def prepare_crops():
    if PREPARED.exists():
        raise FileExistsError(f"Preserving the existing prepared artifact: {PREPARED}")
    source_freeze = verify_freeze(ORIGINAL)
    plan_file, construct_file, verify_file = (ORIGINAL / name for name in ("plan.json", "report.json", "verification.json"))
    planned, constructed, verified = (read(path) for path in (plan_file, construct_file, verify_file))
    if (constructed["plan_sha256"] != sha(plan_file) or verified["construction_report_sha256"] != sha(construct_file)
            or len(planned["roster"]) != PARENTS or len(constructed["parents"]) != PARENTS or len(verified["records"]) != PARENTS):
        raise ValueError("Expected the existing fixed eight-parent construction and verified roster")
    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    inputs = {plan_file, construct_file, verify_file, ORIGINAL / "freeze.json", Path(__file__).resolve()}
    with TemporaryDirectory(prefix=".multiglyph-", dir=PREPARED.parent) as tmp:
        stage = Path(tmp) / "prepared"
        items = []
        for declaration, row, proof in zip(planned["roster"], constructed["parents"], verified["records"], strict=True):
            uid = row["id"]
            if (declaration["id"] != uid or proof["id"] != uid or declaration["labels"] != row["labels"]
                    or proof["expected"] != row["labels"] or not row["full_rgb_collision"] or not proof["same_complete_cpu_inputs"]
                    or row["visual_k"] != 247):
                raise ValueError(f"The recorded fixed collision proof differs for {uid}")
            paths = [ORIGINAL / row["paths"][side] for side in ("source_a", "source_b")]
            high = [rgb_read(path, digest) for path, digest in zip(paths, row["source_rgb_sha256_pair"], strict=True)]
            old_low_path = ORIGINAL / row["paths"]["same_low"]
            stored_low = rgb_read(old_low_path, row["low_rgb_sha256"])
            wh = tuple(row["native_wh"])
            low = [image.resize(wh, BICUBIC) for image in high]
            if (any(list(image.size) != row["source_wh"] for image in high) or wh[0] * wh[1] != 247 * 784
                    or low[0].tobytes() != low[1].tobytes() or low[0].tobytes() != stored_low.tobytes()):
                raise ValueError(f"Whole 247-token RGB collision no longer replays for {uid}")
            box, normalized, low_box = roi_for(row)
            views = {arm: save_crop(stage, uid, arm, image, crop)
                     for arm, image, crop in zip(ARMS, (*low, *high), (low_box, low_box, box, box), strict=True)}
            verify_views(views, uid)
            items.append({"id": uid, "parent": row["parent"], "labels": row["labels"], "prompt": PROMPT, "views": views,
                          "source_roi_xyxy": list(box), "roi_normalized_xyxy": normalized, "low_roi_xyxy": low_box,
                          "source_glyph_crop_xyxy": row["shared_source_ocr_crop_xyxy"], "old_native_wh": row["native_wh"],
                          "whole_247_rgb_sha256": rgb_sha(stored_low), "whole_247_low_replay": True})
            inputs.update((*paths, old_low_path))
        save(stage / "manifest.json", {"schema": 1, "kind": "fixed_multiglyph_collision", "items": items,
              "construction_freeze_sha256": source_freeze, "plan_sha256": sha(plan_file), "visual_k": K,
              "scope": "Existing synthesized single characters on eight previously exposed HierText photo backgrounds.",
              "roi_rule": "One centered source-pixel square around the original shared plaque and glyph crop. "
                          "Project its exact normalized edges into the full colliding 247-token RGB for both low arms."})
        files = [{"path": str(PREPARED / path.relative_to(stage)), "sha256": sha(path), "size": path.stat().st_size}
                 for path in sorted(stage.rglob("*")) if path.is_file()]
        files.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(inputs))
        save(stage / "freeze.json", {"files": files})
        stage.rename(PREPARED)
    print(f"Frozen {PARENTS} constructed parents and {EXPECTED['qa']} crops at {PREPARED / 'manifest.json'}", flush=True)


def load_roster(manifest):
    data = read(manifest)
    rows = data["items"]
    labels = [tuple(row["labels"]) for row in rows]
    if (data["kind"] != "fixed_multiglyph_collision" or data["visual_k"] != K or len(rows) != PARENTS
            or len({row["id"] for row in rows}) != PARENTS or len({row["parent"] for row in rows}) != PARENTS
            or labels != list(FAMILIES) * 2):
        raise ValueError("Expected the frozen eight-parent, four-family study")
    roster = []
    for row in rows:
        uid = row["id"]
        if (row["prompt"] != PROMPT or set(row["views"]) != set(ARMS) or row["whole_247_low_replay"] is not True):
            raise ValueError(f"Frozen four-arm data differs for {uid}")
        views = {}
        for arm in ARMS:
            view, _ = load_input(manifest.parent, row["views"][arm], materialized=True)
            grid, k, area = budget(view)
            if (grid, k, area) != (GRID, K, AREA) or view["grid"] != GRID or view["requested_pixels"] != AREA:
                raise ValueError(f"Invalid 64-token crop geometry for {uid}/{arm}")
            views[arm] = {**view, "k": k, "area": area}
        verify_views(views, uid)
        roster.append({**row, "views": views})
    return roster


def cpu_inputs(items):
    # The previous auditor's view names are only positional aliases. The wire names stay label-neutral.
    aliases = dict(zip(collision.ARMS, ARMS, strict=True))
    legacy = [{"id": item["id"], "prompt": item["prompt"],
               "views": {old: item["views"][new] for old, new in aliases.items()}} for item in items]
    packed = collision.cpu_inputs(legacy)
    return {uid: {aliases[name]: witness for name, witness in row.items()} for uid, row in packed.items()}


def pair_result(item, rows):
    a, b, c, d = (rows[arm] for arm in ARMS)
    replay = crossover.compare(a, b, external.NOOP_FIELDS)
    layouts = {arm: crossover.compare(a, row, LIVE_LAYOUT) for arm, row in rows.items()}
    predicted = {arm: row["answer"].strip() for arm, row in rows.items()}
    labels = dict(zip(ARMS, item["labels"] * 2, strict=True))
    strict = {arm: text == labels[arm] for arm, text in predicted.items()}
    folded = {arm: text.casefold() == labels[arm].casefold() for arm, text in predicted.items()}
    exact_replay = all(replay.values())
    layout_equal = all(all(fields.values()) for fields in layouts.values())
    both_source = all(strict[arm] for arm in ("source_a", "source_b"))
    return {"id": item["id"], "parent": item["parent"], "labels": item["labels"], "group": "/".join(item["labels"]),
            "answers": {arm: row["answer"] for arm, row in rows.items()},
            "token_ids": {arm: row["token_ids"] for arm, row in rows.items()},
            "low_exact_replay": exact_replay, "low_replay_checks": replay, "layout_identity": layout_equal, "layout_checks": layouts,
            "strict_correct": strict, "casefold_correct": folded, "both_source_strict": both_source,
            "both_source_casefold": all(folded[arm] for arm in ("source_a", "source_b")),
            "source_features_distinct": c["consumed_features_sha256"] != d["consumed_features_sha256"],
            "strict_acquisition_witness": exact_replay and layout_equal and both_source and not (strict["low_a"] and strict["low_b"])}


def summarize(rows):
    return {"parents": len(rows), "low_exact_replay": sum(row["low_exact_replay"] for row in rows),
            "layout_identity": sum(row["layout_identity"] for row in rows),
            "both_source_strict": sum(row["both_source_strict"] for row in rows),
            "both_source_casefold": sum(row["both_source_casefold"] for row in rows),
            "strict_acquisition_witnesses": sum(row["strict_acquisition_witness"] for row in rows),
            "strict_correct": {arm: sum(row["strict_correct"][arm] for row in rows) for arm in ARMS},
            "casefold_correct": {arm: sum(row["casefold_correct"][arm] for row in rows) for arm in ARMS},
            "empty": {arm: sum(not row["answers"][arm].strip() for row in rows) for arm in ARMS}}


def report(run, rows, setup):
    terminal = read(run / "status.json")
    preflight_file = run / "worker_preflight.json"
    preflight = read(preflight_file)
    bindings = {key: value for key, value in setup.items() if key != "seconds"}
    if (terminal["stage"] != "complete" or terminal["counts"] != EXPECTED or terminal["completed_parents"] != PARENTS
            or terminal["worker_preflight_sha256"] != sha(preflight_file)
            or any(record[key] != value for record in (terminal, preflight) for key, value in bindings.items())):
        raise ValueError("Expected the complete frozen 32-request execution before scoring")
    roster = {item["id"]: item for item in rows}
    ledger = run / "requests.jsonl"
    requests = {}
    with ledger.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            uid, arm = row["id"], row["arm"]
            key = uid, arm
            if (key in requests or uid not in roster or arm not in ARMS or row["kind"] != "qa" or row["view"] != arm
                    or row["status"] != "complete" or row["truncated"] or row["parent"] != roster[uid]["parent"]
                    or row["vision_calls"] != 1 or row["image_feature_calls"] != 1 or row["image_slots"] != 1
                    or row["visual_k"] != K or row["donor_k"] != K or row["receiver_grid_thw"] != [GRID]
                    or row["donor_grid_thw"] != [GRID] or row["prefill_cache_length_before"] != 0
                    or any(not row[key] or not all(row[key].values()) for key in
                           ("reference_checks", "interface_checks", "external_checks", "runtime_integrity"))):
                raise ValueError(f"Unqualified stock collision request: {key}")
            witness = preflight["inputs"][uid][arm]
            view = roster[uid]["views"][arm]
            n = len(row["token_ids"])
            if (row["receiver_source_sha256"] != view["sha256"] or row["donor_source_sha256"] != view["sha256"]
                    or row["receiver_rgb_sha256"] != witness["pixel_sha256"] or row["donor_rgb_sha256"] != witness["pixel_sha256"]
                    or row["receiver_packed_sha256"] != witness["packed_pixels_sha256"]
                    or row["donor_packed_sha256"] != witness["packed_pixels_sha256"]
                    or row["receiver_pixel_values_shape"] != witness["pixel_values_shape"]
                    or row["donor_features_sha256"] != row["consumed_features_sha256"]
                    or not all(crossover.compare(row, witness, TEXT_LAYOUT).values())
                    or not 0 < n == row["generated_tokens"] == len(row["step_logits_sha256"]) <= crossover.CAP
                    or row["first_logits_sha256"] != row["step_logits_sha256"][0]
                    or row["final_cache_length"] != row["prefill_cache_length"] + n - 1):
                raise ValueError(f"Actual vision/text ingress or trajectory differs: {key}")
            requests[key] = row
    if requests.keys() != {(uid, arm) for uid in roster for arm in ARMS}:
        raise ValueError("Raw ledger does not cover every fixed parent and each of its four arms")
    parents = [pair_result(item, {arm: requests[uid, arm] for arm in ARMS}) for uid, item in roster.items()]
    result = summarize(parents)
    valid = result["low_exact_replay"] == result["layout_identity"] == PARENTS
    passed = valid and result["both_source_strict"] >= MIN_SOURCE_BOTH
    output = {"status": "complete" if valid else "hold_input_or_replay_identity",
              "outcome": ("source_gate_passed" if passed else "source_gate_not_met" if valid else "hold_input_or_replay_identity"),
              "manifest_sha256": setup["manifest_sha256"], "requests_sha256": sha(ledger), "counts": EXPECTED,
              "visual_k": K, "parents": PARENTS, "summary": result,
              "strict_source_gate": {"min_parents": MIN_SOURCE_BOTH, "observed": result["both_source_strict"], "passed": passed},
              "by_pair": {"/".join(pair): summarize([row for row in parents if row["group"] == "/".join(pair)]) for pair in FAMILIES},
              "scope": "Constructed single-character labels on eight previously exposed HierText photos, one fixed known ROI per parent.",
              "items": parents}
    save(run / "analysis/report.json", output)
    print(output["outcome"], result, flush=True)
    if not valid:
        raise RuntimeError("Exact observed low replay or shared decoder layout was violated")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seconds", type=int, default=420)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        if args.manifest is not None or args.run_dir is not None:
            parser.error("--prepare publishes the independent fixed crop manifest")
        prepare_crops()
        return
    if args.manifest is None or args.run_dir is None or args.seconds < 1:
        parser.error("--manifest, --run-dir and positive --seconds are required to run or report")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items = load_roster(manifest)
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": PARENTS, "arms": list(ARMS),
             "expected_counts": EXPECTED, "max_new_tokens": crossover.CAP, "actual_visual_k": K, "actual_pixels": AREA,
             "seconds": args.seconds}
    if args.report_only:
        report(run, items, setup)
        return
    run.mkdir(parents=True, exist_ok=True)
    preflight = run / "worker_preflight.json"
    if args.preflight:
        if preflight.exists():
            raise FileExistsError(f"Preserving existing CPU witnesses at {preflight}")
        save(preflight, {**setup, "inputs": cpu_inputs(items), "model_weights_loaded": False, "gpu_launched": False})
        print(f"Stock CPU ingress and eight exact low sibling packs verified on all {EXPECTED['qa']} crops", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError(f"Preserving existing run at {run}")
    frozen = read(preflight)
    if any(frozen[key] != value for key, value in setup.items()):
        raise ValueError("Live study differs from its CPU preflight")
    receipts = {collision.request_key(item, arm): {"A": frozen["inputs"][item["id"]][arm]}
                for item in items for arm in ARMS}
    setup["worker_preflight_sha256"] = sha(preflight)
    completed = count = 0
    status(run, "loading", **setup, counts={"qa": count})
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", engine.metadata)
        study = external.Study(engine, run, receipts, args.seconds)
        status(run, "running", **setup, counts={"qa": count}, completed_parents=completed)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            for arm in ARMS[shift:] + ARMS[:shift]:
                collision.call(study, run, item, arm)
                count += 1
            completed += 1
            status(run, "running", **setup, counts={"qa": count}, completed_parents=completed)
        status(run, "complete", **setup, counts={"qa": count}, completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts={"qa": count}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
