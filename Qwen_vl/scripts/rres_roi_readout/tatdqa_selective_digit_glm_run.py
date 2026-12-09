"""Freeze GLM native low-budget one-digit edits and single-slot readout on the original TAT-DQA pages."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import ceil, floor, prod
from pathlib import Path
from shutil import copy2, copytree
from types import SimpleNamespace
import subprocess
import time
import traceback

import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import screenqa_digit_glm_preflight as physical
from scripts.rres_roi_readout import tatdqa_connected_fields_glm_ordinal as ordinal
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


glm, stock = physical.glm, physical.stock
digit, ocr, shuffle = physical.digit, physical.ocr, physical.shuffle
ARMS, ORDERS = physical.ARMS, physical.ORDERS
LOW, REAL, SHAM = ARMS
ROLES = ("unedited", "edited")
ROOT = physical.screen.ROOT
OUT = ROOT / "tatdqa_selective_digit_single_slot_glm_20261203_v3"
INTAKE = ROOT / "cpu_tatdqa_numeric_confirmation_intake_20261203"
INTAKE_SHA = "a91c893349fc42becc94e895b2efcba3254f235012553b330a21f51d74e5a288"
SOURCE = ROOT / "tatdqa_selective_digit_confirmation_transcribe_qwen3_20261203_v2"
SOURCE_SHA = "02ef4efb550ebf1a55599d6849a208c230daff5e93d4bf84801466147829c136"
AUTH = ROOT / "tatdqa_selective_digit_confirmation_qwen3_20261203"
AUTH_SHA = "733b543255855705bca89ef000a4a2eb89039137bccc8faf92dc0fd452381b25"
PATCH, CAP = 14, 256
STUDY = "tatdqa_glm_native_selective_digit_single_slot"
MODULE = "scripts.rres_roi_readout.tatdqa_selective_digit_glm_run"
TEXT = ("The first image is the whole page. Read the main printed numeral in the {slot} image. "
        "Return only that numeral, without any explanation.")
LAYOUT = (*stock.LAYOUT_FIELDS, "rendered_prompt_sha256", "visual_k", "grid_thw", "image_slots", "packed_vision_rows")
VISUAL = ("grid_thw", "visual_k", "packed_vision_rows", "rgb_sha256", "context_bf16_sha256", "roi_bf16_sha256",
          "view_bf16_sha256")


def raster(raw, context, transform, field, other, renderer, reader):
    loc = field["layout"]
    crop = loc["source_box"]
    if intersection_area(crop, other["layout"]["source_box"]):
        raise ValueError("Frozen digit receiving crops must be physically disjoint")
    wh = physical.canvas_size(loc["canvas_wh"], 8)
    fit = renderer.fitted_size(crop[2] - crop[0], crop[3] - crop[1], wh)
    donor, base, origin, corner = physical.glm_run.native.connected.band.band_crop(
        raw, context, transform, crop, wh, fit, renderer)
    rendered = [*origin, origin[0] + fit[0], origin[1] + fit[1]]
    value = field["value"]
    x, y, w, h = value["bbox"]
    printed = value["text"]
    potential = digit.native.project_box((x, y, x + w, y + h), crop, fit, origin)
    margin = 4 * 7 / 8
    guard = [floor(potential[0] - margin), floor(potential[1] - margin),
             ceil(potential[2] + margin), ceil(potential[3] + margin)]
    receipt = {"source_box_xyxy": crop, "raw_digit_xyxy": [x, y, x + w, y + h], "value": printed, "canvas_wh": wh,
               "context_box_xyxy": corner, "fitted_wh": fit, "canvas_origin_xy": origin, "guard_xyxy": guard}
    if tuple(digit.native.clip_box(guard, rendered)) != tuple(guard):
        return None, {**receipt, "eligible": False, "reason": "native_guard_exceeds_exact_crop_content"}
    tx, ty, ex, ey = guard
    real = base.copy()
    real.paste(donor.crop(guard), (tx, ty))
    sham, dose = shuffle.matched_shuffle(base, real, guard, patch=PATCH)
    views = {LOW: base, REAL: real, SHAM: sham}
    baseline, actual, synthetic = (np.asarray(im, dtype=np.int16) for im in views.values())
    diff, diffs = actual - baseline, synthetic - baseline
    outside = np.ones(baseline.shape[:2], dtype=bool)
    outside[ty:ey, tx:ex] = False
    exact = all(np.array_equal(physical.vector_multiset(diff[y:y + PATCH, x:x + PATCH].reshape(-1, 3)),
                               physical.vector_multiset(diffs[y:y + PATCH, x:x + PATCH].reshape(-1, 3)))
                for y, x in product(range(0, base.height, PATCH), range(0, base.width, PATCH)))
    if np.any(diff[outside]) or np.any(diffs[outside]) or not exact:
        raise ValueError("Raw protected support or native signed sham dose failed")
    tight = ocr.tight_box(potential, rendered)
    readings = {arm: ocr.witness.transcribe(*reader, im.crop(tight)) for arm, im in views.items()}
    low_fit, low_offset = transform["context_fitted_wh"], transform["context_origin_xy"]
    projected_ctx = [a * low_fit[i % 2] / raw.size[i % 2] + low_offset[i % 2]
                     for i, a in enumerate(receipt["raw_digit_xyxy"])]
    context_box = ocr.tight_box(projected_ctx, (*low_offset, low_offset[0] + low_fit[0], low_offset[1] + low_fit[1]))
    global_ocr = ocr.witness.transcribe(*reader, context.crop(context_box))
    gates = {"real_number_exact_confident": ocr.trusted(printed, readings[REAL]), "sham_number_inexact": not ocr.exact(printed, readings[SHAM]),
             "moved_fraction_ge_0_75": dose["moved_energy_fraction"] >= .75, "distinct_edits": not np.array_equal(diff, diffs)}
    return views, {**receipt, **dose, "gates": gates, "eligible": all(gates.values()), "digit_ocr": readings, "global_digit_ocr": global_ocr,
                   "low_exact": ocr.exact(printed, readings[LOW]), "global_exact": ocr.exact(printed, global_ocr),
                   "outside_numeric_guard_rgb_exact": True, "exact_native14_signed_vector_each_patch": exact}


def pack(item, arm, runtime):
    processor, config, torch, cls = runtime
    views = item["arms"][arm]
    content = [{"type": "image"} for view in views] + [{"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=[read_rgb(view) for view in views], text=prompt, return_tensors="pt")
    grid = batch.image_grid_thw.tolist()
    rows = tuple(map(prod, grid))
    k = int((batch.input_ids == config.image_token_id).sum())
    if (grid != [view["grid"] for view in views] or sum(rows) != 4 * k or rows[1:] != (32, 32)
            or k != item["actual_visual_k"] or list(batch.pixel_values.shape) != [4 * k, 1176]):
        raise ValueError("The processor changed original stock context or native 8+8 input positions")
    pos, delta = cls.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                    image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    vis = [glm.tensor_digest(chunk, torch) for chunk in batch.pixel_values.bfloat16().split(rows)]
    return batch, {"grid_thw": grid, "visual_k": k, "packed_vision_rows": 4 * k, "image_slots": 3,
                   "rgb_sha256": [view["rgb_sha256"] for view in views], "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(),
                   "view_bf16_sha256": vis, **stock.tensor_identities(batch, pos, delta, torch)}


def make_studies(parents, context, parts, families, runtime):
    torch = runtime[2]
    idmap = {field["id"]: (field, segment) for field, segment in zip(parents, parts, strict=True)}
    items, proof, order_hash = [], [], {}
    for family in families:
        ordered = family["ordered_original_ids"]
        edited = family["selected_image_slot"] - 2
        if ordered[edited] != family["selected_original_id"]:
            raise ValueError("The Qwen source's selected original numeral is not at the declared physical slot")
        views = {arm: [context, *(idmap[uid][1]["rasters"][arm if i == edited else LOW] for i, uid in enumerate(ordered))]
                 for arm in ARMS}
        expected = None
        for role, slot in zip(ROLES, (1 - edited, edited), strict=True):
            ask, foil = [idmap[ordered[i]][0]["value"]["text"] for i in (slot, 1 - slot)]
            item = {"id": family["id"] + "/glm-" + role, "phase": role, "parent": family["parent"], "source_group_id": family["id"],
                    "image_order": family["image_order"], "selected_original_id": family["selected_original_id"], "arms": views,
                    "actual_visual_k": family["actual_visual_k"], "height_band": "original_80_86k", "asked_crop_slot": slot + 2,
                    "printed_expected": ask, "other_printed": foil,
                    "prompt": TEXT.format(slot=("second", "third")[slot])}
            variant = {arm: pack(item, arm, runtime) for arm in ARMS}
            arrays = {arm: batch.pixel_values.bfloat16() for arm, (batch, _) in variant.items()}
            receipts = {arm: receipt for arm, (_, receipt) in variant.items()}
            box = idmap[ordered[edited]][1]["guard"]
            w, h = views[LOW][edited + 1]["wh"]
            start = 4 * (item["actual_visual_k"] - 16) + 32 * edited
            allow = {start + i for i, (_, _, xy) in enumerate(digit.block_rows(h // PATCH, w // PATCH, PATCH, 2))
                     if digit.intersects(xy, box)}
            keep = sorted(set(range(4 * item["actual_visual_k"])) - allow)
            if (not allow or any(receipts[first][key] != receipts[LOW][key] for first in ARMS for key in LAYOUT)
                    or any(not torch.equal(arrays[LOW][keep], arrays[arm][keep]) or torch.equal(arrays[LOW], arrays[arm])
                           for arm in ARMS[1:])):
                raise ValueError("A GLM native input changed unrelated rows, positions, or actual K")
            hashes = {arm: {key: receipts[arm][key] for key in VISUAL} for arm in ARMS}
            if expected is None:
                expected = hashes
            if expected != hashes:
                raise ValueError("The two prompt slots should see the same complete pixel arrays")
            items.append(item)
            proof.append({"id": item["id"], "arms": receipts, "seed": stock.frozen_seed(item["parent"]),
                          "other_view_and_outside_guard_bf16_exact": True, "allowed_native_digit_rows": sorted(allow)})
        order_hash[family["selected_original_id"], family["image_order"]] = expected
    for selected in idmap:
        a, b = (order_hash[selected, order] for order in ORDERS)
        for arm in ARMS:
            for key in ("grid_thw", "view_bf16_sha256", "rgb_sha256"):
                if b[arm][key] != [a[arm][key][0], a[arm][key][2], a[arm][key][1]]:
                    raise ValueError("Crop reversal did more than permute the two native local slots")
    return items, proof


def fixtures(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], REAL]]


def freeze(root):
    if any(verify_freeze(path) != digest for path, digest in ((SOURCE, SOURCE_SHA), (AUTH, AUTH_SHA), (INTAKE, INTAKE_SHA))):
        raise ValueError("Original physical source, roster, or author QA changed")
    source = read(SOURCE / "manifest.json")
    intake = {row["id"]: row for row in read(INTAKE / "manifest.json")["items"]}
    by_parent = defaultdict(list)
    for item in source["items"]:
        by_parent[item["parent"]].append(item)
    if len(by_parent) != 12 or {len(x) for x in by_parent.values()} != {4} or source["training"] or source["source_model_outcome_files_read_for_freeze"]:
        raise ValueError("Retain every original parent and two digits × two orders without using answers for selection")
    root.mkdir(exist_ok=False)
    images = root / "images"
    images.mkdir()
    renderer = digit.native.frozen_renderer()
    model, dependencies = ocr.model_files()
    reader = ocr.recognizer(model)
    config = stock.make_processor(stock.MODEL)
    config[2].set_num_threads(2)
    audit, items, cases, raws = [], [], [], set()
    for rank, (parent, families) in enumerate(by_parent.items(), 1):
        original = [intake[uid] for uid in families[0]["ordered_original_ids"]]
        if original[0]["raw"] != original[1]["raw"]:
            raise ValueError("The two previously frozen digits were not from exactly the same raster")
        raws.add(Path(original[0]["raw"]["path"]))
        raw = read_rgb(original[0]["raw"])
        reference = families[0]["arms"][LOW]["views"][0]
        wh = physical.canvas_size(reference["wh"], families[0]["actual_visual_k"] - 16)
        fit = renderer.fitted_size(*raw.size, wh)
        context, offset = renderer.canvas(raw, wh, fit)
        layout = {"context_fitted_wh": fit, "context_origin_xy": offset}
        rendered = [raster(raw, context, layout, original[i], original[1 - i], renderer, reader) for i in range(2)]
        eligible = all(row["eligible"] for _, row in rendered)
        strict = eligible and all(not row["low_exact"] and not row["global_exact"] for _, row in rendered)
        audit.append({"parent": parent, "eligible": eligible, "strict_new_readability_both": strict,
                      "fields": [row for _, row in rendered]})
        print(f"GLM original TAT-DQA optical {rank}/12, qualified {eligible}, strict {strict}", flush=True)
        if not eligible:
            continue
        out = images / original[0]["blind_parent_id"]
        out.mkdir()
        ctx = digit.native.view_spec(context, "whole_context", out / "context.png", PATCH)
        parts = [{"guard": receipt["guard_xyxy"], "rasters": {
            arm: digit.native.view_spec(img, f"local_{i}", out / f"{i}_{arm}.png", PATCH) for arm, img in arms.items()}}
                 for i, (arms, receipt) in enumerate(rendered)]
        a, b = make_studies(original, ctx, parts, families, config)
        items.extend(a)
        cases.extend(b)
    if config[2].cuda.is_initialized():
        raise ValueError("Unapproved CUDA initialization")
    census = root / "optics.json"
    save(census, {"registered_parents": 12, "parents": audit, "qualified_parents": sum(x["eligible"] for x in audit),
                  "strict_new_readability_both": sum(x["strict_new_readability_both"] for x in audit), "full_original_visual_groups": 48,
                  "visual_groups": len(items) // 2, "cpu_packets": 3 * len(items), "training": False, "gpu_requests": 0,
                  "model_outcomes_read": False})
    if not items:
        raise ValueError("No same-parent two-field GLM optics passed. The full frozen optical census is kept.")
    versions = glm.author_config(config)
    checkpoints, weights = glm.receipt.verify_checkpoint_receipt()
    dependencies = [census, *dependencies, *raws, *(p for p in images.rglob("*.png")),
                    SOURCE / "freeze.json", AUTH / "freeze.json", INTAKE / "freeze.json", SOURCE / "manifest.json",
                    INTAKE / "manifest.json", Path(physical.__file__), *(Path(p) for p in versions["native_code"])]
    inherited = {row["path"]: row for row in (*checkpoints, *weights)}
    inherited.update({str(path): pin(path) for path in dependencies})
    for role in ROLES:
        run = root / role
        run.mkdir()
        group = [item for item in items if item["phase"] == role]
        ids = {item["id"] for item in group}
        cpu, m, stage = (run / name for name in ("processor.json", "manifest.json", "stage.json"))
        counts = {"probe": 3 * len(group), "gate": 4}
        save(m, {"study_kind": STUDY, "source_freeze_sha256": SOURCE_SHA, "items": group, "role": role, "training": False,
                 "model_outcomes_read": False})
        save(cpu, {"cases": {row["id"]: row for row in cases if row["id"] in ids}, "runtime": versions, "gpu_requests": 0,
                   "model_weights_loaded": False, "manifest_sha256": sha(m)})
        save(stage, {"study_kind": STUDY, "role": role, "counts": counts, "max_new_tokens": CAP, "arms": ARMS,
                     "decode": stock.DECODE, "gates": fixtures(group), "seconds": 14 * sum(counts.values()),
                     "manifest_sha256": sha(m), "processor_sha256": sha(cpu)})
        snap = run / "snapshot"
        copytree(ordinal.qa.OUT / "snapshot", snap)
        base = Path(__file__).resolve().parents[2]
        for f in local_sources([Path(__file__).resolve()]):
            target = snap / "Qwen_vl" / f.relative_to(base)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(f, target)
        pins = {**inherited, **{str(p): pin(p) for p in (m, cpu, stage, *(p for p in snap.rglob("*") if p.is_file()))}}
        save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
        digest, *_ = panel(run)
        subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                       env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
        print(role, counts, digest, flush=True)


def panel(run):
    digest = verify_freeze(run)
    m, p, s = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    data, proof, stage = map(read, (m, p, s))
    items = data["items"]
    if (data["study_kind"] != STUDY or stage["study_kind"] != STUDY or data["training"] or data["model_outcomes_read"]
            or data["source_freeze_sha256"] != SOURCE_SHA or stage["role"] != data["role"] or stage["max_new_tokens"] != CAP
            or stage["counts"] != {"probe": len(items) * 3, "gate": 4} or tuple(stage["arms"]) != ARMS
            or stage["decode"] != stock.DECODE or stage["gates"] != fixtures(items)
            or stage["manifest_sha256"] != proof["manifest_sha256"] or stage["manifest_sha256"] != sha(m)
            or stage["processor_sha256"] != sha(p) or proof["gpu_requests"] or proof["model_weights_loaded"]
            or {row["id"] for row in items} != set(proof["cases"])):
        raise ValueError("Frozen GLM low-budget slot experiment changed")
    return digest, stage, items, proof


def entrance(run):
    _, _, items, proof = panel(run)
    cfg = glm.initialize(proof)
    cfg[2].set_num_threads(2)
    for row in items:
        for arm in ARMS:
            if pack(row, arm, cfg)[1] != proof["cases"][row["id"]]["arms"][arm]:
                raise ValueError("Snapshot stock GLM stock input did not exactly replay")
    if cfg[2].cuda.is_initialized():
        raise ValueError("CPU packet replay unexpectedly touched CUDA")
    print("Stock CPU snapshot exact packets", len(items) * 3, flush=True)


def command(run, action):
    return [str(glm.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def schedule(stage, items):
    for uid, arm in stage["gates"]:
        yield from (("gate", uid, arm, repeat) for repeat in range(2))
    yield from (("probe", row["id"], arm, None) for row in items for arm in ARMS)


def execute(run):
    from transformers import Glm4vForConditionalGeneration

    digest, stage, items, proof = panel(run)
    if (run / "status.json").exists() or (run / "requests.jsonl").exists():
        raise FileExistsError("Preserve the exact previous run")
    cfg = glm.initialize(proof)
    processor, _, torch, _ = cfg
    by_id = {row["id"]: row for row in items}
    counts, gates = Counter(), {}
    common = {"freeze_sha256": digest, "training": False, "study_kind": STUDY, "expected_counts": stage["counts"]}
    status(run, "loading", **common, counts={})
    try:
        model, info = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True,
            trust_remote_code=False, output_loading_info=True)
        model.eval().requires_grad_(False)
        if any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")) or any(
                getattr(model.generation_config, key) != value for key, value in stock.DECODE.items()):
            raise RuntimeError("The verified GLM checkpoint or native sampling changed")
        torch.cuda.synchronize(model.device)
        save(run / "runtime.json", {**proof["runtime"], "native_decode": stock.DECODE, "max_new_tokens": CAP, "training": False})
        deadline = time.perf_counter() + stage["seconds"]
        for kind, uid, arm, repeat in schedule(stage, items):
            item, case = by_id[uid], proof["cases"][uid]
            batch, receipt = pack(item, arm, cfg)
            if receipt != case["arms"][arm]:
                raise ValueError("Runtime GLM packet changed")
            result = stock.generate(model, processor, torch, item, arm, batch, receipt, case["seed"], deadline, max_new_tokens=CAP)
            append(run / "requests.jsonl", {**result, "kind": kind, "repeat": repeat})
            if result["status"] != "complete" or not all(result["runtime_integrity"].values()):
                raise ValueError("Native GLM route or deadline failed")
            if kind == "gate" or (uid, arm) in gates:
                anchor = gates.setdefault((uid, arm), result)
                if any(result[k] != anchor[k] for k in glm.REPLAY_KEYS):
                    raise ValueError("Parent-seed replay or its probe twin changed")
            counts[kind] += 1
            status(run, "running", **common, counts=dict(counts))
        if dict(counts) != stage["counts"]:
            raise ValueError("Incomplete frozen GLM scope")
        status(run, "complete", **common, counts=dict(counts))
    except BaseException as error:
        status(run, "failed", **common, counts=dict(counts), error=repr(error), traceback=traceback.format_exc())
        raise


def classify(item, row):
    if row["truncated"]:
        return "truncated"
    if row["answer_absent"] or not row["answer"].strip():
        return "absent"
    case = glm.canonical(row["answer"])
    target, other = (glm.canonical(item[name]) for name in ("printed_expected", "other_printed"))
    if case == target:
        return "asked_value"
    if case == other:
        return "other_value"
    return "other_numeric" if not isinstance(case, str) else "unparsed"


def report(run):
    import json

    digest, stage, items, proof = panel(run)
    state, rt = map(read, (run / "status.json", run / "runtime.json"))
    ledger = run / "requests.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (state["stage"] != "complete" or state["freeze_sha256"] != digest or state["counts"] != stage["counts"]
            or rt["max_new_tokens"] != CAP or rt["native_decode"] != stock.DECODE
            or [(r["kind"], r["id"], r["arm"], r["repeat"]) for r in rows] != list(schedule(stage, items))):
        raise ValueError("Terminal GLM ordinal archive did not match the exact schedule")
    lookup = {item["id"]: item for item in items}
    scored = []
    for row in rows:
        case = proof["cases"][row["id"]]
        frozen = case["arms"][row["arm"]]
        if (row["status"] != "complete" or not all(row["runtime_integrity"].values()) or row["seed"] != case["seed"]
                or row["rgb_sha256"] != frozen["rgb_sha256"] or row["grids"] != frozen["grid_thw"]
                or any(row["actual_layout"][key] != frozen[key] for key in (*stock.LAYOUT_FIELDS, "roi_bf16_sha256"))):
            raise ValueError("Terminal GLM route differs from the stored actual CPU packet")
        if row["kind"] == "probe":
            item = lookup[row["id"]]
            scored.append({"id": row["id"], "parent": item["parent"], "source_group_id": item["source_group_id"], "arm": row["arm"],
                           "role": item["phase"], "order": item["image_order"], "asked_slot": item["asked_crop_slot"],
                           "class": classify(item, row), "answer": row["answer"], "raw_generation_text": row["raw_generation_text"],
                           "generated_tokens": row["generated_tokens"], "cap_reached": row["cap_reached"]})
    out = run / "analysis/report.json"
    if out.exists():
        raise FileExistsError(out)
    save(out, {"ledger_sha256": sha(ledger), "rows": scored, "parent_count": len({row["parent"] for row in items}),
               "by_arm": {arm: dict(Counter(r["class"] for r in scored if r["arm"] == arm)) for arm in ARMS}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    flags = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        entrance(run)
    elif args.worker:
        execute(run)
    elif args.report:
        report(run)
    else:
        digest, stage, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), f"GLM TAT-DQA {stage['role']} slot",
                      post_load_seconds=stage["seconds"])
