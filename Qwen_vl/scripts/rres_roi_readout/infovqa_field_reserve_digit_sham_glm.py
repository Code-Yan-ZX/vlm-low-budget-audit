"""Transfer the full two-chart matched-digit assay to the native GLM-4.1V lattice."""

from argparse import ArgumentParser
from collections import Counter
from inspect import getfile
from itertools import product
import json
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess
import time
import traceback

from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import SOURCE as QWEN_ROOT, local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import infovqa_field_label_swap_glm as glm
from scripts.rres_roi_readout import source_lowfail_positions_glm_preflight as checkpoint
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as stock
from scripts.rres_roi_readout.operational_worker import tensor_digest
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT = checkpoint.ROOT
PREP = ROOT / "cpu_infovqa_field_natural_holdout_reserve_digit_sham_20261203"
SOURCE = ROOT / "cpu_infovqa_field_natural_holdout_reserve_qwen3_20261203"
RASTERS = ROOT / "cpu_infovqa_field_natural_holdout_reserve_digit_sham_glm_rasters_20261203"
RUN = ROOT / "infovqa_field_natural_holdout_reserve_digit_sham_glm_20261203"
PREP_PIN = "5f46e92572aed1732dc12bebf04aa5af061067bb7df01cbdd9f117b6df2a3929"
SOURCE_PIN = "924e788e947d568f6bf72aee1677d3861d1ceba6749bb31a8dbf8734b6825c74"
MODULE = "scripts.rres_roi_readout.infovqa_field_reserve_digit_sham_glm"
STUDY = "infovqa_glm4v_registered_digit_matched_sham"
REAL_LOW, SHAM_LOW, REAL_CLEAR, SHAM_CLEAR = ARMS = (
    "real_low_labels", "sham_low_labels", "real_source_labels", "sham_source_labels",
)
ORDERS = ("as_registered", "reversed")
LOW, CLEAR = ANCHORS = ("anchor_low", "anchor_labels")
CAP, SECONDS = 1024, 3060
COUNTS = {"qa": 64, "gate": 4}
SCOPE = "Both previously frozen reserve charts, with both original questions and both orders for each registered numeral"
PRIMARY = "Count true minus sham competing-field answers for rival questions within each label stratum, then low minus clear."


def prepare_slot(views, field, printed, recorded, reader):
    import numpy as np

    from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
    from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as shuffle
    from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
    from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
    from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask

    boxes = {role: glm.scaled_box(field["guard_xyxy"][role]) for role in ("value", "label")}
    for role, box in boxes.items():
        x0, y0, x1, y1 = glm.scaled_box(field["closures_xyxy"][role])
        if not (x0 <= box[0] < box[2] <= x1 and y0 <= box[1] < box[3] <= y1):
            raise ValueError("Scaled guard exceeded its registered native closure")
    baseline, source_number, source_label = (
        glm.root_raster(views[arm]) for arm in (native.LOW, native.VALUE, native.LABEL)
    )
    number, label = (baseline.copy() for _ in range(2))
    number.paste(source_number.crop(boxes["value"]), boxes["value"][:2])
    label.paste(source_label.crop(boxes["label"]), boxes["label"][:2])
    sham, dose = shuffle.matched_shuffle(baseline, number, boxes["value"], patch=glm.PATCH)
    base, real, matched, labeled = (np.asarray(img, dtype=np.int16) for img in (baseline, number, sham, label))
    supports = {role: rect_mask(base.shape[:2], box) for role, box in boxes.items()}
    numeric, lexical = (supports[role] for role in ("value", "label"))
    real_delta, sham_delta, label_delta = real - base, matched - base, labeled - base
    if (np.any(numeric & lexical) or np.any(real_delta[~numeric]) or np.any(sham_delta[~numeric])
            or np.any(label_delta[~lexical]) or not np.any(real_delta) or not np.any(label_delta)
            or np.array_equal(real_delta, sham_delta)):
        raise ValueError("Numeric and label RGB interventions are unclosed, empty or indistinguishable")
    for top in range(0, baseline.height, glm.PATCH):
        for left in range(0, baseline.width, glm.PATCH):
            tile = np.s_[top:top + glm.PATCH, left:left + glm.PATCH, :]
            if not np.array_equal(vector_multiset(real_delta[tile].reshape(-1, 3)),
                                  vector_multiset(sham_delta[tile].reshape(-1, 3))):
                raise ValueError("The rendered sham changed the native signed RGB residual multiset")
    def add_label(delta):
        result = labeled + delta
        if result.min() < 0 or result.max() > 255 or not np.array_equal(result - labeled, delta):
            raise ValueError("Label clarity changed the signed numeric dose")
        return Image.fromarray(result.astype(np.uint8))

    digit_box = glm.scaled_box(ocr.tight_box(field["projected_boxes"]["value"], field["content_xyxy"]))
    label_box = glm.scaled_box(ocr.tight_box(field["projected_boxes"]["label"], field["content_xyxy"]))
    crops = {LOW: baseline, CLEAR: label, REAL_LOW: number, SHAM_LOW: sham,
             REAL_CLEAR: add_label(real_delta), SHAM_CLEAR: add_label(sham_delta)}
    readings = {arm: ocr.witness.transcribe(*reader, image.crop(digit_box)) for arm, image in crops.items()}
    label_reads = {arm: ocr.witness.transcribe(*reader, crops[arm].crop(label_box)) for arm in ANCHORS}
    dropped = {}
    for role, image in (("value", source_number), ("label", source_label)):
        direct = np.asarray(image, dtype=np.int16)
        dropped[role] = int(np.count_nonzero(np.any(direct[~supports[role]] != base[~supports[role]], axis=1)))
    passed = dose["moved_energy_fraction"] >= .75
    return crops, {"printed": printed, "native_guard_xyxy": boxes, "source_box": field["source_box"],
                   "dose": dose, "source_qwen3_rgb_sse": recorded["rgb_sse"],
                   "boundary_resample_pixels_discarded": dropped, "signed_residual_per_14px_patch_exact": True,
                   "identical_numeric_dose_across_label_strata": True, "dose_admissible": passed,
                   "digit_ocr": readings, "real_ocr_exact_confident": all(ocr.trusted(printed, readings[a]) for a in
                                                                        (REAL_LOW, REAL_CLEAR)),
                   "sham_ocr_exact": any(ocr.exact(printed, readings[a]) for a in (SHAM_LOW, SHAM_CLEAR)),
                   "label_ocr_diagnostic": label_reads}


def render(prep, source, output):
    from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
    from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
    from scripts.rres_roi_readout.infovqa_field_two_roi_label_swap import matched_shuffle

    if (verify_freeze(prep), verify_freeze(source)) != (PREP_PIN, SOURCE_PIN):
        raise ValueError("The original rank-independent CPU freezes changed")
    schedule, origin, packets = read(prep / "report.json"), read(source / "manifest.json"), read(source / "processor.json")
    if (schedule["source_freeze_sha256"] != SOURCE_PIN or schedule["model_outcomes_consulted"]
            or schedule["gpu_requests"] or schedule["training"] or origin["model_requests"] or origin["training"]
            or packets["gpu_requests"] or schedule["numeric_slots_passing_dose"] != 4 or schedule["charts"] != 2):
        raise ValueError("Expected the complete frozen two-chart CPU-only roster")
    items = {item["id"]: item for item in origin["items"]}
    geometry = {row["id"]: row["view_geometry"] for row in packets["rows"]}
    path, deps = ocr.model_files()
    reader = ocr.recognizer(path)
    output.mkdir(exist_ok=False)
    audits, candidates = [], []
    for index, case in enumerate(schedule["rows"]):
        own, rival = (case[f"selected_digit_{key}_question_id"] for key in ("own", "rival"))
        first, second = items[own], items[rival]
        if first["arms"] != second["arms"] or first["parent"] != second["parent"] or first["parent"] != case["parent"]:
            raise ValueError("Both original questions need the same physical chart")
        registered = [field["original_id"] for field in geometry[own]]
        if registered != case["orders"][ORDERS[0]]["chart_fields_by_visual_order"] or set(registered) != {own, rival}:
            raise ValueError("Original CPU field order changed")
        selected, competitor = registered.index(own), registered.index(rival)
        crop_specs = {arm: views[selected + 1] for arm, views in first["arms"].items()}
        crops, proof = prepare_slot(crop_specs, geometry[own][selected], first["printed_number"], case["physical_receipt"], reader)
        exclusions = [] if proof["dose_admissible"] else ["native_14px_sham_relocation_under_fixed_75pct"]
        audits.append({"parent": case["parent"], "digit_id": own, "exclusions": exclusions, **proof})
        if exclusions:
            continue
        root = output / f"digit_{index}"
        root.mkdir()
        def write(image, slug):
            target = root / f"{slug}.png"
            image.save(target)
            return {"path": str(target), "sha256": sha(target), "rgb_sha256": rgb_sha(image), "wh": list(image.size),
                    "grid": [1, image.height // glm.PATCH, image.width // glm.PATCH]}
        ctx = write(glm.root_raster(first["arms"][native.LOW][0]), "context")
        pairs = {arm: write(img, arm) for arm, img in crops.items()}
        # Clip interpolation bleed for the untouched competing field in the clear-label stratum.
        companion_field = geometry[own][competitor]
        label_box = glm.scaled_box(companion_field["guard_xyxy"]["label"])
        comp_low = glm.root_raster(first["arms"][native.LOW][competitor + 1])
        comp_label = glm.root_raster(first["arms"][native.LABEL][competitor + 1])
        comp_clear = comp_low.copy()
        comp_clear.paste(comp_label.crop(label_box), label_box[:2])
        other = {LOW: write(comp_low, f"other_{LOW}"), CLEAR: write(comp_clear, f"other_{CLEAR}")}
        roles = {LOW: LOW, CLEAR: CLEAR, REAL_LOW: LOW, SHAM_LOW: LOW, REAL_CLEAR: CLEAR, SHAM_CLEAR: CLEAR}
        for order in ORDERS:
            reference = case["orders"][order]
            slots = reference["chart_fields_by_visual_order"]
            if slots != (registered if order == ORDERS[0] else registered[::-1]):
                raise ValueError("Invalid preregistered field-order reversal")
            assembled = {}
            for arm, anchor in roles.items():
                local = {own: pairs[arm], rival: other[anchor]}
                assembled[arm] = [ctx, *(local[uid] for uid in slots)]
                reference_grid = reference["cpu_receipts"][own]["packets"][arm]["image_grid_thw"]
                if [view["grid"] for view in assembled[arm]] != reference_grid:
                    raise ValueError("Resized GLM images have a different physical visual grid")
            closures = {field["original_id"]: field["patch_rows"] for field in geometry[own]}
            for qid, role in ((own, "own"), (rival, "rival")):
                item = items[qid]
                candidates.append({**item, "id": f"{qid}/{own}/{order}", "original_id": qid, "selected_digit": own,
                                   "role": role, "order": order, "visual_order": slots, "height_band": "independent_digit_sham",
                                   "patch_rows": closures, "arms": assembled})
    save(output / "manifest.json", {"study_kind": STUDY, "training": False, "scope": SCOPE, "primary": PRIMARY,
                                    "preparation_freeze_sha256": PREP_PIN, "original_freeze_sha256": SOURCE_PIN,
                                    "items": candidates, "arms": ARMS})
    save(output / "physical.json", {"roster": audits, "gpu_requests": 0, "model_outcomes_consulted": False,
                                    "context_and_roi_transfer": "Bicubic downsample by 7/8; keep fixed source boxes and token grids. "
                                                                "Paste only within scaled frozen guards.",
                                    "controlled_patch": 14, "source_numeric_slots": 4,
                                    "prepared_numeric_slots": sum(not row["exclusions"] for row in audits)})
    script = Path(copy2(__file__, output / Path(__file__).name))
    shuffle_code = Path(copy2(getfile(matched_shuffle), output / Path(getfile(matched_shuffle)).name))
    dependencies = {prep / "freeze.json", prep / "report.json", source / "freeze.json", source / "manifest.json",
                    source / "processor.json", script, shuffle_code, *deps,
                    *(path for path in output.rglob("*") if path.is_file())}
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print("Digit-sham GLM native rasters", verify_freeze(output), len(candidates), "question/order/slot cells", flush=True)


def packet_families(item, runtime):
    receipts, pixels = {}, {}
    torch = runtime[2]
    for arm in (*ARMS, *ANCHORS):
        batch, receipts[arm] = glm.pack(item, arm, runtime)
        pixels[arm] = batch.pixel_values.bfloat16()
    base = receipts[LOW]
    fixed = (*stock.LAYOUT_FIELDS, "rendered_prompt_sha256", "grid_thw", "visual_k", "image_slots", "packed_vision_rows")
    if any(any(row[key] != base[key] for key in fixed) for row in receipts.values()):
        raise ValueError("A digit or label arm changed context, prompt, positions or visual budget")
    offset = prod(base["grid_thw"][0])
    active = item["selected_digit"]
    order = item["visual_order"]
    labels = {offset + i * 32 + row for i, uid in enumerate(order) for row in item["patch_rows"][uid]["label"]}
    digits = {offset + order.index(active) * 32 + row for row in item["patch_rows"][active]["value"]}
    if not labels or not digits or labels & digits:
        raise ValueError("Registered digit and label BF16 groups intersect or are empty")
    tests = ((LOW, REAL_LOW, digits), (LOW, SHAM_LOW, digits), (CLEAR, REAL_CLEAR, digits), (CLEAR, SHAM_CLEAR, digits),
             (REAL_LOW, SHAM_LOW, digits), (REAL_CLEAR, SHAM_CLEAR, digits),
             (LOW, CLEAR, labels), (REAL_LOW, REAL_CLEAR, labels), (SHAM_LOW, SHAM_CLEAR, labels))
    groups = {}
    for left, right, allowed in tests:
        outside = [row for row in range(len(pixels[left])) if row not in allowed]
        if not torch.equal(pixels[left][outside], pixels[right][outside]) or torch.equal(pixels[left], pixels[right]):
            raise ValueError(f"BF16 closure mismatch in {item['id']} {left}/{right}")
        groups[f"{left}/{right}"] = {"equal_outside_sha256": tensor_digest(pixels[left][outside], torch),
                                     "nonempty_inside": True}
    sizes = [prod(grid) for grid in base["grid_thw"]]
    hashes = {arm: [tensor_digest(chunk, torch) for chunk in matrix.split(sizes)] for arm, matrix in pixels.items()}
    return {"arms": receipts, "bf16_closed_comparisons": groups, "image_bf16_sha256": hashes,
            "seed": stock.frozen_seed(item["parent"])}


def verify_families(items, runtime):
    proofs = {item["id"]: packet_families(item, runtime) for item in items}
    peers = {}
    for item in items:
        key = item["parent"], item["selected_digit"], item["order"]
        images = proofs[item["id"]]["image_bf16_sha256"]
        if peers.setdefault(key, images) != images:
            raise ValueError("Two original questions do not receive the same visual input")
    for (parent, digit, order), images in peers.items():
        if order == ORDERS[0]:
            reverse = peers[parent, digit, ORDERS[1]]
            if any(reverse[arm] != [h[0], h[2], h[1]] for arm, h in images.items()):
                raise ValueError("Field reversal changed visual pixels rather than only swapping local slots")
    if runtime[2].cuda.is_initialized():
        raise ValueError("Native GLM CPU preflight initialized CUDA")
    return proofs


def fixtures(items):
    return [[items[0]["id"], REAL_LOW], [items[-1]["id"], SHAM_CLEAR]]


def command(run, action):
    return [str(checkpoint.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, rasters):
    raster_pin = verify_freeze(rasters)
    manifest, physical = read(rasters / "manifest.json"), read(rasters / "physical.json")
    if (manifest["study_kind"] != STUDY or manifest["preparation_freeze_sha256"] != PREP_PIN
            or physical["model_outcomes_consulted"] or physical["gpu_requests"] or physical["prepared_numeric_slots"] != 4):
        raise ValueError("The physical audit lacks the complete original digit roster. See physical.json.")
    model_configs, shards = checkpoint.verify_checkpoint_receipt(checkpoint.ARCHIVE)
    runtime = stock.make_processor(stock.MODEL)
    runtime[2].set_num_threads(4)
    items = manifest["items"]
    proofs = verify_families(items, runtime)
    run.mkdir(exist_ok=False)
    paths = {run / name for name in ("manifest.json", "processor.json", "stage.json")}
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, manifest)
    save(pp, {"cases": proofs, "runtime": glm.author_config(runtime), "cpu_inference_packs": len(items) * len(ARMS),
              "additional_cpu_anchor_packs": len(items) * len(ANCHORS), "gpu_requests": 0, "weight_tensors_loaded": False})
    save(sp, {"study_kind": STUDY, "training": False, "counts": COUNTS, "gates": fixtures(items),
              "cap": CAP, "deadline_seconds": SECONDS, "decode": stock.DECODE, "manifest_sha256": sha(mp),
              "processor_sha256": sha(pp), "raster_freeze_sha256": raster_pin})
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    paths.add(Path(copy2(QWEN_ROOT.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md")))
    paths.add(checkpoint.ARCHIVE)
    paths.add(rasters / "freeze.json")
    for source in sorted(local_sources([Path(__file__).resolve()])):
        dest = snapshot / source.relative_to(QWEN_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(source, dest)))
    entries = {row["path"]: row for row in (*model_configs, *shards, *read(rasters / "freeze.json")["files"])}
    entries.update({str(p): pin(p) for p in paths})
    entries.update({path: pin(Path(path)) for path in glm.author_config(runtime)["native_code"]})
    save(run / "freeze.json", {"files": [entries[key] for key in sorted(entries)]})
    digest, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen GLM digit-sham trial {digest}, 64 treatment inputs, 32 CPU anchors, 0 GPU", flush=True)


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or tuple(manifest["arms"]) != ARMS or stage["counts"] != COUNTS or stage["gates"] != fixtures(items)
            or stage["decode"] != stock.DECODE or stage["cap"] != CAP or stage["deadline_seconds"] != SECONDS
            or (stage["manifest_sha256"], stage["processor_sha256"]) != (sha(mp), sha(pp))
            or proof["gpu_requests"] or proof["weight_tensors_loaded"] or proof["cpu_inference_packs"] != COUNTS["qa"]
            or len(items) != 16 or set(Counter(item["parent"] for item in items).values()) != {8}
            or {item["id"] for item in items} != proof["cases"].keys()):
        raise ValueError("Frozen digit-sham roster or runtime changed")
    return digest, stage, items, proof


def schedule(stage, items):
    yield from (("gate", uid, arm, repeat) for uid, arm in stage["gates"] for repeat in range(2))
    yield from (("qa", item["id"], arm, None) for item, arm in product(items, ARMS))


def entrance(run):
    _, _, items, proof = panel(run)
    if verify_families(items, glm.initialize(proof)) != proof["cases"]:
        raise ValueError("Snapshot CPU entrance did not reproduce the frozen stock GLM packets")
    print("GLM snapshot verified 64 trial and 32 anchor CPU packs", flush=True)


def worker(run):
    from transformers import Glm4vForConditionalGeneration

    digest, stage, items, proof = panel(run)
    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError("Use an independent output for another execution")
    runtime = glm.initialize(proof)
    processor, _, torch, _ = runtime
    counts = dict.fromkeys(COUNTS, 0)
    fixed = {"study_kind": STUDY, "training": False, "freeze_sha256": digest, "counts": counts, "expected_counts": COUNTS}
    lookup = {item["id"]: item for item in items}
    status(run, "loading", **fixed)
    try:
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("GLM weights did not load exactly")
        if any(getattr(model.generation_config, key) != value for key, value in stage["decode"].items()):
            raise ValueError("The fixed GLM native decode policy changed")
        torch.cuda.synchronize(model.device)
        save(run / "runtime.json", {**proof["runtime"], "training": False, "native_decode": stage["decode"],
                                    "max_new_tokens": CAP, "dtype": "bfloat16", "load_report": loading})
        began, gates = time.perf_counter(), {}
        for kind, uid, arm, repeat in schedule(stage, items):
            spec = proof["cases"][uid]
            batch, receipt = glm.pack(lookup[uid], arm, runtime)
            if receipt != spec["arms"][arm]:
                raise ValueError(f"Actual stock processor changed {uid}/{arm}")
            row = stock.generate(model, processor, torch, lookup[uid], arm, batch, receipt, spec["seed"], began + SECONDS,
                                 max_new_tokens=CAP)
            append(run / "requests.jsonl", {**row, "kind": kind, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()):
                raise ValueError(f"Unreplayed GLM input {uid}/{arm}")
            if kind == "gate" and repeat == 0:
                gates[uid, arm] = row
            elif (uid, arm) in gates and any(row[key] != gates[uid, arm][key] for key in glm.REPLAY_KEYS):
                raise ValueError("Deterministic same-seed gate or its QA twin disagrees")
            counts[kind] += 1
            status(run, "running", **fixed, current={"kind": kind, "id": uid, "arm": arm})
        status(run, "complete", **fixed, post_load_seconds=time.perf_counter() - began)
    except BaseException as exc:
        status(run, "failed", **fixed, error=repr(exc), traceback=traceback.format_exc())
        raise


def contrast(classes, role):
    preferred = "reciprocal" if role == "rival" else "own"
    def pair(first, second):
        if any(classes[key] in {"capped_empty_final", "empty_final", "truncated_visible_final"} for key in (first, second)):
            return None
        return int(classes[first] == preferred) - int(classes[second] == preferred)
    low, clear = pair(REAL_LOW, SHAM_LOW), pair(REAL_CLEAR, SHAM_CLEAR)
    return {"low_labels_true_minus_sham": low, "restored_labels_true_minus_sham": clear,
            "low_minus_restored_interaction": low - clear if low is not None and clear is not None else None}


def summarize(rows):
    result = {}
    for role in ("rival", "own"):
        subset = [row for row in rows if row["role"] == role]
        results = {}
        for key in next(iter(subset))["contrasts"]:
            values = [row["contrasts"][key] for row in subset]
            n = sum(value is not None for value in values)
            results[key] = {"net": sum(value for value in values if value is not None),
                            "evaluable_conditions": n, "registered_conditions": len(values)}
        result[role] = {"contrasts": results, "classes_by_arm": {arm: dict(Counter(row["classes"][arm] for row in subset))
                                                                 for arm in ARMS}}
    return result


def report(run):
    digest, stage, items, proof = panel(run)
    ledger_path = run / "requests.jsonl"
    receipts = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    terminal = read(run / "status.json")
    if (terminal["stage"] != "complete" or terminal["counts"] != COUNTS or terminal["freeze_sha256"] != digest
            or [(r["kind"], r["id"], r["arm"], r["repeat"]) for r in receipts] != list(schedule(stage, items))):
        raise ValueError("The ledger does not complete the frozen GLM roster")
    actual = {}
    for row in receipts:
        spec = proof["cases"][row["id"]]
        arm = spec["arms"][row["arm"]]
        if (row["status"] != "complete" or row["seed"] != spec["seed"] or not all(row["runtime_integrity"].values())
                or row["visual_k"] != arm["visual_k"] or row["grids"] != arm["grid_thw"] or row["rgb_sha256"] != arm["rgb_sha256"]
                or row["actual_layout"] != {key: arm[key] for key in (*stock.LAYOUT_FIELDS, "roi_bf16_sha256")}):
            raise ValueError("Actual GLM input differs from its CPU freeze")
        actual[row["kind"], row["id"], row["arm"], row["repeat"]] = row
    for uid, arm in stage["gates"]:
        anchor = actual["gate", uid, arm, 0]
        if any(other[key] != anchor[key] for other in (actual["gate", uid, arm, 1], actual["qa", uid, arm, None])
               for key in glm.REPLAY_KEYS):
            raise ValueError("The same-seed gate and formal QA differ")
    rows = []
    for item in items:
        cell = {arm: actual["qa", item["id"], arm, None] for arm in ARMS}
        aliases = (item["answers"], item["other_answers"])
        own, other = ({glm.canonical(text) for text in group} for group in aliases)
        if not own or own & other or glm.canonical(item["printed_number"]) not in own or glm.canonical(item["other_printed"]) not in other:
            raise ValueError("Registered scoring endpoints are not distinct")
        classes = {}
        for arm, row in cell.items():
            role = glm.answer_role(row, own, other)
            if role != "capped_empty_final":
                if row["answer_absent"]:
                    role = "empty_final"
                elif row["truncated"]:
                    role = "truncated_visible_final"
            classes[arm] = role
        fields = ("id", "original_id", "parent", "selected_digit", "role", "order", "visual_order", "printed_number", "other_printed")
        rows.append({**{key: item[key] for key in fields}, "responses": {arm: row["answer"] for arm, row in cell.items()},
                     "truncated": {arm: row["truncated"] for arm, row in cell.items()}, "classes": classes,
                     "contrasts": contrast(classes, item["role"])})
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserve the original completed scoring artifact")
    save(target, {"study_kind": STUDY, "scope": SCOPE, "primary": PRIMARY, "counts": terminal["counts"],
                  "ledger_sha256": sha(ledger_path), "run_freeze_sha256": digest, "stock_receipts_verified": len(receipts),
                  "primary_counts": summarize(rows), "rows": rows,
                  "by_order": {order: summarize([r for r in rows if r["order"] == order]) for order in ORDERS},
                  "by_parent": {p: summarize([r for r in rows if r["parent"] == p]) for p in sorted({r["parent"] for r in rows})}})
    print("GLM digit-sham complete", summarize(rows), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for label, default in (("source", SOURCE), ("prep", PREP), ("rasters", RASTERS), ("run-dir", RUN)):
        cli.add_argument(f"--{label}", type=Path, default=default)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("render-only", "freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.render_only:
        render(args.prep.resolve(strict=True), args.source.resolve(strict=True), args.rasters.resolve())
    elif args.freeze_only:
        freeze(run, args.rasters.resolve(strict=True))
    elif args.cpu_entrance:
        entrance(run)
    elif args.worker:
        worker(run)
    elif args.report:
        report(run)
    else:
        digest, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "GLM-4.1V registered digit sham",
                      post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
