"""Transfer reciprocal label swaps to the native GLM-4.1V vision lattice."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from inspect import getfile
import json
from math import ceil, floor, prod
from pathlib import Path
import re
from shutil import copy2
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from PIL import Image

from scripts.rres_merger_crossover.launch import SOURCE as QWEN_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_glm_preflight as receipt
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as stock
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as ocr
from scripts.rres_roi_readout.operational_worker import tensor_digest
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb, rgb_sha


ROOT = receipt.ROOT
SOURCE = ROOT / "cpu_infovqa_field_two_roi_label_swap_20261203"
NATURAL = ROOT / "cpu_infovqa_field_two_roi_qwen3_20261202_v2"
RASTERS = ROOT / "cpu_infovqa_field_label_swap_glm_rasters_20261203"
RUN = ROOT / "infovqa_field_label_swap_glm_20261203"
HOLDOUT_SOURCE = ROOT / "cpu_infovqa_field_natural_holdout_label_swap_20261203"
HOLDOUT_NATURAL = ROOT / "cpu_infovqa_field_natural_holdout_qwen3_20261203"
HOLDOUT_RASTERS = ROOT / "cpu_infovqa_field_natural_holdout_label_swap_glm_rasters_20261203"
HOLDOUT_RUN = ROOT / "infovqa_field_natural_holdout_label_swap_glm_20261203"
HOLDOUT_QWEN_REFERENCE = ROOT / "infovqa_field_natural_holdout_label_swap_qwen3_20261203"
PYTHON = receipt.PYTHON
STUDY = "infovqa_glm4v_reciprocal_label_resampling_transfer"
MODULE = "scripts.rres_roi_readout.infovqa_field_label_swap_glm"
NATIVE, SWAP, SHAM = ARMS = ("context_sourcecrop", "reciprocal_label_swap", "matched_label_residual_shuffle")
PATCH, CAP, SECONDS = 14, 1024, 720
QWEN_PIN = "66ad77e1230d0025e4cb4459f908cac77b27899336670a3a145eef3d734e6a6f"
HOLDOUT_PIN = "3aefc2eaca80abb2daf857a32d6658650dce59f228926351a966e7aa4f5de26f"
HOLDOUT_QWEN_PIN = "6c231f43c652c1e1c5574651a94130a866986ef57b9e7656cb0f7f9ae929c9db"


def root_raster(view):
    image = read_rgb(view)
    if any(side % 32 for side in image.size):
        raise ValueError("The source did not use an exact Qwen3 merger lattice")
    return image.resize(tuple(side * 7 // 8 for side in image.size), Image.Resampling.BICUBIC)


def check_reference_roster(reference, proofs, optical_parents):
    freeze_path, manifest_path = (reference / name for name in ("freeze.json", "manifest.json"))
    if sha(freeze_path) != HOLDOUT_QWEN_PIN:
        raise ValueError("Expected the pre-outcome Qwen3 run freeze for roster cross-checking")
    bound = {row["path"]: row.get("sha256") for row in read(freeze_path)["files"]}
    if bound[str(manifest_path)] != sha(manifest_path):
        raise ValueError("Qwen3's pre-outcome roster hash changed")
    document = read(manifest_path)
    ids = [(row["parent"], row["id"]) for row in document["items"]]
    eligible = [(parent, uid) for parent, row in proofs.items() for uid in row["question_ids"]]
    if (ids != eligible or set(document["swap_eligible_parents"]) != optical_parents
            or set(document["eligible_without_exact_sham"]) != optical_parents - proofs.keys()
            or document["outcomes_used_for_admission"] or document["training"]):
        raise ValueError("Qwen3's frozen manifest differs from the CPU exact-control roster")
    return (freeze_path, manifest_path)


def scaled_box(box):
    return [op(value * 7 / 8) for op, value in zip((floor, floor, ceil, ceil), box, strict=True)]


def render(source, original, output, reference=None):
    import numpy as np

    from scripts.rres_roi_readout.infovqa_field_ocr_strata import exact, trusted
    from scripts.rres_roi_readout.infovqa_field_two_roi_label_swap import matched_shuffle
    from scripts.rres_roi_readout.low_crop_stability_replay import recognizer
    from scripts.rres_roi_readout.source_lowfail_ocr_forecast import model_files
    from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset

    source_pin, original_pin = verify_freeze(source), verify_freeze(original)
    source_manifest, control = read(source / "manifest.json"), read(source / "report.json")
    holdout = reference is not None
    if (source_pin != (HOLDOUT_PIN if holdout else QWEN_PIN) or source_manifest["source_freeze_sha256"] != original_pin
            or control["model_requests"] or control["model_outcomes_read"] or source_manifest["training"]):
        raise ValueError("Expected the CPU preselected physical Qwen3 source")
    optics = {row["parent"] for row in control["parents"] if not row["reasons"]}
    proofs = {row["parent"]: row for row in control["parents"] if not row["reasons"] and row["matched_shuffle"]}
    expected = (16, 5, 4) if holdout else (13, 2, 2)
    if (len(control["parents"]), len(optics), len(proofs)) != expected:
        raise ValueError("The frozen upstream eligibility counts changed")
    crosscheck = check_reference_roster(reference, proofs, optics) if holdout else ()
    pairs = defaultdict(list)
    for item in source_manifest["items"]:
        if item["parent"] in proofs:
            pairs[item["parent"]].append(item)
    if pairs.keys() != proofs.keys():
        raise ValueError("Expected all CPU exact-control candidates")
    source_geometry = {row["id"]: row["view_geometry"] for row in read(original / "processor.json")["rows"]}
    model_path, ocr_dependencies = model_files()
    reader = recognizer(model_path)
    output.mkdir(exist_ok=False)
    ready, chart_audit = [], []
    for order, (parent, questions) in enumerate(pairs.items()):
        first = questions[0]
        if ([item["id"] for item in questions] != proofs[parent]["question_ids"]
                or len(questions) != 2 or any(item["arms"] != first["arms"] for item in questions)):
            raise ValueError("Expected two original questions with identical visual inputs")
        evidence = proofs[parent]["optical"]
        geometry = source_geometry[first["id"]]
        native = [root_raster(view) for view in first["arms"][NATIVE]]
        qwen_swap = [root_raster(view) for view in first["arms"][SWAP]]
        variants = {arm: [native[0]] for arm in ARMS}
        dosimetry, failures = [], []
        for idx, (baseline, donor, proof, view) in enumerate(zip(native[1:], qwen_swap[1:], evidence, geometry, strict=True)):
            rect = scaled_box(proof["receiver_xyxy"])
            changed = baseline.copy()
            changed.paste(donor.crop(rect), rect[:2])
            sham, residual = matched_shuffle(baseline, changed, rect, patch=PATCH)
            reads = [ocr.transcribe(*reader, image.crop(rect)) for image in (baseline, changed, sham)]
            label, exchanged = proof["original_label"], proof["donor_label"]
            passed = (trusted(label, reads[0]) and trusted(exchanged, reads[1]) and not exact(label, reads[2])
                      and not exact(exchanged, reads[2]) and residual["moved_energy_fraction"] >= .75)
            if not passed:
                failures.append({"slot": idx + 1, "reason": "native_optical_or_sham_relocation_gate"})
            numeric = scaled_box(view["projected_boxes"]["value"])
            views = (baseline, changed, sham)
            if len({rgb_sha(image.crop(numeric)) for image in views}) != 1:
                raise ValueError(f"Numeric RGB changed at {parent}/{idx}")
            number = questions[idx]["printed_number"]
            numeric_read = ocr.transcribe(*reader, baseline.crop(numeric))
            base = np.asarray(baseline, dtype=np.int16)
            diff, placebo = (np.asarray(image, dtype=np.int16) - base for image in (changed, sham))
            for top in range(0, baseline.height, PATCH):
                for left in range(0, baseline.width, PATCH):
                    tile = np.s_[top:top + PATCH, left:left + PATCH, :]
                    if not np.array_equal(vector_multiset(diff[tile].reshape(-1, 3)),
                                          vector_multiset(placebo[tile].reshape(-1, 3))):
                        raise ValueError(f"GLM exact signed residual mismatch at {parent}/{idx}")
            dosimetry.append({"local_slot": idx + 1, "receiving_xyxy": rect, "original_label": label, "donor_label": exchanged,
                              "numeric_patch_rows": view["patch_rows"]["value"], "label_patch_rows": view["patch_rows"]["label"],
                              "same_optical_gate": passed, "transcriptions": dict(zip(ARMS, reads, strict=True)),
                              "numeric_xyxy": numeric, "numeric_printed": number, "numeric_ocr": numeric_read,
                              "numeric_exact_confident": trusted(number, numeric_read),
                              "numeric_rgb_fixed": True, "signed_14px_dose_equal": True, **residual})
            for arm, image in zip(ARMS, views, strict=True):
                variants[arm].append(image)
        chart_audit.append({"parent": parent, "local_controls": dosimetry, "glm_exclusion_reasons": failures})
        if failures:
            continue
        charts = output / f"chart_{order}"
        charts.mkdir()
        arms = {}
        for arm, images in variants.items():
            specs = []
            for index, image in enumerate(images):
                path = charts / ("context.png" if index == 0 else f"{arm}_field{index}.png")
                if not path.exists():
                    image.save(path)
                specs.append({"path": str(path), "wh": list(image.size), "sha256": sha(path), "rgb_sha256": rgb_sha(image),
                              "grid": [1, image.height // PATCH, image.width // PATCH]})
            arms[arm] = specs
        for i, item in enumerate(questions):
            if geometry[i]["original_id"] != item["id"]:
                raise ValueError("Native field order changed before attaching optical metadata")
            ready.append({**item, "arms": arms, "original_label": evidence[i]["original_label"],
                          "transplanted_label_at_own_value": evidence[i]["donor_label"],
                          "height_band": "independent_holdout_transfer" if holdout else "same_two_chart_transfer",
                          "label_and_numeric_groups": [{key: row[key] for key in ("label_patch_rows", "numeric_patch_rows")}
                                                       for row in dosimetry]})
    scope = ("Project-independent holdout charts admitted by CPU geometry before Qwen3 QA"
             if holdout else "Cross-architecture assay on the same previously tested scenes")
    save(output / "manifest.json", {"items": ready, "study_kind": STUDY, "arms": ARMS, "training": False,
                                    "source_scope": scope, "source_freeze_sha256": source_pin, "source_original_freeze_sha256": original_pin,
                                    "upstream_exact_control_parents": list(proofs), "local_visual_k": [8, 8]})
    save(output / "physical.json", {"charts": chart_audit, "gpu_requests": 0, "vlm_outcomes_read": False,
                                    "upstream_census": [{"parent": row["parent"], "question_ids": row["question_ids"],
                                                         "original_physical_exclusions": row["reasons"],
                                                         "upstream_exact_sham_eligible": row["matched_shuffle"]}
                                                        for row in control["parents"]],
                                    "roster_reference_manifest_sha256": sha(crosscheck[1]) if holdout else None,
                                    "selected_glm_parent_count": len(ready) // 2,
                                    "intervention": "Native-lattice geometry conversion at ratio 7/8; label-only support written "
                                                    "after bicubic conversion; exact signed-residual 14px shuffle rerendered"})
    frozen_code = Path(copy2(__file__, output / Path(__file__).name))
    frozen_shuffle = Path(copy2(getfile(matched_shuffle), output / Path(getfile(matched_shuffle)).name))
    artifacts = {source / "freeze.json", source / "manifest.json", source / "report.json", original / "freeze.json",
                 original / "processor.json", frozen_code, frozen_shuffle, *ocr_dependencies, *crosscheck,
                 *(path for path in output.rglob("*") if path.is_file())}
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(artifacts)]})
    print(f"GLM native rasters {verify_freeze(output)}: {len(ready)} questions across "
          f"{len(ready) // 2}/{len(proofs)} physically eligible candidate charts", flush=True)


def pack(item, arm, runtime):
    processor, config, torch, cls = runtime
    views = item["arms"][arm]
    content = [{"type": "image"} for _ in views] + [{"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=list(map(read_rgb, views)), text=prompt, return_tensors="pt")
    grids = batch.image_grid_thw.tolist()
    cells = [prod(grid) for grid in grids]
    total = int((batch.input_ids == config.image_token_id).sum())
    if (len(grids) != 3 or grids != [view["grid"] for view in views] or cells[1:] != [32, 32]
            or list(batch.pixel_values.shape) != [sum(cells), 1176] or total != item["actual_visual_k"]):
        raise ValueError(f"Native GLM did not preserve the exact three images and total K at {item['id']}/{arm}")
    positions, delta = cls.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                          image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    receipt = {"grid_thw": grids, "visual_k": total, "packed_vision_rows": len(batch.pixel_values), "image_slots": 3,
               "rgb_sha256": [view["rgb_sha256"] for view in views], "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(),
               **stock.tensor_identities(batch, positions, delta, torch)}
    return batch, receipt


def packed_family(item, runtime):
    batches, proof = {}, {}
    for arm in ARMS:
        batches[arm], proof[arm] = pack(item, arm, runtime)
    native = proof[NATIVE]
    common = (*stock.LAYOUT_FIELDS, "rendered_prompt_sha256", "grid_thw", "visual_k", "packed_vision_rows", "image_slots")
    if any(any(p[key] != native[key] for key in common) for p in proof.values()):
        raise ValueError("The GLM factor altered the physical layout, language input or mRoPE")
    ctx = prod(native["grid_thw"][0])
    pixels = {name: batch.pixel_values.bfloat16() for name, batch in batches.items()}
    tested = []
    torch = runtime[2]
    for i, fixture in enumerate(item["label_and_numeric_groups"]):
        pos = ctx + i * 32
        numeric, label = (set(fixture[key]) for key in ("numeric_patch_rows", "label_patch_rows"))
        if numeric & label or not (numeric | label) <= set(range(32)):
            raise ValueError("Frozen GLM digit and label merger groups intersect")
        fixed = [pos + index for index in range(32) if index not in label]
        selected = [pos + index for index in sorted(numeric)]
        if any(not torch.equal(pixels[arm][fixed], pixels[NATIVE][fixed]) or
               torch.equal(pixels[arm][pos:pos + 32], pixels[NATIVE][pos:pos + 32]) for arm in (SWAP, SHAM)):
            raise ValueError("A GLM non-label BF16 group changed or the intervention was empty")
        tested.append({"digit_bf16": {arm: tensor_digest(pixels[arm][selected], torch) for arm in ARMS},
                       "non_label_bf16": {arm: tensor_digest(pixels[arm][fixed], torch) for arm in ARMS}})
    return batches, proof, tested


def author_config(runtime):
    processor, config, torch, cls = runtime
    source = {str(Path(getfile(x)).resolve()): sha(getfile(x)) for x in (type(processor), type(processor.image_processor), cls)}
    lattice = processor.image_processor
    if (lattice.patch_size, lattice.merge_size, lattice.temporal_patch_size) != (14, 2, 2):
        raise ValueError("Unexpected GLM patch lattice")
    return {"checkpoint": str(stock.MODEL), "python": sys.executable, "torch": torch.__version__,
            "transformers": stock.HF_VERSION, "vision_model_type": config.vision_config.model_type, "native_code": source}


def fixtures(items):
    each_parent = {}
    for item in items:
        each_parent.setdefault(item["parent"], item["id"])
    return [[uid, ARMS[i % 2]] for i, uid in enumerate(each_parent.values())]


def deadline(counts):
    return max(SECONDS, 45 * sum(counts.values()))


def freeze(run, rasters):
    raster_pin = verify_freeze(rasters)
    model_configs, shards = receipt.verify_checkpoint_receipt(receipt.ARCHIVE)
    document = read(rasters / "manifest.json")
    physical = read(rasters / "physical.json")
    if (document["study_kind"] != STUDY or document["training"] or tuple(document["arms"]) != ARMS
            or not document["items"] or physical["vlm_outcomes_read"] or physical["gpu_requests"]):
        raise ValueError("Expected the original fixed-three-image transfer raster freeze")
    runtime = stock.make_processor(stock.MODEL)
    runtime[2].set_num_threads(4)
    cases, peers = {}, {}
    for item in document["items"]:
        _, arms, groups = packed_family(item, runtime)
        visual = {name: row["roi_bf16_sha256"] for name, row in arms.items()}
        if peers.setdefault(item["parent"], visual) != visual:
            raise ValueError("The two original questions do not share exact GLM visual inputs")
        cases[item["id"]] = {"arms": arms, "registered_nonlabel_groups": groups, "seed": stock.frozen_seed(item["parent"])}
    if runtime[2].cuda.is_initialized():
        raise ValueError("CPU-only GLM preflight initialized CUDA")
    run.mkdir(exist_ok=False)
    manifests = run / "manifest.json"
    proof, stage = run / "processor.json", run / "stage.json"
    save(manifests, document)
    save(proof, {"cpu_packs": len(cases) * len(ARMS), "cases": cases, "gpu_requests": 0, "weight_tensors_loaded": False,
                 "runtime": author_config(runtime), "manifest_sha256": sha(manifests)})
    gates = fixtures(document["items"])
    counts = {"qa": len(cases) * len(ARMS), "gate": 2 * len(gates)}
    save(stage, {"study_kind": STUDY, "arms": ARMS, "gates": gates, "counts": counts,
                 "decode": stock.DECODE, "cap": CAP, "deadline_seconds": deadline(counts), "manifest_sha256": sha(manifests),
                 "processor_sha256": sha(proof), "source_raster_freeze_sha256": raster_pin, "training": False})
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    navigation_file = Path(copy2(QWEN_ROOT.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md"))
    files = {manifests, proof, stage, rasters / "manifest.json", rasters / "freeze.json", receipt.ARCHIVE, navigation_file}
    entry = QWEN_ROOT / "scripts/rres_roi_readout/infovqa_field_label_swap_glm.py"
    for source in sorted(local_sources([entry])):
        dest = snapshot / source.relative_to(QWEN_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, dest)))
    pins = {row["path"]: row for row in (*model_configs, *shards, *read(rasters / "freeze.json")["files"])}
    pins.update({str(path): pin(path) for path in files})
    pins.update({path: pin(Path(path)) for path in author_config(runtime)["native_code"]})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest = verify_freeze(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Frozen GLM label-swap assay {digest}, {len(cases) * len(ARMS)} verified CPU inputs, 0 GPU", flush=True)


def panel(run):
    digest = verify_freeze(run)
    stage, data, proof = (read(run / filename) for filename in ("stage.json", "manifest.json", "processor.json"))
    items = data["items"]
    if (stage["study_kind"] != STUDY or stage["manifest_sha256"] != proof["manifest_sha256"] or proof["gpu_requests"]
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["processor_sha256"] != sha(run / "processor.json")
            or stage["training"] or tuple(stage["arms"]) != ARMS or stage["decode"] != stock.DECODE
            or stage["cap"] != CAP or stage["deadline_seconds"] != deadline(stage["counts"]) or stage["gates"] != fixtures(items)
            or stage["counts"] != {"qa": len(items) * len(ARMS), "gate": 2 * len(stage["gates"])}
            or proof["cpu_packs"] != stage["counts"]["qa"] or {item["id"] for item in items} != proof["cases"].keys()):
        raise ValueError("Frozen GLM transfer scope or runtime changed")
    return digest, stage, items, proof


def initialize(proof):
    result = stock.make_processor(stock.MODEL)
    result[2].set_num_threads(4)
    if author_config(result) != proof["runtime"]:
        raise ValueError("The exact GLM CPU and frozen checkpoint runtime changed")
    return result


def entrance(run):
    _, _, items, proof = panel(run)
    runtime = initialize(proof)
    for item in items:
        _, arms, groups = packed_family(item, runtime)
        expected = proof["cases"][item["id"]]
        if arms != expected["arms"] or groups != expected["registered_nonlabel_groups"]:
            raise ValueError("The snapshot GLM CPU packets did not replay")
    if runtime[2].cuda.is_initialized():
        raise ValueError("The frozen GLM CPU replay initialized CUDA")
    print(f"GLM frozen entrance reproduced {proof['cpu_packs']} stock three-image CPU packs", flush=True)


def schedule(stage, items):
    yield from (("gate", uid, arm, repeat) for uid, arm in stage["gates"] for repeat in range(2))
    yield from (("qa", item["id"], arm, None) for item in items for arm in ARMS)


REPLAY_KEYS = ("answer", "generated_token_ids", "actual_layout", "runtime_integrity", "grids", "visual_k", "truncated", "answer_absent")
ESCAPED_PERCENT = re.compile(r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))\\%")


def run_worker(run):
    from transformers import Glm4vForConditionalGeneration

    digest, stage, items, proof = panel(run)
    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError("Preserve existing launch and use a separate output")
    lookup = {item["id"]: item for item in items}
    runtime = initialize(proof)
    processor, _, torch, _ = runtime
    counts = {"qa": 0, "gate": 0}
    fixed = {"study_kind": STUDY, "training": False, "freeze_sha256": digest, "counts": counts,
             "expected_counts": stage["counts"], "parents": len(stage["gates"])}
    status(run, "loading", **fixed)
    try:
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("The bound GLM checkpoint did not load exactly")
        if any(getattr(model.generation_config, key) != value for key, value in stage["decode"].items()):
            raise ValueError("The anchored native GLM decoding policy changed")
        torch.cuda.synchronize(model.device)
        save(run / "runtime.json", {**proof["runtime"], "native_decode": stage["decode"], "training": False, "max_new_tokens": CAP,
                                    "dtype": "bfloat16", "attn_implementation": "sdpa", "loading": loading})
        started = time.perf_counter()
        rows = {}
        for kind, uid, arm, repeat in schedule(stage, items):
            item = lookup[uid]
            evidence = proof["cases"][uid]
            batch, expected = pack(item, arm, runtime)
            if expected != evidence["arms"][arm]:
                raise ValueError("Actual GLM GPU request did not replay its input CPU receipt")
            row = stock.generate(model, processor, torch, item, arm, batch, expected, evidence["seed"],
                                 started + stage["deadline_seconds"],
                                 max_new_tokens=CAP)
            append(run / "requests.jsonl", {**row, "kind": kind, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()):
                raise RuntimeError(f"GLM model stage stopped on a non-replaying request {uid}/{arm}")
            rows[kind, uid, arm, repeat] = row
            anchor = rows.get(("gate", uid, arm, 0))
            if anchor is not None and any(row[key] != anchor[key] for key in REPLAY_KEYS):
                raise ValueError(f"GLM same-seed replay differed at {uid}/{arm}")
            counts[kind] += 1
            status(run, "running", **fixed, current={"kind": kind, "id": uid, "arm": arm})
        status(run, "complete", **fixed, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", **fixed, error=repr(error), traceback=traceback.format_exc())
        raise


def canonical(text):
    value = ocr.normalize(text).rstrip(".").replace("−", "-").replace(",", "")
    if match := ESCAPED_PERCENT.fullmatch(value):
        value = match[1] + "%"
    # A multicomponent printed date is an exact source string, not a number.
    if value.count(".") > 1:
        return value
    unit = value.endswith("%")
    try:
        number = Decimal(value.rstrip("%").strip())
    except InvalidOperation:
        return value
    if not number.is_finite():
        return value
    return (number, "%") if unit else number


def answer_role(row, own, exchanged):
    if row["answer_absent"] and row["truncated"] and row["cap_reached"]:
        return "capped_empty_final"
    value = canonical(row["answer"])
    if value in own:
        return "own"
    if value in exchanged:
        return "reciprocal"
    return "other"


def report(run, output=None):
    digest, stage, items, proof = panel(run)
    terminal = read(run / "status.json")
    ledger = run / "requests.jsonl"
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (terminal["stage"] != "complete" or terminal["counts"] != stage["counts"] or terminal["freeze_sha256"] != digest
            or [(row["kind"], row["id"], row["arm"], row["repeat"]) for row in records] != list(schedule(stage, items))):
        raise ValueError("GLM receipt or destination ledger not terminal")
    actual = {}
    for row in records:
        uid, arm = row["id"], row["arm"]
        expected = proof["cases"][uid]["arms"][arm]
        if (row["status"] != "complete" or not all(row["runtime_integrity"].values())
                or row["seed"] != proof["cases"][uid]["seed"] or row["grids"] != expected["grid_thw"]
                or row["visual_k"] != expected["visual_k"] or row["rgb_sha256"] != expected["rgb_sha256"]
                or row["actual_layout"] != {key: expected[key] for key in (*stock.LAYOUT_FIELDS, "roi_bf16_sha256")}):
            raise ValueError("The actual GLM receipt failed the frozen input evidence")
        actual[row["kind"], uid, arm, row["repeat"]] = row
    for uid, arm in stage["gates"]:
        anchor = actual["gate", uid, arm, 0]
        if any(candidate[key] != anchor[key] for candidate in (actual["gate", uid, arm, 1], actual["qa", uid, arm, None])
               for key in REPLAY_KEYS):
            raise ValueError("The two same-seed gates did not reproduce GLM")
    parents = defaultdict(list)
    for item in items:
        uid = item["id"]
        arms = {arm: actual["qa", uid, arm, None] for arm in ARMS}
        own = {canonical(alias) for alias in item["answers"]}
        exchanged = {canonical(alias) for alias in item["expected_swapped_answer_aliases"]}
        classes = {arm: answer_role(row, own, exchanged) for arm, row in arms.items()}
        parents[item["parent"]].append({"id": uid, "question": item["question"], "original_label": item["original_label"],
                                       "own_printed": item["printed_number"], "reciprocal_printed": item["expected_swapped_answer"],
                                       "own_aliases": item["answers"], "reciprocal_aliases": item["expected_swapped_answer_aliases"],
                                       "responses": {arm: row["answer"] for arm, row in arms.items()}, "classes": classes,
                                       "truncated": {arm: row["truncated"] for arm, row in arms.items()},
                                       "answer_absent": {arm: row["answer_absent"] for arm, row in arms.items()},
                                       "cap_reached": {arm: row["cap_reached"] for arm, row in arms.items()}})
    details = {}
    for parent, rows in parents.items():
        a, b = (proof["cases"][row["id"]]["arms"] for row in rows)
        if any(a[arm]["roi_bf16_sha256"] != b[arm]["roi_bf16_sha256"] for arm in ARMS):
            raise ValueError("Live two-question contrast lost exact shared physical images")
        both_own = all(row["classes"][NATIVE] == "own" for row in rows)
        both_swap = all(row["classes"][SWAP] == "reciprocal" for row in rows)
        both_sham = all(row["classes"][SHAM] == "reciprocal" for row in rows)
        evaluable = all(not any(row["truncated"].values()) and not any(row["answer_absent"].values()) for row in rows)
        details[parent] = {"both_native_own": both_own, "both_swapped_reciprocal": both_swap,
                           "matched_sham_both_reciprocal": both_sham, "all_arms_have_complete_finals": evaluable,
                           "strict_witness": evaluable and both_own and both_swap and not both_sham,
                           "rows": rows}
    result = {"study_kind": STUDY, "model": str(stock.MODEL), "training": False,
              "scope": read(run / "manifest.json")["source_scope"],
              "freeze_sha256": digest, "ledger_sha256": sha(ledger), "counts": terminal["counts"],
              "new_model_requests": 0, "stock_input_receipts_verified": len(records),
              "same_seed_gate_pairs_verified": len(stage["gates"]),
              "scoring": "Use all frozen aliases. Unescape one LaTeX percent marker on a complete decimal percentage; retain "
                         "the percent unit and exact numeric equality. Record capped empty finals separately.",
              "summary": {"parents": len(details),
                          "parents_with_all_complete_finals": sum(case["all_arms_have_complete_finals"] for case in details.values()),
                          "strict_witnesses": sum(case["strict_witness"] for case in details.values()),
                          "qa_roles_by_arm": {arm: dict(Counter(row["classes"][arm] for case in details.values()
                                                                for row in case["rows"])) for arm in ARMS}},
              "parent_results": details}
    original = run / "analysis/report.json"
    if output is None:
        if original.exists():
            raise FileExistsError("Use --report-dir to preserve the existing scored run")
        save(original, result)
    else:
        rescore(run, original, output, result)
    print("GLM-4.1V distinct-family transfer", {key: [row["responses"] for row in value["rows"]]
                                                 for key, value in details.items()}, flush=True)


def rescore(run, original, output, result):
    previous = read(original)
    if any(previous[key] != result[key] for key in ("freeze_sha256", "ledger_sha256", "counts")):
        raise ValueError("The previous GLM score used a different original run")
    if previous["parent_results"].keys() != result["parent_results"].keys():
        raise ValueError("The previous GLM score used a different chart census")
    changed = []
    fixed_fields = ("id", "question", "original_label", "own_printed", "reciprocal_printed", "responses", "truncated", "cap_reached")
    for parent, case in result["parent_results"].items():
        for old, new in zip(previous["parent_results"][parent]["rows"], case["rows"], strict=True):
            if any(old[key] != new[key] for key in fixed_fields):
                raise ValueError("The previous GLM score did not use the exact ledger responses")
            for arm in ARMS:
                before, after = old["classes"][arm], new["classes"][arm]
                if before != after:
                    changed.append({"id": new["id"], "arm": arm, "old_class": before, "new_class": after})
    result.update(original_report_sha256=sha(original), original_report=str(original), changed_qa_classifications=changed)
    output.mkdir(exist_ok=False)
    report_path = output / "report.json"
    classifier = Path(copy2(__file__, output / Path(__file__).name))
    save(report_path, result)
    inputs = (report_path, classifier, original, *(run / name for name in
              ("freeze.json", "status.json", "requests.jsonl", "stage.json", "manifest.json", "processor.json")))
    save(output / "freeze.json", {"files": [pin(path) for path in inputs]})
    print("Frozen CPU score", verify_freeze(output), result["summary"], flush=True)


def command(run, mode):
    return [str(PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for label in ("source", "native-qwen-source", "rasters", "run-dir"):
        cli.add_argument(f"--{label}", type=Path)
    cli.add_argument("--holdout", action="store_true", help="Use the four registered independent chart parents")
    cli.add_argument("--report-dir", type=Path, help="Write a frozen rescore while preserving the original report")
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("render-only", "freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = (args.run_dir or (HOLDOUT_RUN if args.holdout else RUN)).resolve()
    rasters = (args.rasters or (HOLDOUT_RASTERS if args.holdout else RASTERS)).resolve()
    if args.render_only:
        source = (args.source or (HOLDOUT_SOURCE if args.holdout else SOURCE)).resolve(strict=True)
        native = (args.native_qwen_source or (HOLDOUT_NATURAL if args.holdout else NATURAL)).resolve(strict=True)
        render(source, native, rasters, HOLDOUT_QWEN_REFERENCE if args.holdout else None)
    elif args.freeze_only:
        freeze(run, rasters.resolve(strict=True))
    elif args.start_frozen:
        digest, stage, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "GLM-4.1V reciprocal label transfer",
                      post_load_seconds=stage["deadline_seconds"])
    elif args.cpu_entrance:
        entrance(run)
    elif args.worker:
        run_worker(run)
    else:
        report(run, args.report_dir.resolve() if args.report_dir else None)
