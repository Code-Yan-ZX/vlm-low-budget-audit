"""Prepare a native GLM replica of the fixed-budget TAT-DQA author-question experiment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_glm_run as native
from scripts.rres_roi_readout import tatdqa_target_dose_original_question_qwen3_run as author
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.tatdqa_fresh_connected_reserve_pair_score import numeric_currency_sensitivity


ROOT = native.ROOT
RUN = ROOT / "tatdqa_author_target_dose_glm_20261203"
NATIVE_SOURCE = native.OUT / "unedited"
AUTHOR_SOURCE = ROOT / "tatdqa_target_dose_original_question_qwen3_20261203"
NATIVE_PIN = "7a1f8249d23fa41ff0ac9d4b43fd63e3c92a021b0bc9109fb4c30a1121f0127c"
AUTHOR_PIN = "0bda03ddee99cf1d1bdf482a75bdde095caa6976e494842d722d2c00dc292951"
OPTICS_PIN = "9c5ca3452c3913d23b6231ae2270c014770175db49551dc4a6310db443e01982"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "tatdqa_native_glm_author_question_rival_dose_pilot"
ARMS = native.ARMS
LOW, REAL, SHAM = ARMS
LEVELS = (2, 8)
VISUAL_K = 86
PARENT_LIMIT = 4
CAP = 2048
SELECT = "glm-native-author-dose-pilot-20261203"


def source_rows():
    digest, _, ordinal, proof = native.panel(NATIVE_SOURCE)
    author_freeze = AUTHOR_SOURCE / "freeze.json"
    author_manifest = AUTHOR_SOURCE / "manifest.json"
    optics = native.OUT / "optics.json"
    if (digest != NATIVE_PIN or sha(author_freeze) != AUTHOR_PIN or sha(optics) != OPTICS_PIN
            or pin(author_manifest) not in read(author_freeze)["files"]):
        raise ValueError("An original frozen source changed")
    index = {(item["source_group_id"], item["actual_visual_k"]): item for item in ordinal}
    matched, excluded = defaultdict(list), set()
    for item in read(author_manifest)["items"]:
        other = index.get((item["original_group_id"], VISUAL_K))
        if other is None:
            excluded.add(item["parent"])
            continue
        i = item["asked_image_slot"] - 2
        expected, rival = item["ordered_printed_values"][i], item["ordered_printed_values"][1 - i]
        if (
            (item["parent"], item["selected_original_id"], item["image_order"], item["asked_image_slot"], expected, rival)
            != (other["parent"], other["selected_original_id"], other["image_order"], other["asked_crop_slot"],
                other["printed_expected"], other["other_printed"])
            or not item["prompt"].startswith(item["question"] + "\n")
            or any(
                [view["grid"] for view in item["arms"][arm]["views"]] != [view["grid"] for view in other["arms"][arm]]
                for arm in ARMS
            )
        ):
            raise ValueError("Original QA and GLM physical field identities or native grids differ")
        matched[item["parent"]].append((item, other))
    if len(matched) != 10 or len(excluded) != 1 or {len(rows) for rows in matched.values()} != {8}:
        raise ValueError("The 86-token intersected parents and two-order/two-dose census changed")
    return matched, sorted(excluded), {row["parent"]: row for row in read(optics)["parents"]}, proof


def numeric_region(optical):
    crop = optical["source_box_xyxy"]
    fit, origin = optical["fitted_wh"], optical["canvas_origin_xy"]
    inner = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    projected = native.digit.native.project_box(optical["raw_digit_xyxy"], crop, fit, origin)
    return native.ocr.tight_box(projected, inner)


def optical_pair(rows, fields, reader):
    directions = {}
    for item, basis in rows:
        if item["dose_eighths"] != LEVELS[0]:
            continue
        rival_index = 4 - basis["asked_crop_slot"]
        full, low = (basis["arms"][arm][rival_index] for arm in (REAL, LOW))
        key = item["selected_original_id"]
        check = (full, low, fields[basis["other_printed"]])
        if key in directions and directions[key] != check:
            raise ValueError("Order reversal changed a single field's native donor or anchor")
        directions[key] = check
    if len(directions) != 2:
        raise ValueError("The two physical donor fields must be distinct")
    dose_views, witnesses = {}, {}
    for uid, (full, low, field) in sorted(directions.items()):
        a = np.asarray(read_rgb(low), dtype=np.int16)
        b = np.asarray(read_rgb(full), dtype=np.int16)
        delta = b - a
        x, y, right, bottom = field["guard_xyxy"]
        inside = np.zeros(a.shape[:2], dtype=bool)
        inside[y:bottom, x:right] = True
        if np.any(delta[~inside]) or not np.any(delta):
            raise ValueError("Native target donor altered protected pixels or carried no edit")
        tight = numeric_region(field)
        energy = np.square(delta, dtype=np.int32).sum(dtype=np.int64)
        for level in LEVELS:
            step = np.rint(delta * (level / 8)).astype(np.int16)
            image = Image.fromarray((a + step).astype(np.uint8))
            reading = native.ocr.witness.transcribe(*reader, image.crop(tight))
            if level == 8 and reading != field["digit_ocr"][REAL]:
                raise ValueError("Full native GLM target OCR did not reproduce the frozen donor")
            dose_views[uid, level] = image if level == 2 else full
            relative_rms = np.sqrt(np.square(step, dtype=np.int32).sum(dtype=np.int64) / energy)
            witnesses.setdefault(uid, {})[str(level)] = {
                "native_guard": field["guard_xyxy"], "source_box_xyxy": field["source_box_xyxy"],
                "printed_value": field["value"], "known_box_ocr": reading,
                "trusted": native.ocr.trusted(field["value"], reading),
                "measured_rgb_rms_relative_to_full": float(relative_rms),
            }
    return dose_views, witnesses


def pack_family(original, basis, local, physical, prior, runtime):
    target = basis["asked_crop_slot"] - 1
    rival = 3 - target
    level = original["dose_eighths"]
    item = {**basis, "id": original["id"] + "/glm", "phase": "author_qa",
            "prompt": original["prompt"], "question": original["question"], "reference_aliases": original["reference_aliases"],
            "qwen_author_id": original["id"], "target_original_id": original["target_original_id"], "dose_eighths": level,
            "arms": {}}
    receipts, packed = {}, {}
    for arm in ARMS:
        views = list(basis["arms"][arm])
        views[target] = local[original["target_original_id"], level]
        item["arms"][arm] = views
        batch, receipt = native.pack(item, arm, runtime)
        before = prior["arms"][arm]
        if receipt["grid_thw"] != before["grid_thw"] or any(
            receipt["view_bf16_sha256"][i] != before["view_bf16_sha256"][i] for i in (0, rival)
        ) or receipt["view_bf16_sha256"][target] == before["view_bf16_sha256"][target]:
            raise ValueError("Native target restoration must leave page and rival bitwise fixed")
        receipts[arm] = receipt
        packed[arm] = batch.pixel_values.bfloat16()
    start = 4 * (VISUAL_K - 16) + 32 * (rival - 1)
    guard = physical[original["selected_original_id"]]["8"]["native_guard"]
    width, height = item["arms"][LOW][rival]["wh"]
    patch_px = native.PATCH
    allowed = {start + i for i, (_, _, box) in enumerate(
        native.digit.block_rows(height // patch_px, width // patch_px, patch_px, 2)
    ) if native.digit.intersects(box, guard)}
    protected = sorted(set(range(4 * VISUAL_K)) - allowed)
    torch = runtime[2]
    if (
        not allowed
        or any(receipts[arm][key] != receipts[LOW][key] for arm in ARMS for key in native.LAYOUT)
        or any(not torch.equal(packed[arm][protected], packed[LOW][protected]) for arm in ARMS)
        or any(torch.equal(packed[a], packed[b]) for a, b in ((LOW, REAL), (LOW, SHAM), (REAL, SHAM)))
    ):
        raise ValueError("A native rival edit changed protected processor rows or layout")
    return item, {"arms": receipts, "seed": prior["seed"], "rival_only_allowed_native_bf16_rows": sorted(allowed)}


def prepare_inputs(run):
    sources, excluded, optics, previous = source_rows()
    model, ocr_dependencies = native.ocr.model_files()
    reader = native.ocr.recognizer(model)
    runtime = native.glm.initialize(previous)
    torch = runtime[2]
    torch.set_num_threads(2)
    views, physical = {}, {}
    for parent, rows in sources.items():
        optical = optics[parent]
        fields = {field["value"]: field for field in optical["fields"]}
        if not optical["eligible"] or len(fields) != 2:
            raise ValueError("Only parent-level signed-residual optical passes are inherited")
        views[parent], physical[parent] = optical_pair(rows, fields, reader)
    ranked = sorted(sources, key=lambda parent: sha256(f"{SELECT}:{parent}".encode()).hexdigest())
    eligible = [parent for parent in ranked if all(
        row["trusted"] for levels in physical[parent].values() for row in levels.values()
    )]
    admitted = eligible[:PARENT_LIMIT]
    if not admitted:
        raise ValueError("No common parent has two previously eligible rivals and both readable target doses")
    items, cases = [], {}
    files = [Path(path) for path in ocr_dependencies]
    for rank, parent in enumerate(admitted, start=1):
        local = {}
        for index, (key, value) in enumerate(sorted(views[parent].items())):
            if key[1] == 8:
                local[key] = value
            else:
                path = run / "images" / f"{rank:02d}_{index}_target25.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                local[key] = native.digit.native.view_spec(value, "target_dose_25", path, native.PATCH)
                files.append(path)
        for original, basis in sources[parent]:
            item, case = pack_family(original, basis, local, physical[parent], previous["cases"][basis["id"]], runtime)
            items.append(item)
            cases[item["id"]] = case
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized CUDA")
    return items, cases, physical, ranked, eligible, admitted, excluded, previous["runtime"], files


def command(run, action):
    return [str(native.glm.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def panel(run):
    digest = verify_freeze(run)
    m, p, s = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    manifest, proof, stage = map(read, (m, p, s))
    items = manifest["items"]
    census = Counter((item["parent"], item["dose_eighths"]) for item in items)
    if (
        manifest["study_kind"] != STUDY or manifest["training"] or manifest["model_output_files_read_for_admission"]
        or manifest["native_input_freeze"] != NATIVE_PIN or manifest["author_input_freeze"] != AUTHOR_PIN
        or census != {(parent, level): 4 for parent, level in product(manifest["admitted_parents"], LEVELS)}
        or any(item["actual_visual_k"] != VISUAL_K for item in items)
        or stage["counts"] != {"probe": len(items) * len(ARMS), "gate": 4}
        or stage["decode"] != native.stock.DECODE or stage["max_new_tokens"] != CAP or tuple(stage["arms"]) != ARMS
        or stage["gates"] != native.fixtures(items) or stage["manifest_sha256"] != sha(m) or stage["processor_sha256"] != sha(p)
        or proof["manifest_sha256"] != sha(m) or proof["gpu_requests"] or proof["model_weights_loaded"]
        or {item["id"] for item in items} != proof["cases"].keys()
    ):
        raise ValueError("The frozen author question dose pilot changed")
    return digest, stage, items, proof


def freeze(run):
    run.mkdir(exist_ok=False)
    items, cases, physical, ranked, eligible, admitted, excluded, runtime, files = prepare_inputs(run)
    m, p, s = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    save(m, {"study_kind": STUDY, "native_input_freeze": NATIVE_PIN, "author_input_freeze": AUTHOR_PIN,
             "scope": "Previously exposed architecture pilot, exact author wording and source geometry, 86 actual tokens, "
                      "architecture-specific native 14px or 16px resampling.",
             "selection": f"First {PARENT_LIMIT} SHA256-ranked common parents passing independent both-dose target OCR for both fields. Seed {SELECT}.",
             "ranked_common_parents": ranked, "eligible_parents": eligible, "admitted_parents": admitted,
             "excluded_no_glm_86_geometry": excluded,
             "physical": physical, "model_output_files_read_for_admission": 0, "training": False, "items": items})
    save(p, {"runtime": runtime, "cases": cases, "manifest_sha256": sha(m), "gpu_requests": 0, "model_weights_loaded": False})
    counts = {"probe": len(items) * len(ARMS), "gate": 4}
    save(s, {"counts": counts, "decode": native.stock.DECODE, "max_new_tokens": CAP,
             "seconds": 60 * sum(counts.values()), "arms": ARMS, "gates": native.fixtures(items),
             "manifest_sha256": sha(m), "processor_sha256": sha(p)})
    snapshot = run / "snapshot"
    copytree(NATIVE_SOURCE / "snapshot", snapshot)
    source_root = Path(__file__).resolve().parents[2]
    for source in local_sources([Path(__file__).resolve()]):
        path = snapshot / "Qwen_vl" / source.relative_to(source_root)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, path)
    pins = {row["path"]: row for row in read(NATIVE_SOURCE / "freeze.json")["files"]
            if not Path(row["path"]).is_relative_to(NATIVE_SOURCE / "snapshot")}
    paths = [m, p, s, *files, NATIVE_SOURCE / "freeze.json", AUTHOR_SOURCE / "freeze.json",
             AUTHOR_SOURCE / "manifest.json", *(path for path in snapshot.rglob("*") if path.is_file())]
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    work = snapshot / "Qwen_vl"
    subprocess.run(command(run, "cpu-entrance"), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen {len(admitted)}/{len(eligible)} qualified of {len(ranked)} common 86-token parents, {counts}, {verify_freeze(run)}", flush=True)


def classify(item, row, currency=False):
    decode = author.ORDINAL.original.score.numeric
    numbers = tuple(decode(item[name], "") for name in ("printed_expected", "other_printed"))
    reply = {**row, "answer": numeric_currency_sensitivity(row["answer"])} if currency else row
    return author.ORDINAL.classify(reply, *numbers)


def report(run):
    digest, stage, items, proof = panel(run)
    state = read(run / "status.json")
    ledger = run / "requests.jsonl"
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (state["stage"] != "complete" or state["freeze_sha256"] != digest or state["counts"] != stage["counts"]
            or [(row["kind"], row["id"], row["arm"], row["repeat"]) for row in records] != list(native.schedule(stage, items))):
        raise ValueError("GLM terminal ledger does not match the frozen census")
    outputs, rows = defaultdict(dict), []
    for record in records:
        case = proof["cases"][record["id"]]
        frozen = case["arms"][record["arm"]]
        if (not all(record["runtime_integrity"].values()) or record["seed"] != case["seed"]
                or record["rgb_sha256"] != frozen["rgb_sha256"] or record["grids"] != frozen["grid_thw"]
                or any(record["actual_layout"][key] != frozen[key] for key in (*native.stock.LAYOUT_FIELDS, "roi_bf16_sha256"))):
            raise ValueError("GPU realization failed the frozen vision or prefill receipt")
        if record["kind"] == "probe":
            outputs[record["id"]][record["arm"]] = record
    for item in items:
        arms = outputs[item["id"]]
        row = {key: item[key] for key in ("parent", "image_order", "question", "dose_eighths", "target_original_id", "qwen_author_id")}
        row.update({"answers": {arm: arms[arm]["answer"] for arm in ARMS},
                    "generated_tokens": {arm: arms[arm]["generated_tokens"] for arm in ARMS},
                    "classification": {arm: classify(item, arms[arm]) for arm in ARMS},
                    "currency_sensitivity": {arm: classify(item, arms[arm], currency=True) for arm in ARMS}})
        rows.append(row)
    summaries = {}
    for level in LEVELS:
        selected = [row for row in rows if row["dose_eighths"] == level]
        summaries[str(level)] = {
            "primary": author.dose.summarize(selected),
            "currency_sensitivity": author.dose.summarize([{**row, "classification": row["currency_sensitivity"]} for row in selected]),
        }
    save(run / "analysis/report.json", {"ledger_sha256": sha(ledger), "scope": "Native 2048-output-cap GLM",
                                      "dose_summaries": summaries, "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    flags = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.report:
        report(run)
    elif args.worker or args.cpu_entrance:
        with patch.multiple(native, panel=panel, CAP=CAP, STUDY=STUDY):
            (native.execute if args.worker else native.entrance)(run)
    else:
        digest, stage, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "GLM TAT-DQA original-question target-readable pilot", post_load_seconds=stage["seconds"])


if __name__ == "__main__":
    main()
