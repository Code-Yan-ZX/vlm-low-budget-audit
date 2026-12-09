"""Decompose the Dogs exterior rescue while holding the numeric target literally low."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
import subprocess

import numpy as np
from PIL import Image

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_window as window
from scripts.rres_roi_readout import source_lowfail_infovqa_qwen3_run as external
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import source_lowfail_residual_prepare as residual
from scripts.rres_roi_readout.source_lowfail_infovqa_budget96_intake import parquet_rows
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, project_box, read_rgb, pin
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask


ROOT = external.prep.ROOT
RUN = ROOT / "source_lowfail_infovqa_qwen3_field_20261202"
SOURCE = external.OUT
STUDY = "infovqa_qwen3_seen_field_decomposition_20261202"
SOURCE_PIN = "8c7c0bf128ad5d14869e9eb4f0651da5e164dfa9371688d451943eacaf5264cd"
UID = "InfoVQA_TRAIN_73915"
LABEL, REST, SHUFFLED, WRONG_LABEL = ("exterior_dogs_label_only", "exterior_except_dogs_label",
                                     "exterior_dogs_label_shuffled", "exterior_same_chart_cats_label")
CORE = external.ARMS
LOW, HIGH, INSIDE, OUTSIDE = CORE
ARMS = (*CORE, LABEL, REST, SHUFFLED, WRONG_LABEL)
COUNTS = {"gate": 2, "qa": len(ARMS)}
SECONDS = 180
PATCH = 16
MODULE = "scripts.rres_roi_readout.source_lowfail_infovqa_qwen3_field"


def spread_label(low, high, box):
    x0, y0, x1, y1 = box
    delta = np.zeros_like(low)
    delta[y0:y1, x0:x1] = high[y0:y1, x0:x1] - low[y0:y1, x0:x1]
    shuffled = np.zeros_like(low)
    patches = []
    for start_y in range(y0 // PATCH * PATCH, y1, PATCH):
        for start_x in range(x0 // PATCH * PATCH, x1, PATCH):
            y, x = np.mgrid[max(y0, start_y):min(y1, start_y + PATCH),
                             max(x0, start_x):min(x1, start_x + PATCH)].reshape(2, -1)
            aligned = delta[y, x]
            permuted = aligned[residual.bijection(np.column_stack((x, y)), low[y, x], aligned)]
            signed = residual.vector_multiset(aligned)
            if not np.array_equal(signed, residual.vector_multiset(permuted)):
                raise ValueError("Signed delta multiset changed inside a registered Qwen3 patch")
            shuffled[y, x] = permuted
            moved = (aligned != permuted).any(axis=1)
            patches.append({"patch_origin_xy": [start_x, start_y], "triplet_multiset_sha256": sha256(signed.tobytes()).hexdigest(),
                            "total_squared": int(np.square(permuted, dtype=np.int64).sum()),
                            "relocated_squared": int(np.square(permuted[moved], dtype=np.int64).sum())})
    value = low + shuffled
    if np.any(value < 0) or np.any(value > 255):
        raise ValueError("The matched residual would require clipping")
    energy = sum(row["total_squared"] for row in patches)
    return value, {"patches": patches, "changed_pixels": int(np.count_nonzero(np.any(shuffled, axis=2))),
                   "squared_RGB_energy": energy, "relocated_energy_share": sum(row["relocated_squared"] for row in patches) / energy}


def original_words():
    intake = read(external.prep.INTAKE / "private_index.json")["items"]
    item = next(row for row in intake if row["id"] == UID)
    path = Path(item["source_parquet"])
    row = parquet_rows(path, [item["source_row"]])[item["source_row"]]
    payload = row["image"]["bytes"]
    if sha256(payload).hexdigest() != item["raw"]["sha256"] or row["question"] != item["question"]:
        raise ValueError("Source OCR lineage changed")
    _, words = window.word_annotations(payload, row["ocr"])
    lookup = {entry["id"]: entry for entry in words}
    dogs = next(word for word in words if word["text"] == "Dogs")
    cats = next(word for word in words if word["text"] == "Cats")
    thirteen = next(word for word in words if word["text"] == "13")
    return item, lookup, dogs, cats, thirteen, path


def donor_label(item, dogs, cats, box):
    layout = item["layout"]
    mapped = project_box(box_from_xywh(dogs["bbox"]), layout["source_box"], layout["fit_local_wh"], layout["origin_local_xy"])
    left, top, width, height = cats["bbox"]
    donor = [left + (box[0] - mapped[0]) * width / (mapped[2] - mapped[0]),
             top + (box[1] - mapped[1]) * height / (mapped[3] - mapped[1]),
             left + (box[2] - mapped[0]) * width / (mapped[2] - mapped[0]),
             top + (box[3] - mapped[1]) * height / (mapped[3] - mapped[1])]
    original = read_rgb(item["raw"])
    return np.asarray(original.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.BICUBIC, box=donor)), donor, mapped


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), action]


def freeze(run):
    source_pin, _, candidates, source_proof, _ = external.load_panel(SOURCE)
    if source_pin != SOURCE_PIN:
        raise ValueError("The historical Qwen3 field result is not the bound comparison")
    previous = load_rows(SOURCE / "requests.jsonl")
    expected = ["13 million", "9", "13", "9"]
    if [previous["qa", UID, arm, None]["answer"] for arm in CORE] != expected:
        raise ValueError("The observed case or historical answers changed")
    item = next(dict(row) for row in candidates if row["id"] == UID)
    parent_cpu = next(row["arms"] for row in source_proof["rows"] if row["id"] == UID)
    physical, words, dogs, cats, thirteen, parquet = original_words()
    numeric = words[physical["ocr_annotation_id"]]
    label = item["layout"]["projected_neighbors"]
    if (len(label) != 1 or label[0]["id"] != dogs["id"] or numeric["text"] != "9"
            or item["raw"] != physical["raw"] or item["answers"] != ["9"]):
        raise ValueError("Official label and metric identity do not match this source field")
    box = label[0]["protected_roi_xyxy"]
    x0, y0, x1, y1 = box
    mask = rect_mask((128, 128), box)
    closure = rect_mask((128, 128), item["layout"]["closure_roi_xyxy"])
    if np.any(mask & closure):
        raise ValueError("The label cannot change the true target receiving cell")
    context = read_rgb(item["arms"][LOW]["views"][0])
    anchors = {arm: np.array(read_rgb(item["arms"][arm]["views"][1]), dtype=np.int16) for arm in CORE}
    low, high, outside = (anchors[arm] for arm in (LOW, HIGH, OUTSIDE))
    sharp_label = np.where(mask[..., None], high, low)
    rest = np.where(mask[..., None], low, outside)
    if not np.array_equal(sharp_label + rest, low + outside):
        raise ValueError("Label and residual exterior must partition the original outside source restoration")
    shuffled, dose = spread_label(low, high, box)
    difference = sharp_label - low
    if (dose["changed_pixels"] != int(np.count_nonzero(np.any(difference, axis=2)))
            or dose["squared_RGB_energy"] != int(np.square(difference, dtype=np.int64).sum())):
        raise ValueError("The word-only and shuffled label arms have different actual preprocessor dose")
    foil, donor_box, mapped_dogs = donor_label(item, dogs, cats, box)
    wrong_label = low.copy()
    wrong_label[y0:y1, x0:x1] = foil
    additions = {LABEL: sharp_label, REST: rest, SHUFFLED: shuffled, WRONG_LABEL: wrong_label}
    if any(not np.array_equal(raster[closure], low[closure]) for raster in additions.values()):
        raise ValueError("A new exterior diagnostic changes target RGB")
    run.mkdir(exist_ok=False)
    images = run / "images"
    images.mkdir()
    stock = external.prep.stock
    processor, config, model_class, torch, runtime = worker.initialize(source_proof)
    torch.set_num_threads(4)
    assets, receipts, packed_rows = set(), {}, {}
    context_view = item["arms"][LOW]["views"][0]
    label_rows = [index for index, (_, _, region) in enumerate(block_rows(8, 8, PATCH, 2)) if intersects(box, region)]
    for arm, array in {**anchors, **additions}.items():
        raster = Image.fromarray(array.astype(np.uint8))
        if arm in additions:
            path = images / f"{arm}.png"
            local = stock.write_view(raster, path, arm)
            item["arms"][arm] = {**item["arms"][LOW], "views": [context_view, local]}
            assets.add(path)
        packet, receipts[arm] = stock.stock_pack(context, raster, item["prompt"], processor, config, model_class, torch)
        packed_rows[arm] = packet.pixel_values[-64:].bfloat16()
    fixed = item["layout"]["closed_roi_patch_rows_zero_based"]
    if (torch.cuda.is_initialized() or any(receipts[arm] != parent_cpu[arm] for arm in CORE)
            or any(any(row[key] != receipts[LOW][key] for key in stock.PACKED_FIELDS) for row in receipts.values())
            or any(not torch.equal(packed_rows[LOW][fixed], packed_rows[arm][fixed]) for arm in additions)
            or any(not torch.equal(packed_rows[LOW][[i for i in range(64) if i not in label_rows]],
                                   packed_rows[arm][[i for i in range(64) if i not in label_rows]])
                   for arm in (LABEL, SHUFFLED, WRONG_LABEL))):
        raise ValueError("The BF16 target, patch mask, layout, or historical Qwen3 identity changed")
    manifest, proof, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(manifest, {"study_kind": STUDY, "source_freeze_sha256": source_pin, "training": False,
                    "outcome_exposure": "Single Qwen3 selected exterior rescue, exploratory field-path diagnostic",
                    "items": [item]})
    save(proof, {"rows": [{"id": UID, "arms": receipts}], "runtime": runtime, "cpu_packs": len(ARMS),
                 "qwen3_deepstack_visual_indexes": source_proof["qwen3_deepstack_visual_indexes"],
                 "outside_and_label_target_rows_equal_low": True, "native_label_rows_zero_based": label_rows,
                 "label_box_xyxy": box, "numeral_9": numeric, "dogs_label": dogs, "cats_label_foil": cats,
                 "competing_13": thirteen, "competing_13_visual_meaning": "HOUSEBOUND: households in the UK have pets",
                 "target_visual_meaning": "REIGNING CATS & DOGS: 9 belongs to Dogs and nearby 8 to Cats",
                 "same_chart_foil_crop_xyxy": donor_box, "full_label_xyxy_in_local_raster": mapped_dogs,
                 "new_arms_squared_RGB_energy": {arm: int(np.square(raster - low, dtype=np.int64).sum())
                                                 for arm, raster in additions.items()}, "shuffled_dose": dose,
                 "training": False, "gpu_requests": 0})
    save(stage, {"study_kind": STUDY, "training": False, "arms": ARMS, "expected_counts": COUNTS,
                 "post_load_seconds": SECONDS, "max_new_tokens": worker.qwen3.CAP, "gate_fixtures": [[UID, LABEL]],
                 "historical_ledger": str(SOURCE / "requests.jsonl"),
                 "source_freeze_sha256": source_pin, "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                 "preparation_freeze_sha256": source_pin})
    snapshot = run / "snapshot/Qwen_vl"
    metric_dir = snapshot.parent / "metric"
    metric_dir.mkdir(parents=True)
    metric_files = SOURCE / "snapshot/metric"
    files = {manifest, proof, stage, parquet, SOURCE / "freeze.json", SOURCE / "requests.jsonl", *assets}
    files.update(Path(copy2(file, metric_dir / file.name)) for file in metric_files.iterdir() if file.is_file())
    source_file = SOURCE_ROOT / "scripts/rres_roi_readout/source_lowfail_infovqa_qwen3_field.py"
    for path in sorted(local_sources([source_file])):
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    entries = {row["path"]: row for row in read(SOURCE / "freeze.json")["files"]}
    entries.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [entries[key] for key in sorted(entries)]})
    subprocess.run(command(run, "--cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Qwen3 field discrimination frozen {verify_freeze(run)}, 8 QA plus 2 replays, zero executed. "
          f"Matched same-patch dose {dose['relocated_energy_share']:.2%} relocated", flush=True)


def panel(run):
    freeze_sha = verify_freeze(run)
    stage = read(run / "stage.json")
    manifest, proof = (read(run / name) for name in ("manifest.json", "processor.json"))
    if (stage["study_kind"] != STUDY or manifest["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or stage["expected_counts"] != COUNTS or tuple(stage["arms"]) != ARMS or stage["post_load_seconds"] != SECONDS
            or stage["source_freeze_sha256"] != SOURCE_PIN or proof["gpu_requests"] or stage["gate_fixtures"] != [[UID, LABEL]]
            or proof["cpu_packs"] != len(ARMS) or not proof["outside_and_label_target_rows_equal_low"]
            or [item["id"] for item in manifest["items"]] != [UID]
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["processor_report_sha256"] != sha(run / "processor.json")):
        raise ValueError("The selected field diagnostic or exact CPU evidence changed")
    return freeze_sha, stage, manifest["items"], proof, ()


def report(run):
    _, results, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False)
    archived = load_rows(Path(read(run / "stage.json")["historical_ledger"]))
    actual = results[UID]
    matches = {arm: worker.qwen3.equal_fields(archived["qa", UID, arm, None], actual[arm], worker.REPLAY) for arm in CORE}
    if not all(all(arms.values()) for arms in matches.values()):
        raise ValueError("A historical anchor did not reproduce bitwise in the current field assay")
    score = {arm: row["answer"] for arm, row in actual.items()}
    save(run / "analysis/report.json", {"study_kind": STUDY, "id": UID, "training": False, "audit": proof,
                                       "observed_case_only": True, "same_parent_chart_label_exterior_only": True,
                                       "anchor_replay": matches, "predictions": score,
                                       "truncations": {arm: row["truncated"] for arm, row in actual.items()}})
    print("Qwen3 field discrimination complete", score, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "--worker"), command(run, "--report"), "Qwen3 Dogs label diagnostic",
                      post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)
