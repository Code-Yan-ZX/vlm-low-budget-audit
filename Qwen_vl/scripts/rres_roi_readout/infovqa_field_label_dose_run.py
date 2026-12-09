"""Freeze and execute label-only clarity controls on the two exposed swap charts."""

from argparse import ArgumentParser
from collections import defaultdict
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as labels
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap_run as swap
from scripts.rres_roi_readout import infovqa_field_two_roi_run as three
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = three.ROOT / "infovqa_field_two_roi_label_dose_qwen3_20261203"
HIGH = swap.RUN
NATURAL_PREP = three.PREP
PROTOCOL = "rres_roi_infovqa_field_label_dose_20261203.md"
STUDY = "qwen3_label_clarity_with_both_native_numbers_fixed"
MODULE = "scripts.rres_roi_readout.infovqa_field_label_dose_run"
ARMS = BASE, TRANSFER, SHAM = ("low_native_labels", "low_reciprocal_labels", "low_label_matched_shuffle")
SECONDS = 180


def command(run, mode):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def gates(items):
    parents = list(dict.fromkeys(item["parent"] for item in items))[:2]
    return [[next(row["id"] for row in items if row["parent"] == parent), arm]
            for parent, arm in zip(parents, ARMS)]


def panel(run):
    digest = verify_freeze(run)
    manifest, cpu, stage = (read(run / name) for name in ("manifest.json", "processor.json", "stage.json"))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or cpu["gpu_requests"] or not items or tuple(stage["arms"]) != ARMS or tuple(manifest["arms"]) != ARMS
            or stage["image_slots"] != 3 or stage["local_visual_k"] != [8, 8]
            or sha(run / "manifest.json") != stage["manifest_sha256"] or cpu["manifest_sha256"] != stage["manifest_sha256"]
            or sha(run / "processor.json") != stage["processor_report_sha256"]
            or [row["id"] for row in items] != [row["id"] for row in cpu["rows"]]
            or stage["gate_fixtures"] != gates(items) or cpu["cpu_packs"] != len(items) * len(ARMS)
            or stage["expected_counts"] != {"qa": cpu["cpu_packs"], "gate": 2 * len(gates(items))}):
        raise ValueError("Source pixels, low label intervention, or roster changed")
    return digest, stage, items, cpu, ()


def create_arms(full, low, optical, recognizer):
    boxes = [tuple(row["receiver_xyxy"]) for row in optical]
    local = {arm: [] for arm in ARMS}
    diagnostics = []
    for i, (image, box, labels_at_position) in enumerate(zip(full, boxes, optical, strict=True)):
        natural_label, donor_label, fit = labels.swapped_labels(low, boxes, i)
        native = image.copy()
        native.paste(natural_label, box[:2])
        moved = native.copy()
        moved.paste(donor_label, box[:2])
        matched, dose = labels.matched_shuffle(native, moved, box)
        local[BASE].append(native)
        local[TRANSFER].append(moved)
        local[SHAM].append(matched)
        reads = {arm: ocr.witness.transcribe(*recognizer, local[arm][-1].crop(box)) for arm in ARMS}
        own, rival = labels_at_position["original_label"], labels_at_position["donor_label"]
        diagnostics.append({"receiver_xyxy": box, "own_label": own, "rival_label": rival,
                            "native_low_to_low_appearance": fit, "dose": dose, "ocr": reads,
                            "own_label_recognized_low": ocr.trusted(own, reads[BASE]),
                            "rival_label_recognized_low": ocr.trusted(rival, reads[TRANSFER]),
                            "strict_sham_qualified": dose["moved_energy_fraction"] >= .75
                            and not any(ocr.exact(label, reads[SHAM]) for label in (own, rival))})
    return local, diagnostics


def freeze(run, high, natural_prep):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    high_pin, high_stage, high_items, high_cpu, _ = swap.panel(high)
    if read(high / "status.json")["stage"] != "complete":
        raise ValueError("The high-label reference must have a complete exact GPU ledger")
    native_pin = verify_freeze(natural_prep)
    if native_pin != read(Path(high_stage["natural_run"]) / "processor.json")["source_prepare_freeze_sha256"]:
        raise ValueError("Actual low images do not inhabit the already frozen physical crop")
    natural = {row["id"]: row for row in read(natural_prep / "manifest.json")["items"]}
    geometry = {row["id"]: row["view_geometry"] for row in read(natural_prep / "processor.json")["rows"]}
    optical = {row["parent"]: row for row in read(swap.PREP / "report.json")["parents"] if not row["reasons"]}
    high_witness = {row["id"]: row["arms"][swap.NATIVE] for row in high_cpu["rows"]}
    processor, config = worker.qwen3.load_processor(), AutoConfig.from_pretrained(worker.qwen3.MODEL, local_files_only=True)
    torch.set_num_threads(4)
    rec_path, rec_files = ocr.model_files()
    recognizer = ocr.recognizer(rec_path)
    run.mkdir(exist_ok=False)
    parents = defaultdict(list)
    for item in high_items:
        parents[item["parent"]].append(item)
    items, receipts, evidence, paths = [], [], [], set()
    for index, (parent, members) in enumerate(parents.items(), 1):
        uid = members[0]["id"]
        full = [read_rgb(view) for view in members[0]["arms"][swap.NATIVE]["views"]]
        low = [read_rgb(view) for view in natural[uid]["arms"][three.LOW]]
        if low[0].tobytes() != full[0].tobytes() or low[0].size != full[0].size:
            raise ValueError("Both label doses must use the same full-chart context")
        crops, diagnostics = create_arms(full[1:], low[1:], optical[parent]["optical"], recognizer)
        evidence.append({"parent": parent, "diagnostics": diagnostics})
        directory = run / "images" / str(index)
        directory.mkdir(parents=True)
        ctx_spec = members[0]["arms"][swap.NATIVE]["views"][0]
        views = {}
        for arm, pair in crops.items():
            specs = [labels.prepared.view_spec(img, f"local_{j}", directory / f"{arm}_{j}.png", 16)
                     for j, img in enumerate(pair, 1)]
            paths.update(Path(spec["path"]) for spec in specs)
            views[arm] = [ctx_spec, *specs]
        previously_shared = None
        for item in members:
            uid, prompt = item["id"], item["prompt"]
            high_packet, high_proof = worker.stock_pack_images(full, prompt, processor, config, Qwen3VLModel, torch,
                                                              local_visual_k=three.LOCAL_VISUAL_K)
            if high_proof != high_witness[uid]:
                raise ValueError("High-label native control no longer exactly replays")
            grids = high_packet.image_grid_thw.tolist()
            context_rows = prod(grids[0])
            unaffected = [*range(context_rows)]
            for j, layout in enumerate(geometry[uid]):
                label_rows = set(layout["patch_rows"]["label"])
                if set(layout["patch_rows"]["value"]) & label_rows:
                    raise ValueError("A label group intersects number evidence")
                unaffected.extend(context_rows + j * 32 + row for row in range(32) if row not in label_rows)
            row, arm_views = {}, {}
            for arm, pair in crops.items():
                packet, proof = worker.stock_pack_images([full[0], *pair], prompt, processor, config, Qwen3VLModel, torch,
                                                         local_visual_k=three.LOCAL_VISUAL_K)
                if (not torch.equal(packet.pixel_values.bfloat16()[unaffected],
                                    high_packet.pixel_values.bfloat16()[unaffected])
                        or any(proof[k] != high_proof[k] for k in three.packing.PACKED_FIELDS)):
                    raise ValueError("Labels changed non-label BF16 or position state")
                row[arm] = proof
                arm_views[arm] = {"views": views[arm], "grid_thw": grids, "actual_visual_k": proof["actual_visual_k"]}
            current_shared = {arm: row[arm]["packed_pixels_sha256"] for arm in ARMS}
            if previously_shared is not None and previously_shared != current_shared:
                raise ValueError("The two prompts received different visual tensors")
            previously_shared = current_shared
            receipts.append({"id": uid, "arms": row})
            items.append({**item, "arms": arm_views})
    if torch.cuda.is_initialized():
        raise ValueError("CPU preparation opened CUDA")
    manifest, proof, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(manifest, {"study_kind": STUDY, "arms": ARMS, "items": items, "training": False,
                    "physical_parent_evidence": evidence, "input_outcome_exposure": "same two previously evaluated charts"})
    save(proof, {"rows": receipts, "runtime": worker.qwen3.versions(processor), "cpu_packs": len(items) * len(ARMS),
                 "gpu_requests": 0, "manifest_sha256": sha(manifest),
                 "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    high_ledger = high / "requests.jsonl"
    save(stage, {"study_kind": STUDY, "arms": ARMS, "gate_fixtures": gates(items), "training": False,
                 "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                 "preparation_freeze_sha256": native_pin, "high_label_reference_sha256": high_pin,
                 "high_label_ledger": str(high_ledger), "high_label_ledger_sha256": sha(high_ledger),
                 "post_load_seconds": SECONDS, "max_new_tokens": worker.qwen3.CAP, "image_slots": 3, "local_visual_k": [8, 8],
                 "expected_counts": {"qa": len(items) * len(ARMS), "gate": 2 * len(gates(items))}})
    snapshot = run / "snapshot/Qwen_vl"
    metric, nav = snapshot.parent / "metric", snapshot.parent / "navigation"
    metric.mkdir(parents=True)
    nav.mkdir()
    paths.update({manifest, proof, stage, high / "freeze.json", high_ledger, high / "status.json",
                  natural_prep / "freeze.json", *rec_files})
    paths.update(Path(copy2(path, metric / path.name)) for path in (high / "snapshot/metric").iterdir())
    docs = SOURCE_ROOT.parent / "docs"
    paths.update(Path(copy2(docs / name, nav / name)) for name in (PROTOCOL, "RESEARCH_CURRENT.md"))
    entry = SOURCE_ROOT / "scripts/rres_roi_readout" / Path(__file__).name
    for path in sorted(local_sources([entry])):
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, target)))
    bindings = {row["path"]: row for row in read(high / "freeze.json")["files"]}
    bindings.update({row["path"]: row for row in read(natural_prep / "freeze.json")["files"]})
    bindings.update({str(p): pin(p) for p in paths})
    save(run / "freeze.json", {"files": [bindings[k] for k in sorted(bindings)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Frozen label clarity dose", digest, len(items), "questions", flush=True)


def report(run):
    items, rows, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=BASE)
    stage, manifest = (read(run / name) for name in ("stage.json", "manifest.json"))
    high_ledger = Path(stage["high_label_ledger"])
    if sha(high_ledger) != stage["high_label_ledger_sha256"]:
        raise ValueError("High-label source ledger identity changed")
    high = load_rows(high_ledger)
    grouped = defaultdict(list)
    for item in items:
        uid, question = item["id"], item["question"]
        phases = {arm: rows[uid][arm]["answer"] for arm in ARMS}
        phases.update({arm: high["qa", uid, arm, None]["answer"] for arm in swap.ARMS})
        classes = {arm: ("own" if swap.match(text, item["answers"], question)
                         else "rival" if swap.match(text, item["expected_swapped_answer_aliases"], question)
                         else "other") for arm, text in phases.items()}
        grouped[item["parent"]].append({"id": uid, "predictions": phases, "class": classes})
    evidence = {row["parent"]: row["diagnostics"] for row in manifest["physical_parent_evidence"]}
    summaries = []
    for parent, group in grouped.items():
        good = all(row["strict_sham_qualified"] for row in evidence[parent])
        summaries.append({"parent": parent, "questions": group, "optical": evidence[parent],
                          "strict_low_reciprocal": good and all(r["class"][BASE] == "own" and
                              r["class"][TRANSFER] == "rival" for r in group) and not all(r["class"][SHAM] == "rival" for r in group),
                          "high_swap_reciprocal": all(r["class"][swap.SWAP] == "rival" for r in group)})
    factorial.save_cpu_report(run / "analysis/report.json", {"study_kind": STUDY, "training": False,
                              "audit": proof, "parents": summaries}, run, Path(__file__).resolve())
    print("Completed actual low-label dose", [(row["parent"], row["strict_low_reciprocal"], row["high_swap_reciprocal"])
                                               for row in summaries], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, HIGH, NATURAL_PREP)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 actual low-label dose",
                      post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)
