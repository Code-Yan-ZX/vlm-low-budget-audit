"""Freeze and run Qwen3 on two simultaneous native field crops and their shared context."""

from argparse import ArgumentParser
from collections import defaultdict
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_preflight as packing
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = packing.ROOT
RUN = ROOT / "infovqa_field_factorial_train_two_roi_qwen3_20261203_v2"
PREP = ROOT / "cpu_infovqa_field_two_roi_qwen3_20261202_v2"
GEOMETRY = ROOT / "cpu_infovqa_field_two_roi_geometry_20261202"
REFERENCE = ROOT / "source_lowfail_infovqa_qwen3_20261202"
STUDY = "infovqa_simultaneous_two_eight_token_roi_factorial"
MODULE = "scripts.rres_roi_readout.infovqa_field_two_roi_run"
PROTOCOL = "rres_roi_infovqa_field_factorial_20261202.md"
ARMS = factorial.ARMS
LOW, VALUE, LABEL, BOTH, SOURCE = ARMS
LOCAL_VISUAL_K = (8, 8)
IMAGE_SLOTS = 3
SECONDS = 420


def receive(prep, geometry):
    prep_pin, geometry_pin = verify_freeze(prep), verify_freeze(geometry)
    manifest_path, witness_path = prep / "manifest.json", prep / "processor.json"
    manifest, proof, geometry_data = read(manifest_path), read(witness_path), read(geometry / "report.json")
    items, rows = manifest["items"], proof["rows"]
    if (manifest["model"] != "qwen3" or proof["model"] != "qwen3" or manifest["training"]
            or manifest["model_requests"] or proof["model_weights_loaded"] or proof["gpu_requests"]
            or manifest["geometry_freeze_sha256"] != geometry_pin or geometry_data["model_requests"]
            or geometry_data["model_outcomes_consulted"] or tuple(manifest["arms"]) != ARMS
            or not items or len(items) != len({row["id"] for row in items})
            or len(items) != proof["original_questions"] or proof["native_cpu_packs"] != len(items) * len(ARMS)
            or [row["id"] for row in items] != [row["id"] for row in rows]
            or proof["manifest_sha256"] != sha(manifest_path)):
        raise ValueError("The outcome-free stock three-image source preparation changed")
    common = {row["parent"] for row in geometry_data["geometry"] if row["architecture_set"] == "both"}
    competition = {row["parent"]: row["competition_metadata"] for row in geometry_data["per_parent"]}
    return manifest, proof, common, competition, prep_pin, geometry_pin


def cpu_pack_item(original, historic, cfg):
    processor, config, model_class, torch = cfg
    if set(original["arms"]) != set(ARMS) or historic["parent"] != original["parent"]:
        raise ValueError("A registered train question lost its factor or chart")
    receipts, physical, masks, view_specs = {}, {}, {}, {}
    for arm in ARMS:
        views = original["arms"][arm]
        images = [read_rgb(view) for view in views]
        pack, receipt = worker.stock_pack_images(images, original["prompt"], processor, config, model_class, torch,
                                                    local_visual_k=LOCAL_VISUAL_K)
        prior = historic["receipts"][arm]
        nrows = [prod(grid) for grid in receipt["image_grid_thw"]]
        pixels = pack.pixel_values.bfloat16()
        interpreted = {key: receipt[key] for key in ("image_grid_thw", "input_ids_sha256", "attention_mask_sha256",
                                                       "rgb_sha256", "image_slots")}
        interpreted.update(mrope_sha256=receipt["cpu_mrope_position_ids_sha256"],
                           mrope_deltas_sha256=receipt["cpu_mrope_deltas_sha256"],
                           visual_slots_sha256=receipt["visual_token_positions_sha256"],
                           image_bf16_sha256=[tensor_sha(tensor, torch) for tensor in pixels.split(nrows)],
                           total_visual_k=receipt["actual_visual_k"], context_visual_k=nrows[0] // 4,
                           local_visual_k=[n // 4 for n in nrows[1:]])
        if (prior != interpreted or receipt["actual_visual_k"] != original["actual_visual_k"]
                or any(view["grid"] != grid or view["wh"] != size
                       for view, grid, size in zip(views, receipt["image_grid_thw"], receipt["image_wh"], strict=True))):
            raise ValueError(f"Independent three-image stock processor disagrees at {original['id']}/{arm}")
        receipts[arm] = receipt
        physical[arm] = pixels
        view_specs[arm] = {"views": views, "grid_thw": receipt["image_grid_thw"],
                           "actual_visual_k": receipt["actual_visual_k"]}
        masks[arm] = interpreted["image_bf16_sha256"]
    low = receipts[LOW]
    if not all(all(receipt[key] == low[key] for key in packing.PACKED_FIELDS) for receipt in receipts.values()):
        raise ValueError("Factor changed the text, context, geometry or mRoPE")
    context_n = 4 * historic["receipts"][LOW]["context_visual_k"]
    for arm, role, opposite in ((VALUE, "value", LABEL), (LABEL, "label", VALUE)):
        local_rows = [item["patch_rows"][role] for item in historic["view_geometry"]]
        if any(not rows or not set(rows) <= set(range(32)) for rows in local_rows):
            raise ValueError("Factor support escapes a native eight-token field")
        permitted = {context_n + 32 * index + row for index, rows in enumerate(local_rows) for row in rows}
        outside = [i for i in range(len(physical[LOW])) if i not in permitted]
        if (not torch.equal(physical[arm][outside], physical[LOW][outside])
                or not torch.equal(physical[BOTH][outside], physical[opposite][outside])
                or any(masks[arm][slot] == masks[LOW][slot] for slot in (1, 2))):
            raise ValueError("A factor changed other BF16 rows or failed to affect both field crops")
    return view_specs, receipts, masks


def panel(run):
    digest = verify_freeze(run)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (manifest_path, proof_path, stage_path))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or proof["gpu_requests"] or proof["model_weights_loaded"] or list(ARMS) != stage["arms"]
            or list(ARMS) != manifest["arms"] or stage["image_slots"] != IMAGE_SLOTS
            or stage["local_visual_k"] != list(LOCAL_VISUAL_K)
            or not items or len(items) != len({row["id"] for row in items})
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]
            or sha(manifest_path) != proof["manifest_sha256"] or sha(manifest_path) != stage["manifest_sha256"]
            or sha(proof_path) != stage["processor_report_sha256"]
            or stage["preparation_freeze_sha256"] != proof["source_prepare_freeze_sha256"]
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["gate_fixtures"] != factorial.gate_fixtures(items)
            or proof["cpu_packs"] != len(items) * len(ARMS)
            or stage["expected_counts"] != {"qa": proof["cpu_packs"], "gate": 2 * len(stage["gate_fixtures"])}
            or any(receipt["image_slots"] != IMAGE_SLOTS for row in proof["rows"] for receipt in row["arms"].values())):
        raise ValueError("The frozen simultaneous two-field run drifted from its stock three-image packets")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, geometry):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    if run.exists():
        raise FileExistsError(f"Use a new independent run directory: {run}")
    base, preflight, common, competition, prep_pin, geo_pin = receive(prep, geometry)
    torch.set_num_threads(4)
    processor = worker.qwen3.load_processor()
    config = AutoConfig.from_pretrained(worker.qwen3.MODEL, local_files_only=True)
    cfg = processor, config, Qwen3VLModel, torch
    by_parent = defaultdict(list)
    for item in base["items"]:
        by_parent[item["parent"]].append(item)
    if len(by_parent) != preflight["parents"] or any(len(rows) != 2 for rows in by_parent.values()):
        raise ValueError("Both original questions must be present for every chart")
    items, rows, shared_vis = [], [], {}
    for item, original_proof in zip(base["items"], preflight["rows"], strict=True):
        arms, receipts, visual = cpu_pack_item(item, original_proof, cfg)
        uid, parent = item["id"], item["parent"]
        earlier = shared_vis.setdefault(parent, visual)
        if earlier != visual:
            raise ValueError("Original question swap does not preserve all three packed physical views")
        other, = (row for row in by_parent[parent] if row["id"] != uid)
        if (item["other_printed"] != other["printed_number"] or item["other_answers"] != other["answers"]
                or {arm: values["views"] for arm, values in arms.items()} != other["arms"]
                or item["question"] == other["question"] or item["printed_number"] == other["printed_number"]):
            raise ValueError("Fields, rival reference values or shared chart views are not independently registered")
        items.append({**item, "original_id": uid, "other_printed": [
                          {"id": other["id"], "printed": item["other_printed"], "aliases": item["other_answers"]}],
                      "asked_label": None, "view_id": parent, "case_type": "simultaneous_two_roi",
                      "own_local_scope": True, "layout": original_proof["view_geometry"], "arms": arms,
                      "qwen25_geometry_also_available": parent in common, "competition_metadata": competition[parent]})
        rows.append({"id": uid, "arms": receipts, "native_three_image_bf16_sha256": visual,
                     "source_doses": original_proof["doses"]})
    if torch.cuda.is_initialized():
        raise ValueError("Native Qwen3 CPU entrance initialized CUDA")
    run.mkdir(exist_ok=False)
    manifest_path, proof_path, stage_path = (run / key for key in ("manifest.json", "processor.json", "stage.json"))
    save(manifest_path, {"items": items, "study_kind": STUDY, "arms": ARMS, "training": False,
                         "source_exposure": base["source_exposure"], "source_prepare_freeze_sha256": prep_pin,
                         "source_geometry_freeze_sha256": geo_pin, "no_qa_outcomes_used_for_admission": True})
    save(proof_path, {"rows": rows, "runtime": worker.qwen3.versions(processor), "cpu_packs": len(items) * len(ARMS),
                      "image_slots": IMAGE_SLOTS, "local_visual_k": LOCAL_VISUAL_K, "gpu_requests": 0,
                      "model_weights_loaded": False, "manifest_sha256": sha(manifest_path),
                      "source_prepare_freeze_sha256": prep_pin, "same_pack_before_and_after_prompt_swap": True,
                      "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    reference = verify_freeze(REFERENCE)
    fixtures = factorial.gate_fixtures(items)
    save(stage_path, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": fixtures,
                      "manifest_sha256": sha(manifest_path), "processor_report_sha256": sha(proof_path),
                      "preparation_freeze_sha256": prep_pin, "checkpoint_reference_freeze_sha256": reference,
                      "image_slots": IMAGE_SLOTS, "local_visual_k": LOCAL_VISUAL_K, "max_new_tokens": worker.qwen3.CAP,
                      "post_load_seconds": SECONDS, "expected_counts": {"gate": 2 * len(fixtures),
                                                                         "qa": len(items) * len(ARMS)}})
    snapshot = run / "snapshot/Qwen_vl"
    metric, navigation = (snapshot.parent / name for name in ("metric", "navigation"))
    metric.mkdir(parents=True)
    navigation.mkdir()
    files = {manifest_path, proof_path, stage_path, prep / "freeze.json", geometry / "freeze.json", REFERENCE / "freeze.json"}
    docs = SOURCE_ROOT.parent / "docs"
    files.update(Path(copy2(docs / name, navigation / name)) for name in (PROTOCOL, "RESEARCH_CURRENT.md"))
    files.update(Path(copy2(path, metric / path.name)) for path in (REFERENCE / "snapshot/metric").iterdir() if path.is_file())
    source = SOURCE_ROOT / "scripts/rres_roi_readout/infovqa_field_two_roi_run.py"
    for path in sorted(local_sources([source])):
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(worker.qwen3.MODEL) or "/site-packages/" in row["path"]}
    for directory in (prep, geometry):
        pins.update({row["path"]: row for row in read(directory / "freeze.json")["files"]})
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Frozen native 8+8 Qwen3 factorial {digest}: {len(items)} questions, 0 GPU requests", flush=True)


def report(run):
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False)
    rows = []
    by_parent = defaultdict(list)
    visual = ("image_grid_thw", "image_slots", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256",
              "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
    for item in items:
        by_parent[item["parent"]].append(item["id"])
        result = factorial.score_item(item, qa[item["id"]])
        rows.append({**result, "qwen25_geometry_also_available": item["qwen25_geometry_also_available"],
                     "competition_metadata": item["competition_metadata"]})
    for uids in by_parent.values():
        first, second = (qa[uid] for uid in uids)
        if any(first[arm][key] != second[arm][key] for arm in ARMS for key in visual):
            raise ValueError("The two original questions did not see identical content in all three native image slots")
    groups = {"all": rows,
              "qwen25_geometry_matched": [row for row in rows if row["qwen25_geometry_also_available"]],
              "same_question_template_metadata": [row for row in rows
                                                  if row["competition_metadata"]["same_original_question_template"]]}
    primary = [row["id"] for row in rows if row["classes"][LOW] == "other_field" and row["classes"][LABEL] == "correct"]
    save(run / "analysis/report.json", {"study_kind": STUDY, "training": False, "scope": read(run / "manifest.json")["source_exposure"],
                                       "image_slots": IMAGE_SLOTS, "local_visual_k": LOCAL_VISUAL_K, "audit": proof,
                                       "same_image_all_four_streams_across_both_questions": True,
                                       "chart_groups": dict(by_parent), "label_otherfield_to_correct_ids": primary,
                                       "cohorts": {key: factorial.summary(value) for key, value in groups.items()}, "rows": rows})
    print(f"Qwen3 simultaneous 8+8: {len(rows)} QA scopes, {len(primary)} alternate-field to correct via label only", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--prep-dir", type=Path, default=PREP)
    cli.add_argument("--geometry-dir", type=Path, default=GEOMETRY)
    mode = cli.add_mutually_exclusive_group(required=True)
    for label in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        mode.add_argument(f"--{label}", action="store_true")
    args = cli.parse_args()
    target = args.run_dir.resolve()
    if args.freeze_only:
        freeze(target, args.prep_dir.resolve(strict=True), args.geometry_dir.resolve(strict=True))
    elif args.start_frozen:
        digest, _, _, _, _ = panel(target)
        execute_bound(target, digest, command(target, "worker"), command(target, "report"),
                      "Qwen3 simultaneous 8+8 fields", post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        worker.cpu_entrance(target, panel_loader=panel)
    elif args.worker:
        worker.execute(target, panel_loader=panel)
    else:
        report(target)
