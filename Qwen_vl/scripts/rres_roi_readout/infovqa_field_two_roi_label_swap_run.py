"""Run the frozen reciprocal literal-label swap and exact-dose sham through stock Qwen3."""

from argparse import ArgumentParser
from collections import defaultdict
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess

import numpy as np

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import infovqa_field_two_roi_run as three
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import normalize


RUN = three.ROOT / "infovqa_field_two_roi_label_swap_qwen3_20261203"
PREP = three.ROOT / "cpu_infovqa_field_two_roi_label_swap_20261203"
NATURAL = three.RUN
NATIVE, SWAP, SHAM = ARMS = ("context_sourcecrop", "reciprocal_label_swap", "matched_label_residual_shuffle")
STUDY = "infovqa_qwen3_natural_label_swap_at_fixed_numeric_inputs"
MODULE = "scripts.rres_roi_readout.infovqa_field_two_roi_label_swap_run"
SECONDS = 180
PROSPECTIVE_PROTOCOL = "rres_roi_infovqa_field_independent_20261203.md"


def fixtures(items):
    parents = list(dict.fromkeys(item["parent"] for item in items))[:2]
    return [[next(item["id"] for item in items if item["parent"] == parent), arm]
            for parent, arm in zip(parents, (NATIVE, SWAP))]


def pack(original, prior, source_receipts, cfg):
    processor, config, cls, torch = cfg
    arms, receipts, pixels, rgb = {}, {}, {}, {}
    for arm in ARMS:
        views = original["arms"][arm]
        images = [read_rgb(view) for view in views]
        batch, proof = worker.stock_pack_images(images, original["prompt"], processor, config, cls, torch,
                                                local_visual_k=three.LOCAL_VISUAL_K)
        nrows = [prod(grid) for grid in proof["image_grid_thw"]]
        bf16 = batch.pixel_values.bfloat16()
        interpretable = {key: proof[key] for key in ("image_grid_thw", "input_ids_sha256", "rgb_sha256",
                                                     "attention_mask_sha256", "image_slots")}
        interpretable.update(mrope_sha256=proof["cpu_mrope_position_ids_sha256"],
                             mrope_deltas_sha256=proof["cpu_mrope_deltas_sha256"],
                             visual_slots_sha256=proof["visual_token_positions_sha256"],
                             image_bf16_sha256=[tensor_sha(chunk, torch) for chunk in bf16.split(nrows)],
                             context_visual_k=nrows[0] // 4, local_visual_k=list(three.LOCAL_VISUAL_K),
                             total_visual_k=proof["actual_visual_k"])
        if interpretable != prior[arm] or proof["actual_visual_k"] != original["actual_visual_k"]:
            raise ValueError(f"Previous native three-image CPU receipt differs at {original['id']}/{arm}")
        if not all(view["grid"] == grid and view["wh"] == wh
                   for view, grid, wh in zip(views, proof["image_grid_thw"], proof["image_wh"], strict=True)):
            raise ValueError("An arm does not realize its frozen native dimensions")
        receipts[arm], pixels[arm], rgb[arm] = proof, bf16, [np.asarray(image, dtype=np.int16) for image in images]
        arms[arm] = {"views": views, "grid_thw": proof["image_grid_thw"], "actual_visual_k": proof["actual_visual_k"]}
    if (receipts[NATIVE] != source_receipts["arms"][NATIVE]
            or any(any(row[key] != receipts[NATIVE][key] for key in three.packing.PACKED_FIELDS)
                   for row in receipts.values())):
        raise ValueError("Unedited exact replay, context, or native language layout changed")
    return arms, receipts, pixels, rgb


def verify_only_labels(prior, pixels, rasters, optical, torch):
    context_n = 4 * prior[NATIVE]["context_visual_k"]
    checked = []
    for slot, (view, label) in enumerate(zip(optical["view_geometry"], optical["optical"], strict=True)):
        base = context_n + 32 * slot
        numeric, labelrows = (view["patch_rows"][role] for role in ("value", "label"))
        if not numeric or not labelrows or set(numeric) & set(labelrows) or not set(numeric + labelrows) <= set(range(32)):
            raise ValueError("The pre-registered label and both numeral groups intersect")
        delta, sham = (rasters[arm][slot + 1] - rasters[NATIVE][slot + 1] for arm in (SWAP, SHAM))
        x0, y0, x1, y1 = label["receiver_xyxy"]
        area = np.zeros(delta.shape[:2], dtype=bool)
        area[y0:y1, x0:x1] = True
        if np.any(delta[~area]) or np.any(sham[~area]) or not np.any(delta):
            raise ValueError("The label changed pixels beyond its tight frozen rectangle")
        for top in range(0, delta.shape[0], 16):
            for left in range(0, delta.shape[1], 16):
                crop = np.s_[top:top + 16, left:left + 16, :]
                if not np.array_equal(vector_multiset(delta[crop].reshape(-1, 3)),
                                      vector_multiset(sham[crop].reshape(-1, 3))):
                    raise ValueError("Per-native-patch signed residual histogram differs between swap and sham")
        unchanged = [base + i for i in range(32) if i not in labelrows]
        number_rows = [base + i for i in numeric]
        if any(not torch.equal(pixels[arm][unchanged], pixels[NATIVE][unchanged]) or
               torch.equal(pixels[arm][base:base + 32], pixels[NATIVE][base:base + 32]) for arm in (SWAP, SHAM)):
            raise ValueError("A label intervention changed a protected native BF16 group")
        dose = int(np.square(delta, dtype=np.int64).sum())
        if dose != optical["shuffle_evidence"][slot]["rgb_sse"]:
            raise ValueError("Matched residual dose no longer agrees with the independent control freeze")
        checked.append({"numeric_bf16_sha256": {arm: tensor_sha(pixels[arm][number_rows], torch) for arm in ARMS},
                        "non_label_local_bf16_sha256": {arm: tensor_sha(pixels[arm][unchanged], torch) for arm in ARMS},
                        "label_receiving_rectangle": label["receiver_xyxy"], "changed_rgb_sse": dose,
                        "exact_signed_rgb_residual_multiset_per_native_patch": True})
    return checked


def panel(run):
    digest = verify_freeze(run)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (manifest_path, proof_path, stage_path))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or proof["gpu_requests"] or tuple(manifest["arms"]) != ARMS or tuple(stage["arms"]) != ARMS
            or stage["image_slots"] != three.IMAGE_SLOTS or stage["local_visual_k"] != list(three.LOCAL_VISUAL_K)
            or stage["manifest_sha256"] != sha(manifest_path) or proof["manifest_sha256"] != sha(manifest_path)
            or stage["processor_report_sha256"] != sha(proof_path)
            or stage["expected_counts"] != {"gate": 2 * len(fixtures(items)), "qa": len(items) * len(ARMS)}
            or proof["cpu_packs"] != stage["expected_counts"]["qa"] or stage["gate_fixtures"] != fixtures(items)
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen three-image label swap roster or CPU proof changed")
    return digest, stage, items, proof, ()


def command(run, mode):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def freeze(run, prep, natural, *, prospective=False):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    prep_pin = verify_freeze(prep)
    natural_pin, _, _, natural_packs, _ = three.panel(natural)
    natural_results = (natural / "requests.jsonl", natural / "status.json")
    if prospective and any(path.exists() for path in natural_results):
        raise ValueError("Prospective admission must be frozen before any natural-arm GPU requests")
    if not prospective and not all(path.exists() for path in natural_results):
        raise ValueError("An exposed-frame run needs both original natural GPU ledger and terminal status")
    data, preflight, geometry_report = (read(prep / file) for file in ("manifest.json", "processor.json", "report.json"))
    physical = {row["parent"]: row for row in geometry_report["parents"] if not row["reasons"]}
    eligible = {uid: row for uid, row in physical.items() if row["matched_shuffle"]}
    if (data["training"] or data["model_requests"] or geometry_report["model_outcomes_read"] or preflight["gpu_requests"]
            or data["optional_arm"] != SHAM or tuple(data["arms"]) != (NATIVE, SWAP)
            or not eligible or data.get("model", "qwen3") != "qwen3"
            or data["source_freeze_sha256"] != natural_packs["source_prepare_freeze_sha256"]
            or len(data["items"]) != 2 * len(physical)):
        raise ValueError("The blind, physically eligible chart census or exact-dose control changed")
    native_prep = Path(data.get("source_prepare_directory", str(three.PREP))).resolve(strict=True)
    if verify_freeze(native_prep) != data["source_freeze_sha256"]:
        raise ValueError("The native unedited CPU roster differs from the swap preparation")
    source_views = {row["id"]: row for row in read(native_prep / "processor.json")["rows"]}
    native = {row["id"]: row for row in natural_packs["rows"]}
    earlier = {row["id"]: row["receipts"] for row in preflight["rows"]}
    processor = worker.qwen3.load_processor()
    config = AutoConfig.from_pretrained(worker.qwen3.MODEL, local_files_only=True)
    torch.set_num_threads(4)
    items, rows = [], []
    for item in data["items"]:
        if item["parent"] not in eligible:
            continue
        arms, receipts, pixels, rasters = pack(item, earlier[item["id"]], native[item["id"]],
                                               (processor, config, Qwen3VLModel, torch))
        proof = {**eligible[item["parent"]], "view_geometry": source_views[item["id"]]["view_geometry"]}
        hashes = verify_only_labels(earlier[item["id"]], pixels, rasters, proof, torch)
        items.append({**item, "arms": arms})
        rows.append({"id": item["id"], "arms": receipts, "numeric_and_non_label_bf16": hashes})
    if torch.cuda.is_initialized():
        raise ValueError("CPU stock replay initialized CUDA")
    run.mkdir(exist_ok=False)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    exposure = ("new TRAIN charts staged after the intake's project exposure audit; no natural-arm model outcomes existed at freeze"
                if prospective else "same TRAIN charts already evaluated in natural 8+8 arms; outcome-blind reciprocal swaps")
    save(manifest_path, {"items": items, "arms": ARMS, "study_kind": STUDY, "training": False,
                         "source_exposure": exposure, "outcomes_used_for_admission": False,
                         "swap_eligible_parents": list(physical), "eligible_without_exact_sham": [
                             uid for uid in physical if uid not in eligible]})
    save(proof_path, {"rows": rows, "runtime": worker.qwen3.versions(processor), "cpu_packs": len(items) * len(ARMS),
                      "gpu_requests": 0, "manifest_sha256": sha(manifest_path),
                      "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    gates = fixtures(items)
    save(stage_path, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": gates,
                      "manifest_sha256": sha(manifest_path), "processor_report_sha256": sha(proof_path),
                      "preparation_freeze_sha256": prep_pin, "natural_run_freeze_sha256": natural_pin,
                      "natural_run": str(natural), "prospective": prospective,
                      "image_slots": three.IMAGE_SLOTS, "local_visual_k": three.LOCAL_VISUAL_K,
                      "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS,
                      "expected_counts": {"gate": 2 * len(gates), "qa": len(items) * len(ARMS)}})
    snapshot = run / "snapshot/Qwen_vl"
    metric, navigation = (snapshot.parent / name for name in ("metric", "navigation"))
    metric.mkdir(parents=True)
    navigation.mkdir()
    files = {manifest_path, proof_path, stage_path, prep / "freeze.json", natural / "freeze.json"}
    if not prospective:
        files.update(natural_results)
    docs = SOURCE_ROOT.parent / "docs"
    files.add(Path(copy2(docs / "RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md")))
    if prospective:
        files.add(Path(copy2(docs / PROSPECTIVE_PROTOCOL, navigation / PROSPECTIVE_PROTOCOL)))
    files.update(Path(copy2(path, metric / path.name)) for path in (natural / "snapshot/metric").iterdir() if path.is_file())
    entry = SOURCE_ROOT / "scripts/rres_roi_readout/infovqa_field_two_roi_label_swap_run.py"
    for source in sorted(local_sources([entry])):
        target = snapshot / source.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))
    pins = {row["path"]: row for row in read(natural / "freeze.json")["files"]}
    pins.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Frozen Qwen3 label identity swap {digest}: {len(items)} questions, 0 GPU requests", flush=True)


def match(answer, choices, question):
    canonical = normalize(answer).rstrip(".").strip()
    if canonical in {normalize(value).rstrip(".").strip() for value in choices}:
        return True
    value = factorial.numeric(answer, question)
    return value is not None and value in {factorial.numeric(alias, question) for alias in choices}


def report(run, report_dir=None):
    items, qa, _, _, audit_proof = audit.audit(run, panel_loader=panel, require_untruncated=False,
                                               layout_reference_arm=NATIVE)
    _, stage, _, packed, _ = panel(run)
    old = None if stage.get("prospective", False) else load_rows(Path(stage["natural_run"]) / "requests.jsonl")
    bf16 = {row["id"]: row["numeric_and_non_label_bf16"] for row in packed["rows"]}
    pairs = defaultdict(list)
    checks = ("rgb_sha256", "packed_pixels_sha256", "image_grid_thw", "actual_visual_k",
              "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
    for item in items:
        uid, parent = item["id"], item["parent"]
        family = qa[uid]
        replay = None if old is None else worker.qwen3.equal_fields(
            family[NATIVE], old["qa", uid, NATIVE, None], worker.REPLAY)
        if replay is not None and not all(replay.values()):
            raise ValueError(f"Original unswapped 8+8 anchor failed exact replay at {uid}")
        answers = {arm: row["answer"] for arm, row in family.items()}
        cls = {arm: ("original" if match(answer, item["answers"], item["question"])
                     else "reciprocal" if match(answer, item["expected_swapped_answer_aliases"], item["question"])
                     else "other") for arm, answer in answers.items()}
        pairs[parent].append({"id": uid, "question": item["question"], "original_label": item["original_label"],
                              "own_printed_value": item["printed_number"], "own_aliases": item["answers"],
                              "reciprocal_printed_value": item["expected_swapped_answer"],
                              "reciprocal_aliases": item["expected_swapped_answer_aliases"],
                              "responses": answers, "role_matches": cls, "native_replay": replay,
                              "exact_physical_groups": bf16[uid]})
    results = []
    for parent, rows in pairs.items():
        first, second = (qa[row["id"]] for row in rows)
        if any(first[arm][key] != second[arm][key] for arm in ARMS for key in checks):
            raise ValueError("Original two questions did not share all three rasters and four visual output streams")
        baseline = all(row["role_matches"][NATIVE] == "original" for row in rows)
        swap = all(row["role_matches"][SWAP] == "reciprocal" for row in rows)
        sham = all(row["role_matches"][SHAM] == "reciprocal" for row in rows)
        results.append({"parent": parent, "questions": rows, "both_sources_own": baseline,
                        "both_swaps_reciprocal": swap, "both_shams_reciprocal": sham,
                        "both_sources_own_and_swap_reciprocal_control_not": baseline and swap and not sham})
    manifest = read(run / "manifest.json")
    factorial.save_cpu_report((report_dir or run / "analysis") / "report.json",
                              {"study_kind": STUDY, "training": False, "audit": audit_proof,
                               "scope": manifest["source_exposure"], "parents": results,
                               "summary": {"complete_control_parents": len(results),
                                           "baseline_correct_pair_count": sum(row["both_sources_own"] for row in results),
                                           "reciprocal_pair_count": sum(row["both_swaps_reciprocal"] for row in results),
                                           "sham_reciprocal_pair_count": sum(row["both_shams_reciprocal"] for row in results),
                                           "strict_pair_count": sum(row["both_sources_own_and_swap_reciprocal_control_not"]
                                                                    for row in results),
                                           "optical_eligible_without_control": manifest.get("eligible_without_exact_sham", [])}},
                              run, Path(__file__).resolve(), additional_code=(Path(audit.__file__).resolve(),))
    print("Qwen3 reciprocal label swap complete", {row["parent"]: [
        q["responses"] for q in row["questions"]] for row in results}, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--prep-dir", type=Path, default=PREP)
    cli.add_argument("--natural-run", type=Path, default=NATURAL)
    cli.add_argument("--report-dir", type=Path)
    cli.add_argument("--prospective", action="store_true", help="Freeze before any natural-arm GPU requests")
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    target = args.run_dir.resolve()
    if args.freeze_only:
        freeze(target, args.prep_dir.resolve(strict=True), args.natural_run.resolve(strict=True),
               prospective=args.prospective)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(target)
        execute_bound(target, digest, command(target, "worker"), command(target, "report"),
                      "Qwen3 reciprocal literal labels", post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        worker.cpu_entrance(target, panel_loader=panel)
    elif args.worker:
        worker.execute(target, panel_loader=panel)
    else:
        report(target, args.report_dir.resolve() if args.report_dir else None)
