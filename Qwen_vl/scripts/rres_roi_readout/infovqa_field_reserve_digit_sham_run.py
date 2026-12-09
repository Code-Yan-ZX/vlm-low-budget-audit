"""Freeze and audit selected-digit recovery versus exact shams on the untouched reserve."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import SOURCE as SOURCE_ROOT, local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham as preparation
from scripts.rres_roi_readout import infovqa_field_two_roi_run as three
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = three.ROOT / "infovqa_field_natural_holdout_reserve_digit_sham_qwen3_20261203"
STUDY = "infovqa_qwen3_single_digit_matched_sham_with_balanced_order"
MODULE = "scripts.rres_roi_readout.infovqa_field_reserve_digit_sham_run"
ARMS = tuple(preparation.ARMS)
ORDERS = tuple(preparation.ORDERS)
REAL_LOW, SHAM_LOW, REAL_LABEL, SHAM_LABEL = ARMS
SECONDS = three.SECONDS
SCOPE = "Two untouched reserve parent charts selected through outcome-blind physical and optical checks. Feasibility only."


def unpack(item, case, label_rows, value_rows, cfg):
    torch = cfg[-1]
    parameters = case["cpu_receipts"][item["id"]]
    exact_proofs = parameters["packets"]
    views, receipts, pixels, slot_hashes = {}, {}, {}, {}
    for arm in ARMS:
        images = [read_rgb(view) for view in case["arms"][arm]]
        packet, witness = worker.stock_pack_images(
            images, item["prompt"], *cfg, local_visual_k=three.LOCAL_VISUAL_K,
        )
        nrows = [prod(grid) for grid in witness["image_grid_thw"]]
        bf16 = packet.pixel_values.bfloat16()
        interpreted = {key: witness[key] for key in ("image_grid_thw", "input_ids_sha256", "attention_mask_sha256",
                                                      "rgb_sha256", "image_slots")}
        interpreted.update(mrope_sha256=witness["cpu_mrope_position_ids_sha256"],
                           mrope_deltas_sha256=witness["cpu_mrope_deltas_sha256"],
                           visual_slots_sha256=witness["visual_token_positions_sha256"],
                           image_bf16_sha256=[tensor_sha(chunk, torch) for chunk in bf16.split(nrows)],
                           total_visual_k=witness["actual_visual_k"], context_visual_k=nrows[0] // 4,
                           local_visual_k=[count // 4 for count in nrows[1:]])
        if (interpreted != exact_proofs[arm] or witness["actual_visual_k"] != item["actual_visual_k"]
                or interpreted["image_bf16_sha256"] != parameters["image_bf16_sha256_by_arm"][arm]
                or any((view["wh"], view["grid"]) != (size, grid) for view, size, grid in zip(
                    case["arms"][arm], witness["image_wh"], witness["image_grid_thw"], strict=True))):
            raise ValueError(f"Stock GPU entrance contract differs from CPU control at {item['id']}/{arm}")
        views[arm] = {"views": case["arms"][arm], "grid_thw": witness["image_grid_thw"],
                      "actual_visual_k": witness["actual_visual_k"]}
        receipts[arm], pixels[arm] = witness, bf16
        slot_hashes[arm] = interpreted["image_bf16_sha256"]
    for permitted, pairs in ((value_rows, ((REAL_LOW, SHAM_LOW), (REAL_LABEL, SHAM_LABEL))),
                             (label_rows, ((REAL_LOW, REAL_LABEL), (SHAM_LOW, SHAM_LABEL)))):
        outside = [index for index in range(len(pixels[REAL_LOW])) if index not in permitted]
        if not permitted or any(not torch.equal(pixels[first][outside], pixels[second][outside])
                                or torch.equal(pixels[first], pixels[second]) for first, second in pairs):
            raise ValueError(f"An input factor changed BF16 rows outside its registered closure at {item['id']}")
    return views, receipts, slot_hashes


def inputs(prep, source, cfg):
    prep_pin, source_pin = verify_freeze(prep), verify_freeze(source)
    p, data, prior = read(prep / "report.json"), read(source / "manifest.json"), read(source / "processor.json")
    if (p["source_freeze_sha256"] != source_pin or p["model_weights_loaded"] or p["model_outcomes_consulted"]
            or p["gpu_requests"] or p["training"] or data["training"] or data["model_requests"]
            or p["charts"] != p["charts_fully_dose_admissible"] or p["charts"] != 2
            or p["numeric_slots"] != p["numeric_slots_passing_dose"] or p["numeric_slots"] != 4
            or len(p["rows"]) != 4 or len(data["items"]) != 4):
        raise ValueError("The outcome-blind, fully dose-admissible two-chart reserve changed")
    by_id = {item["id"]: item for item in data["items"]}
    geometry = {item["id"]: item["view_geometry"] for item in prior["rows"]}
    items, receipts = [], []
    for intervention in p["rows"]:
        own, rival = (intervention[f"selected_digit_{key}_question_id"] for key in ("own", "rival"))
        active = intervention["physical_receipt"]
        if not (active["dose_admissible"] and active["outside_guard_rgb_identical"]
                and active["disjoint_label_composition_exact"]
                and active["moved_energy_fraction"] >= p["native_16px_sham_move_gate"]):
            raise ValueError("A selected digit lost its registered matched-sham proof")
        order_hashes = {}
        for order in ORDERS:
            case = intervention["orders"][order]
            by_slot = case["chart_fields_by_visual_order"]
            layout = geometry[own]
            if by_slot != [layout[i]["original_id"] for i in preparation.ORDERS[order]] or set(by_slot) != {own, rival}:
                raise ValueError("The two physical local positions do not have the registered field IDs")
            ori = {view["original_id"]: view for view in layout}
            ordered = [ori[uid] for uid in by_slot]
            offset = (intervention["actual_visual_k"] - 16) * 4
            label_rows = {offset + 32 * j + row for j, view in enumerate(ordered) for row in view["patch_rows"]["label"]}
            value_rows = {offset + 32 * by_slot.index(own) + row for row in ori[own]["patch_rows"]["value"]}
            if label_rows & value_rows:
                raise ValueError("Registered numeric and label closures intersect")
            shared = None
            for qid, role in ((own, "own"), (rival, "rival")):
                src = by_id[qid]
                competitor = by_id[rival if qid == own else own]
                if (src["parent"] != intervention["parent"] or competitor["parent"] != src["parent"]
                        or src["other_printed"] != competitor["printed_number"]):
                    raise ValueError("Competitor differs from the original independently registered field")
                arm_views, packs, hashes = unpack(src, case, label_rows, value_rows, cfg)
                if shared is not None and shared != hashes:
                    raise ValueError("The original prompts receive different image tensors")
                shared = hashes
                uid = f"{qid}/{own}/{order}"
                registered = {**src, "id": uid, "original_id": qid, "selected_digit_question_id": own,
                              "digit_role": role, "image_order": order, "digit_image_ordinal": by_slot.index(own) + 2,
                              "chart_fields_by_visual_order": by_slot, "arms": arm_views}
                if (classify(registered, src["printed_number"]) != "correct"
                        or classify(registered, competitor["printed_number"]) != "other_field"):
                    raise ValueError("The scorer does not distinguish the two printed numeric endpoints")
                items.append(registered)
                receipts.append({"id": uid, "arms": packs, "image_bf16_sha256": hashes})
            order_hashes[order] = shared
        for arm in ARMS:
            before = order_hashes[ORDERS[0]][arm]
            if order_hashes[ORDERS[1]][arm] != [before[0], before[2], before[1]]:
                raise ValueError("Reversal changed content within the three registered BF16 image chunks")
    return items, receipts, prep_pin, source_pin


def fixtures(items):
    return [[items[0]["id"], REAL_LOW], [items[-1]["id"], SHAM_LABEL]]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or len(items) != 16 or len({item["id"] for item in items}) != 16
            or set(Counter(item["parent"] for item in items).values()) != {8}
            or tuple(manifest["arms"]) != ARMS or tuple(stage["arms"]) != ARMS
            or stage["image_slots"] != 3 or stage["local_visual_k"] != [8, 8]
            or proof["gpu_requests"] or proof["model_weights_loaded"] or proof["cpu_packs"] != 64
            or stage["expected_counts"] != {"qa": 64, "gate": 4} or stage["gate_fixtures"] != fixtures(items)
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp)
            or stage["preparation_freeze_sha256"] != manifest["preparation_freeze_sha256"]
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen digit-control roster or processor proof changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, source):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    if run.exists():
        raise FileExistsError(f"Use an independent run directory: {run}")
    torch.set_num_threads(4)
    processor = worker.qwen3.load_processor()
    config = AutoConfig.from_pretrained(worker.qwen3.MODEL, local_files_only=True)
    items, rows, prep_pin, source_pin = inputs(prep, source, (processor, config, Qwen3VLModel, torch))
    if torch.cuda.is_initialized():
        raise ValueError("The stock reserve CPU replay initialized CUDA")
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "scope": SCOPE, "training": False, "arms": ARMS, "image_orders": ORDERS,
              "items": items, "model_outcomes_used_for_admission": False,
              "preparation_freeze_sha256": prep_pin, "source_freeze_sha256": source_pin,
              "primary": "On the rival question, count rival answers in true digit recovery minus exact digit sham "
                         "with low labels, and then subtract the corresponding contrast with restored labels. "
                         "Weight both orders equally. Own-slot correct-answer change is a separate control."})
    save(pp, {"rows": rows, "runtime": worker.qwen3.versions(processor), "cpu_packs": len(items) * len(ARMS),
              "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(mp),
              "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": fixtures(items),
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": prep_pin,
              "image_slots": 3, "local_visual_k": [8, 8], "max_new_tokens": worker.qwen3.CAP,
              "post_load_seconds": SECONDS, "expected_counts": {"qa": len(items) * len(ARMS), "gate": 4}})
    snapshot = run / "snapshot/Qwen_vl"
    metric, navigation = (snapshot.parent / name for name in ("metric", "navigation"))
    metric.mkdir(parents=True)
    navigation.mkdir()
    files = {mp, pp, sp, prep / "freeze.json", source / "freeze.json", three.REFERENCE / "freeze.json"}
    for name in ("RESEARCH_CURRENT.md", "rres_budget_boundary_direction_20261202.md"):
        files.add(Path(copy2(SOURCE_ROOT.parent / "docs" / name, navigation / name)))
    files.update(Path(copy2(path, metric / path.name)) for path in (three.REFERENCE / "snapshot/metric").iterdir()
                 if path.is_file())
    for source_path in sorted(local_sources([Path(__file__).resolve()])):
        target = snapshot / source_path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source_path, target)))
    pins = {row["path"]: row for row in read(three.REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(worker.qwen3.MODEL) or "/site-packages/" in row["path"]}
    for directory in (prep, source):
        pins.update({row["path"]: row for row in read(directory / "freeze.json")["files"]})
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen reserve matched digit control {digest}: {len(items)} comparisons, zero GPU requests", flush=True)


def classify(item, reply):
    def recognized(text):
        return factorial.numeric(text, item["question"])

    target = {recognized(text) for text in item["answers"]} - {None}
    printed, other = recognized(item["printed_number"]), recognized(item["other_printed"])
    if printed not in target or other is None or other in target:
        raise ValueError(f"The official references do not distinguish the two numeric fields for {item['id']}")
    observed = recognized(reply)
    return "correct" if observed in target else "other_field" if observed == other else "other"


def contrast(classes, role):
    preferred = "other_field" if role == "rival" else "correct"
    low = int(classes[REAL_LOW] == preferred) - int(classes[SHAM_LOW] == preferred)
    clear = int(classes[REAL_LABEL] == preferred) - int(classes[SHAM_LABEL] == preferred)
    return {"low_labels_true_minus_sham": low, "restored_labels_true_minus_sham": clear,
            "low_minus_restored_interaction": low - clear}


def summarize(rows):
    result = {}
    for role in ("rival", "own"):
        scored = [row for row in rows if row["digit_role"] == role]
        counts = Counter()
        for row in scored:
            counts.update(row["true_minus_sham"])
        result[role] = {"question_conditions": len(scored), "contrasts_net_counts": dict(counts),
                        "class_totals_by_arm": {arm: Counter(row["classes"][arm] for row in scored) for arm in ARMS}}
    return result


def report(run):
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=REAL_LOW)
    comparison, rows = defaultdict(list), []
    for item in items:
        uid = item["id"]
        comparison[item["parent"], item["selected_digit_question_id"], item["image_order"]].append(uid)
        answers = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        classes = {arm: classify(item, answer) for arm, answer in answers.items()}
        fields = ("id", "original_id", "parent", "selected_digit_question_id", "digit_role", "image_order",
                  "digit_image_ordinal", "printed_number", "other_printed")
        rows.append({**{key: item[key] for key in fields}, "answers": answers, "classes": classes,
                     "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS},
                     "true_minus_sham": contrast(classes, item["digit_role"])})
    same = ("image_grid_thw", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256",
            "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
    for a, b in comparison.values():
        if any(qa[a][arm][key] != qa[b][arm][key] for key in same for arm in ARMS):
            raise ValueError("Paired questions did not actually consume the same four visual streams")
    save(run / "analysis/report.json", {
        "study_kind": STUDY, "scope": SCOPE, "audit": proof, "primary": read(run / "manifest.json")["primary"],
        "orders_pooled_equal": summarize(rows),
        "orders": {name: summarize([row for row in rows if row["image_order"] == name]) for name in ORDERS},
        "parents": {parent: summarize([row for row in rows if row["parent"] == parent])
                    for parent in sorted({row["parent"] for row in rows})}, "rows": rows,
    })
    print(f"Audited matched numeral sham with {len(rows)} paired QA conditions", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--prep-dir", type=Path, default=preparation.OUTPUT)
    cli.add_argument("--source-dir", type=Path, default=preparation.SOURCE)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.prep_dir.resolve(strict=True), args.source_dir.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 matched numeral sham", post_load_seconds=SECONDS)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
