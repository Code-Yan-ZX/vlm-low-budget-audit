"""Freeze and run a single-numeral intervention with semantic context held fixed."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
import subprocess

import numpy as np
from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as old
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as shuffle
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as train
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask


STUDY = "qwen3_single_digit_matched_sham_fixed_whole_page"
MODULE = "scripts.rres_roi_readout.selective_digit_context_run"
ARMS = ("anchor_low", "digit_real", "digit_sham")
ORDERS = {"as_registered": (0, 1), "reversed": (1, 0)}
PATCH = 16


def box(layout, key):
    rect = layout[key]
    return rect["value"] if isinstance(rect, dict) else rect


def canvas(raw, context, fit, offset, layout, reader, printed, renderer):
    physical = layout["source_box"]
    low_box = [coordinate * fit[i % 2] / raw.size[i % 2] + offset[i % 2]
               for i, coordinate in enumerate(physical)]
    dimensions, resized = layout["canvas_wh"], layout["fitted_wh"]
    low, origin = renderer.canvas(context, dimensions, resized, box=low_box)
    full, high_origin = renderer.canvas(raw, dimensions, resized, box=physical)
    if list(origin) != list(layout["origin_xy"]) or origin != high_origin:
        raise ValueError("Numeric source and low-quality canvas are not physically registered")
    guard = box(layout, "guard_xyxy")
    target_key = "projected_boxes" if "projected_boxes" in layout else "projected_box"
    tight = ocr.tight_box(box(layout, target_key), layout["content_xyxy"])
    base = np.asarray(low)
    support = rect_mask(base.shape[:2], guard)
    real = Image.fromarray(np.where(support[..., None], np.asarray(full), base))
    sham, dose = shuffle.matched_shuffle(low, real, guard, patch=PATCH)
    probes = {key: ocr.witness.transcribe(*reader, image.crop(tight))
              for key, image in zip(ARMS, (low, real, sham), strict=True)}
    receipt = {**dose, "ocr": probes, "guard_xyxy": guard, "tight_ocr_xyxy": tight,
               "true_exact_confident": ocr.trusted(printed, probes["digit_real"]),
               "sham_exact": ocr.exact(printed, probes["digit_sham"])}
    allowed = [index for index, (_, _, cell) in enumerate(block_rows(low.height // PATCH, low.width // PATCH, PATCH, 2))
               if intersects(cell, guard)]
    return dict(zip(ARMS, (low, real, sham), strict=True)), receipt, allowed


def paired_inputs(parent, members, directory, cfg, reader, smart_resize):
    raw = read_rgb(members[0]["raw"])
    renderer = native.frozen_renderer()
    context = train.dataset.geometry(raw.size, members[0]["value"]["bbox"], smart_resize, renderer)
    if context is None:
        return [], [], {"parent": parent, "eligible": False, "reason": "whole_page_grid"}, []
    row_count, col_count = context["context_grid_hw"]
    context_k = row_count * col_count
    wh = col_count * PATCH * 2, row_count * PATCH * 2
    fit = renderer.fitted_size(*raw.size, wh)
    low, offset = renderer.canvas(raw, wh, fit)
    prepared = [canvas(raw, low, fit, offset, item["layout"], reader, item["value"]["text"], renderer)
                for item in members]
    receipts = [row[1] for row in prepared]
    eligible = all(row["moved_energy_fraction"] >= .75 and row["true_exact_confident"] and not row["sham_exact"]
                   for row in receipts)
    info = {"parent": parent, "eligible": eligible, "numeric_checks": receipts, "whole_page_visual_k": context_k,
            "total_visual_k": context_k + 16, "native_full_visual_k": context["native"]["actual_visual_k"]}
    if not eligible:
        return [], [], info, []
    if not 0 <= info["native_full_visual_k"] - info["total_visual_k"] <= 3:
        raise ValueError("Local crops exceed the registered whole-page token budget")
    directory.mkdir()
    ctx = native.view_spec(low, "whole_context", directory / "context.png", PATCH)
    specs = [{arm: native.view_spec(image, f"local_{i}", directory / f"{i}_{arm}.png", PATCH)
              for arm, image in variants.items()} for i, (variants, _, _) in enumerate(prepared)]
    items, proofs = [], []
    torch = cfg[-1]
    for selected in range(2):
        for name, order in ORDERS.items():
            views = {arm: [ctx, *(specs[j][arm if j == selected else ARMS[0]] for j in order)] for arm in ARMS}
            start = 4 * context_k + 32 * order.index(selected)
            within = {start + i for i in prepared[selected][2]}
            outside = [i for i in range(4 * (context_k + 16)) if i not in within]
            for index, item in enumerate(members):
                prompt = item["question"] + native.factorial.PROMPT_SUFFIX
                uid = f"{item['id']}/{members[selected]['id']}/{name}"
                images = {arm: [read_rgb(view) for view in family] for arm, family in views.items()}
                packs, proof = {}, {}
                for arm, family in images.items():
                    pack, proof[arm] = old.worker.stock_pack_images(family, prompt, *cfg, local_visual_k=(8, 8))
                    packs[arm] = pack.pixel_values.bfloat16()
                fixed = ("input_ids_sha256", "cpu_mrope_position_ids_sha256", "visual_token_positions_sha256",
                         "attention_mask_sha256", "image_grid_thw", "actual_visual_k", "context_bf16_sha256")
                base = proof[ARMS[0]]
                if (base["actual_visual_k"] != info["total_visual_k"] or not within
                        or any(any(p[key] != base[key] for key in fixed) for p in proof.values())
                        or any(not torch.equal(packs[arm][outside], packs[ARMS[0]][outside]) or
                               torch.equal(packs[arm], packs[ARMS[0]]) for arm in ARMS[1:])):
                    raise ValueError("An experimental arm changed an unrelated BF16 input or its budget")
                rival = members[1 - index]
                record = {"id": uid, "original_id": item["id"], "selected_original_id": members[selected]["id"],
                          "image_order": name, "parent": parent, "question": item["question"], "prompt": prompt,
                          "answers": item["answers"], "printed_number": item["value"]["text"],
                          "other_printed": rival["value"]["text"], "role": "own" if index == selected else "rival",
                          "arms": {arm: {"views": views[arm], "grid_thw": proof[arm]["image_grid_thw"],
                                        "actual_visual_k": info["total_visual_k"]} for arm in ARMS}}
                if (old.classify(record, record["printed_number"]) != "correct"
                        or old.classify(record, record["other_printed"]) != "other_field"):
                    raise ValueError("The two references are ambiguous under the original numeric scoring")
                items.append(record)
                proofs.append({"id": uid, "arms": proof})
    assets = list(directory.glob("*.png")) + [Path(members[0]["raw"]["path"])]
    return items, proofs, info, assets


def panel(run):
    checksum = verify_freeze(run)
    manifest, proof, stage = [read(run / name) for name in ("manifest.json", "processor.json", "stage.json")]
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or tuple(stage["arms"]) != ARMS
            or set(Counter(item["parent"] for item in items).values()) != {8}
            or stage["expected_counts"] != {"qa": len(items) * len(ARMS), "gate": 4}
            or [row["id"] for row in proof["rows"]] != [item["id"] for item in items]):
        raise ValueError("The frozen same-page numeric evaluation contract changed")
    return checksum, stage, items, proof, ()


def command(run, action):
    return [str(old.worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, intake, blind):
    import torch
    from qwen_vl_utils import smart_resize

    intake_pin, blind_pin = verify_freeze(intake), verify_freeze(blind)
    admitted, source = read(blind / "merged_review.json"), read(intake / "manifest.json")
    if admitted["intake_freeze_sha256"] != intake_pin or admitted["vlm_requests"] or source["vlm_requests"]:
        raise ValueError("Use only new source items with outcome-blind physical and referent review")
    by_id = {item["blind_id"]: item for item in source["items"]}
    statuses = {row["blind_id"]: row["status"] for row in admitted["decisions"]}
    processor, config, cls = native.load_processor("qwen3")
    torch.set_num_threads(4)
    model, deps = ocr.model_files()
    reader = ocr.recognizer(model)
    run.mkdir(exist_ok=False)
    img_dir = run / "images"
    img_dir.mkdir()
    items, rows, admissions, assets = [], [], [], []
    for pair in admitted["pairs"]:
        if pair["status"] != "accept":
            continue
        ids = pair["blind_ids"]
        members = [by_id[uid] for uid in ids]
        if {statuses[uid] for uid in ids} != {"accept"} or len({item["parent"] for item in members}) != 1:
            raise ValueError("Both original questions must pass blind review on the same source page")
        parent = members[0]["parent"]
        if any(item["raw"] != members[0]["raw"] for item in members):
            raise ValueError("The two original questions use different page bytes")
        key = sha256(parent.encode()).hexdigest()[:16]
        a, b, c, found = paired_inputs(parent, members, img_dir / key, (processor, config, cls, torch), reader, smart_resize)
        items.extend(a)
        rows.extend(b)
        admissions.append(c)
        assets.extend(found)
    if torch.cuda.is_initialized():
        raise ValueError("Native physical checks unexpectedly initialized CUDA")
    stop = run / "qualification.json"
    save(stop, {"intake_freeze_sha256": intake_pin, "blind_freeze_sha256": blind_pin,
                "accepted_pairs": len(admissions), "gpu_qualified_parents": sum(item["eligible"] for item in admissions),
                "parents": admissions, "model_requests": 0, "training": False})
    files = {stop, intake / "freeze.json", intake / "manifest.json", blind / "freeze.json", blind / "merged_review.json",
             old.three.REFERENCE / "freeze.json", *assets, *deps}
    verify_freeze(old.three.REFERENCE)
    snapshot = run / "snapshot/Qwen_vl"
    navigation, metric = (snapshot.parent / name for name in ("navigation", "metric"))
    navigation.mkdir(parents=True)
    metric.mkdir()
    docs = old.SOURCE_ROOT.parent / "docs"
    files.update(Path(copy2(docs / name, navigation / name)) for name in (
        "RESEARCH_CURRENT.md", "rres_roi_selective_digit_20261203.md"))
    files.update(Path(copy2(path, metric / path.name)) for path in (old.RUN / "snapshot/metric").iterdir() if path.is_file())
    for path in sorted(local_sources([Path(__file__).resolve()])):
        dest = snapshot / path.relative_to(old.SOURCE_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, dest)))
    if items:
        manifest, proof, stage = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
        save(manifest, {"study_kind": STUDY, "items": items, "training": False})
        save(proof, {"rows": rows, "runtime": old.worker.qwen3.versions(processor), "cpu_packs": len(items) * len(ARMS),
                     "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(manifest),
                     "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
        save(stage, {"study_kind": STUDY, "training": False, "arms": ARMS,
                     "gate_fixtures": [[items[0]["id"], ARMS[0]], [items[-1]["id"], ARMS[-1]]],
                     "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                     "preparation_freeze_sha256": intake_pin, "image_slots": 3, "local_visual_k": [8, 8],
                     "max_new_tokens": old.worker.qwen3.CAP, "post_load_seconds": old.SECONDS,
                     "expected_counts": {"qa": len(items) * len(ARMS), "gate": 4}})
        files.update((manifest, proof, stage))
    pins = {row["path"]: row for row in read(old.three.REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(old.worker.qwen3.MODEL) or "/site-packages/" in row["path"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(read(stop)["gpu_qualified_parents"], verify_freeze(run), flush=True)
    if items:
        subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                       env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)


def summarize(rows):
    roles = {}
    for role, desired in (("own", "correct"), ("rival", "other_field")):
        subset = [row for row in rows if row["role"] == role]
        complete = [row for row in subset if not any(row["truncated"].values())]
        counts = {arm: Counter(row["classes"][arm] for row in complete) for arm in ARMS}
        transitions = {}
        for control in (ARMS[0], ARMS[-1]):
            transitions[control] = {
                "net_preferred_answers": counts["digit_real"][desired] - counts[control][desired],
                "paired_class_transitions": Counter(row["classes"][control] + "->" + row["classes"]["digit_real"]
                                                    for row in complete),
            }
        calls = defaultdict(set)
        for row in complete:
            c = row["classes"]
            if c["digit_real"] == desired and all(c[arm] != desired for arm in (ARMS[0], ARMS[-1])):
                calls[row["parent"], row["original_id"], row["selected_original_id"]].add(row["image_order"])
        same_both_orders = [{"parent": p, "question": q, "digit": d} for (p, q, d), values in calls.items()
                            if values == set(ORDERS)]
        roles[role] = {"total_question_conditions": len(subset), "complete_question_conditions": len(complete),
                       "counts_by_arm": counts, "real_vs_control": transitions,
                       "same_direction_against_both_controls_in_both_orders": same_both_orders}
    return roles


def report(run):
    items, qa, _, _, audit = old.audit.audit(run, panel_loader=panel, require_untruncated=False,
                                            layout_reference_arm=ARMS[0])
    groups, rows = defaultdict(list), []
    visual = ("image_grid_thw", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256", "donor_streams_sha256",
              "consumed_streams_sha256", "deepstack_injections_sha256")
    for item in items:
        uid = item["id"]
        groups[item["parent"], item["selected_original_id"], item["image_order"]].append(uid)
        predictions = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        rows.append({**{key: item[key] for key in ("id", "parent", "original_id", "selected_original_id", "image_order",
                                                 "role", "printed_number", "other_printed")},
                     "predictions": predictions, "classes": {arm: old.classify(item, ans) for arm, ans in predictions.items()},
                     "truncated": {arm: qa[uid][arm]["truncated"] for arm in ARMS}})
    for left, right in groups.values():
        if any(qa[left][arm][key] != qa[right][arm][key] for arm in ARMS for key in visual):
            raise ValueError("The original question pair did not consume the same visual streams")
    save(run / "analysis/report.json", {"study_kind": STUDY, "audit": audit, "all_eligible_parents": summarize(rows),
                                       "by_order": {name: summarize([row for row in rows if row["image_order"] == name])
                                                    for name in ORDERS}, "rows": rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--intake", type=Path)
    cli.add_argument("--blind", type=Path)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.intake.resolve(strict=True), args.blind.resolve(strict=True))
    elif args.start_frozen:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 fixed whole-page numeric context", post_load_seconds=old.SECONDS)
    elif args.cpu_entrance:
        old.worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        old.worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
