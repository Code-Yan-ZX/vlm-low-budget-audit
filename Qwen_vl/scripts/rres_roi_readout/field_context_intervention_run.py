"""Factor unchanged local numeral views against audited edits of the whole-page view."""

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
from scripts.rres_roi_readout import selective_digit_context_run as source_run
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows


STUDY = "qwen3_same_page_binding_context_intervention"
MODULE = "scripts.rres_roi_readout.field_context_intervention_run"
CONTEXTS = ("intact", "weakened", "shuffled")
DIGITS = source_run.ARMS
ARMS = tuple(f"{context}__{digit}" for context in CONTEXTS for digit in DIGITS)
PATCH = 16


def project(rect, original_wh, fit, offset, image_wh, margin=0):
    w, h = image_wh
    x0, y0, x1, y1 = [value * fit[i % 2] / original_wh[i % 2] + offset[i % 2] for i, value in enumerate(rect)]
    return [max(0, int(np.floor(x0)) - margin), max(0, int(np.floor(y0)) - margin),
            min(w, int(np.ceil(x1)) + margin), min(h, int(np.ceil(y1)) + margin)]


def region(rect):
    x0, y0, x1, y1 = rect
    return np.s_[y0:y1, x0:x1]


def numeric_keep(shape, rectangles):
    keep = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in rectangles:
        keep[y0 // PATCH * PATCH:(y1 + PATCH - 1) // PATCH * PATCH,
             x0 // PATCH * PATCH:(x1 + PATCH - 1) // PATCH * PATCH] = True
    return keep


def contextual_images(plan, intact, fit, offset, raw_wh, mode, reader):
    base = np.asarray(intact)
    keep_rects = [project(box, raw_wh, fit, offset, intact.size, margin=2) for box in plan["protected_xyxy"]]
    keep = numeric_keep(base.shape[:2], keep_rects)
    words = [{**record, "actual_context_xyxy": project(record["box_xyxy"], raw_wh, fit, offset, intact.size, margin=1)}
             for record in plan["cues"]]
    support = ~keep
    weak = base.copy()
    if mode == "whole":
        reduced = intact.resize(tuple(side // 2 for side in intact.size), Image.Resampling.LANCZOS)
        weak[support] = np.asarray(reduced.resize(intact.size, Image.Resampling.LANCZOS))[support]
        changed_rects = [[0, 0, intact.width, intact.height]]
    else:
        support[:] = False
        changed_rects = [record["actual_context_xyxy"] for record in words]
        for rect in changed_rects:
            tile = region(rect)
            if keep[tile].any() or support[tile].any():
                return None, {"reason": "cue_rect_intersects_protected_digit_or_another_cue", "cues": words,
                              "protected_xyxy": keep_rects}
            support[tile] = True
            pixel = base[tile]
            border = np.concatenate((pixel[0], pixel[-1], pixel[:, 0], pixel[:, -1]))
            weak[tile] = np.rint(np.median(border, axis=0)).astype(np.uint8)
    weak_img = Image.fromarray(weak)
    shuffled, doses = weak.copy(), []
    for rect in changed_rects:
        tile = region(rect)
        donor = weak.copy()
        donor[tile] = base[tile]
        control, dose = shuffle.matched_shuffle(weak_img, Image.fromarray(donor), rect, patch=PATCH)
        shuffled[tile] = np.asarray(control)[tile]
        doses.append(dose)
    if any(np.any(altered[~support] != base[~support]) for altered in (weak, shuffled)):
        raise ValueError("Context residual escaped the registered edits or reached a protected number patch")
    images = dict(zip(CONTEXTS, (intact, weak_img, Image.fromarray(shuffled)), strict=True))
    for record in words:
        box = record["actual_context_xyxy"]
        record["ocr"] = {arm: ocr.witness.transcribe(*reader, image.crop(box)) for arm, image in images.items()}
        record["clean_trusted"] = ocr.trusted(record["text"], record["ocr"]["intact"])
        record["still_exact_in_controls"] = [key for key in CONTEXTS[1:] if ocr.exact(record["text"], record["ocr"][key])]
    energy = sum(d["rgb_sse"] for d in doses)
    moved = sum(d["moved_energy_fraction"] * d["rgb_sse"] for d in doses) / energy if energy else 0
    eligible = moved >= .75 and (mode == "whole" or all(
        r["clean_trusted"] and not r["still_exact_in_controls"] for r in words))
    proof = {"mode": mode, "eligible": eligible, "rgb_sse": energy, "moved_energy_fraction": moved,
             "number_patches_protected": int(keep.sum() // PATCH**2), "protected_xyxy": keep_rects,
             "registered_context_edits": changed_rects, "dose_by_region": doses, "cues": words}
    if not eligible:
        return None, proof
    permitted = [i for i, (_, _, box) in enumerate(block_rows(base.shape[0] // PATCH, base.shape[1] // PATCH, PATCH, 2))
                 if support[region(box)].any()]
    return (images, set(permitted)), proof


def parent_inputs(plan, members, original_proofs, destination, cfg, reader, mode):
    raw = read_rgb(plan["raw"])
    stored = read_rgb(members[0]["arms"][DIGITS[0]]["views"][0])
    renderer = native.frozen_renderer()
    fit = renderer.fitted_size(*raw.size, stored.size)
    recreated, offset = renderer.canvas(raw, stored.size, fit)
    if not np.array_equal(np.asarray(recreated), np.asarray(stored)):
        raise ValueError("The authored page does not reproduce the original whole-context raster")
    edited, physical = contextual_images(plan, stored, fit, offset, raw.size, mode, reader)
    if edited is None:
        return [], [], physical, []
    images, allowed = edited
    destination.mkdir()
    choices = {arm: native.view_spec(image, "whole_context", destination / f"{arm}.png", PATCH)
               for arm, image in images.items()}
    rows, items = [], []
    torch = cfg[-1]
    for item in members:
        receipt, arms, packets = {}, {}, {}
        for context in CONTEXTS:
            for digit in DIGITS:
                arm = f"{context}__{digit}"
                existing = item["arms"][digit]["views"]
                if existing[0]["rgb_sha256"] != choices["intact"]["rgb_sha256"]:
                    raise ValueError("Whole context differs between the frozen local treatments")
                views = [choices[context], *existing[1:]]
                packet, proof = old.worker.stock_pack_images([read_rgb(v) for v in views], item["prompt"], *cfg,
                                                              local_visual_k=(8, 8))
                packets[arm] = packet.pixel_values.bfloat16()
                if context == "intact" and proof != original_proofs[item["id"]][digit]:
                    raise ValueError("The live stock intact input differs from the original frozen receipt")
                receipt[arm] = proof
                arms[arm] = {"views": views, "grid_thw": proof["image_grid_thw"],
                             "actual_visual_k": proof["actual_visual_k"]}
        fixed = ("image_grid_thw", "actual_visual_k", "input_ids_sha256", "cpu_mrope_position_ids_sha256",
                 "attention_mask_sha256", "visual_token_positions_sha256", "roi_bf16_sha256")
        outside = [i for i in range(len(next(iter(packets.values())))) if i not in allowed]
        for digit in DIGITS:
            anchor = f"intact__{digit}"
            for context in CONTEXTS[1:]:
                arm = f"{context}__{digit}"
                if (any(receipt[arm][key] != receipt[anchor][key] for key in fixed)
                        or not torch.equal(packets[arm][outside], packets[anchor][outside])):
                    raise ValueError("Changing whole context altered local crops, positions or protected input rows")
        items.append({**item, "arms": arms})
        rows.append({"id": item["id"], "arms": receipt})
    return items, rows, physical, [Path(v["path"]) for v in choices.values()]


def panel(run):
    digest = verify_freeze(run)
    manifest, proof, stage = [read(run / name) for name in ("manifest.json", "processor.json", "stage.json")]
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or tuple(stage["arms"]) != ARMS
            or stage["expected_counts"] != {"qa": len(items) * len(ARMS), "gate": 4}
            or [r["id"] for r in proof["rows"]] != [item["id"] for item in items]):
        raise ValueError("Frozen context intervention contract changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(old.worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, source, plan_path, mode):
    import torch

    source_hash, _, items, receipts, _ = source_run.panel(source)
    source_staff = read(source / "status.json")
    source_report = source / "analysis/report.json"
    if (source_staff["stage"] != "complete" or source_staff["freeze_sha256"] != source_hash
            or read(source_report)["audit"]["ledger_sha256"] != sha(source / "requests.jsonl")):
        raise ValueError("The frozen natural baseline and its answers are not complete")
    registered = read(plan_path)
    verify_freeze(plan_path.parent)
    if registered["original_run_freeze_sha256"] != source_hash:
        raise ValueError("The context plan is not bound to this frozen whole-page study")
    parents = defaultdict(list)
    for item in items:
        parents[item["parent"]].append(item)
    planned = {row["parent"]: row for row in registered["pages"]}
    if not planned or not set(planned) <= set(parents):
        raise ValueError("The independent source cues refer to unregistered pages")
    by_id = {row["id"]: row["arms"] for row in receipts["rows"]}
    torch.set_num_threads(4)
    processor, config, cls = native.load_processor("qwen3")
    reader_path, ocr_files = ocr.model_files()
    reader = ocr.recognizer(reader_path)
    run.mkdir(exist_ok=False)
    out = run / "images"
    out.mkdir()
    requests, packed, qualification, img_files = [], [], {}, []
    for parent, plan in planned.items():
        rows, proofs, receipt, pictures = parent_inputs(plan, parents[parent], by_id, out / sha256(parent.encode()).hexdigest()[:12],
                                                        (processor, config, cls, torch), reader, mode)
        requests.extend(rows)
        packed.extend(proofs)
        qualification[parent] = receipt
        img_files.extend(pictures)
    if torch.cuda.is_initialized():
        raise ValueError("The CPU context preflight unexpectedly initialized CUDA")
    snapshot = run / "snapshot/Qwen_vl"
    inspection = run / "qualification.json"
    save(inspection, {"mode": mode, "cpu_only": True, "parents": qualification, "source_sha256": source_hash})
    if not requests:
        save(run / "freeze.json", {"files": [pin(p) for p in (inspection, plan_path, plan_path.parent / "freeze.json",
                                                                source / "freeze.json")]})
        print("No page cleared the context intervention's physical and optical requirements", flush=True)
        return
    plan_snapshot = run / "context_plan.json"
    copy2(plan_path, plan_snapshot)
    paths = {inspection, plan_snapshot, *img_files, *ocr_files, source / "freeze.json", source_report,
             source / "requests.jsonl", source / "status.json", plan_path.parent / "freeze.json"}
    manifest, proof, stage = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    save(manifest, {"study_kind": STUDY, "mode": mode, "source_report": str(source_report),
                    "training": False, "items": requests})
    save(proof, {"rows": packed, "runtime": old.worker.qwen3.versions(processor), "cpu_packs": len(requests) * len(ARMS),
                 "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(manifest),
                 "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    save(stage, {"study_kind": STUDY, "training": False, "arms": ARMS, "image_slots": 3, "local_visual_k": [8, 8],
                 "gate_fixtures": [[requests[0]["id"], ARMS[0]], [requests[-1]["id"], ARMS[-1]]],
                 "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                 "preparation_freeze_sha256": source_hash, "max_new_tokens": old.worker.qwen3.CAP,
                 "post_load_seconds": old.SECONDS, "expected_counts": {"qa": len(requests) * len(ARMS), "gate": 4}})
    paths.update((manifest, proof, stage))
    metric, navigation = snapshot.parent / "metric", snapshot.parent / "navigation"
    metric.mkdir(parents=True)
    navigation.mkdir()
    docs = old.SOURCE_ROOT.parent / "docs"
    for name in ("RESEARCH_CURRENT.md", "rres_roi_field_context_intervention_20261203.md"):
        paths.add(Path(copy2(docs / name, navigation / name)))
    paths.update(Path(copy2(p, metric / p.name)) for p in (source / "snapshot/metric").iterdir() if p.is_file())
    for path in sorted(local_sources([Path(__file__).resolve()])):
        dest = snapshot / path.relative_to(old.SOURCE_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, dest)))
    pins = {row["path"]: row for row in read(source / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(f"Context qualified {len(requests)} comparisons", verify_freeze(run), flush=True)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)


def report(run):
    items, qa, _, _, audit = old.audit.audit(run, panel_loader=panel, require_untruncated=False,
                                            layout_reference_arm=ARMS[0])
    prior = {row["id"]: row for row in read(Path(read(run / "manifest.json")["source_report"]))["rows"]}
    rows, groups, misses = [], defaultdict(list), []
    visual = ("image_grid_thw", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256", "donor_streams_sha256",
              "consumed_streams_sha256", "deepstack_injections_sha256")
    for item in items:
        uid = item["id"]
        group = item["parent"], item["selected_original_id"], item["image_order"]
        groups[group].append(uid)
        raw = qa[uid]
        if any(raw[f"intact__{d}"]["answer"] != prior[uid]["predictions"][d] for d in DIGITS):
            misses.append(uid)
        fields = {key: item[key] for key in ("id", "parent", "original_id", "selected_original_id", "image_order", "role")}
        rows.append({**fields, "predictions": {k: raw[k]["answer"] for k in ARMS},
                     "classes": {k: old.classify(item, raw[k]["answer"]) for k in ARMS},
                     "truncated": {k: raw[k]["truncated"] for k in ARMS}})
    if any(len(pair) != 2 or any(qa[pair[0]][arm][key] != qa[pair[1]][arm][key]
                                for arm in ARMS for key in visual) for pair in groups.values()):
        raise ValueError("The two original questions did not consume the same per-arm visual streams")
    counts = {role: {arm: Counter(r["classes"][arm] for r in rows if r["role"] == role and not r["truncated"][arm])
                     for arm in ARMS} for role in ("own", "rival")}
    strict = defaultdict(set)
    for row in rows:
        c = row["classes"]
        if (row["role"] == "rival" and not any(row["truncated"].values()) and c["intact__digit_real"] == "correct"
                and all(c[f"{k}__digit_real"] == "other_field" and all(c[f"{k}__{d}"] != "other_field"
                                                                      for d in (DIGITS[0], DIGITS[-1]))
                        for k in CONTEXTS[1:])):
            strict[row["parent"], row["original_id"], row["selected_original_id"]].add(row["image_order"])
    save(run / "analysis/report.json", {"study_kind": STUDY, "audit": audit, "intact_replay_mismatch_ids": misses,
                                       "complete_counts_by_role_and_arm": counts,
                                       "strict_protection_both_orders": [key for key, orders in strict.items() if len(orders) == 2],
                                       "rows": rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--mode", choices=("whole", "cues"), default="whole")
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True), args.plan.resolve(strict=True), args.mode)
    elif args.start_frozen:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 fixed-digit whole-context intervention", post_load_seconds=old.SECONDS)
    elif args.cpu_entrance:
        old.worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        old.worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
