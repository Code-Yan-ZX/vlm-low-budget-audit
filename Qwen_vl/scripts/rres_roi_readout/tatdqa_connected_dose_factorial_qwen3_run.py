"""Calibrate numeral dose on connected native inputs using independent CPU OCR."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from PIL import Image
import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import connected_whole_timing_run as timing
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as connected
from scripts.rres_roi_readout import tatdqa_native_cue_band as band
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb, rgb_sha


RUN = joint.ROOT / "tatdqa_connected_dose_factorial_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_dose_factorial_qwen3_run"
STUDY = "tatdqa_connected_readable_numeral_dose_by_native_label"
ALPHAS = (.25, .5, .75)
ARMS = tuple(f"high{owner}_{label}" for owner in range(2) for label in prior.ARMS)
COUNTS, SECONDS = {"qa": 96, "gate": 4}, 300
LOCAL_K = (14, 14)


def guard_timing():
    pending = timing.ROOT.with_name("queued_connected_whole_timing_qwen3_20261203")
    for root in (timing.ROOT, timing.ROOT.with_name("connected_whole_timing_qwen3_20261203_v3"), pending):
        status, launch, admitted, worker_log = (root / name for name in ("status.json", "launch.json", "admission.json", "worker.log"))
        if status.exists() and read(status)["stage"] in {"complete", "failed"}:
            continue
        worker_started = worker_log.exists() and worker_log.stat().st_size > 0
        if launch.exists() or worker_started or admitted.exists() and read(admitted)["stage"] in {"waiting", "admitted"}:
            raise RuntimeError("Fixed whole timing owns the CPU. Resume this preparation after it finishes.")


def slices(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def calibration_field(raw, context, item, geometry, recipe, renderer, reader):
    patch = recipe["patches"][geometry["original_id"]]
    source, observed, _, _ = band.band_crop(raw, context, recipe, patch["source_box_xyxy"], tuple(patch["canvas_wh"]),
                                             tuple(patch["fitted_wh"]), renderer)
    area = slices(patch["numeric_keep_xyxy"])
    label_area = slices(patch["label_support_xyxy"])
    before, source_crop = np.asarray(observed), np.asarray(source)
    old = {key: np.asarray(read_rgb(view)) for key, view in item["arms"].items()}
    eligible = next(check for check in geometry["budgets"]["14"] if check["eligible"] and not check["other_printed_digits"])
    tight = eligible["digit_xyxy"]
    if (patch["numeric_keep_xyxy"] != item["numeric_keep_xyxy"] or patch["label_support_xyxy"] != item["label_support_xyxy"]
            or intersection_area(patch["label_support_xyxy"], patch["numeric_keep_xyxy"]) or patch["numeric_keep_xyxy"] != eligible["digit_support_xyxy"]):
        raise ValueError("Registered label and numeral footprints or their exact geometry disagree")
    labels_only = before.copy()
    labels_only[area] = source_crop[area]
    real = labels_only.copy()
    real[label_area] = source_crop[label_area]
    if not np.array_equal(labels_only, old[prior.LOW]) or not np.array_equal(real, old[prior.REAL]):
        raise ValueError("Observed-origin rerender did not exactly reproduce the original stock connected crops")
    delta = source_crop[area].astype(np.int16) - before[area].astype(np.int16)
    if not np.any(delta):
        raise ValueError("The raw digits do not differ from the observed-origin digits within the specified border")
    full_rec = ocr.witness.transcribe(*reader, Image.fromarray(old[prior.LOW]).crop(tight))
    if not ocr.trusted(geometry["printed_number"], full_rec):
        raise ValueError("Full source digit optics did not replay")
    trials, varied = [], {}
    for alpha in ALPHAS:
        levels = before[area].astype(np.int16) + np.rint(alpha * delta).astype(np.int16)
        if np.min(levels) < 0 or np.max(levels) > 255:
            raise ValueError("An attenuated source residual is out of the RGB range")
        restored = {}
        for arm in prior.ARMS:
            donor = old[arm].copy()
            donor[area] = levels
            # Validate differences in both directions without erasing the control's old background.
            guard = np.ones(before.shape[:2], dtype=bool)
            guard[area] = False
            if not np.array_equal(donor[guard], old[arm][guard]) or np.array_equal(donor[area], old[arm][area]):
                raise ValueError("A lower numeral dose did not act solely inside the specified guard")
            restored[arm] = Image.fromarray(donor)
        readout = {arm: ocr.witness.transcribe(*reader, image.crop(tight)) for arm, image in restored.items()}
        if len({x["input_tensor_sha256"] for x in readout.values()}) != 1:
            raise ValueError("Numeral optical probes differ across label arms")
        trusted = all(ocr.trusted(geometry["printed_number"], r) for r in readout.values())
        trials.append({"alpha": alpha, "all_label_arms_read_exact_confident": trusted, "ocr_by_label": readout,
                       "signed_rounded_rgb_squared_residual": int(np.square(levels - before[area].astype(np.int16), dtype=np.int64).sum())})
        varied[alpha] = restored
    return {"original_id": item["original_id"], "source_box_xyxy": patch["source_box_xyxy"],
            "digit_guard_xyxy": patch["numeric_keep_xyxy"], "label_support_xyxy": patch["label_support_xyxy"],
            "literal_printed_number": geometry["printed_number"], "full_digit_ocr": full_rec, "levels": trials}, varied


def calibrate():
    for path, digest in ((timing.OPTICAL, timing.OPTICAL_SHA), (timing.GEOMETRY, timing.GEOMETRY_SHA),
                         (timing.SOURCE, timing.SOURCE_SHA)):
        if verify_freeze(path) != digest:
            raise ValueError("Original known-source connected fixture changed")
    model, deps = ocr.model_files()
    reader, renderer = ocr.recognizer(model), frozen_renderer()
    stock_views = {case["parent"]: case for case in read(timing.OPTICAL / "views.json")["items"] if case["no_extra_printed_numbers"]}
    native_geometry = {p["parent"]: p for p in read(timing.GEOMETRY / "report.json")["pages"]}
    optics = {p["parent"]: p for p in read(timing.OPTICAL / "report.json")["pages"]}
    if len(stock_views) != 4:
        raise ValueError("Expected all four strict original native connected parents")
    trials, rendered = [], {}
    for parent, case in stock_views.items():
        guard_timing()
        recipe = timing.registered_recipe(optics[parent], native_geometry[parent])
        raw = timing.load_raw(recipe["raw"])
        if rgb_sha(raw) != recipe["raw"]["rgb_sha256"]:
            raise ValueError("Decoded source pixels changed")
        context, origin = renderer.canvas(raw, tuple(recipe["context_wh"]), tuple(recipe["context_fitted_wh"]))
        if tuple(origin) != tuple(recipe["context_origin_xy"]) or rgb_sha(context) != case["context"]["rgb_sha256"]:
            raise ValueError("Observed-origin 70-token context did not replay")
        gold = {f["original_id"]: f for f in optics[parent]["fields"]}
        probes, by_field = [], {}
        for item in case["fields"]:
            guard_timing()
            uid = item["original_id"]
            proof, variants = calibration_field(raw, context, item, gold[uid], recipe, renderer, reader)
            probes.append(proof)
            by_field[uid] = variants
        trials.append({"parent": parent, "raw": recipe["raw"], "fields": probes,
                       "alphas_pass_both_values": {str(alpha): all(any(level["alpha"] == alpha and level["all_label_arms_read_exact_confident"]
                                                                      for level in row["levels"]) for row in probes) for alpha in ALPHAS}})
        rendered[parent] = by_field
    alpha = next((value for value in ALPHAS if all(row["alphas_pass_both_values"][str(value)] for row in trials)), None)
    return alpha, trials, rendered, stock_views, deps


def pack(out, alpha, rendered, original):
    rows, items = [], []
    original_run = read(timing.SOURCE / "manifest.json")
    frozen_proof = read(timing.SOURCE / "processor.json")
    p, c, cls, torch, versions = worker.initialize(frozen_proof)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    shaped = {}
    pictures = out / "images"
    pictures.mkdir()
    for parent, registered in original.items():
        guard_timing()
        path = pictures / hashlib.sha256(parent.encode()).hexdigest()[:14]
        path.mkdir()
        shaped[parent] = {}
        for slot, field in enumerate(registered["fields"]):
            uid = field["original_id"]
            low = {arm: band.native.view_spec(image, f"connected{slot}_dose_low", path / f"{slot}_{arm}.png", 16)
                   for arm, image in rendered[parent][uid][alpha].items()}
            shaped[parent][uid] = {**field, "degraded": low, "source_slot": slot}
    view_census = {}
    for item in original_run["items"]:
        if item["parent"] not in original:
            continue
        guard_timing()
        parent, order = item["parent"], item["image_order"]
        registered = original[parent]
        fields = [shaped[parent][uid] for uid in item["armed_field_order"]]
        context = read_rgb(registered["context"])
        proofs, packets, stimuli = {}, {}, {}
        for owner in range(2):
            for label in prior.ARMS:
                arm = f"high{owner}_{label}"
                images = [row["arms"][label] if row["source_slot"] == owner else row["degraded"][label] for row in fields]
                views = [registered["context"], *images]
                loaded = [context, *map(read_rgb, images)]
                packet, proof = worker.stock_pack_images(loaded, item["prompt"], *cfg, local_visual_k=LOCAL_K)
                stimuli[arm] = {"views": views, "grid_thw": proof["image_grid_thw"], "actual_visual_k": proof["actual_visual_k"]}
                proofs[arm], packets[arm] = proof, packet.pixel_values.bfloat16()
        label_rows, number_rows = connected.patch_rows(context, loaded[1:], fields)
        base = proofs[ARMS[0]]
        all_rows = set(range(len(packets[ARMS[0]])))
        if (base["actual_visual_k"] != 98 or base["image_grid_thw"][0] != [1, 20, 14]
                or any(witness[k] != base[k] for witness in proofs.values() for k in prior.LAYOUT)
                or any(stimuli[a]["views"][0] != registered["context"] for a in ARMS)):
            raise ValueError("The factorial changed 98-token input geometry, context, positions or question tokens")
        for owner in range(2):
            low = f"high{owner}_{prior.LOW}"
            fixed = sorted(all_rows - label_rows)
            if any(not torch.equal(packets[low][fixed], packets[f"high{owner}_{label}"][fixed]) for label in prior.ARMS):
                raise ValueError("A label factor changed a numerical BF16 patch")
        fixed = sorted(all_rows - number_rows)
        if any(not torch.equal(packets[f"high0_{label}"][fixed], packets[f"high1_{label}"][fixed]) for label in prior.ARMS):
            raise ValueError("A numeral-dose factor changed a non-numerical BF16 patch")
        visual = {arm: proof["packed_pixels_sha256"] for arm, proof in proofs.items()}
        if view_census.setdefault((parent, order), visual) != visual:
            raise ValueError("Both original questions must receive the exact same factorial visuals at each order")
        uid = item["id"] + "/connected-dose"
        items.append({**item, "id": uid, "arms": stimuli, "high_fields": [f["original_id"] for f in registered["fields"]]})
        rows.append({"id": uid, "arms": proofs, "mutable_label_rows": sorted(label_rows), "mutable_number_rows": sorted(number_rows)})
    if torch.cuda.is_initialized() or len(items) * len(ARMS) != COUNTS["qa"]:
        raise ValueError("CPU pack did not replay the full factorial roster")
    return items, rows, versions, c.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    manifest, proof, stage = [read(run / key) for key in ("manifest.json", "processor.json", "stage.json")]
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["expected_counts"] != COUNTS
            or manifest["training"] or stage["training"] or proof["gpu_requests"] or proof["model_weights_loaded"]
            or manifest["alpha"] not in ALPHAS or tuple(stage["arms"]) != ARMS or stage["image_slots"] != 3
            or stage["local_visual_k"] != list(LOCAL_K) or stage["post_load_seconds"] != SECONDS
            or stage["max_new_tokens"] != worker.qwen3.CAP or proof["cpu_packs"] != COUNTS["qa"]
            or len(items) * len(ARMS) != COUNTS["qa"] or set(Counter(r["parent"] for r in items).values()) != {4}
            or [r["id"] for r in items] != [r["id"] for r in proof["rows"]]
            or stage["gate_fixtures"] != [[items[0]["id"], ARMS[0]], [items[-1]["id"], ARMS[-1]]]
            or sha(run / "manifest.json") != stage["manifest_sha256"] or sha(run / "processor.json") != stage["processor_report_sha256"]
            or sha(run / "calibration.json") != stage["preparation_freeze_sha256"]):
        raise ValueError("Factorial roster, optical proof or matched-budget snapshots changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run):
    if run.exists():
        raise FileExistsError("Preserving existing calibration or run")
    guard_timing()
    alpha, trial, rendered, original, model_deps = calibrate()
    guard_timing()
    run.mkdir(exist_ok=False)
    optical = run / "calibration.json"
    save(optical, {"scope": "Four exposed strict native connected pages. PP-OCR only, original VLM outcomes unread.",
                   "candidate_alphas": ALPHAS, "selected_smallest_common_alpha": alpha, "fields_and_failed_levels": trial,
                   "rule": "Select smallest alpha reading both correct native printed values with the pinned confidence gates "
                           "on every page and label arm. Residual = observed + round(alpha * (raw - observed)), digit guard only.",
                   "source_freeze_sha256": timing.SOURCE_SHA, "geometry_freeze_sha256": timing.GEOMETRY_SHA,
                   "optical_layout_freeze_sha256": timing.OPTICAL_SHA, "gpu_requests": 0})
    deps = {row["path"]: row for root in (timing.SOURCE, timing.OPTICAL, timing.GEOMETRY) for row in read(root / "freeze.json")["files"]}
    kept = {optical, RENDERER, *model_deps, *(p / "freeze.json" for p in (timing.SOURCE, timing.OPTICAL, timing.GEOMETRY))}
    if alpha is None:
        kept.add(Path(copy2(__file__, run / Path(__file__).name)))
        deps.update({str(path): pin(path) for path in kept})
        save(run / "freeze.json", {"files": [deps[key] for key in sorted(deps)]})
        print("No alpha reads both printed values on all four pages", verify_freeze(run), flush=True)
        return
    items, receipts, versions, indexes = pack(run, alpha, rendered, original)
    mp, pp, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "items": items, "alpha": alpha, "training": False,
              "selection": "Four exposed strict TAT-DQA parents. No QA outcomes used to choose the shared dose."})
    save(pp, {"rows": receipts, "runtime": versions, "cpu_packs": COUNTS["qa"], "model_weights_loaded": False,
              "gpu_requests": 0, "qwen3_deepstack_visual_indexes": indexes})
    save(stage, {"study_kind": STUDY, "training": False, "arms": ARMS, "expected_counts": COUNTS,
                 "gate_fixtures": [[items[0]["id"], ARMS[0]], [items[-1]["id"], ARMS[-1]]], "image_slots": 3,
                 "local_visual_k": LOCAL_K, "post_load_seconds": SECONDS, "max_new_tokens": worker.qwen3.CAP,
                 "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": sha(optical)})
    snap = run / "snapshot"
    copytree(timing.SOURCE / "snapshot", snap)
    entry = Path(__file__).resolve()
    for source in sorted(local_sources([entry, RENDERER])):
        dest = snap / "Qwen_vl" / source.relative_to(entry.parents[2])
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, dest)
    kept.update({mp, pp, stage, *(f for f in snap.rglob("*") if f.is_file()), *run.glob("images/*/*.png")})
    deps.update({str(path): pin(path) for path in kept})
    save(run / "freeze.json", {"files": [deps[key] for key in sorted(deps)]})
    checksum, *_ = panel(run)
    guard_timing()
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Connected digit dose alpha={alpha} factorial {COUNTS}: {checksum}", flush=True)


def report(run):
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARMS[0])
    rows = []
    summary = defaultdict(Counter)
    for it in items:
        query = {k: it[k] for k in ("id", "parent", "original_id", "image_order", "printed_number", "other_printed")}
        answers = {}
        for arm, reply in qa[it["id"]].items():
            high = int(arm[4])
            label = arm.split("_", 1)[1]
            role = "target" if it["original_id"] == it["high_fields"][high] else "rival"
            outcome = "incomplete" if reply["truncated"] or not reply["answer"].strip() else prior.qa_score.classify(it, reply["answer"])
            answers[arm] = {"high_digit_role": role, "label": label, "answer": reply["answer"], "classification": outcome}
            summary[f"{role}__{label}"][outcome] += 1
        rows.append({**query, "arms": answers})
    result = run / "analysis/report.json"
    if result.exists():
        raise FileExistsError("Preserving previous factorial results")
    save(result, {"study_kind": STUDY, "alpha": read(run / "manifest.json")["alpha"], "audit": proof,
                  "scope": "Exposed four-page diagnostic, not independent confirmation.", "by_dose_role_and_labels": summary, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        checksum, *_ = panel(run)
        execute_bound(run, checksum, command(run, "worker"), command(run, "report"),
                      "Qwen3 connected numeral dose factorial", post_load_seconds=SECONDS)
