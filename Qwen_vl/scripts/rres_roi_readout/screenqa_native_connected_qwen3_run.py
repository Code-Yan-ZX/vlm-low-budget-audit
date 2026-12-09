"""Freeze stock connected ScreenQA question and ordinal runs with a repeat-value audit."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_native_connected_qwen3_run as previous
from scripts.rres_roi_readout import screenqa_native_connected_intake as source
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as packing
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = source.source.connected.ROOT
BLIND = ROOT / "cpu_screenqa_native_connected_blind_20261203"
BLIND_SHA = "0a4dd0cc385e7ecc35113381510ffa60d6aca9ea65ec9746395877a7ab82d7f0"
SOURCE_SHA = "d2cd865abf02c155103d88cbf5b028b447f8717ef90de708dddb3ecd13036dc4"
WORKER, RULES = previous.WORKER, previous.RULES
ARMS, ORDERS, K = previous.preflight.ARMS, previous.preflight.ORDERS, previous.preflight.LOCAL_K
STUDY = "screenqa_native_connected_label_values_100k"
MODULE = "scripts.rres_roi_readout.screenqa_native_connected_qwen3_run"
RUNS = {mode: ROOT / f"screenqa_native_connected_{mode}_qwen3_20261203" for mode in previous.COUNTS}
SECS = previous.protocol.SECONDS
TOTAL_K = source.GLOBAL_K + 2 * source.LOCAL_K
# Separate visible Camera field from the original screenshot, independently localized in source OCR.
REPEAT_SOURCE_BOX = (458, 673, 475, 687)


def inputs():
    if (verify_freeze(source.OUT), verify_freeze(BLIND)) != (SOURCE_SHA, BLIND_SHA):
        raise ValueError("The independently reviewed native screenshot freeze changed")
    original = read(source.OUT / "manifest.json")
    visual = read(source.OUT / "views.json")
    blind = read(BLIND / "merged_review.json")
    (pair,), (panel,) = original["pairs"], visual["items"]
    by_blind = {x["blind_id"]: x for x in original["items"]}
    ordered = {x["id"]: x for x in by_blind.values()}
    if (blind["stimuli_sha256"] != sha(source.OUT / "review/batch_01/stimuli.json")
            or blind["accepted_pairs"] != [pair["blind_parent_id"]] or blind["accepted_question_count"] != 2
            or blind["vlm_requests"] or visual["vlm_requests"] or visual["expected_total_visual_k"] != TOTAL_K
            or {x["blind_id"] for x in blind["decisions"]} != set(pair["blind_ids"])
            or any(not x["accepted"] or x["observed_printed_number"] != by_blind[x["blind_id"]]["value"]["text"]
                   for x in blind["decisions"])):
        raise ValueError("Blind decisions do not confirm the exact original question pair")
    return [ordered[x["original_id"]] for x in panel["fields"]], panel


def read_repeat(fields, panel):
    ocr = source.CONNECTED.connected.ocr
    model, deps = ocr.model_files()
    reader = ocr.recognizer(model)
    raw, low = read_rgb(fields[0]["raw"]), read_rgb(panel["context"])
    renderer = source.CONNECTED.connected.frozen_renderer()
    fit = renderer.fitted_size(*raw.size, low.size)
    replay, origin = renderer.canvas(raw, low.size, fit)
    if replay.tobytes() != low.tobytes():
        raise ValueError("The registered whole-screen context does not replay")
    low_box = source.CONNECTED.connected.geometry.project(REPEAT_SOURCE_BOX, raw.size, fit, origin, low.size)
    source_read, low_read = (ocr.witness.transcribe(*reader, image.crop(box))
                             for image, box in ((raw, REPEAT_SOURCE_BOX), (low, low_box)))
    if not ocr.trusted("2", source_read):
        raise ValueError("The independently annotated other Camera count was not transcribed in the original")
    proof = {"repeated_printed_count": "2", "other_role": "Camera", "asked_role": "CameraWithStickers",
             "source_repeat_box_xyxy": REPEAT_SOURCE_BOX, "unchanged_low_context_repeat_box_xyxy": low_box,
             "source_independent_ocr": source_read, "actual_unchanged_low_context_independent_ocr": low_read,
             "actual_unchanged_low_context_ocr_exact": ocr.exact("2", low_read),
             "actual_unchanged_low_context_ocr_exact_confident": ocr.trusted("2", low_read),
             "scope": "Repeated value outside both registered local windows. Same-number provenance remains a sensitivity.",
             "vlm_requests": 0}
    return proof, [*deps, Path(fields[0]["raw"]["path"]), Path(panel["context"]["path"])]


def semantic(fields, panel):
    old = previous.preflight.earlier.STOCK
    if verify_freeze(old) != previous.preflight.earlier.STOCK_SHA:
        raise ValueError("Stock three-image runtime changed")
    expected = read(old / "processor.json")
    processor, config, cls, torch, runtime = WORKER.initialize(expected)
    torch.set_num_threads(4)
    records, proofs, groups = [], [], defaultdict(list)
    context_hashes = set()
    for order, slots in ORDERS.items():
        arrangement = [panel["fields"][index] for index in slots]
        for own, rival in (fields, fields[::-1]):
            prompt = RULES.FIXTURE_PROMPT + "\n" + own["question"] + source.CONNECTED.admission.stock.native.factorial.PROMPT_SUFFIX
            row = {"id": f"{own['id']}/connected/{order}", "parent": own["parent"], "original_id": own["id"],
                   "image_order": order, "question": own["question"], "prompt": prompt, "answers": own["answers"],
                   "rival_official_aliases": rival["answers"], "printed_number": own["value"]["text"],
                   "other_printed": rival["value"]["text"], "armed_field_order": [x["original_id"] for x in arrangement],
                   "strict_two_numbers_only": True, "same_number_source_repeat_sensitivity": True}
            arrays, receipts, specs = {}, {}, {}
            for arm in ARMS:
                views = [panel["context"], *(x["arms"][arm] for x in arrangement)]
                pixels = [read_rgb(view) for view in views]
                pack, proof = WORKER.stock_pack_images(pixels, prompt, processor, config, cls, torch, local_visual_k=K)
                arrays[arm], receipts[arm] = pack.pixel_values.bfloat16(), proof
                specs[arm] = {"views": views, "grid_thw": proof["image_grid_thw"], "actual_visual_k": proof["actual_visual_k"]}
                context_hashes.add(proof["context_bf16_sha256"])
            labels, digits = packing.patch_rows(pixels[0], pixels[1:], arrangement)
            baseline = receipts["low"]
            anchors = sorted(set(range(len(arrays["low"]))) - labels)
            if (any(x["actual_visual_k"] != TOTAL_K or any(x[k] != baseline[k] for k in previous.preflight.LAYOUT)
                    for x in receipts.values())
                    or any(not torch.equal(arrays[a][anchors], arrays["low"][anchors])
                           or torch.equal(arrays[a][sorted(labels)], arrays["low"][sorted(labels)]) for a in ARMS[1:])
                    or classify(row, row["printed_number"]) != "correct"
                    or classify(row, row["other_printed"]) != "other_field"):
                raise ValueError("A label edit changed fixed text, pixel groups, context or unambiguous references")
            records.append({**row, "arms": specs})
            proofs.append({"id": row["id"], "arms": receipts, "allowed_label_patch_rows": sorted(labels),
                           "protected_numeric_patch_rows": sorted(digits),
                           "protected_numeric_bf16_sha256": WORKER.tensor_sha(arrays["low"][sorted(digits)], torch)})
            groups[order].append((specs, {a: r["packed_pixels_sha256"] for a, r in receipts.items()}))
    if len(context_hashes) != 1 or any(x != y for x, y in groups.values()) or torch.cuda.is_initialized():
        raise ValueError("Both original questions must consume identical visuals without CUDA initialization")
    return records, {"rows": proofs, "cpu_packs": 12, "runtime": runtime, "gpu_requests": 0, "model_weights_loaded": False,
                     "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes}


def classify(item, answer):
    stock = RULES.qa_score.classify(item, answer)
    if stock != "other":
        return stock
    normalize = source.CONNECTED.connected.ocr.witness.normalize
    own = {normalize(alias) for alias in item["answers"]}
    rival = {normalize(alias) for alias in item["rival_official_aliases"]}
    if own & rival:
        raise ValueError("The unchanged released exact aliases are ambiguous")
    text = normalize(answer)
    return "correct" if text in own else "other_field" if text in rival else "other"


def panel_loader(run):
    digest = verify_freeze(run)
    manifest, cpu, stage = [read(run / n) for n in ("manifest.json", "processor.json", "stage.json")]
    items, mode = manifest["items"], manifest["mode"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["mode"] != mode
            or stage["blind_freeze_sha256"] != BLIND_SHA or stage["preparation_freeze_sha256"] != SOURCE_SHA
            or stage["expected_counts"] != previous.COUNTS[mode] or stage["gate_fixtures"] != RULES.gates(items)
            or stage["image_slots"] != 3 or tuple(stage["local_visual_k"]) != K or tuple(stage["arms"]) != ARMS
            or stage["manifest_sha256"] != sha(run / "manifest.json") or cpu["manifest_sha256"] != stage["manifest_sha256"]
            or stage["processor_report_sha256"] != sha(run / "processor.json") or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or cpu["cpu_packs"] != previous.COUNTS[mode]["qa"] or len(items) * len(ARMS) != cpu["cpu_packs"]
            or [item["id"] for item in items] != [row["id"] for row in cpu["rows"]]):
        raise ValueError("The stock ScreenQA frozen run contract changed")
    return digest, stage, items, cpu, ()


def command(run, mode):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def freeze(run, mode):
    fields, visual = inputs()
    pin_prior = ()
    if mode == "qa":
        items, cpu = semantic(fields, visual)
        repeat, extra = read_repeat(fields, visual)
    else:
        qa = RUNS["qa"]
        _, stage, original, saved, _ = panel_loader(qa)
        if stage["mode"] != "qa":
            raise ValueError("Ordinal requires the already frozen same-visual QA panel")
        items, rows = previous.ordinal(original, saved)
        for row in items:
            row["same_number_source_repeat_sensitivity"] = True
        cpu = {**saved, "rows": rows, "cpu_packs": len(rows) * len(ARMS)}
        repeat, extra = read(qa / "source_repeat_ocr.json"), [qa / "source_repeat_ocr.json", qa / "freeze.json"]
        pin_prior = tuple(read(qa / "freeze.json")["files"])
    run.mkdir(exist_ok=False)
    m, p, s, repeat_path = [run / n for n in ("manifest.json", "processor.json", "stage.json", "source_repeat_ocr.json")]
    save(repeat_path, repeat)
    save(m, {"items": items, "mode": mode, "study_kind": STUDY, "training": False, "source_repeat_is_sensitivity": True,
             "native_original_rico": True, "frozen_independent_review": BLIND_SHA})
    save(p, {**cpu, "manifest_sha256": sha(m)})
    save(s, {"study_kind": STUDY, "mode": mode, "training": False, "arms": ARMS, "image_slots": 3,
             "local_visual_k": K, "gate_fixtures": RULES.gates(items), "expected_counts": previous.COUNTS[mode],
             "max_new_tokens": WORKER.qwen3.CAP, "post_load_seconds": SECS, "manifest_sha256": sha(m),
             "processor_report_sha256": sha(p), "preparation_freeze_sha256": SOURCE_SHA, "blind_freeze_sha256": BLIND_SHA})
    snapshot = run / "snapshot/Qwen_vl"
    old = previous.preflight.earlier.STOCK
    copytree(old / "snapshot", snapshot.parent)
    base = Path(__file__).resolve().parents[2]
    for f in sorted(local_sources([Path(__file__).resolve()])):
        dest = snapshot / f.relative_to(base)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(f, dest)
    roots = (source.OUT, BLIND, old)
    pins = {row["path"]: row for root in roots for row in read(root / "freeze.json")["files"]}
    pins.update({row["path"]: row for row in pin_prior})
    files = {m, p, s, repeat_path, *extra, *(r / "freeze.json" for r in roots),
             *(f for f in snapshot.parent.rglob("*") if f.is_file())}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest, *_ = panel_loader(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print("ScreenQA native connected", mode, previous.COUNTS[mode], digest, flush=True)


def report(run):
    reader = previous.audit
    items, qa, _, _, ledger = reader.audit(run, panel_loader=panel_loader, require_untruncated=False, layout_reference_arm="low")
    mode = read(run / "manifest.json")["mode"]
    scoring = classify if mode == "qa" else RULES.transcription_class
    rows = []
    for item in items:
        direct = qa[item["id"]]
        classes, numeric = {}, {}
        for arm, row in direct.items():
            no_final = row["truncated"] or not row["answer"].strip()
            classes[arm] = "incomplete" if no_final else scoring(item, row["answer"])
            if mode == "qa":
                numeric[arm] = "incomplete" if no_final else RULES.qa_score.classify(item, row["answer"])
        rows.append({**{k: v for k, v in item.items() if k != "arms"}, "classes": classes,
                     "stock_numeric_classes": numeric, "responses": {a: v["answer"] for a, v in direct.items()}})
    save(run / "analysis/report.json", {"study_kind": STUDY, "mode": mode, "audit": ledger, "rows": rows,
                "counts_by_arm": {arm: dict(Counter(x["classes"][arm] for x in rows)) for arm in ARMS},
                "repeat_value_provenance_sensitivity": read(run / "source_repeat_ocr.json")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=RUNS, default="qa")
    cli.add_argument("--run-dir", type=Path)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    root = (args.run_dir or RUNS[args.mode]).resolve()
    if args.freeze_only:
        freeze(root, args.mode)
    elif args.cpu_entrance:
        WORKER.cpu_entrance(root, panel_loader=panel_loader)
    elif args.worker:
        WORKER.execute(root, panel_loader=panel_loader)
    elif args.report:
        report(root)
    else:
        digest, stage, *_ = panel_loader(root)
        execute_bound(root, digest, command(root, "worker"), command(root, "report"),
                      f"Qwen3 ScreenQA connected field {stage['mode']}", post_load_seconds=SECS)
