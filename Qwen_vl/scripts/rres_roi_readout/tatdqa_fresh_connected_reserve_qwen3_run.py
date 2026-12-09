"""Freeze the independently blinded strict connected-field reserve page."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields as optical
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields_qwen3_preflight as cpu
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields_qwen3_run as shared
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as ordinal
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = joint.ROOT
INTAKE = ROOT / "cpu_tatdqa_connected_native_reserve_intake_20261203_v2"
BLIND = ROOT / "cpu_tatdqa_connected_native_reserve_blind_20261203"
PREP = ROOT / "cpu_tatdqa_fresh_connected_native_reserve_qwen3_preflight_20261203"
RUNS = {"qa": ROOT / "tatdqa_fresh_connected_native_reserve_qwen3_20261203",
        "transcribe": ROOT / "tatdqa_fresh_connected_native_reserve_transcribe_qwen3_20261203"}
MODULE = "scripts.rres_roi_readout.tatdqa_fresh_connected_reserve_qwen3_run"
STUDY = "tatdqa_independent_reserve_strict_connected_only_98k"
INTAKE_SHA = "2ebf795be39ba4d6afedd0ee1d471dc9cd5a398d5c6af8c66a588c1288dacf9d"
BLIND_SHA = "8032dcd6bb11587a7a4bab2ae8d8c65bde9127fa8345e9bcb52661659a376cb6"
COUNTS = {"qa": {"qa": 12, "gate": 4}, "transcribe": {"qa": 6, "gate": 4}}


def bound_pair():
    if verify_freeze(INTAKE) != INTAKE_SHA or verify_freeze(BLIND) != BLIND_SHA:
        raise ValueError("Changed independently blinded source")
    review = read(BLIND / "merged_review.json")
    public = INTAKE / "review/batch_01/stimuli.json"
    source = read(INTAKE / "manifest.json")
    pair = source["items"]
    printed = {row["blind_id"]: row["value"]["text"] for row in pair}
    approved = {row["blind_id"]: row["observed_printed_number"] for row in review["decisions"] if row["accepted"]}
    if (source["vlm_requests"] or review["vlm_requests"] or review["stimuli_sha256"] != sha(public)
            or len(pair) != 2 or approved != printed or review["accepted_question_count"] != 2
            or {row["blind_parent_id"] for row in pair} != set(review["accepted_pairs"])
            or pair[0]["raw"] != pair[1]["raw"] or pair[0]["official_ocr_words"] != pair[1]["official_ocr_words"]):
        raise ValueError("Blind direct-answer observations or original pair membership disagree")
    return pair


def make_studies(pair, context, crops, cfg):
    manifest = {mode: [] for mode in COUNTS}
    receipts = {mode: [] for mode in COUNTS}
    for order, indices in joint.original.ORDERS.items():
        ordered = [crops[i] for i in indices]
        views = {arm: [context, *(crop["arms"][arm] for crop in ordered)] for arm in prior.ARMS}
        common = {"parent": pair[0]["parent"], "image_order": order, "strict_two_numbers_only": True,
                  "armed_field_order": [pair[i]["id"] for i in indices]}
        qa_proofs = []
        for i, field in enumerate(pair):
            prompt = f"{prior.FIXTURE_PROMPT}\n{field['question']}\nAnswer the question using a single word or phrase."
            witness, physical = cpu.stock(views, ordered, prompt, cfg)
            qa_proofs.append(witness)
            arms = {arm: {"views": views[arm], "grid_thw": row["image_grid_thw"], "actual_visual_k": 98}
                    for arm, row in witness.items()}
            uid = f"{field['id']}/connected-reserve/{order}"
            record = {**common, "id": uid, "original_id": field["id"], "question": field["question"], "prompt": prompt,
                      "answers": field["answers"], "printed_number": field["value"]["text"],
                      "other_printed": pair[1 - i]["value"]["text"], "arms": arms}
            if (prior.qa_score.classify(record, record["printed_number"]) != "correct"
                    or prior.qa_score.classify(record, record["other_printed"]) != "other_field"):
                raise ValueError("Official aliases do not uniquely match the human-verified values")
            manifest["qa"].append(record)
            receipts["qa"].append({"id": uid, "arms": witness, **physical})
        uid = f"{pair[0]['parent']}/connected-reserve-transcribe/{order}"
        witness, physical = cpu.stock(views, ordered, ordinal.PROMPT, cfg)
        if any(witness[arm][key] != qa[arm][key] for qa in qa_proofs for arm in prior.ARMS for key in ordinal.EXACT_VISUAL):
            raise ValueError("Original QA and ordinal prompt have different visual arrays")
        manifest["transcribe"].append({**common, "id": uid, "prompt": ordinal.PROMPT, "arms": arms,
                                      "ordered_printed_values": [pair[i]["value"]["text"] for i in indices]})
        receipts["transcribe"].append({"id": uid, "arms": witness, **physical})
    return manifest, receipts


def prepare(out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = optical.geometry.compat_file_digest
    pair = bound_pair()
    _, _, _, stock, _ = joint.panel(joint.RUN)
    p, c, cls, torch, versions = worker.initialize(stock)
    torch.set_num_threads(4)
    raw = read_rgb(pair[0]["raw"])
    grid_h, grid_w = pair[0]["geometry"]["context_grid_hw"]
    if (grid_h, grid_w) != (10, 7):
        raise ValueError("Unexpected context grid for the qualified reserve page")
    renderer = optical.frozen_renderer()
    wh = (grid_w * 32, grid_h * 32)
    fit = renderer.fitted_size(*raw.size, wh)
    context, offset = renderer.canvas(raw, wh, fit)
    model, deps = optical.ocr.model_files()
    physical, patches = optical.try_case(pair, "original_registered_qualifiers", raw, context,
                                         {"context_fitted_wh": fit, "context_origin_xy": offset}, renderer,
                                         optical.ocr.recognizer(model))
    if not physical["strict_alphabetic_two_values_only"] or len(patches) != 2:
        raise ValueError("The independent original strict optical witness did not replay")
    out.mkdir(exist_ok=False)
    images = out / "images"
    images.mkdir()
    context_spec = optical.native.view_spec(context, "whole_context", images / "context.png", 16)
    crops = []
    for index, (proof, variants) in enumerate(patches):
        specs = {arm: optical.native.view_spec(image, f"connected_field_{index}", images / f"{index}_{arm}.png", 16)
                 for arm, image in variants.items()}
        crops.append({"arms": specs, "label_support_xyxy": proof["label_support_xyxy"],
                      "numeric_keep_xyxy": proof["digit_support_xyxy"]})
    planned, records = make_studies(pair, context_spec, crops, (p, c, cls, torch))
    if torch.cuda.is_initialized():
        raise ValueError("CPU preparation unexpectedly initialized CUDA")
    mp, pp, op = (out / name for name in ("manifest.json", "processor.json", "optical.json"))
    save(mp, {"studies": planned, "scope": "One fresh independently blind-admitted native strict reserve page",
              "actual_visual_k": 98, "vlm_requests": 0, "intake_sha256": INTAKE_SHA, "blind_sha256": BLIND_SHA})
    save(pp, {"studies": records, "runtime": versions, "gpu_requests": 0, "model_weights_loaded": False,
              "qwen3_deepstack_visual_indexes": c.vision_config.deepstack_visual_indexes})
    save(op, physical)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    inputs = {Path(row["path"]): row for root in (INTAKE, BLIND) for row in read(root / "freeze.json")["files"]}
    extra = (mp, pp, op, snapshot, INTAKE / "freeze.json", BLIND / "freeze.json", joint.RUN / "freeze.json",
             optical.RENDERER, *images.glob("*.png"), *deps)
    inputs.update({path: pin(path) for path in extra})
    save(out / "freeze.json", {"files": [inputs[path] for path in sorted(inputs)]})
    print("Strict reserve CPU geometry and packs", verify_freeze(out), flush=True)


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, processor, stage = map(read, (mp, pp, sp))
    mode, items = manifest["mode"], manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["mode"] != mode
            or manifest["training"] or stage["training"] or manifest["intake_sha256"] != INTAKE_SHA
            or manifest["blind_sha256"] != BLIND_SHA or processor["gpu_requests"] or processor["model_weights_loaded"]
            or len({row["parent"] for row in items}) != 1 or not all(row["strict_two_numbers_only"] for row in items)
            or [row["id"] for row in items] != [row["id"] for row in processor["rows"]]
            or stage["image_slots"] != 3 or stage["local_visual_k"] != shared.LOCAL_K or tuple(stage["arms"]) != prior.ARMS
            or stage["expected_counts"] != COUNTS[mode] or stage["gate_fixtures"] != prior.gates(items)
            or len(items) * len(prior.ARMS) != COUNTS[mode]["qa"] or processor["cpu_packs"] != COUNTS[mode]["qa"]
            or stage["post_load_seconds"] != shared.SECONDS or stage["max_new_tokens"] != worker.qwen3.CAP
            or sha(mp) != stage["manifest_sha256"] or sha(mp) != processor["manifest_sha256"]
            or sha(pp) != stage["processor_report_sha256"]):
        raise ValueError("Changed strict reserve scope or CPU freeze identities")
    return digest, stage, items, processor, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, mode):
    prep_sha = verify_freeze(prep)
    source, cpu_data = [read(prep / name) for name in ("manifest.json", "processor.json")]
    if source["intake_sha256"] != INTAKE_SHA or source["blind_sha256"] != BLIND_SHA or source["vlm_requests"]:
        raise ValueError("Unexpected prospective source custody")
    items = source["studies"][mode]
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {**{key: val for key, val in source.items() if key != "studies"}, "items": items, "mode": mode,
              "study_kind": STUDY, "training": False})
    save(pp, {**{key: val for key, val in cpu_data.items() if key != "studies"}, "rows": cpu_data["studies"][mode],
              "cpu_packs": COUNTS[mode]["qa"], "manifest_sha256": sha(mp)})
    save(sp, {"study_kind": STUDY, "mode": mode, "training": False, "arms": prior.ARMS, "gate_fixtures": prior.gates(items),
              "expected_counts": COUNTS[mode], "image_slots": 3, "local_visual_k": shared.LOCAL_K,
              "post_load_seconds": shared.SECONDS, "max_new_tokens": worker.qwen3.CAP, "preparation_freeze_sha256": prep_sha,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(prior.RUN / "snapshot", snap)
    entry = Path(__file__).resolve()
    for source in sorted(local_sources([entry])):
        target = snap / "Qwen_vl" / source.relative_to(entry.parents[2])
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, target)
    deps = {row["path"]: row for row in read(prep / "freeze.json")["files"]}
    added = {mp, pp, sp, prep / "freeze.json", *(p for p in snap.rglob("*") if p.is_file())}
    deps.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [deps[key] for key in sorted(deps)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Fresh strict connected reserve {mode}: {digest}", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--prep", type=Path, default=PREP)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--mode", choices=tuple(COUNTS), default="qa")
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("prepare-only", "freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = (args.run_dir or RUNS[args.mode]).resolve()
    if args.prepare_only:
        prepare(args.prep.resolve())
    elif args.freeze_only:
        freeze(run, args.prep.resolve(strict=True), args.mode)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        shared.score(run, panel_loader=panel)
    else:
        digest, stage, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      f"Qwen3 fresh connected strict reserve {stage['mode']}", post_load_seconds=shared.SECONDS)
