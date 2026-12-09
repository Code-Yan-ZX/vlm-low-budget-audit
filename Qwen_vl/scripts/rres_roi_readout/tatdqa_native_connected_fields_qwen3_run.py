"""Run CPU-frozen, connected native label/value crops at the matched 98-token budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


PREP = joint.ROOT / "cpu_tatdqa_native_connected_fields_qwen3_preflight_20261203"
PREP_SHA = "96beae84c4452d5246bc39279d75c9bf63bc8103e0f41dbaf9695c7c9f473ad9"
RUN = joint.ROOT / "tatdqa_native_connected_fields_qwen3_20261203"
TRANSCRIBE_RUN = joint.ROOT / "tatdqa_native_connected_fields_transcribe_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.tatdqa_native_connected_fields_qwen3_run"
STUDY = "tatdqa_native_connected_label_values_98k"
ARMS, LOCAL_K = prior.ARMS, (14, 14)
COUNTS = prior.COUNTS
SECONDS = 280
PROMPT = ("The first image is the whole page. Read the main printed numeral from the second image and then "
          "the main printed numeral from the third image. Return only those two numerals in that order, "
          "with a vertical bar between them.")
EXACT_VISUAL = ("image_grid_thw", "actual_visual_k", "image_slots", "image_wh", "pixel_values_shape",
                "packed_pixels_sha256", "roi_bf16_sha256", "context_bf16_sha256", "rgb_sha256",
                "visual_token_positions_sha256")


def transcribe(items, cpu):
    processor, config, cls, torch, _ = worker.initialize(cpu)
    torch.set_num_threads(4)
    families = defaultdict(list)
    original = {item["original_id"]: item["printed_number"] for item in items}
    receipts = {row["id"]: row for row in cpu["rows"]}
    for item in items:
        families[item["parent"], item["image_order"]].append(item)
    rows, proofs = [], []
    for (parent, order), questions in families.items():
        one, two = questions
        if one["arms"] != two["arms"] or one["armed_field_order"] != two["armed_field_order"]:
            raise ValueError("Both semantic questions must use the same connected visuals")
        proof = {}
        for arm, stimulus in one["arms"].items():
            images = [read_rgb(image) for image in stimulus["views"]]
            _, witness = worker.stock_pack_images(images, PROMPT, processor, config, cls, torch, local_visual_k=LOCAL_K)
            if any(witness[key] != receipts[item["id"]]["arms"][arm][key]
                   for item in questions for key in EXACT_VISUAL):
                raise ValueError("The ordinal prompt changed the connected visual evidence")
            proof[arm] = witness
        uid = f"{parent}/connected-transcribe/{order}"
        rows.append({"id": uid, "parent": parent, "image_order": order, "prompt": PROMPT, "arms": one["arms"],
                     "strict_two_numbers_only": one["strict_two_numbers_only"],
                     "original_qa_ids": [q["id"] for q in questions],
                     "ordered_printed_values": [original[field] for field in one["armed_field_order"]]})
        proofs.append({"id": uid, "arms": proof, "semantic_visual_inputs_equal": True})
    if len(rows) != 10 or torch.cuda.is_initialized():
        raise ValueError("The 10 parent/order probes are incomplete or the CPU path initialized CUDA")
    return rows, proofs


def panel(run):
    checksum = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, cpu, stage = map(read, (mp, pp, sp))
    mode, items = manifest["mode"], manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["preflight_sha256"] != PREP_SHA or stage["preparation_freeze_sha256"] != PREP_SHA
            or stage["mode"] != mode or tuple(stage["arms"]) != ARMS or stage["image_slots"] != 3
            or stage["local_visual_k"] != list(LOCAL_K) or stage["expected_counts"] != COUNTS[mode]
            or stage["gate_fixtures"] != prior.gates(items) or stage["post_load_seconds"] != SECONDS
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or cpu["manifest_sha256"] != sha(mp)
            or cpu["gpu_requests"] or cpu["model_weights_loaded"] or cpu["cpu_packs"] != COUNTS[mode]["qa"]
            or len(items) * len(ARMS) != COUNTS[mode]["qa"] or len({item["parent"] for item in items}) != 5
            or len({item["parent"] for item in items if item["strict_two_numbers_only"]}) != 4
            or [item["id"] for item in items] != [row["id"] for row in cpu["rows"]]):
        raise ValueError("Frozen connected-field QA or ordinal specification changed")
    return checksum, stage, items, cpu, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, source, mode):
    if verify_freeze(prep) != PREP_SHA or verify_freeze(source) != prior.JOINT_SHA or run.exists():
        raise ValueError("The exact precursor receipts and new destination are required")
    manifest, cpu = [read(prep / key) for key in ("manifest.json", "processor.json")]
    items, rows = manifest["items"], cpu["rows"]
    if mode == "transcribe":
        items, rows = transcribe(items, cpu)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {**manifest, "items": items, "mode": mode, "study_kind": STUDY, "training": False,
              "preflight_sha256": PREP_SHA, "scope": "Four strict exposed pages and one separately reported sensitivity page."})
    save(pp, {**cpu, "rows": rows, "cpu_packs": len(rows) * len(ARMS), "manifest_sha256": sha(mp), "model_weights_loaded": False})
    save(sp, {"study_kind": STUDY, "mode": mode, "training": False, "arms": ARMS, "gate_fixtures": prior.gates(items),
              "expected_counts": COUNTS[mode], "image_slots": 3, "local_visual_k": LOCAL_K, "post_load_seconds": SECONDS,
              "max_new_tokens": worker.qwen3.CAP, "preparation_freeze_sha256": PREP_SHA,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    script = Path(__file__).resolve()
    package = script.relative_to(script.parents[2]).parent
    prior_file = Path(prior.__file__).name
    frozen_prior = prior.RUN / "snapshot/Qwen_vl" / package / prior_file
    for path in (script, frozen_prior):
        copy2(path, snap / "Qwen_vl" / package / path.name)
    added = {mp, pp, sp, prep / "freeze.json", source / "freeze.json", frozen_prior,
             *(p for p in snap.rglob("*") if p.is_file())}
    pinned = {row["path"]: row for row in read(prep / "freeze.json")["files"]}
    pinned.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen connected native {mode}: {COUNTS[mode]}, {checksum}", flush=True)


def report(run):
    items, qa, _, _, verified = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=prior.LOW)
    mode = read(run / "manifest.json")["mode"]
    classify = prior.qa_score.classify if mode == "qa" else prior.transcription_class
    rows = []
    for item in items:
        results = qa[item["id"]]
        classes = {arm: "incomplete" if row["truncated"] or not row["answer"].strip() else classify(item, row["answer"])
                   for arm, row in results.items()}
        rows.append({**{key: val for key, val in item.items() if key != "arms"}, "classes": classes,
                     "responses": {arm: row["answer"] for arm, row in results.items()}})
    subsets = {"four_strict": [r for r in rows if r["strict_two_numbers_only"]],
               "one_sensitivity_with_intermediate_numeric_rows": [r for r in rows if not r["strict_two_numbers_only"]]}
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving the previous connected field report")
    save(target, {"study_kind": STUDY, "mode": mode, "audit": verified, "rows": rows,
                  "by_subset": {key: {arm: dict(Counter(r["classes"][arm] for r in group)) for arm in ARMS}
                                for key, group in subsets.items()}})
    print(f"Connected native {mode}: {len(items) * len(ARMS)} stock audited requests", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--prep", type=Path, default=PREP)
    cli.add_argument("--source", type=Path, default=joint.RUN)
    cli.add_argument("--mode", choices=tuple(COUNTS), default="qa")
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = (args.run_dir or (RUN if args.mode == "qa" else TRANSCRIBE_RUN)).resolve()
    if args.freeze_only:
        freeze(run, args.prep.resolve(strict=True), args.source.resolve(strict=True), args.mode)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        checksum, stage, *_ = panel(run)
        execute_bound(run, checksum, command(run, "worker"), command(run, "report"),
                      f"Qwen3 connected native field {stage['mode']}", post_load_seconds=SECONDS)
