"""Independently transcribe both restored numeral views in displayed order."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as score
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as standard
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = joint.ROOT / "tatdqa_joint_digit_transcribe_qwen3_20261203"
SOURCE_PIN = "333cb696c06ff1ab7d90fb3155e92234a70e2431e4e3c7744398957279d9bf18"
MODULE = "scripts.rres_roi_readout.tatdqa_joint_digit_transcribe_run"
STUDY = "tatdqa_qwen3_joint_digit_ordinal_transcription"
ARM = "both_digit_real"
COUNTS = {"qa": 24, "gate": 4}
SECONDS = 180
PROMPT = ("The first image is the whole page. Read the main printed numeral from the second image and then "
          "the main printed numeral from the third image. Return only the two numerals in that order with a vertical bar between them.")
VISUAL = ("image_grid_thw", "actual_visual_k", "image_slots", "image_wh", "pixel_values_shape", "packed_pixels_sha256",
          "roi_bf16_sha256", "context_bf16_sha256", "rgb_sha256", "visual_token_positions_sha256")


def gates(items):
    return [[items[0]["id"], ARM], [items[-1]["id"], ARM]]


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["frozen_joint_qa_sha256"] != SOURCE_PIN or stage["preparation_freeze_sha256"] != SOURCE_PIN
            or stage["arms"] != [ARM] or stage["image_slots"] != 3 or stage["local_visual_k"] != [8, 8]
            or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != gates(items)
            or set(Counter(item["parent"] for item in items).values()) != {2} or len(items) != COUNTS["qa"]
            or len({item["id"] for item in items}) != COUNTS["qa"] or any(item["prompt"] != PROMPT for item in items)
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp) or stage["processor_report_sha256"] != sha(pp)
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or proof["gpu_requests"] or proof["model_weights_loaded"] or proof["cpu_packs"] != COUNTS["qa"]
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen both-numeral readout panel changed")
    return digest, stage, items, proof, ()


def freeze(run, source):
    source_pin, _, old_items, old_proof, _ = joint.panel(source)
    if source_pin != SOURCE_PIN:
        raise ValueError("Expected the independently frozen joint-digit QA phase")
    p, c, cls, torch, versions = worker.initialize(old_proof)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    source_proof = {row["id"]: row for row in old_proof["rows"]}
    references = {row["original_id"]: row["printed_number"] for row in old_items}
    pairs = defaultdict(list)
    for row in old_items:
        pairs[row["parent"], row["image_order"]].append(row)
    selected, packets = [], []
    for (parent, order), family in pairs.items():
        first, second = family
        if first["arms"][joint.REAL] != second["arms"][joint.REAL] or first["armed_field_order"] != second["armed_field_order"]:
            raise ValueError("The source QA pair did not share the same joint numeric input")
        images = first["arms"][joint.REAL]["views"]
        fields = first["armed_field_order"]
        printed = [references[field] for field in fields]
        own, peer = (source_proof[item["id"]] for item in family)
        live, new_chunks = joint.pack(images, PROMPT, cfg)
        native = own["arms"][joint.REAL]
        if (any(live[key] != native[key] for key in VISUAL)
                or new_chunks != own["local_and_context_bf16_sha256"][joint.REAL]
                or new_chunks != peer["local_and_context_bf16_sha256"][joint.REAL]
                or len(set(printed)) != 2 or any(score.numeric(value, "") is None for value in printed)):
            raise ValueError("The new transcription prompt altered the exact joint-QA visual input")
        uid = f"{parent}/joint-transcribe/{order}"
        selected.append({"id": uid, "parent": parent, "order": order, "prompt": PROMPT, "ordered_original_ids": fields,
                         "ordered_printed_values": printed, "source_joint_qa_ids": [item["id"] for item in family],
                         "arms": {ARM: first["arms"][joint.REAL]}})
        packets.append({"id": uid, "arms": {ARM: live}, "local_and_context_bf16_sha256": new_chunks, "matches_joint_qa": True})
    if torch.cuda.is_initialized() or len(selected) != 24:
        raise ValueError("Joint ordinal-transcription roster incomplete or CPU preflight initialized CUDA")
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "training": False, "frozen_joint_qa_sha256": SOURCE_PIN, "items": selected,
              "scope": "All 12 admitted pages and both orders. This separate ordinal probe cannot change QA inclusion.",
              "scoring": "Two complete numeric strings divided by a vertical bar or newline. Preserve order and exact numeric identity."})
    save(pp, {"rows": packets, "runtime": versions, "cpu_packs": len(packets), "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp),
              "qwen3_deepstack_visual_indexes": c.vision_config.deepstack_visual_indexes})
    save(sp, {"study_kind": STUDY, "training": False, "arms": [ARM], "gate_fixtures": gates(selected),
              "expected_counts": COUNTS, "image_slots": 3, "local_visual_k": [8, 8],
              "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS, "preparation_freeze_sha256": SOURCE_PIN,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    added = {mp, pp, sp, source / "freeze.json", *(path for path in snap.rglob("*") if path.is_file())}
    deps = {row["path"]: row for row in read(source / "freeze.json")["files"]}
    deps.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [deps[key] for key in sorted(deps)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen 24 ordinal transcription packets and four gates: {digest}", flush=True)


def parse(answer):
    clean = answer.strip()
    chunks = clean.split("|") if "|" in clean else clean.splitlines()
    if len(chunks) != 2:
        return None
    numbers = [score.numeric(text, "") for text in chunks]
    return numbers if all(value is not None for value in numbers) else None


def report(run):
    items, qa, _, _, audit = standard.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM)
    parents, rows = defaultdict(dict), []
    for item in items:
        response = qa[item["id"]][ARM]
        parsed = parse(response["answer"])
        expected = [score.numeric(value, "") for value in item["ordered_printed_values"]]
        if response["truncated"] or not response["answer"].strip():
            label = "incomplete"
        elif parsed is None:
            label = "unparsed"
        elif parsed == expected:
            label = "both_correct_in_order"
        elif parsed == expected[::-1]:
            label = "exact_reversal"
        elif [parsed[0], parsed[0]] == parsed and parsed[0] in expected:
            label = "one_registered_value_repeated"
        else:
            label = "different_pair"
        fields = ("id", "parent", "order", "ordered_original_ids", "ordered_printed_values", "source_joint_qa_ids")
        rows.append({**{key: item[key] for key in fields}, "response": response["answer"], "classification": label,
                     "ordered_individual_correct": [value == target for value, target in zip(parsed, expected, strict=True)]
                     if parsed is not None and not response["truncated"] else None})
        parents[item["parent"]][item["order"]] = label
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving the existing readout report")
    result = {"study_kind": STUDY, "audit": audit, "training": False, "scope": read(run / "manifest.json")["scope"],
              "scoring": read(run / "manifest.json")["scoring"], "rows": rows, "parents": dict(parents),
              "class_counts": dict(Counter(row["classification"] for row in rows)),
              "both_values_correct_in_both_orders": sum(all(value == "both_correct_in_order" for value in orders.values())
                                                       for orders in parents.values())}
    save(target, result)
    print("TAT-DQA both-numeral transcription", result["class_counts"], flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--source", type=Path, default=joint.RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 both-digit ordinal transcription", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
