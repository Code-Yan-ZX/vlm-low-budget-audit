"""Run the frozen coordinate-assignment cues on the existing true-digit inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import SOURCE as QWEN_ROOT, local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as digit
from scripts.rres_roi_readout import page_crop_binding_cue_cpu as cue
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as standard
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = cue.ROOT / "tatdqa_slidevqa_page_crop_binding_cue_qwen3_20261203"
PREP_PIN = "a63945f9f27ef8ff599442cd4e692fe7b01d2cd760876d30c5d55c5a01ce23bc"
STUDY = "qwen3_page_crop_assignment_cue_digit_real"
MODULE = "scripts.rres_roi_readout.page_crop_binding_cue_run"
DIGIT_REAL = "digit_real"
ARM = "position_cue_on_digit_real"
COUNTS = {"qa": 192, "gate": 4}
DATASET_COUNTS = {"tatdqa": 144, "slidevqa": 48}
ORDERS = ("as_registered", "reversed")
DEADLINE = 420
TEXT_IDENTITIES = {"input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256"}
LIVE_LAYOUT = tuple(key for key in worker.qwen3.LANGUAGE_LAYOUT if key not in TEXT_IDENTITIES)
STREAMS = ("donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")


def original_streams(original):
    ledger = load_rows(original / "requests.jsonl")
    return {uid: {key: row[key] for key in STREAMS}
            for (kind, uid, arm, _), row in ledger.items() if kind == "qa" and arm == DIGIT_REAL}


def source_panel(prep):
    preparation = verify_freeze(prep)
    study, cpu = read(prep / "design.json"), read(prep / "processor.json")
    if (preparation != PREP_PIN or tuple(study["conditions"]) != cue.CUES or cpu["matched_original_visual_inputs"] != 192
            or cpu["equivalent_cue_packs"] != 576 or not cpu["all_visual_tensors_bitwise_equal"] or cpu["gpu_requests"]
            or cpu["weights_loaded"] or cpu["model_answers_used_to_generate_cues"]):
        raise ValueError("Expected the already frozen CPU equal-token three-cue registry")
    real = {(row["dataset"], row["id"]): row for row in cpu["rows"] if row["visual_condition"] == DIGIT_REAL}
    specs, proofs, references, originals = [], [], [], []
    for dataset, (original_name, _) in cue.SOURCES.items():
        original = cue.ROOT / original_name
        originals.append(original)
        inventory = study["fixed_input_inventory"][dataset]
        if verify_freeze(original) != inventory["source_run_freeze_sha256"]:
            raise ValueError("Original source identity changed after cue construction")
        original_proof = read(original / "processor.json")
        references.append(original_proof)
        vision = original_streams(original)
        cues = {(row["parent"], row["selected_field_id"], row["order"]): row["cue"] for row in inventory["families"]}
        for item in read(original / "manifest.json")["items"]:
            oid, parent, selected, order = (item[key] for key in ("id", "parent", "selected_original_id", "image_order"))
            text = cues[parent, selected, order]
            packets = real[dataset, oid]
            if (item["question"] != packets["original_question"] or item["role"] != packets["field_role"]
                    or order != packets["order"] or item["parent"] != packets["parent"]):
                raise ValueError("A CPU cue receipt lost its original question or physical condition")
            if (digit.classify(item, item["printed_number"]) != "correct"
                    or digit.classify(item, item["other_printed"]) != "other_field"):
                raise ValueError("The original source scorer no longer distinguishes the two printed numerals")
            # Rotate mode ordering with only the frozen original cell ID. Each request remains a stock invocation.
            offset = int(sha256(oid.encode()).hexdigest(), 16) % len(cue.CUES)
            for name in cue.CUES[offset:] + cue.CUES[:offset]:
                uid = f"{oid}/{name}"
                prompt = item["prompt"] + " " + text[name]
                evidence = packets["cue_packets"][name]
                if (evidence["prompt_sha256"] != sha256(prompt.encode()).hexdigest()
                        or any(evidence[key] != value for key, value in packets["old_visual"].items())):
                    raise ValueError("New prompt or image identity differs from the selected frozen cue packet")
                specs.append({**item, "id": uid, "source_cell_id": oid, "dataset": dataset, "cue": name,
                              "prompt": prompt, "arms": {ARM: item["arms"][DIGIT_REAL]}})
                proofs.append({"id": uid, "arms": {ARM: evidence}, "original_visual_streams": vision[oid],
                               "assignment_token_delta_vs_true": packets["changes_vs_true"].get(name, [])})
    if (len(real) != 64 or len(specs) != COUNTS["qa"] or Counter(row["dataset"] for row in specs) != DATASET_COUNTS
            or any(source["runtime"] != references[0]["runtime"] or
                   source["qwen3_deepstack_visual_indexes"] != references[0]["qwen3_deepstack_visual_indexes"]
                   for source in references)):
        raise ValueError("Expected all eight original pages and one stock Qwen3 checkpoint")
    return specs, proofs, references[0], originals


def gates(items):
    first = next(item["id"] for item in items if item["dataset"] == "tatdqa" and item["cue"] == "true")
    last = next(item["id"] for item in reversed(items) if item["dataset"] == "slidevqa" and item["cue"] == "neutral")
    return [[first, ARM], [last, ARM]]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    cells = defaultdict(set)
    for item in items:
        cells[item["source_cell_id"]].add(item["cue"])
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or stage["arms"] != [ARM] or stage["image_slots"] != 3 or stage["local_visual_k"] != [8, 8]
            or len(cells) != 64 or any(names != set(cue.CUES) for names in cells.values())
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != DEADLINE
            or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != gates(items)
            or manifest["preparation_freeze_sha256"] != PREP_PIN or stage["preparation_freeze_sha256"] != PREP_PIN
            or len({item["id"] for item in items}) != COUNTS["qa"]
            or Counter(item["dataset"] for item in items) != DATASET_COUNTS
            or len({item["parent"] for item in items}) != 8
            or proof["cpu_packs"] != COUNTS["qa"] or proof["gpu_requests"] or proof["model_weights_loaded"]
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp)
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen digit_real cue census drifted from the intended 192 QA and four gates")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep):
    items, rows, old_cpu, originals = source_panel(prep)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "training": False, "visual_condition": DIGIT_REAL, "items": items,
              "cue_conditions": cue.CUES, "preparation_freeze_sha256": PREP_PIN,
              "scope": "Equal-token position-assignment intervention on all eight previously exposed parent pages"})
    save(pp, {"rows": rows, "runtime": old_cpu["runtime"], "cpu_packs": len(rows), "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp),
              "qwen3_deepstack_visual_indexes": old_cpu["qwen3_deepstack_visual_indexes"]})
    save(sp, {"study_kind": STUDY, "training": False, "arms": [ARM], "gate_fixtures": gates(items),
              "preparation_freeze_sha256": PREP_PIN, "image_slots": 3, "local_visual_k": [8, 8],
              "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": DEADLINE, "expected_counts": COUNTS,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot/Qwen_vl"
    metric, nav = snap.parent / "metric", snap.parent / "navigation"
    metric.mkdir(parents=True)
    nav.mkdir()
    files = {mp, pp, sp, *(directory / "freeze.json" for directory in (prep, *originals))}
    files.update(Path(copy2(path, metric / path.name)) for path in (originals[0] / "snapshot/metric").iterdir() if path.is_file())
    files.add(Path(copy2(QWEN_ROOT.parent / "docs/RESEARCH_CURRENT.md", nav / "RESEARCH_CURRENT.md")))
    for path in sorted(local_sources([Path(__file__).resolve()])):
        target = snap / path.relative_to(QWEN_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    pinned = {row["path"]: row for directory in (prep, *originals) for row in read(directory / "freeze.json")["files"]}
    pinned.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap, env=dict(environment(snap), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen Qwen3 page-coordinate cue run {digest}, {len(items)} QA, four replay gates, no CUDA", flush=True)


def selection_counts(rows):
    by_role = {}
    for role in ("own", "rival"):
        enrolled = [row for row in rows if row["role"] == role]
        complete = [row for row in enrolled if not any(row["incomplete"].values())]
        counts = {name: sum(row["selected_digit_returned"][name] for row in complete) for name in cue.CUES}
        contrasts = {name: counts["true"] - counts[name] for name in ("reversed", "neutral")}
        by_role[role] = {"registered": len(enrolled), "complete": len(complete), "selected_value_counts": counts,
                         "true_minus_control": contrasts,
                         "classes_by_cue": {name: dict(Counter(row["classes"][name] for row in enrolled)) for name in cue.CUES}}
    return by_role


def sign_pattern(rows):
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[row["parent"], row["selected_original_id"], row["image_order"]][row["role"]] = row
    outcomes = {}
    for (parent, selected, order), by_role in by_pair.items():
        own, rival = (by_role[role] for role in ("own", "rival"))
        if any(any(row["incomplete"].values()) for row in (own, rival)):
            result = None
        else:
            a, b = own["selected_digit_returned"], rival["selected_digit_returned"]
            result = a["true"] and not a["reversed"] and not b["true"] and b["reversed"]
        outcomes.setdefault((parent, selected), {})[order] = result
    return [{"parent": parent, "selected_original_id": selected, "strict_paired_by_order": by_order,
             "strict_both_orders": all(value is True for value in by_order.values())}
            for (parent, selected), by_order in outcomes.items()]


def report(run):
    items, qa, _, _, audited = standard.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM)
    proof = {row["id"]: row for row in read(run / "processor.json")["rows"]}
    by_cell = defaultdict(dict)
    for item in items:
        row = qa[item["id"]][ARM]
        if {key: row[key] for key in STREAMS} != proof[item["id"]]["original_visual_streams"]:
            raise ValueError("A live cue request changed a vision output stream from the original true-digit run")
        by_cell[item["source_cell_id"]][item["cue"]] = (item, row)
    rows = []
    for cell, members in by_cell.items():
        item, ref = members["true"]
        layout = {field: ref[field] for field in (*cue.VISUAL, *LIVE_LAYOUT, *STREAMS)}
        if any(any(row[field] != value for field, value in layout.items()) for _, row in members.values()):
            raise ValueError("Live vision streams or equal-token language geometry changed across cues")
        answers = {name: members[name][1]["answer"] for name in cue.CUES}
        incomplete = {name: row["truncated"] or not row["answer"].strip() for name, (_, row) in members.items()}
        classes = {name: "incomplete" if incomplete[name] else digit.classify(item, answers[name]) for name in cue.CUES}
        desired = "correct" if item["role"] == "own" else "other_field"
        fields = ("dataset", "parent", "question", "original_id", "selected_original_id", "image_order",
                  "role", "printed_number", "other_printed")
        rows.append({"id": cell, **{field: item[field] for field in fields}, "responses": answers, "classes": classes,
                     "incomplete": incomplete, "selected_digit_returned": {name: label == desired for name, label in classes.items()},
                     "selected_value": item["printed_number"] if item["role"] == "own" else item["other_printed"]})
    result = run / "analysis/report.json"
    if result.exists():
        raise FileExistsError("Preserving the existing cue score report")
    save(result, {"study_kind": STUDY, "audit": audited, "scope": read(run / "manifest.json")["scope"],
                  "visual_condition": DIGIT_REAL, "distinct_parents": len({row["parent"] for row in rows}),
                  "live_original_four_stream_receipts": len(items), "cue_groups": len(rows), "rows": rows,
                  "all": selection_counts(rows), "source_split": {name: selection_counts([r for r in rows if r["dataset"] == name])
                                                                   for name in DATASET_COUNTS},
                  "by_parent": {parent: selection_counts([r for r in rows if r["parent"] == parent])
                                for parent in sorted({row["parent"] for row in rows})},
                  "by_order": {order: selection_counts([r for r in rows if r["image_order"] == order]) for order in ORDERS},
                  "same_restored_digit_direction": sign_pattern(rows), "training": False})
    print(f"Qwen3 assignment cue finished {len(items)} matched requests and {len(rows)} scored cue groups", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--prep-dir", type=Path, default=cue.OUT)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.prep_dir.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 coordinate-assignment cues",
                      post_load_seconds=DEADLINE)


if __name__ == "__main__":
    main()
