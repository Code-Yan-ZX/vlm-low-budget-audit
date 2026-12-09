"""Freeze the exact-visual-input ordered numeral probe for the connected dose factorial."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_connected_dose_factorial_qwen3_run as factorial
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as ordinal
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = factorial.RUN.with_name("tatdqa_connected_dose_factorial_transcribe_qwen3_20261203")
SOURCE_SHA = "ddb1226f087b155984322f1eac41950cc38d2b55641f9fbce80f0f944b43c1c3"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_dose_factorial_transcribe_qwen3_run"
STUDY = "tatdqa_connected_dose_ordered_numeral_readout_exact_visual_inputs"
ARMS, LOCAL_K = factorial.ARMS, factorial.LOCAL_K
COUNTS, SECONDS = {"qa": 48, "gate": 4}, 210
STREAMS = ("donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
VISUAL = ordinal.EXACT_VISUAL


def probes(source_items, source_proof):
    p, c, cls, torch, versions = worker.initialize(source_proof)
    torch.set_num_threads(4)
    numbers = {row["original_id"]: row["printed_number"] for row in source_items}
    lookup = {row["id"]: row["arms"] for row in source_proof["rows"]}
    by_group = defaultdict(list)
    for item in source_items:
        by_group[item["parent"], item["image_order"]].append(item)
    selected, receipts = [], []
    for (parent, order), pair in by_group.items():
        factorial.guard_timing()
        first, second = pair
        if (first["arms"] != second["arms"] or first["high_fields"] != second["high_fields"]
                or first["armed_field_order"] != second["armed_field_order"]
                or set(first["armed_field_order"]) != {q["original_id"] for q in pair}):
            raise ValueError("The source original questions have different visual variants or reference order")
        proofs, cells = {}, {}
        for arm in ARMS:
            visual = first["arms"][arm]
            _, proof = worker.stock_pack_images([read_rgb(x) for x in visual["views"]], ordinal.PROMPT,
                                                 p, c, cls, torch, local_visual_k=LOCAL_K)
            if proof["actual_visual_k"] != 98 or any(proof[key] != lookup[item["id"]][arm][key]
                                                    for item in pair for key in VISUAL):
                raise ValueError("A probe prompt altered a canonical factorial visual input")
            proofs[arm] = proof
            owner, state = arm.split("_", 1)
            cells[arm] = {"parent": parent, "image_order": order, "high_field_index": int(owner[4:]), "label_state": state,
                          "high_original_id": first["high_fields"][int(owner[4:])]}
        if any(proof[key] != proofs[ARMS[0]][key] for proof in proofs.values() for key in prior.LAYOUT):
            raise ValueError("Numeral probes do not share matched visual and language geometry within a group")
        uid = f"{parent}/connected-dose-transcribe/{order}"
        selected.append({"id": uid, "parent": parent, "image_order": order, "prompt": ordinal.PROMPT,
                         "armed_field_order": first["armed_field_order"], "high_fields": first["high_fields"],
                         "ordered_printed_values": [numbers[q] for q in first["armed_field_order"]],
                         "source_qa_ids": [item["id"] for item in pair], "canonical_cells": cells, "arms": first["arms"]})
        receipts.append({"id": uid, "arms": proofs, "equals_both_semantic_qa_view_packets": True})
    if len(selected) != 8 or torch.cuda.is_initialized():
        raise ValueError("Expected eight parent-order groups and CPU-only preparation")
    return selected, receipts, versions, c.vision_config.deepstack_visual_indexes


def gates(items):
    return [[items[0]["id"], ARMS[0]], [items[-1]["id"], ARMS[-1]]]


def panel(run):
    checksum = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["source_run_sha256"] != SOURCE_SHA or stage["preparation_freeze_sha256"] != SOURCE_SHA
            or manifest["alpha"] != .5 or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != gates(items)
            or tuple(stage["arms"]) != ARMS or stage["image_slots"] != 3 or stage["local_visual_k"] != list(LOCAL_K)
            or stage["post_load_seconds"] != SECONDS or stage["max_new_tokens"] != worker.qwen3.CAP
            or len(items) * len(ARMS) != COUNTS["qa"] or set(Counter(row["parent"] for row in items).values()) != {2}
            or proof["cpu_packs"] != COUNTS["qa"] or proof["model_weights_loaded"] or proof["gpu_requests"]
            or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
            or sha(mp) != stage["manifest_sha256"] or sha(pp) != stage["processor_report_sha256"]):
        raise ValueError("Ordered probe census, native image layout or factorial source identity changed")
    return checksum, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, source):
    factorial.guard_timing()
    digest, _, source_items, proof, _ = factorial.panel(source)
    if digest != SOURCE_SHA or read(source / "manifest.json")["alpha"] != .5 or run.exists():
        raise ValueError("Expected unchanged four-page native connected dose factorial and new destination")
    items, receipts, versions, indexes = probes(source_items, proof)
    factorial.guard_timing()
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "alpha": .5, "training": False, "model_answers_read_for_admission": False,
              "source_run": str(source), "source_run_sha256": SOURCE_SHA, "items": items,
              "measure": "Two complete printed numerals in visual order, separated by a vertical bar, with no semantic query."})
    save(pp, {"rows": receipts, "runtime": versions, "cpu_packs": COUNTS["qa"], "gpu_requests": 0, "model_weights_loaded": False,
              "qwen3_deepstack_visual_indexes": indexes})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "expected_counts": COUNTS, "gate_fixtures": gates(items),
              "preparation_freeze_sha256": SOURCE_SHA, "image_slots": 3, "local_visual_k": LOCAL_K, "post_load_seconds": SECONDS,
              "max_new_tokens": worker.qwen3.CAP, "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    entry = Path(__file__).resolve()
    for dep in sorted(local_sources([entry])):
        dest = snap / "Qwen_vl" / dep.relative_to(entry.parents[2])
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(dep, dest)
    pinned = {row["path"]: row for row in read(source / "freeze.json")["files"]}
    additions = {mp, pp, sp, source / "freeze.json", *(f for f in snap.rglob("*") if f.is_file())}
    pinned.update({str(path): pin(path) for path in additions})
    save(run / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    checksum, *_ = panel(run)
    factorial.guard_timing()
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"48 exact-factorial ordered numeral CPU packs: {checksum}", flush=True)


def visual_bindings(run, items, probe_qa, proof):
    source = Path(read(run / "manifest.json")["source_run"])
    original, original_stage, reference, frozen, _ = factorial.panel(source)
    if original != SOURCE_SHA:
        raise ValueError("The designated source Qwen3 factorial freeze changed")
    original_ids = {row["id"]: row for row in reference}
    prior_cpu = {row["id"]: row["arms"] for row in frozen["rows"]}
    source_live = None
    if (source / "status.json").is_file():
        status = read(source / "status.json")
        if status["stage"] == "complete":
            _, source_live, _, _, _ = audit.audit(source, panel_loader=factorial.panel, require_untruncated=False,
                                                   layout_reference_arm=original_stage["arms"][0])
    bindings = []
    for row in items:
        for arm in ARMS:
            probe = probe_qa[row["id"]][arm]
            if not all(original_ids[uid]["parent"] == row["parent"] and original_ids[uid]["image_order"] == row["image_order"]
                       and all(probe[key] == prior_cpu[uid][arm][key] for key in VISUAL) for uid in row["source_qa_ids"]):
                raise ValueError("Canonical probe cell differs from the exact QA BF16/image fingerprint")
            if source_live is not None:
                if not all(all(probe[k] == source_live[uid][arm][k] for k in STREAMS) for uid in row["source_qa_ids"]):
                    raise ValueError("A complete QA ledger disagrees on one or more of the four native vision streams")
            bindings.append({**row["canonical_cells"][arm], "probe_id": row["id"], "arm": arm,
                             "source_qa_ids": row["source_qa_ids"], "input_bf16_exact": True,
                             "cross_prompt_four_streams_exact": True if source_live is not None else None,
                             "probe_donor_streams_sha256": probe["donor_streams_sha256"]})
    return {"source_live_streams_available": source_live is not None, "verified_cpu_cells": len(bindings),
            "verified_cross_prompt_gpu_cells": len(bindings) if source_live is not None else 0,
            "ordered_probe_audit": proof, "bindings": bindings}


def report(run, bindings_only=False):
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARMS[0])
    relations = visual_bindings(run, items, qa, proof)
    target = run / "analysis" / ("visual_bindings.json" if bindings_only else "report.json")
    if target.exists():
        raise FileExistsError("Preserving the previous probe or binding report")
    if bindings_only:
        if not relations["source_live_streams_available"]:
            raise FileNotFoundError("The factorial QA ledger has not completed its native four-stream audit")
        save(target, relations)
        return
    rows, by_label = [], defaultdict(Counter)
    for item in items:
        for arm, response in qa[item["id"]].items():
            cell = item["canonical_cells"][arm]
            value = response["answer"]
            state = "incomplete" if response["truncated"] or not value.strip() else prior.transcription_class(item, value)
            rows.append({**cell, "id": item["id"], "arm": arm, "ordered_printed_values": item["ordered_printed_values"],
                         "answer": value, "class": state})
            by_label[cell["label_state"]][state] += 1
    save(target, {"study_kind": STUDY, "held_model_readout": "Numeral ordering, no field terms or candidate number strings.",
                  "by_label": dict(by_label), "results": rows, "visual_bindings": relations})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--source", type=Path, default=factorial.RUN)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "worker", "report", "bindings", "start-frozen"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report or args.bindings:
        report(run, bindings_only=args.bindings)
    else:
        checksum, *_ = panel(run)
        execute_bound(run, checksum, command(run, "worker"), command(run, "report"), "Qwen3 matched-visual connected numeral probe",
                      post_load_seconds=SECONDS)
