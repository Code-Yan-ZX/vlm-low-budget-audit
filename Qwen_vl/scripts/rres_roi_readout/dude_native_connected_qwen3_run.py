"""Bind a blind-approved original DUDE page to stock connected QA and ordinal probes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_native_connected_preflight as preflight
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as protocol
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = preflight.earlier.ROOT
BLIND = ROOT / "cpu_dude_native_connected_reserve_blind_20261203"
BLIND_SHA = "ff2181681a1989e24b57ecb0596a5ebb194472c97ca8a319fddb93e02de670ec"
PREP_SHA = "33ee83337622c8b5afc1f498bcfcc9b96c72bce2ce7ed1ca9bf722a04a00f98e"
WORKER, RULES = protocol.worker, protocol.prior
STUDY = "dude_native_connected_label_values_98k"
MODULE = "scripts.rres_roi_readout.dude_native_connected_qwen3_run"
RUNS = {mode: ROOT / f"dude_native_connected_reserve_{mode}_qwen3_20261203" for mode in ("qa", "ordinal")}
COUNTS = {"qa": {"qa": 12, "gate": 4}, "ordinal": {"qa": 6, "gate": 4}}


def validate_blind():
    if verify_freeze(BLIND) != BLIND_SHA or verify_freeze(preflight.SOURCE) != preflight.SOURCE_SHA:
        raise ValueError("The original private input or public blind-receipt freeze changed")
    review = read(BLIND / "merged_review.json")
    stimuli = preflight.SOURCE / "review/batch_01/stimuli.json"
    source = read(preflight.SOURCE / "manifest.json")
    by_id = {row["blind_id"]: row for row in source["items"]}
    (pair,) = source["pairs"]
    if (review["stimuli_sha256"] != sha(stimuli) or review["accepted_pairs"] != [pair["blind_parent_id"]]
            or review["accepted_question_count"] != 2 or review["vlm_requests"] != 0
            or {row["blind_id"] for row in review["decisions"]} != set(pair["blind_ids"])
            or any(not row["accepted"] or row["blind_parent_id"] != pair["blind_parent_id"]
                   or row["observed_printed_number"] != by_id[row["blind_id"]]["value"]["text"]
                   for row in review["decisions"])):
        raise ValueError("The independent review failed to confirm both unique original referents")


def ordinal(items, cpu):
    processor, cfg, cls, torch, _ = WORKER.initialize(cpu)
    torch.set_num_threads(4)
    by_id = {row["id"]: row["arms"] for row in cpu["rows"]}
    references = {row["original_id"]: row["printed_number"] for row in items}
    output, proofs = [], []
    for order in preflight.ORDERS:
        one, two = [item for item in items if item["image_order"] == order]
        if one["arms"] != two["arms"] or one["armed_field_order"] != two["armed_field_order"]:
            raise ValueError("The two original questions use different visual evidence")
        inputs = {}
        for arm, cell in one["arms"].items():
            _, witness = WORKER.stock_pack_images([read_rgb(view) for view in cell["views"]], protocol.PROMPT,
                                                  processor, cfg, cls, torch, local_visual_k=preflight.LOCAL_K)
            if any(witness[key] != by_id[item["id"]][arm][key] for item in (one, two) for key in protocol.EXACT_VISUAL):
                raise ValueError("Ordinal text changed any visual tensor or its occupied positions")
            inputs[arm] = witness
        uid = f"{one['parent']}/connected-ordinal/{order}"
        output.append({"id": uid, "parent": one["parent"], "image_order": order, "prompt": protocol.PROMPT,
                       "arms": one["arms"], "strict_two_numbers_only": True,
                       "original_qa_ids": [one["id"], two["id"]],
                       "ordered_printed_values": [references[x] for x in one["armed_field_order"]]})
        proofs.append({"id": uid, "arms": inputs, "semantic_visual_inputs_equal": True})
    if torch.cuda.is_initialized():
        raise ValueError("Ordinal CPU process unexpectedly initialized CUDA")
    return output, proofs


def panel(run):
    checksum = verify_freeze(run)
    manifest, cpu, stage = (read(run / name) for name in ("manifest.json", "processor.json", "stage.json"))
    items, mode = manifest["items"], manifest["mode"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["mode"] != mode
            or stage["blind_freeze_sha256"] != BLIND_SHA or stage["preparation_freeze_sha256"] != PREP_SHA
            or stage["expected_counts"] != COUNTS[mode] or stage["gate_fixtures"] != RULES.gates(items)
            or stage["image_slots"] != 3 or tuple(stage["local_visual_k"]) != preflight.LOCAL_K
            or tuple(stage["arms"]) != preflight.ARMS or stage["manifest_sha256"] != sha(run / "manifest.json")
            or cpu["manifest_sha256"] != stage["manifest_sha256"] or stage["processor_report_sha256"] != sha(run / "processor.json")
            or cpu["gpu_requests"] or cpu["model_weights_loaded"] or cpu["cpu_packs"] != COUNTS[mode]["qa"]
            or len(items) * len(preflight.ARMS) != COUNTS[mode]["qa"] or len({item["parent"] for item in items}) != 1
            or [item["id"] for item in items] != [row["id"] for row in cpu["rows"]]):
        raise ValueError("Frozen independent DUDE run contract changed")
    return checksum, stage, items, cpu, ()


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, mode):
    validate_blind()
    if verify_freeze(preflight.OUT) != PREP_SHA or run.exists():
        raise ValueError("Expected the already proven CPU stock inputs and a new run directory")
    source, cpu = (read(preflight.OUT / name) for name in ("manifest.json", "processor.json"))
    items, rows = source["items"], cpu["rows"]
    if mode == "ordinal":
        items, rows = ordinal(items, cpu)
    run.mkdir(exist_ok=False)
    mf, pf, sf = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest = {**source, "items": items, "mode": mode, "study_kind": STUDY, "training": False,
                "preflight_sha256": PREP_SHA, "blind_freeze_sha256": BLIND_SHA,
                "requires_independent_blind_receipt_before_gpu": False}
    save(mf, manifest)
    save(pf, {**cpu, "rows": rows, "cpu_packs": COUNTS[mode]["qa"], "manifest_sha256": sha(mf)})
    save(sf, {"study_kind": STUDY, "mode": mode, "training": False, "arms": preflight.ARMS,
              "image_slots": 3, "local_visual_k": preflight.LOCAL_K, "gate_fixtures": RULES.gates(items),
              "expected_counts": COUNTS[mode], "max_new_tokens": WORKER.qwen3.CAP, "post_load_seconds": protocol.SECONDS,
              "manifest_sha256": sha(mf), "processor_report_sha256": sha(pf), "preparation_freeze_sha256": PREP_SHA,
              "blind_freeze_sha256": BLIND_SHA})
    snapshot = run / "snapshot/Qwen_vl"
    copytree(preflight.earlier.STOCK / "snapshot", snapshot.parent)
    base = Path(__file__).resolve().parents[2]
    for path in sorted(local_sources([Path(__file__).resolve()])):
        destination = snapshot / path.relative_to(base)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, destination)
    roots = (preflight.OUT, BLIND)
    pinned = {row["path"]: row for root in roots for row in read(root / "freeze.json")["files"]}
    paths = {mf, pf, sf, *(root / "freeze.json" for root in roots), *(p for p in snapshot.parent.rglob("*") if p.is_file())}
    pinned.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print("Frozen DUDE connected", mode, COUNTS[mode], checksum, flush=True)


def report(run):
    items, qa, _, _, ledger = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm="low")
    mode = read(run / "manifest.json")["mode"]
    classify = RULES.qa_score.classify if mode == "qa" else RULES.transcription_class
    scored = []
    for item in items:
        direct = qa[item["id"]]
        classes = {arm: "incomplete" if row["truncated"] or not row["answer"].strip() else classify(item, row["answer"])
                   for arm, row in direct.items()}
        scored.append({**{key: value for key, value in item.items() if key != "arms"}, "classes": classes,
                       "responses": {arm: row["answer"] for arm, row in direct.items()}})
    path = run / "analysis/report.json"
    if path.exists():
        raise FileExistsError("Preserve the prior audited connected-field report")
    save(path, {"study_kind": STUDY, "mode": mode, "audit": ledger, "rows": scored,
                "counts_by_arm": {arm: dict(Counter(row["classes"][arm] for row in scored)) for arm in preflight.ARMS}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--mode", choices=RUNS, default="qa")
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run_dir = (args.run_dir or RUNS[args.mode]).resolve()
    if args.freeze_only:
        freeze(run_dir, args.mode)
    elif args.cpu_entrance:
        WORKER.cpu_entrance(run_dir, panel_loader=panel)
    elif args.worker:
        WORKER.execute(run_dir, panel_loader=panel)
    elif args.report:
        report(run_dir)
    else:
        checksum, stage, *_ = panel(run_dir)
        execute_bound(run_dir, checksum, command(run_dir, "worker"), command(run_dir, "report"),
                      f"Qwen3 DUDE connected field {stage['mode']}", post_load_seconds=protocol.SECONDS)
