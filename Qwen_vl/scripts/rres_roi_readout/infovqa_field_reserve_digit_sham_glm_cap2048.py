"""Test only the original seven no-final GLM cases at an extended generation cap."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import infovqa_field_label_swap_glm as glm
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_glm as base
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_glm_recovery as recovery
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as stock
from scripts.rres_roi_readout.stroke_filter_prepare import pin


SOURCE = recovery.RECOVERY / "merged"
RUN = recovery.ORIGINAL.with_name(recovery.ORIGINAL.name + "_cap2048")
SOURCE_PIN = "bcc02f6479955b478793b84d7ddb7196ee97d6cb1fc934affb1afc53cad00a34"
SOURCE_LEDGER = "4bbdbbe75d454fb8830ff6fa0f66b315bd129133bfbda01085cfdefc54c6b32c"
STUDY = base.STUDY + "_cap2048_sensitivity"
MODULE = "scripts.rres_roi_readout.infovqa_field_reserve_digit_sham_glm_cap2048"
CAP, SECONDS = 2048, 600
SHARDS = ("shard_01", "shard_02")


def token_sha(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prefix_receipt(original, new):
    prefix = new[:len(original)]
    mismatch = next((i for i, (a, b) in enumerate(zip(original, prefix)) if a != b), None)
    if mismatch is None and len(prefix) < len(original):
        mismatch = len(prefix)
    return {"match": mismatch is None, "matched_length_before_difference": len(original) if mismatch is None else mismatch,
            "expected_prefix_sha256": token_sha(original), "actual_prefix_sha256": token_sha(prefix), "actual_prefix_length": len(prefix)}


def source_panel(source):
    run_pin, stage, items, proof = base.panel(source)
    if (verify_freeze(source / "analysis") != SOURCE_PIN or run_pin != recovery.ORIGINAL_PIN
            or sha(source / "requests.jsonl") != SOURCE_LEDGER or read(source / "status.json")["counts"] != base.COUNTS):
        raise ValueError("Expected the sealed final 64-QA combined run")
    rows = recovery.requests(source / "requests.jsonl")
    if [recovery.key(row) for row in rows] != list(base.schedule(stage, items)):
        raise ValueError("The final ledger is incomplete or differs from the original registration")
    qa = {(row["id"], row["arm"]): row for row in rows if row["kind"] == "qa"}
    capped = [row for row in qa.values() if row["truncated"] and row["cap_reached"] and row["answer_absent"]]
    if len(capped) != 7 or any(row["answer"] or row["eos_reached"] or len(row["generated_token_ids"]) != base.CAP
                                or row["arm"] not in (base.SHAM_LOW, base.SHAM_CLEAR) for row in capped):
        raise ValueError("The anchor no-final cap census or full token evidence changed")
    for row in rows:
        recovery.verify_row(row, proof)
    original_gates = {(row["id"], row["arm"]): row for row in rows if row["kind"] == "gate" and row["repeat"] == 0}
    groups = []
    buckets = (capped[:4], capped[4:])
    for number, (name, bucket) in enumerate(zip(SHARDS, buckets, strict=True)):
        uid, arm = stage["gates"][number]
        groups.append({"name": name, "gate": [uid, arm],
                       "extended": [{"id": row["id"], "arm": row["arm"], "original_attempt": row["attempt"],
                                     "seed": row["seed"], "old_prefix_sha256": token_sha(row["generated_token_ids"])}
                                    for row in bucket]})
    return groups, qa, original_gates, items, proof


def command(run, mode, shard=None):
    cmd = [str(base.checkpoint.PYTHON), "-B", "-u", "-m", MODULE, "--run", str(run), f"--{mode}"]
    return cmd if shard is None else [*cmd, shard]


def freeze(run, source):
    groups, _, _, _, _ = source_panel(source)
    run.mkdir(exist_ok=False)
    snapshot = run / "snapshot/Qwen_vl"
    original_snap = Path(read(source.parent / "plan.json")["original"]) / "snapshot/Qwen_vl"
    copytree(original_snap, snapshot)
    source_file = snapshot / "scripts/rres_roi_readout" / Path(__file__).name
    recovery_file = snapshot / "scripts/rres_roi_readout" / Path(recovery.__file__).name
    copy2(__file__, source_file)
    copy2(source.parent / "snapshot/Qwen_vl/scripts/rres_roi_readout" / recovery_file.name, recovery_file)
    plan = run / "plan.json"
    save(plan, {"study_kind": STUDY, "source": str(source), "source_ledger_sha256": SOURCE_LEDGER,
                "source_analysis_freeze_sha256": SOURCE_PIN, "native_decode": stock.DECODE,
                "original_cap": base.CAP, "extended_cap": CAP, "groups": groups, "seconds_per_shard": SECONDS,
                "prefix_policy": "Only classify a longer generation as continuation if all original 1024 token IDs replay exactly.",
                "expected_counts": {"extended": 7, "unchanged_gate": 4}, "new_gpu_requests": 0, "training": False})
    deps = {plan, source.parent / "freeze.json", source / "analysis/freeze.json",
            *(source / file for file in ("requests.jsonl", "status.json", "manifest.json", "processor.json", "stage.json", "freeze.json")),
            *(file for file in snapshot.rglob("*") if file.is_file())}
    save(run / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    for group in groups:
        target = run / group["name"]
        target.mkdir()
        (target / "snapshot").symlink_to(run / "snapshot", target_is_directory=True)
        scope = target / "scope.json"
        save(scope, group)
        save(target / "freeze.json", {"files": [pin(path) for path in (scope, run / "freeze.json", source_file)]})
    digest = verify_freeze(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print("Frozen GLM cap sensitivity", digest, "7 exact-prefix tests, 4 unchanged gates", flush=True)


def panel(run):
    digest = verify_freeze(run)
    plan = read(run / "plan.json")
    groups, qa, old_gates, items, proof = source_panel(Path(plan["source"]))
    if (plan["study_kind"] != STUDY or plan["groups"] != groups or plan["source_ledger_sha256"] != SOURCE_LEDGER
            or plan["source_analysis_freeze_sha256"] != SOURCE_PIN or plan["native_decode"] != stock.DECODE
            or plan["original_cap"] != base.CAP or plan["extended_cap"] != CAP or plan["seconds_per_shard"] != SECONDS
            or plan["expected_counts"] != {"extended": 7, "unchanged_gate": 4} or plan["training"] or plan["new_gpu_requests"]):
        raise ValueError("The frozen cap-extension plan changed")
    return digest, groups, qa, old_gates, {item["id"]: item for item in items}, proof


def scope(run, groups, shard):
    folder = run / shard
    digest = verify_freeze(folder)
    group = next(entry for entry in groups if entry["name"] == shard)
    if read(folder / "scope.json") != group or (folder / "snapshot").resolve(strict=True) != run / "snapshot":
        raise ValueError("The shard does not refer to the pinned cap scope")
    return folder, digest, group


def schedule(group):
    uid, arm = group["gate"]
    yield from (("unchanged_gate", uid, arm, repeat, base.CAP) for repeat in range(2))
    yield from (("extended", row["id"], row["arm"], None, CAP) for row in group["extended"])


def entrance(run):
    _, groups, qa, _, items, proof = panel(run)
    runtime = glm.initialize(proof)
    count = 0
    for group in groups:
        scope(run, groups, group["name"])
        for kind, uid, arm, _, _ in schedule(group):
            _, receipt = glm.pack(items[uid], arm, runtime)
            if receipt != proof["cases"][uid]["arms"][arm]:
                raise ValueError("CPU replay changed the archived stock GLM inputs")
            if kind == "extended":
                old = qa[uid, arm]["generated_token_ids"]
                assert prefix_receipt(old, old + [0])["match"]
                assert not prefix_receipt(old, old[:-1])["match"]
            count += 1
    if count != 11 or runtime[2].cuda.is_initialized():
        raise ValueError("The CPU entrance census changed or CUDA was initialized")
    print("CPU replay verified all 11 scheduled inputs and the recorded exact prefixes", flush=True)


def worker(run, shard):
    from transformers import Glm4vForConditionalGeneration

    _, groups, qa, old_gates, items, proof = panel(run)
    folder, digest, group = scope(run, groups, shard)
    if any((folder / name).exists() for name in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError("Preserving an earlier cap-sensitivity attempt")
    runtime = glm.initialize(proof)
    processor, _, torch, _ = runtime
    counts = {"extended": 0, "unchanged_gate": 0}
    expected = {"extended": len(group["extended"]), "unchanged_gate": 2}
    fixed = {"study_kind": STUDY, "freeze_sha256": digest, "counts": counts, "expected_counts": expected, "training": False}
    status(folder, "loading", **fixed)
    try:
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if (any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                or any(getattr(model.generation_config, k) != v for k, v in stock.DECODE.items())):
            raise ValueError("The stock GLM weights or native sampling changed")
        torch.cuda.synchronize(model.device)
        save(folder / "runtime.json", {**proof["runtime"], "training": False, "native_decode": stock.DECODE,
                                      "caps": [base.CAP, CAP], "attention": "sdpa", "dtype": "bfloat16", "loading": loading})
        began = time.perf_counter()
        for kind, uid, arm, repeat, cap in schedule(group):
            spec = proof["cases"][uid]
            batch, receipt = glm.pack(items[uid], arm, runtime)
            if receipt != spec["arms"][arm]:
                raise ValueError("Unexpected stock processor packet in cap diagnostic")
            row = stock.generate(model, processor, torch, items[uid], arm, batch, receipt, spec["seed"], began + SECONDS,
                                 max_new_tokens=cap)
            row.update(kind=kind, repeat=repeat, executed_cap=cap)
            if kind == "extended":
                row["prefix_replay"] = prefix_receipt(qa[uid, arm]["generated_token_ids"], row["generated_token_ids"])
            append(folder / "requests.jsonl", row)
            recovery.verify_row(row, proof)
            if kind == "unchanged_gate" and not recovery.same_generation(row, old_gates[uid, arm]):
                raise ValueError("An unchanged 1024-cap gate did not replay the original output exactly")
            counts[kind] += 1
            status(folder, "running", **fixed, current={"id": uid, "arm": arm, "kind": kind})
        status(folder, "complete", **fixed, post_load_seconds=time.perf_counter() - began)
    except BaseException as exc:
        status(folder, "failed", **fixed, error=repr(exc), traceback=traceback.format_exc())
        raise


def verified_rows(run, shard):
    _, groups, qa, old_gates, _, proof = panel(run)
    folder, digest, group = scope(run, groups, shard)
    rows = recovery.requests(folder / "requests.jsonl")
    terminal = read(folder / "status.json")
    if (terminal["stage"] != "complete" or terminal["freeze_sha256"] != digest
            or terminal["counts"] != {"extended": len(group["extended"]), "unchanged_gate": 2}
            or [(*recovery.key(row), row["executed_cap"]) for row in rows] != list(schedule(group))):
        raise ValueError("Cap diagnostic ledger did not complete its separate registered scope")
    for row in rows:
        recovery.verify_row(row, proof)
        key = row["id"], row["arm"]
        if row["kind"] == "unchanged_gate":
            if not recovery.same_generation(row, old_gates[key]):
                raise ValueError("Original cap gate did not replay")
        elif row["prefix_replay"] != prefix_receipt(qa[key]["generated_token_ids"], row["generated_token_ids"]):
            raise ValueError("The actual and archived prefix evidence do not match the logged receipt")
    return rows


def classification(row, item):
    if not row["prefix_replay"]["match"]:
        return "prefix_mismatch"
    if row["answer_absent"] or not row["answer"].strip():
        return "still_no_final_at_cap" if row["cap_reached"] else "no_final"
    if row["truncated"]:
        return "truncated_visible_final"
    own, other = ({glm.canonical(text) for text in item[name]} for name in ("answers", "other_answers"))
    return glm.answer_role(row, own, other)


def report(run):
    digest, groups, old, _, items, _ = panel(run)
    evidence = []
    for group in groups:
        shard = group["name"]
        for row in verified_rows(run, shard):
            if row["kind"] != "extended":
                continue
            uid, arm = row["id"], row["arm"]
            item, anchor = items[uid], old[uid, arm]
            evidence.append({"id": uid, "parent": item["parent"], "original_question": item["question"], "digit_role": item["role"],
                             "view_order": item["order"], "arm": arm, "old_attempt": anchor["attempt"], "new_shard": shard,
                             "old_class": "capped_empty_final", "extended_answer": row["answer"],
                             "new_class": classification(row, item), "prefix_replay": row["prefix_replay"],
                             "new_generated_tokens": row["generated_tokens"], "new_capped": row["cap_reached"]})
    out = run / "analysis"
    out.mkdir(exist_ok=False)
    path = out / "report.json"
    counts = dict(Counter(row["new_class"] for row in evidence))
    save(path, {"study_kind": STUDY, "scope": "Sensitivity analysis of seven original no-final sham requests on one parent",
                "original_analysis_unchanged": True, "original_ledger_sha256": SOURCE_LEDGER,
                "standalone_freeze_sha256": digest, "original_cap": base.CAP, "extended_cap": CAP, "unchanged_gate_replays": 4,
                "prefix_identity_passes": sum(row["prefix_replay"]["match"] for row in evidence),
                "diagnostic_counts": counts, "rows": evidence})
    files = [path, run / "freeze.json", *(run / shard / name for shard in SHARDS for name in
             ("freeze.json", "requests.jsonl", "runtime.json", "status.json"))]
    save(out / "freeze.json", {"files": [pin(file) for file in files]})
    print("GLM original-cap continuation sensitivity", counts, verify_freeze(out), flush=True)


def start(run, shard):
    _, groups, _, _, _, _ = panel(run)
    folder, digest, _ = scope(run, groups, shard)
    execute_bound(folder, digest, command(run, "worker", shard), command(run, "verify-shard", shard),
                  f"GLM cap-2048 sensitivity {shard}", post_load_seconds=SECONDS)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--source", type=Path, default=SOURCE)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "report", "start-all"):
        modes.add_argument(f"--{mode}", action="store_true")
    for mode in ("start-shard", "worker", "verify-shard"):
        modes.add_argument(f"--{mode}", choices=SHARDS)
    args = cli.parse_args()
    run = args.run.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        entrance(run)
    elif args.worker:
        worker(run, args.worker)
    elif args.verify_shard:
        verified_rows(run, args.verify_shard)
    elif args.start_shard:
        start(run, args.start_shard)
    elif args.start_all:
        for shard in SHARDS:
            if (run / shard / "status.json").exists():
                verified_rows(run, shard)
            else:
                start(run, shard)
        report(run)
    else:
        report(run)


if __name__ == "__main__":
    main()
