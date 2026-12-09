"""Resume missing GLM digit-sham requests from the original frozen input ledger."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import infovqa_field_label_swap_glm as glm
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_glm as base
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as stock
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ORIGINAL = base.RUN
RECOVERY = ORIGINAL.with_name(ORIGINAL.name + "_recovery")
ORIGINAL_PIN = "1673c3a83d93564ee6f955ad19dd2965f9b0ebcf96c5c8a09f10f45047fcbe53"
ORIGINAL_LEDGER = "d2c612948741c43673fbebaabcf2d16caf2189380e3ada93e9a323179b1a5525"
INITIAL_COUNTS = {"gate": 4, "qa": 25}
STUDY = base.STUDY + "_recovery"
MODULE = "scripts.rres_roi_readout.infovqa_field_reserve_digit_sham_glm_recovery"
SHARD_SIZE, POST_LOAD_SECONDS = 10, 650


def requests(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def key(row):
    return row["kind"], row["id"], row["arm"], row["repeat"]


def verify_row(row, proof):
    uid, arm = row["id"], row["arm"]
    spec = proof["cases"][uid]
    expected = spec["arms"][arm]
    if (row["status"] != "complete" or row["seed"] != spec["seed"] or not row["runtime_integrity"]
            or not all(row["runtime_integrity"].values()) or row["rgb_sha256"] != expected["rgb_sha256"]
            or row["grids"] != expected["grid_thw"] or row["visual_k"] != expected["visual_k"]
            or row["generated_tokens"] != len(row["generated_token_ids"])
            or row["actual_layout"] != {name: expected[name] for name in (*stock.LAYOUT_FIELDS, "roi_bf16_sha256")}):
        raise ValueError(f"Request differs from the original sealed stock inputs: {uid}/{arm}")


def same_generation(left, right):
    keys = (*glm.REPLAY_KEYS, "cap_reached", "eos_reached", "partial_visible_answer")
    return all(left[name] == right[name] for name in keys)


def original_prefix(original):
    digest, stage, items, proof = base.panel(original)
    ledger, terminal = original / "requests.jsonl", original / "status.json"
    rows = requests(ledger)
    planned = list(base.schedule(stage, items))
    if (digest != ORIGINAL_PIN or sha(ledger) != ORIGINAL_LEDGER or Counter(row["kind"] for row in rows) != INITIAL_COUNTS
            or [key(row) for row in rows] != planned[:len(rows)]
            or read(terminal)["counts"] != INITIAL_COUNTS):
        raise ValueError("The published interrupted prefix changed")
    for row in rows:
        verify_row(row, proof)
    completed = {key(row): row for row in rows}
    anchors = {}
    for uid, arm in stage["gates"]:
        anchor = completed["gate", uid, arm, 0]
        twin = completed.get(("qa", uid, arm, None))
        if (not same_generation(anchor, completed["gate", uid, arm, 1])
                or twin is not None and not same_generation(anchor, twin)):
            raise ValueError("The original replay did not agree within its interrupted prefix")
        anchors[uid, arm] = anchor
    return rows, planned[len(rows):], items, proof, anchors


def shard_specs(missing, anchors):
    fixtures = list(anchors)
    return [{"id": f"shard_{index // SHARD_SIZE + 1:02}", "qa": [list(row) for row in missing[index:index + SHARD_SIZE]],
             "restart_gate": ["restart_gate", *fixtures[index // SHARD_SIZE % len(fixtures)], 0]}
            for index in range(0, len(missing), SHARD_SIZE)]


def command(recovery, mode, shard=None):
    cmd = [str(base.checkpoint.PYTHON), "-B", "-u", "-m", MODULE, "--recovery", str(recovery), f"--{mode}"]
    return cmd if shard is None else [*cmd, shard]


def freeze(recovery, original):
    rows, missing, _, _, anchors = original_prefix(original)
    if len(missing) != 39 or any(row[0] != "qa" for row in missing):
        raise ValueError("The 39 outstanding QA requests changed")
    recovery.mkdir(exist_ok=False)
    snapshot = recovery / "snapshot/Qwen_vl"
    copytree(original / "snapshot/Qwen_vl", snapshot)
    code = snapshot / "scripts/rres_roi_readout" / Path(__file__).name
    copy2(__file__, code)
    plan = recovery / "plan.json"
    specs = shard_specs(missing, anchors)
    save(plan, {"study_kind": STUDY, "original": str(original), "original_run_freeze_sha256": ORIGINAL_PIN,
                "original_ledger_sha256": ORIGINAL_LEDGER, "original_status_sha256": sha(original / "status.json"),
                "retained": INITIAL_COUNTS, "retained_order": [key(row) for row in rows],
                "outstanding_qa": len(missing), "shards": specs, "training": False,
                "new_model_requests_by_preflight": 0, "native_decode": stock.DECODE,
                "generation_cap": base.CAP, "per_shard_post_load_seconds": POST_LOAD_SECONDS})
    bind = {plan, *(original / name for name in ("freeze.json", "status.json", "requests.jsonl", "runtime.json", "launch.json")),
            *(path for path in snapshot.rglob("*") if path.is_file())}
    save(recovery / "freeze.json", {"files": [pin(path) for path in sorted(bind)]})
    digest = verify_freeze(recovery)
    for spec in specs:
        destination = recovery / spec["id"]
        destination.mkdir()
        (destination / "snapshot").symlink_to(recovery / "snapshot", target_is_directory=True)
        save(destination / "scope.json", spec)
        save(destination / "freeze.json", {"files": [pin(path) for path in
                                                      (destination / "scope.json", recovery / "freeze.json", code)]})
    subprocess.run(command(recovery, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print("Frozen GLM recovery", digest, "39 outstanding QA in shards", [len(s["qa"]) for s in specs], flush=True)


def panel(recovery):
    digest = verify_freeze(recovery)
    plan = read(recovery / "plan.json")
    original = Path(plan["original"])
    rows, missing, items, proof, anchors = original_prefix(original)
    if (plan["study_kind"] != STUDY or plan["original_run_freeze_sha256"] != ORIGINAL_PIN
            or plan["original_ledger_sha256"] != ORIGINAL_LEDGER or plan["original_status_sha256"] != sha(original / "status.json")
            or plan["retained"] != INITIAL_COUNTS or plan["retained_order"] != [list(key(row)) for row in rows]
            or plan["outstanding_qa"] != len(missing) or plan["shards"] != shard_specs(missing, anchors)
            or plan["native_decode"] != stock.DECODE or plan["generation_cap"] != base.CAP
            or plan["per_shard_post_load_seconds"] != POST_LOAD_SECONDS or plan["training"]):
        raise ValueError("Recovery plan changed the original endpoint, seeds or outstanding roster")
    return digest, plan, rows, items, proof, anchors


def join_scope(recovery, plan, shard):
    spec = next(entry for entry in plan["shards"] if entry["id"] == shard)
    directory = recovery / shard
    digest = verify_freeze(directory)
    if (read(directory / "scope.json") != spec
            or (directory / "snapshot").resolve(strict=True) != recovery / "snapshot"):
        raise ValueError("Shard scope differs from the frozen recovery plan")
    return directory, digest, spec


def entrance(recovery):
    _, plan, _, items, proof, _ = panel(recovery)
    ids = {item["id"]: item for item in items}
    runtime = glm.initialize(proof)
    count = 0
    for spec in plan["shards"]:
        join_scope(recovery, plan, spec["id"])
        for _, uid, arm, _ in (spec["restart_gate"], *spec["qa"]):
            _, actual = glm.pack(ids[uid], arm, runtime)
            if actual != proof["cases"][uid]["arms"][arm]:
                raise ValueError("Recovery CPU input differs from the original freeze")
            count += 1
    if count != 43 or runtime[2].cuda.is_initialized():
        raise ValueError("The CPU-only recovery entrance did not verify the full plan")
    print("GLM CPU entrance verified 39 outstanding packets and four restart gates, no CUDA", flush=True)


def worker(recovery, shard):
    from transformers import Glm4vForConditionalGeneration

    recovery_pin, plan, _, items, proof, anchors = panel(recovery)
    directory, digest, spec = join_scope(recovery, plan, shard)
    if any((directory / name).exists() for name in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError("A previous shard attempt already exists")
    runtime = glm.initialize(proof)
    processor, _, torch, _ = runtime
    counts = {"qa": 0, "restart_gate": 0}
    expected = {"qa": len(spec["qa"]), "restart_gate": 1}
    fixed = {"study_kind": STUDY, "freeze_sha256": digest, "recovery_freeze_sha256": recovery_pin,
             "original_freeze_sha256": ORIGINAL_PIN, "counts": counts, "expected_counts": expected, "training": False}
    item_by_id = {item["id"]: item for item in items}
    status(directory, "loading", **fixed)
    try:
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if (any(loading.get(name) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                or any(getattr(model.generation_config, name) != value for name, value in stock.DECODE.items())):
            raise ValueError("Native GLM checkpoint or sampling config changed")
        torch.cuda.synchronize(model.device)
        save(directory / "runtime.json", {**proof["runtime"], "native_decode": stock.DECODE, "max_new_tokens": base.CAP,
                                          "dtype": "bfloat16", "attn_implementation": "sdpa", "load_report": loading})
        started = time.perf_counter()
        for kind, uid, arm, repeat in (spec["restart_gate"], *spec["qa"]):
            item, expected_case = item_by_id[uid], proof["cases"][uid]
            batch, receipt = glm.pack(item, arm, runtime)
            if receipt != expected_case["arms"][arm]:
                raise ValueError("Actual stock GLM input differs from original CPU receipt")
            row = stock.generate(model, processor, torch, item, arm, batch, receipt, expected_case["seed"],
                                 started + POST_LOAD_SECONDS, max_new_tokens=base.CAP)
            row.update(kind=kind, repeat=repeat, attempt=shard)
            append(directory / "requests.jsonl", row)
            verify_row(row, proof)
            if (uid, arm) in anchors and not same_generation(row, anchors[uid, arm]):
                raise ValueError("A restart gate or its formal QA twin changed from the original seed")
            counts[kind] += 1
            status(directory, "running", **fixed, current={"id": uid, "arm": arm, "kind": kind})
        status(directory, "complete", **fixed, post_load_seconds=time.perf_counter() - started)
    except BaseException as exc:
        status(directory, "failed", **fixed, error=repr(exc), traceback=traceback.format_exc())
        raise


def verify_shard(recovery, shard):
    recovery_pin, plan, _, _, proof, anchors = panel(recovery)
    folder, digest, spec = join_scope(recovery, plan, shard)
    terminal = read(folder / "status.json")
    rows = requests(folder / "requests.jsonl")
    counts = {"qa": len(spec["qa"]), "restart_gate": 1}
    if (terminal["stage"] != "complete" or terminal["counts"] != counts or terminal["expected_counts"] != counts
            or terminal["freeze_sha256"] != digest or terminal["recovery_freeze_sha256"] != recovery_pin
            or [list(key(row)) for row in rows] != [spec["restart_gate"], *spec["qa"]]):
        raise ValueError("The shard terminal does not match its planned remaining QA")
    for row in rows:
        verify_row(row, proof)
        anchor = anchors.get((row["id"], row["arm"]))
        if row["attempt"] != shard or anchor is not None and not same_generation(row, anchor):
            raise ValueError("Recovered row has wrong source attempt or failed the original seed gate")
    return rows


def start_shard(recovery, shard):
    _, plan, _, _, _, _ = panel(recovery)
    folder, digest, _ = join_scope(recovery, plan, shard)
    execute_bound(folder, digest, command(recovery, "worker", shard), command(recovery, "verify-shard", shard),
                  f"GLM digit-sham recovery {shard}", post_load_seconds=POST_LOAD_SECONDS)


def merge(recovery):
    digest, plan, prefix, _, _, _ = panel(recovery)
    original = Path(plan["original"])
    output = recovery / "merged"
    if output.exists():
        raise FileExistsError("Preserving the previous merged ledger")
    registered = [{**row, "attempt": "original_interrupted"} for row in prefix]
    restart_gates, sources = [], []
    for spec in plan["shards"]:
        sid = spec["id"]
        lead, *qa = verify_shard(recovery, sid)
        restart_gates.append(lead)
        registered.extend(qa)
        folder = recovery / sid
        sources += [folder / name for name in ("freeze.json", "status.json", "requests.jsonl", "runtime.json", "launch.json")]
    _, stage, items, _ = base.panel(original)
    if [key(row) for row in registered] != list(base.schedule(stage, items)):
        raise ValueError("Merged registered requests have omissions, duplicates or altered order")
    with TemporaryDirectory(dir=recovery, prefix=".merge-") as scratch:
        staged = Path(scratch) / "merged"
        staged.mkdir()
        for name in ("manifest.json", "stage.json", "processor.json", "freeze.json"):
            copy2(original / name, staged / name)
        for row in registered:
            append(staged / "requests.jsonl", row)
        for row in restart_gates:
            append(staged / "restart_gates.jsonl", row)
        status(staged, "complete", counts=base.COUNTS, freeze_sha256=ORIGINAL_PIN,
               terminal_kind="verified_merged_ledger", training=False)
        base.report(staged)
        scoring = staged / "analysis/report.json"
        receipt = {"recovery_freeze_sha256": digest, "original_run_freeze_sha256": ORIGINAL_PIN,
                   "original_ledger_sha256": ORIGINAL_LEDGER, "registered_counts": base.COUNTS,
                   "retained_original_counts": INITIAL_COUNTS, "recovered_qa_count": len(registered) - len(prefix),
                   "separate_restart_gates": len(restart_gates), "merged_ledger_sha256": sha(staged / "requests.jsonl"),
                   "restart_ledger_sha256": sha(staged / "restart_gates.jsonl"), "scoring_sha256": sha(scoring),
                   "sources": [pin(path) for path in sources], "training": False}
        save(staged / "recovery_receipt.json", receipt)
        local = [*(staged / name for name in ("freeze.json", "requests.jsonl", "restart_gates.jsonl", "status.json",
                                             "recovery_receipt.json")), scoring]
        files = [{"path": str(output / path.relative_to(staged)), "sha256": sha(path)} for path in local]
        files += [pin(path) for path in (recovery / "freeze.json", original / "freeze.json", original / "requests.jsonl", *sources)]
        save(staged / "analysis/freeze.json", {"files": files})
        staged.rename(output)
    print("Merged all 64 registered QA and four original gates. Four restart gates are separately bound.", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, default=ORIGINAL)
    cli.add_argument("--recovery", type=Path, default=RECOVERY)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-all", "merge"):
        modes.add_argument(f"--{mode}", action="store_true")
    for mode in ("start-shard", "verify-shard", "worker"):
        modes.add_argument(f"--{mode}", choices=tuple(f"shard_{i:02}" for i in range(1, 5)))
    args = cli.parse_args()
    recovery = args.recovery.resolve()
    if args.freeze_only:
        freeze(recovery, args.original.resolve(strict=True))
    elif args.cpu_entrance:
        entrance(recovery)
    elif args.worker:
        worker(recovery, args.worker)
    elif args.verify_shard:
        verify_shard(recovery, args.verify_shard)
    elif args.start_shard:
        start_shard(recovery, args.start_shard)
    elif args.start_all:
        _, plan, _, _, _, _ = panel(recovery)
        for spec in plan["shards"]:
            shard = spec["id"]
            terminal = recovery / shard / "status.json"
            if terminal.exists():
                verify_shard(recovery, shard)
            else:
                start_shard(recovery, shard)
        merge(recovery)
    else:
        merge(recovery)


if __name__ == "__main__":
    main()
