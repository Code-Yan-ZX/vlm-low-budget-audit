"""Replay all zero-dose InfoVQA author-QA arms through the original Qwen3 visual tower."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from inspect import getfile
from itertools import product
import json
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import infovqa_author_percentage_joint_transcribe_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_selective_digit_vision_isolation as vision
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = joint.ROOT / "infovqa_author_percentage_vision_isolation_qwen3_20261203"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "infovqa_author_question_vision_isolation_zero_dose"
WORKER = joint.WORKER
ARMS, LOW, REAL, SHAM = joint.ARMS, joint.LOW, joint.REAL, joint.SHAM
STREAMS, PAIRS = vision.STREAMS, ((LOW, REAL), (LOW, SHAM), (REAL, SHAM))
GROUPS, SECONDS = 26, 60
EXPECTED = {"visual_forward": GROUPS * len(ARMS)}
BUDGET = [70, 8, 8]
FOCAL = ("InfoVQA_TRAIN:image:32818.jpeg", "reversed")


def command(run, mode):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def read_ledger(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def source_items():
    items, evidence, bindings = [], [], []
    sources = joint.validated_sources(joint.ROOT)
    weight_map, weight_pins = vision.weights(sources[0][1])
    for cohort, source, cases, processor in sources:
        names, pins = vision.weights(source)
        if names != weight_map or pins != weight_pins:
            raise ValueError("Source cohorts do not share the exact frozen visual weights")
        cases = [case for case in cases if case["dose_eighths"] == 0]
        ids = {case["id"] for case in cases}
        processor_rows = {row["id"]: row["arms"] for row in processor["rows"] if row["id"] in ids}
        source_ledger = source / "requests.jsonl"
        source_report = source / "analysis/report.json"
        scored = read(source_report)
        completion = read(source / "status.json")
        if completion["stage"] != "complete":
            raise ValueError("Prior author QA cohort is nonterminal")
        runtime = read(source / "runtime.json")
        if runtime.get("attn_implementation") != "sdpa":
            raise ValueError("Prior author QA must use the same stock SDPA backend")
        requests_by_key = {}
        for row in read_ledger(source_ledger):
            if row["kind"] == "qa" and row["id"] in ids:
                key = (row["id"], row["arm"])
                if key in requests_by_key:
                    raise ValueError("Duplicate historical QA receipt")
                requests_by_key[key] = row
        for case in cases:
            order = case["image_order"]
            rival_slot = 2 if order == joint.ORDERS[0] else 1
            arms = processor_rows[case["id"]]
            donor = {}
            for arm, ref in arms.items():
                request = requests_by_key[case["id"], arm]
                if any(request[key] != value for key, value in ref.items()) or request["vision_calls"] != 1:
                    raise ValueError("Original author QA GPU packet differs from its frozen CPU receipt")
                donor[arm] = request["donor_streams_sha256"]
                if len(donor[arm]) != len(STREAMS) or donor[arm] != request["consumed_streams_sha256"]:
                    raise ValueError("Missing original stock donor and consumed visual stream hashes")
            role = {"whole_page": 0, "target_crop": 3 - rival_slot, "rival_crop": rival_slot}
            case = {**case, "cohort": cohort, "view_by_role": role}
            items.append(case)
            evidence.append({"id": case["id"], "arms": arms, "historical_post_merger_sha256": donor})
        if cohort == "followup_nine":
            focal, = [row for row in scored["rows"] if (row["parent"], row["image_order"]) == FOCAL
                      and row["dose_eighths"] == 0]
            if focal["classification"] != {LOW: "own", REAL: "other_slot", SHAM: "own"}:
                raise ValueError("Declared retrospective focal case differs from the terminal author report")
        bindings.append({"cohort": cohort, "directory": str(source), "freeze_sha256": verify_freeze(source),
                         "ledger_sha256": sha(source_ledger), "report_sha256": sha(source_report)})
    parents = {case["parent"] for case in items}
    if (len(parents) != 13 or len(items) != GROUPS
            or Counter((case["parent"], case["image_order"]) for case in items) != Counter(product(parents, joint.ORDERS))
            or Counter(case["cohort"] for case in items) != {"first_four": 8, "followup_nine": 18}):
        raise ValueError("Expected both physical orders on every registered original InfoVQA parent")
    first = sources[0][3]
    return items, evidence, bindings, first, weight_map


def registered_packs(item, evidence, cfg):
    refs = {item["id"]: evidence["arms"]}
    packets = {arm: WORKER.verify_stock_pack(item, arm, refs, *cfg) for arm in ARMS}
    grid = packets[LOW][1]["image_grid_thw"]
    if [prod(shape) // 4 for shape in grid] != BUDGET or any(row["image_grid_thw"] != grid for _, row in packets.values()):
        raise ValueError("Visual budgets or actual Qwen3 image grids changed")
    torch = cfg[-1]
    patches = {arm: vision.tensor_parts(packet.pixel_values.bfloat16(), grid, True)
               for arm, (packet, _) in packets.items()}
    comparisons = {}
    for left, right in PAIRS:
        comparison = {}
        for role, slot in item["view_by_role"].items():
            rgb_matches = item["arms"][left]["views"][slot]["rgb_sha256"] == item["arms"][right]["views"][slot]["rgb_sha256"]
            result = vision.compare_tensors(patches[left][slot], patches[right][slot], torch)
            if result["bitwise_equal"] != (role != "rival_crop") or rgb_matches != result["bitwise_equal"]:
                raise ValueError("Only the rival may change across registered RGB and BF16 inputs")
            comparison[role] = result
        comparisons[f"{left}_vs_{right}"] = comparison
    return packets, {"grid_thw": grid, "input": comparisons}


def features(item, model, packets, grid, torch, device):
    captures = {arm: vision.capture(model, value[0], grid, torch, device) for arm, value in packets.items()}
    digests = {arm: [WORKER.tensor_sha(torch.cat(captured["post_merger"][stream]), torch) for stream in STREAMS]
               for arm, captured in captures.items()}
    comparisons = {}
    for left, right in PAIRS:
        comparisons[f"{left}_vs_{right}"] = {
            level: {stream: {role: vision.compare_tensors(captures[left][level][stream][slot],
                                                         captures[right][level][stream][slot], torch)
                             for role, slot in item["view_by_role"].items()}
                    for stream in STREAMS}
            for level in ("pre_merger", "post_merger")
        }
    return {"id": item["id"], "parent": item["parent"], "image_order": item["image_order"],
            "view_by_role": item["view_by_role"], "comparisons": comparisons,
            "post_merger_sha256": digests, "visual_forwards": len(packets)}


def panel(run):
    digest = verify_freeze(run)
    stage, manifest, cpu = [read(run / name) for name in ("stage.json", "manifest.json", "processor.json")]
    items = manifest["items"]
    if (stage["study_kind"] != STUDY or stage["training"] or stage["generates_text"]
            or stage["expected_counts"] != EXPECTED or stage["post_load_seconds"] != SECONDS or tuple(stage["arms"]) != ARMS
            or len(items) != GROUPS or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or [row["id"] for row in items] != [row["id"] for row in cpu["rows"]]
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["processor_sha256"] != sha(run / "processor.json")):
        raise ValueError("Frozen vision isolation contract changed")
    return digest, stage, manifest, cpu


def verify_packs(items, evidence, cfg, tiny=None):
    seen = set()
    for item, ref in zip(items, evidence, strict=True):
        packets, current = registered_packs(item, ref, cfg)
        if tiny is None:
            if current != ref["input_proof"]:
                raise ValueError("Snapshot changed the original RGB or BF16 view boundaries")
        else:
            ref["input_proof"] = current
            sig = tuple(map(tuple, current["grid_thw"]))
            if sig not in seen:
                smoke = features(item, tiny, packets, current["grid_thw"], cfg[-1], "cpu")
                if not all(roles[role]["bitwise_equal"] for pair in smoke["comparisons"].values()
                           for level in pair.values() for roles in level.values() for role in ("whole_page", "target_crop")):
                    raise ValueError("Reduced-width stock visual model failed per-view isolation")
                ref["random_cpu_smoke"] = smoke
                seen.add(sig)


def freeze(run):
    items, evidence, bindings, original, names = source_items()
    *cfg, versions = WORKER.initialize(original)
    torch = cfg[-1]
    torch.set_num_threads(4)
    tiny = vision.tiny_visual(cfg[1], torch)
    verify_packs(items, evidence, cfg, tiny=tiny)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
    run.mkdir(exist_ok=False)
    manifest, processor, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(manifest, {"items": items, "source_author_qa_bindings": bindings, "historical_focal_case": list(FOCAL),
                    "design_scope": "Retrospective diagnostic selected after original QA. All 13 originally admitted parents, both orders, zero target dose, low/real/sham.",
                    "interpretation": "Measures native per-view BF16 feature differences only. Cannot localize language-side causes or establish field-binding generality."})
    save(processor, {"rows": evidence, "runtime": versions, "qwen3_deepstack_visual_indexes": [8, 16, 24],
                     "gpu_requests": 0, "model_weights_loaded": False,
                     "vision_weight_keys_by_shard": dict(Counter(names.values()))})
    save(stage, {"study_kind": STUDY, "training": False, "generates_text": False, "arms": ARMS, "merged_budget": BUDGET,
                 "expected_counts": EXPECTED, "post_load_seconds": SECONDS, "model_source": str(WORKER.qwen3.MODEL),
                 "manifest_sha256": sha(manifest), "processor_sha256": sha(processor)})
    snapshot = run / "snapshot"
    copytree(Path(bindings[-1]["directory"]) / "snapshot", snapshot)
    for module in (vision, joint):
        entry = Path(getfile(module)).resolve()
        copy2(entry, snapshot / "Qwen_vl" / entry.relative_to(entry.parents[2]))
    entry = Path(__file__).resolve()
    copy2(entry, snapshot / "Qwen_vl" / entry.relative_to(entry.parents[2]))
    files = {manifest, processor, stage, Path(getfile(type(tiny))).resolve(), *(f for f in snapshot.rglob("*") if f.is_file())}
    base = {}
    for source in bindings:
        path = Path(source["directory"])
        files.update(path / name for name in ("freeze.json", "manifest.json", "processor.json", "stage.json",
                                              "runtime.json", "status.json", "requests.jsonl", "analysis/report.json"))
        base.update({row["path"]: row for row in read(path / "freeze.json")["files"]
                     if not Path(row["path"]).is_relative_to(path / "snapshot")})
    base.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [base[key] for key in sorted(base)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen {EXPECTED['visual_forward']} exact author QA visual inputs at {digest}", flush=True)


def cpu_entrance(run):
    _, _, manifest, proc = panel(run)
    *cfg, _ = WORKER.initialize(proc)
    cfg[-1].set_num_threads(4)
    verify_packs(manifest["items"], proc["rows"], cfg)
    if cfg[-1].cuda.is_initialized():
        raise RuntimeError("Snapshot CPU replay unexpectedly initialized CUDA")
    print(f"Replayed {EXPECTED['visual_forward']} frozen stock image packets on CPU", flush=True)


def execute(run):
    digest, _, manifest, proc = panel(run)
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError("An earlier vision isolation execution must be preserved")
    *cfg, versions = WORKER.initialize(proc)
    torch = cfg[-1]
    torch.set_num_threads(4)
    names, _ = vision.weights(Path(manifest["source_author_qa_bindings"][0]["directory"]))
    counts = {"visual_forward": 0}
    seal = {"study_kind": STUDY, "freeze_sha256": digest, "training": False, "generates_text": False,
            "expected_counts": EXPECTED, "stage_sha256": sha(run / "stage.json")}
    status(run, "loading", **seal, counts=counts)
    try:
        model = vision.actual_visual(cfg[1], torch, names)
        torch.cuda.synchronize()
        start = time.perf_counter()
        save(run / "runtime.json", {**versions, "vision_class": getfile(type(model)), "vision_weights_loaded_exactly": len(names),
                                    "vision_weight_keys_by_shard": dict(Counter(names.values())), "attention": "sdpa",
                                    "dtype": "bfloat16", "language_weights_loaded": False, "text_generated": False})
        for item, ref in zip(manifest["items"], proc["rows"], strict=True):
            if time.perf_counter() - start >= SECONDS:
                raise TimeoutError("Bounded vision-only diagnostic elapsed")
            packets, current = registered_packs(item, ref, cfg)
            if current != ref["input_proof"]:
                raise ValueError("Frozen RGB/BF16 view proof changed at GPU entrance")
            row = features(item, model, packets, current["grid_thw"], torch, "cuda:0")
            row["historical_post_merger_exact"] = row["post_merger_sha256"] == ref["historical_post_merger_sha256"]
            if not row["historical_post_merger_exact"]:
                raise ValueError(f"Native vision tower did not replay source post-merger hashes for {item['id']}")
            append(run / "requests.jsonl", row)
            counts["visual_forward"] += row["visual_forwards"]
            status(run, "running", **seal, counts=counts)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if elapsed > SECONDS or counts != EXPECTED:
            raise RuntimeError("Bounded native vision forwards did not finish as admitted")
        status(run, "complete", **seal, counts=counts, elapsed_seconds=elapsed)
    except BaseException as error:
        status(run, "failed", **seal, counts=counts, error=repr(error), traceback=traceback.format_exc())
        raise


def report(run):
    digest, _, manifest, processor = panel(run)
    state, runtime = (read(run / name) for name in ("status.json", "runtime.json"))
    ledger = run / "requests.jsonl"
    rows = read_ledger(ledger)
    if (state["stage"] != "complete" or state["counts"] != EXPECTED or state["freeze_sha256"] != digest
            or state["stage_sha256"] != sha(run / "stage.json") or state["elapsed_seconds"] > SECONDS
            or runtime["vision_weight_keys_by_shard"] != processor["vision_weight_keys_by_shard"]
            or runtime["language_weights_loaded"] or runtime["text_generated"]
            or [row["id"] for row in rows] != [row["id"] for row in manifest["items"]]
            or any(not row["historical_post_merger_exact"] for row in rows)):
        raise ValueError("Vision isolation ledger differs from the frozen and historically anchored contract")
    totals = defaultdict(Counter)
    for row in rows:
        for pair, levels in row["comparisons"].items():
            for level, streams in levels.items():
                for stream, roles in streams.items():
                    for role, result in roles.items():
                        equal = result["bitwise_equal"]
                        if equal != (result["different_rows"] == 0) or equal != (result["left_sha256"] == result["right_sha256"]):
                            raise ValueError("Bitwise equality, differing rows and evidence hash disagree")
                        totals[pair][level, stream, role, "same" if equal else "different"] += 1
    summary = {pair: {level: {stream: {role: {kind: counts[level, stream, role, kind] for kind in ("same", "different")}
                                       for role in ("whole_page", "target_crop", "rival_crop")}
                              for stream in STREAMS}
                      for level in ("pre_merger", "post_merger")}
               for pair, counts in totals.items()}
    focal, = [row for row in rows if (row["parent"], row["image_order"]) == FOCAL]
    destination = run / "analysis/report.json"
    if destination.exists():
        raise FileExistsError(destination)
    save(destination, {"study_kind": STUDY, "scope": manifest["design_scope"], "limit": manifest["interpretation"],
                       "parent_count": 13, "order_conditions": GROUPS, "counts": EXPECTED, "elapsed_seconds": state["elapsed_seconds"],
                       "source_author_qa_bindings": manifest["source_author_qa_bindings"], "run_freeze_sha256": digest,
                       "per_arm_exact_source_post_merger_matches": sum(row["visual_forwards"] for row in rows),
                       "ledger_sha256": sha(ledger), "summary": summary, "historical_focal_case": focal,
                       "training": False, "text_generated": False, "rows": rows})
    print(f"Verified InfoVQA visual isolation report {sha(destination)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    options = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        options.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        cpu_entrance(run)
    elif args.worker:
        execute(run)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "InfoVQA native vision-only diagnostic", post_load_seconds=SECONDS)
