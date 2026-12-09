"""Freeze a bounded, pre-stratified original-question replica on GLM-4.1V."""
# ruff: noqa: E402

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
import json
import subprocess
import sys
import time
import traceback

# The established GLM environment lacks PyArrow. Keep its own native packages higher-priority.
GEOMETRY_IMPORT_PATH = "/home/dell/miniconda3/envs/qwen3vl_clean/lib/python3.10/site-packages"
if GEOMETRY_IMPORT_PATH not in sys.path:
    sys.path.append(GEOMETRY_IMPORT_PATH)

from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_fields_glm_preflight as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin


glm, stock = native.glm, native.glm.stock
SOURCE = native.OUT
OUT = native.ROOT / "tatdqa_native_connected_fields_glm_20261203"
SOURCE_SHA = "dc4b204d2deff5fba69c11d13b199469da01a529831ea55b592331b40607f531"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_fields_glm_run"
STUDY = "native_connected_label_value_glm4v_98_tokens_exact_source_bounds"
ARMS = native.ARMS
LOW, REAL, SHAM = ARMS
CAP = 2048
SHARDS = ("shard_01", "shard_02")
CLASSES = ("strict", "intermediate_numeric_sensitivity", "low_ocr_confidence_sensitivity")
TOTAL = {"qa": 60, "gate": 4}


def source_inputs(source):
    if verify_freeze(source) != SOURCE_SHA:
        raise ValueError("Expected the exact five-page native GLM physical and CPU roster")
    manifest, optics, cpu = [read(source / f) for f in ("manifest.json", "physical.json", "processor.json")]
    if optics["model_outcomes_read"] or optics["gpu_requests"] or cpu["weight_tensors_loaded"] or cpu["gpu_requests"]:
        raise ValueError("The same-crop roster must come from the no-model physical qualification")
    strata = {}
    for parent in optics["parents"]:
        if parent["both_fields_optically_eligible"]:
            key = CLASSES[0] if parent["source_no_extra_printed_numbers"] else CLASSES[1]
        else:
            key = CLASSES[2]
            failures = [name for field in parent["fields"] for name, passed in field["optical_gates"].items() if not passed]
            labels = [line for field in parent["fields"] for line in field["label_ocr"] if not line["real_exact_confident"]]
            if (failures != ["all_real_labels_exact"] or len(labels) != 1
                    or labels[0]["ocr"][REAL]["normalized_text"] != glm.ocr.normalize(labels[0]["text"])):
                raise ValueError("Sensitivity page has a discrepancy beyond the predeclared character confidence failure")
        strata[parent["parent"]] = key
    if Counter(strata.values()) != {CLASSES[0]: 3, CLASSES[1]: 1, CLASSES[2]: 1}:
        raise ValueError("Strict and predeclared sensitivity counts differ")
    proofs = {case["id"]: case for case in cpu["cases"]}
    items = [{**row, "optical_stratum": strata[row["parent"]], "height_band": strata[row["parent"]]}
             for row in manifest["items"]]
    if len(items) != 20 or proofs.keys() != {item["id"] for item in items} or any(
            not case["outside_label_cpu_bf16_exact"] or not case["nonempty_glm_label_changes"] for case in proofs.values()):
        raise ValueError("A label intervention is empty or leaks beyond its fixed permitted native patches")
    for item in items:
        answers = {glm.canonical(ref) for ref in item["answers"]}
        if glm.canonical(item["other_printed"]) in answers or glm.canonical(item["printed_number"]) not in answers:
            raise ValueError("Printed author target and rival references must be exact and distinct")
    cases = {item["id"]: {**proofs[item["id"]], "seed": stock.frozen_seed(item["parent"])} for item in items}
    return items, cases, cpu["runtime"], strata


def groups(items, strata):
    strict = sorted(parent for parent, group in strata.items() if group == CLASSES[0])
    sensitivity = [next(parent for parent, group in strata.items() if group == which) for which in CLASSES[1:]]
    plan = []
    for idx, parents in enumerate(([strict[0], strict[1], sensitivity[0]], [strict[2], sensitivity[1]])):
        ids = [item["id"] for item in items if item["parent"] in parents]
        gate = next(item["id"] for item in items if item["parent"] == parents[0])
        counts = {"qa": len(ids) * 3, "gate": 2}
        plan.append({"name": SHARDS[idx], "parents": parents, "ordered_question_ids": ids,
                     "gate": [gate, (LOW, SHAM)[idx]], "counts": counts,
                     "deadline_seconds": 60 * sum(counts.values())})
    return plan


def panel(run):
    digest = verify_freeze(run)
    manifest, processor, stage = [read(run / f) for f in ("manifest.json", "processor.json", "stage.json")]
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or manifest["training"] or manifest["model_outcomes_used_for_admission"]
            or stage["preflight_sha256"] != SOURCE_SHA or stage["counts"] != TOTAL or stage["decode"] != stock.DECODE
            or stage["cap"] != CAP or tuple(stage["arms"]) != ARMS or stage["groups"] != groups(items, manifest["strata"])
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["processor_sha256"] != sha(run / "processor.json")
            or processor["gpu_requests"] or processor["model_weights_loaded"] or processor["cpu_packs"] != TOTAL["qa"]
            or len({item["id"] for item in items}) != 20):
        raise ValueError("The frozen GLM connected QA census or run plan changed")
    return digest, stage, items, processor


def command(run, action):
    return [str(glm.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), *action]


def freeze(run, source):
    items, cases, runtime, strata = source_inputs(source)
    configs, shards = glm.receipt.verify_checkpoint_receipt()
    plan = groups(items, strata)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "items": items, "strata": strata,
              "scope": "Five previously exposed Qwen3 source pages. Three predeclared strict and two separate sensitivity parents.",
              "training": False, "model_outcomes_used_for_admission": False})
    save(pp, {"cases": cases, "cpu_packs": TOTAL["qa"], "runtime": runtime, "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp)})
    save(sp, {"study_kind": STUDY, "arms": ARMS, "counts": TOTAL, "groups": plan, "decode": stock.DECODE,
              "cap": CAP, "training": False, "preflight_sha256": SOURCE_SHA, "manifest_sha256": sha(mp),
              "processor_sha256": sha(pp), "strict_scoring": "Only exact complete answers count as hits in the primary three pages. "
                      "Report original values, raw token sequences, truncation and sensitivity strata separately."})
    snap = run / "snapshot/Qwen_vl"
    navigation = run / "snapshot/navigation"
    navigation.mkdir(parents=True)
    nav_file = Path(copy2(glm.QWEN_ROOT.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md"))
    paths = {mp, pp, sp, source / "freeze.json", source / "manifest.json", source / "physical.json", glm.receipt.ARCHIVE, nav_file}
    for code in sorted(local_sources([Path(__file__).resolve()])):
        dest = snap / code.relative_to(glm.QWEN_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(code, dest)))
    pins = {row["path"]: row for row in (*configs, *shards, *read(source / "freeze.json")["files"])}
    pins.update({str(path): pin(path) for path in paths})
    pins.update({path: pin(Path(path)) for path in runtime["native_code"]})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    for group in plan:
        leaf = run / group["name"]
        leaf.mkdir()
        (leaf / "snapshot").symlink_to(run / "snapshot", target_is_directory=True)
        scope = leaf / "scope.json"
        save(scope, group)
        save(leaf / "freeze.json", {"files": [pin(path) for path in (scope, run / "freeze.json", sp)]})
    subprocess.run(command(run, ["--cpu-entrance"]), cwd=snap, env=dict(environment(snap), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Frozen GLM connected original QA", TOTAL, verify_freeze(run), [verify_freeze(run / key) for key in SHARDS], flush=True)


def entrance(run):
    _, _, items, proof = panel(run)
    runtime = glm.initialize(proof)
    for item in items:
        for arm in ARMS:
            _, result = native.pack(item, arm, runtime)
            if result != proof["cases"][item["id"]]["arms"][arm]:
                raise ValueError("The snapshot GLM processor did not replay the stored native packet")
    if runtime[2].cuda.is_initialized():
        raise ValueError("CPU entrance initialized CUDA")
    print("All 60 connected GLM packets revalidated from the exact snapshot on CPU", flush=True)


def schedule(group):
    uid, arm = group["gate"]
    yield from (("gate", uid, arm, repeat) for repeat in range(2))
    yield from (("qa", uid, arm, None) for uid in group["ordered_question_ids"] for arm in ARMS)


def load_shard(run, stage, which):
    out = run / which
    digest = verify_freeze(out)
    group = next(entry for entry in stage["groups"] if entry["name"] == which)
    if read(out / "scope.json") != group or (out / "snapshot").resolve(strict=True) != run / "snapshot":
        raise ValueError("The selected shard is not bound to its exact frozen parent list")
    return out, digest, group


def worker(run, which):
    from transformers import Glm4vForConditionalGeneration

    _, stage, items, proof = panel(run)
    out, digest, group = load_shard(run, stage, which)
    if any((out / file).exists() for file in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError("A shard execution must use its own previously unused frozen path")
    lookup = {item["id"]: item for item in items}
    runtime = glm.initialize(proof)
    processor, _, torch, _ = runtime
    counts, previous = Counter(), None
    summary = {"study_kind": STUDY, "freeze_sha256": digest, "expected_counts": group["counts"], "training": False}
    status(out, "loading", **summary, counts={})
    try:
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if (any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                or any(getattr(model.generation_config, key) != value for key, value in stage["decode"].items())):
            raise ValueError("Exact native GLM checkpoint or parent-seed decode policy differs")
        torch.cuda.synchronize(model.device)
        save(out / "runtime.json", {**proof["runtime"], "native_decode": stage["decode"], "training": False,
                                    "max_new_tokens": CAP, "dtype": "bfloat16", "attn_implementation": "sdpa", "loading": loading})
        deadline = time.perf_counter() + group["deadline_seconds"]
        for kind, uid, arm, repeat in schedule(group):
            item, case = lookup[uid], proof["cases"][uid]
            batch, expected = native.pack_batch(item, arm, runtime)
            if expected != case["arms"][arm]:
                raise ValueError("The actual native stock packed input does not match its CPU receipt")
            row = stock.generate(model, processor, torch, item, arm, batch, expected, case["seed"], deadline, max_new_tokens=CAP)
            append(out / "requests.jsonl", {**row, "kind": kind, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()):
                raise RuntimeError(f"The GLM request {uid}/{arm} did not replay or exhausted its shard deadline")
            if kind == "gate":
                if previous is not None and any(previous[key] != row[key] for key in glm.REPLAY_KEYS):
                    raise ValueError("Native GLM same-parent-seed replay changed beneath the model")
                previous = row
            counts[kind] += 1
            status(out, "running", **summary, counts=dict(counts), active={"kind": kind, "id": uid, "arm": arm})
        if dict(counts) != group["counts"]:
            raise ValueError("The bounded source shard did not finish its complete registered roster")
        status(out, "complete", **summary, counts=dict(counts))
    except BaseException as error:
        status(out, "failed", **summary, counts=dict(counts), error=repr(error), traceback=traceback.format_exc())
        raise


def classified(item, row):
    if row["truncated"] or row["answer_absent"]:
        return "incomplete"
    if glm.canonical(row["answer"]) == glm.canonical(item["other_printed"]):
        return "other_field"
    if glm.canonical(row["answer"]) in {glm.canonical(answer) for answer in item["answers"]}:
        return "correct"
    return "other"


def report(run):
    _, stage, items, proof = panel(run)
    data = defaultdict(dict)
    complete = {}
    for group in stage["groups"]:
        leaf, digest, _ = load_shard(run, stage, group["name"])
        seal = read(leaf / "status.json")
        raw = [json.loads(line) for line in (leaf / "requests.jsonl").read_text().splitlines() if line]
        if (seal["stage"] != "complete" or seal["counts"] != group["counts"] or seal["freeze_sha256"] != digest
                or [(row["kind"], row["id"], row["arm"], row["repeat"]) for row in raw] != list(schedule(group))):
            raise ValueError("Exactly one terminal entry per frozen condition and two gates per shard are required")
        if any(raw[0][key] != raw[1][key] for key in glm.REPLAY_KEYS):
            raise ValueError("The persisted GLM gate replays differ")
        for row in raw:
            expected = proof["cases"][row["id"]]
            target = expected["arms"][row["arm"]]
            if (row["seed"] != expected["seed"] or row["visual_k"] != target["visual_k"] or row["grids"] != target["grid_thw"]
                    or not all(row["runtime_integrity"].values()) or row["status"] != "complete"):
                raise ValueError("Actual GLM receipt differs from the CPU shard contract")
            if row["kind"] == "qa":
                data[row["id"]][row["arm"]] = row
        complete[group["name"]] = {"counts": group["counts"], "ledger_sha256": sha(leaf / "requests.jsonl")}
    rows = []
    for item in items:
        arms = data[item["id"]]
        rows.append({**{key: item[key] for key in ("id", "parent", "original_id", "image_order", "optical_stratum")},
                     "classes": {arm: classified(item, value) for arm, value in arms.items()},
                     "raw_completions": {arm: {key: value[key] for key in ("answer", "raw_generation_text", "generated_token_ids",
                                                                          "truncated", "cap_reached", "answer_absent")}
                                         for arm, value in arms.items()}})
    strata = {name: {arm: dict(Counter(row["classes"][arm] for row in rows if row["optical_stratum"] == name)) for arm in ARMS}
              for name in CLASSES}
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving the existing terminal report")
    save(target, {"shards": complete, "main_stratum": CLASSES[0], "by_stratum": strata, "rows": rows})
    print("GLM connected complete", {group: row[REAL] for group, row in strata.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze-only", action="store_true")
    action.add_argument("--cpu-entrance", action="store_true")
    action.add_argument("--worker", choices=SHARDS)
    action.add_argument("--report", action="store_true")
    options = parser.parse_args()
    root = options.run_dir.resolve()
    if options.freeze_only:
        freeze(root, options.source.resolve(strict=True))
    elif options.cpu_entrance:
        entrance(root)
    elif options.worker:
        worker(root, options.worker)
    else:
        report(root)
