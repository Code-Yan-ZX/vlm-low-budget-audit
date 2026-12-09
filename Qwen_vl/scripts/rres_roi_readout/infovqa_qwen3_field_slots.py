"""Replay an observed Qwen3 field rescue using same-slot grafts at the four native mergers."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass
from inspect import getfile
from pathlib import Path
from shutil import copy2
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_qwen3_field as field
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as stock
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUN = field.ROOT / "infovqa_qwen3_field_slots_20261202"
SOURCE = field.RUN
SOURCE_FREEZE = "826667e0d0c57cbe07e8506f738f68f0577b10d3648f563f6b14a40d2e4b0df2"
SOURCE_LEDGER = "2a1c322c80c518805e8d43e4f3b07a116c860e9bad2d3f6896d0c33d9425635e"
STUDY = "infovqa_qwen3_single_seen_field_slot_discrimination"
MODULE = "scripts.rres_roi_readout.infovqa_qwen3_field_slots"
LOW, LABEL, UID = field.LOW, field.LABEL, field.UID
GROUPS = ("numeric", "label", "remainder")
SINGLE_SETS = {group: (group,) for group in GROUPS}
SUITES = {**SINGLE_SETS, "all_local": GROUPS, "without_numeric": ("label", "remainder"),
          "without_label": ("numeric", "remainder")}
ARMS = (LOW, LABEL, *(f"post_{group}" for group in SUITES),
        *(f"pre_{group}" for group in (*GROUPS, "all_local")))
GATES = (LOW, LABEL, "post_numeric", "pre_numeric")
COUNTS = {"qa": len(ARMS), "gate": len(GATES)}
SECONDS = 180


def source_panel(source):
    run_pin, _, items, witness, _ = field.panel(source)
    audit, state = read(source / "analysis/report.json"), read(source / "status.json")
    ledger = source / "requests.jsonl"
    if (run_pin != SOURCE_FREEZE or sha(ledger) != SOURCE_LEDGER or state["stage"] != "complete"
            or audit["audit"]["ledger_sha256"] != SOURCE_LEDGER
            or audit["predictions"][LOW] != "13 million" or audit["predictions"][LABEL] != "9"):
        raise ValueError("The completed original Dogs label contrast changed")
    item, = items
    rows = load_rows(ledger)
    return item, witness, {arm: rows["qa", UID, arm, None] for arm in (LOW, LABEL)}


def slot_map(item, witness):
    packet = witness["rows"][0]["arms"][LOW]
    local_rows = 64
    total = packet["actual_visual_k"]
    first = total - local_rows // 4
    numeric = set(item["layout"]["closed_roi_patch_rows_zero_based"])
    label = set(witness["native_label_rows_zero_based"])
    numeric_cells, label_cells = ({first + row // 4 for row in entries} for entries in (numeric, label))
    local = set(range(first, total))
    if (packet["image_grid_thw"][1] != [1, 8, 8] or packet["pixel_values_shape"][0] != 4 * total
            or numeric != {4 * (cell - first) + k for cell in numeric_cells for k in range(4)}
            or not label or not numeric or numeric_cells & label_cells
            or not (numeric_cells | label_cells) <= local or not local - numeric_cells - label_cells):
        raise ValueError("Expected disjoint groups on the 4x4 native local merger grid")
    return {"context": list(range(first)), "numeric": sorted(numeric_cells), "label": sorted(label_cells),
            "remainder": sorted(local - numeric_cells - label_cells)}


def packet_pair(item, witness, processor, config, cls, torch):
    reference = {entry["id"]: entry["arms"] for entry in witness["rows"]}
    pairs = {arm: stock.verify_stock_pack(item, arm, reference, processor, config, cls, torch) for arm in (LOW, LABEL)}
    low, donor = (pairs[arm][0].pixel_values.bfloat16() for arm in (LOW, LABEL))
    changed = torch.nonzero(torch.any(low != donor, dim=-1)).flatten().tolist()
    slots = slot_map(item, witness)
    permitted = {4 * slot + k for slot in slots["label"] for k in range(4)}
    if not changed or not set(changed) <= permitted:
        raise ValueError("Historical label raster changed a non-label or zero BF16 input patch")
    return pairs, slots, changed


def verify_panel(run):
    digest = verify_freeze(run)
    stage = read(run / "stage.json")
    original, witness, history = source_panel(Path(stage["source"]))
    if (stage["study_kind"] != STUDY or stage["source_freeze_sha256"] != SOURCE_FREEZE
            or stage["source_ledger_sha256"] != SOURCE_LEDGER
            or stage["arms"] != list(ARMS) or stage["gate_arms"] != list(GATES) or stage["counts"] != COUNTS
            or stage["seconds"] != SECONDS or stage["training"]
            or stage["slots"] != slot_map(original, witness)):
        raise ValueError("Frozen single-case slot intervention contract changed")
    return digest, stage, original, witness, history


def command(run, mode):
    return [str(stock.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def freeze(run):
    item, witness, _ = source_panel(SOURCE)
    processor, config, cls, torch, _ = stock.initialize(witness)
    torch.set_num_threads(4)
    _, groups, changed = packet_pair(item, witness, processor, config, cls, torch)
    run.mkdir(exist_ok=False)
    stage, cpu = run / "stage.json", run / "cpu_pack.json"
    save(stage, {"study_kind": STUDY, "source": str(SOURCE), "source_freeze_sha256": SOURCE_FREEZE,
                 "source_ledger_sha256": SOURCE_LEDGER, "scope": "one historical Qwen3 Dogs label rescue",
                 "slots": groups, "arms": ARMS, "gate_arms": GATES, "counts": COUNTS, "seconds": SECONDS,
                 "source_of_graft": LABEL, "physical_receiver_for_all_grafts": LOW, "training": False})
    save(cpu, {"receipt_arms": [LOW, LABEL], "raw_bf16_donor_rows_differ_absolute": changed,
               "raw_bf16_numeric_rows_identical": True, "context_rows_identical": True, "gpu_requests": 0,
               "cuda_initialized": torch.cuda.is_initialized(), "model_weights_loaded": False,
               "consumer_streams": ["main_merger", *[f"deepstack_after_block_{i}"
                                    for i in config.vision_config.deepstack_visual_indexes]]})
    snapshot = run / "snapshot/Qwen_vl"
    files = {stage, cpu, SOURCE / "freeze.json", SOURCE / "status.json", SOURCE / "analysis/report.json",
             SOURCE / "requests.jsonl", SOURCE / "manifest.json", SOURCE / "processor.json"}
    source_file = SOURCE_ROOT / "scripts/rres_roi_readout/infovqa_qwen3_field_slots.py"
    for source in sorted(local_sources([source_file])):
        dest = snapshot / source.relative_to(SOURCE_ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        files.add(Path(copy2(source, dest)))
    pins = {row["path"]: row for row in read(SOURCE / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Frozen {verify_freeze(run)}: {COUNTS}, zero GPU requests", flush=True)


def cpu_entrance(run):
    _, _, item, witness, _ = verify_panel(run)
    processor, config, cls, torch, _ = stock.initialize(witness)
    torch.set_num_threads(4)
    _, _, changed = packet_pair(item, witness, processor, config, cls, torch)
    if torch.cuda.is_initialized() or changed != read(run / "cpu_pack.json")["raw_bf16_donor_rows_differ_absolute"]:
        raise ValueError("Frozen Qwen3 raw BF16 partition did not replay")
    print(f"Qwen3 CPU replay: {len(changed)} differing label-only patch rows, context and numeric rows identical", flush=True)


@dataclass
class Features:
    pre: tuple
    post: tuple


def ordered_rows(slots, merger_input):
    return [4 * slot + i for slot in slots for i in range(4)] if merger_input else slots


def partition_sha(tensors, groups, pre, torch):
    return {name: [tensor_sha(x[ordered_rows(rows, pre)], torch) for x in tensors] for name, rows in groups.items()}


def request(model, proc, packet, expected, deadline, torch, groups, arm, anchors):
    # These hooks register before the stock output and consumption checks.
    # Each input hook clones its local tensor, so the native visual blocks
    # and unmodified DeepStack branches continue on the original path.
    visual = model.model.visual
    mergers = (visual.merger, *visual.deepstack_merger_list)
    if len(mergers) != 4:
        raise ValueError("The bound Qwen3 checkpoint did not expose all four native mergers")
    mode, name = arm.split("_", 1) if arm not in (LOW, LABEL) else ("anchor", None)
    selected = sorted({slot for group in SUITES[name] for slot in groups[group]}) if name else []
    traces_pre, raw_pre, raw_post, sent = {}, {}, [], []

    def combine(receiver, donor, patch_rows):
        result = receiver.clone()
        rows = ordered_rows(selected, patch_rows)
        result[rows] = donor[rows]
        return result

    def before(index, inputs):
        first, = inputs
        if index in traces_pre or first.ndim != 2 or first.shape[0] != expected["pixel_values_shape"][0]:
            raise ValueError("Expected a single instance of the full native pre-merger patch sequence")
        raw_pre[index] = first.clone()
        if mode != "anchor" and not torch.equal(first, anchors[LOW].pre[index]):
            raise ValueError("The pre-merger receiver differed from the actual low visual encode")
        if mode == "pre":
            first = combine(first, anchors[LABEL].pre[index], True)
        traces_pre[index] = first.clone()
        return (first,)

    def after(_module, _inputs, output):
        main, deepstack = output
        raw = [main, *deepstack]
        if raw_post or len(raw) != 4 or any(len(stream) != expected["actual_visual_k"] for stream in raw):
            raise ValueError("Expected one physical vision call producing four merged streams")
        raw_post.extend(stream.clone() for stream in raw)
        if mode == "post":
            if not all(torch.equal(stream, reference) for stream, reference in zip(raw, anchors[LOW].post, strict=True)):
                raise ValueError("The post-merger receiver differed from the actual low visual encode")
            raw = [combine(stream, donor, False) for stream, donor in zip(raw, anchors[LABEL].post, strict=True)]
        sent.extend(stream.clone() for stream in raw)
        return raw[0], raw[1:]

    def attach_before(merger, index):
        return merger.register_forward_pre_hook(lambda _module, inputs: before(index, inputs))

    with torch.inference_mode(), ExitStack() as hooks:
        for index, merger in enumerate(mergers):
            hooks.enter_context(attach_before(merger, index))
        hooks.enter_context(visual.register_forward_hook(after))
        record = stock.qwen3.generate(model, proc, packet, expected, deadline, torch)
    features = Features(tuple(traces_pre[i] for i in range(4)), tuple(sent))
    if mode != "anchor":
        selected_set = set(selected)
        low = [slot for slots in groups.values() for slot in slots if slot not in selected_set]
        for pre in (False, True):
            base = ordered_rows(low if (pre and mode == "pre") or not pre else low + selected, pre)
            donor = ordered_rows(selected, pre)
            current = features.pre if pre else features.post
            original = anchors[LOW].pre if pre else anchors[LOW].post
            replacement = anchors[LABEL].pre if pre else anchors[LABEL].post
            if any(not torch.equal(actual[base], ref[base]) for actual, ref in zip(current, original, strict=True)):
                raise ValueError("An untouched receiver slot changed at a native boundary")
            if (not pre or mode == "pre") and any(not torch.equal(actual[donor], ref[donor]) for actual, ref in
                                                 zip(current, replacement, strict=True)):
                raise ValueError("A graft did not place the exact registered donor rows in every stream")
    if record["consumed_streams_sha256"] != [tensor_sha(stream, torch) for stream in features.post]:
        raise ValueError("The resulting slot graft did not reach all native language injections")
    info = {"boundary": mode, "selected_slots": selected,
            "raw_pre_sha256_by_group": partition_sha(tuple(raw_pre[i] for i in range(4)), groups, True, torch),
            "loaded_pre_merge_sha256_by_group": partition_sha(features.pre, groups, True, torch),
            "native_post_sha256_by_group": partition_sha(tuple(raw_post), groups, False, torch),
            "loaded_post_merge_sha256_by_group": partition_sha(features.post, groups, False, torch)}
    return {**record, "graft": info}, features


def run_worker(run):
    from transformers import Qwen3VLForConditionalGeneration

    run_pin, stage, item, witness, historic = verify_panel(run)
    if any((run / file).exists() for file in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError(f"The frozen graft run {run} already has a runtime")
    processor, config, cls, torch, runtime = stock.initialize(witness)
    packs, groups, observed = packet_pair(item, witness, processor, config, cls, torch)
    if observed != read(run / "cpu_pack.json")["raw_bf16_donor_rows_differ_absolute"]:
        raise ValueError("Live label donor changed a different raw BF16 patch footprint")
    fixed = {"study_kind": STUDY, "freeze_sha256": run_pin, "expected_counts": COUNTS, "training": False,
             "parents": 1, "stage_sha256": sha(run / "stage.json")}
    ledger = run / "requests.jsonl"
    counts = {"qa": 0, "gate": 0}
    status(run, "loading", **fixed, counts=counts)
    try:
        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            stock.qwen3.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            low_cpu_mem_usage=True, output_loading_info=True, device_map={"": "cuda:0"})
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("The actual Qwen3 checkpoint loaded with mismatch")
        model.eval().requires_grad_(False)
        torch.cuda.synchronize()
        save(run / "runtime.json", {**runtime, "model_source": getfile(type(model)), "loading_info": loading,
                                    "dtype": "bfloat16", "natural_greedy": True, "training": False,
                                    "attn_implementation": model.config._attn_implementation,
                                    "deepstack_visual_indexes": model.model.visual.deepstack_visual_indexes})
        started = time.perf_counter()
        deadline = started + stage["seconds"]
        anchors, qa = {}, {}
        status(run, "running", **fixed, counts=counts)
        for kind, suite in (("qa", ARMS), ("gate", GATES)):
            for arm in suite:
                ingress = LABEL if arm == LABEL else LOW
                packet, expected = packs[ingress]
                record, features = request(model, processor, packet, expected, deadline, torch, groups, arm, anchors)
                if kind == "qa":
                    qa[arm] = record
                    if arm in (LOW, LABEL):
                        anchors[arm] = features
                        if not all(stock.qwen3.equal_fields(record, historic[arm], stock.REPLAY).values()):
                            raise ValueError(f"The actual frozen whole-packet historical anchor did not replay: {arm}")
                elif (not all(stock.qwen3.equal_fields(record, qa[arm], stock.REPLAY).values())
                      or record["graft"] != qa[arm]["graft"]):
                    raise ValueError(f"The repeated native-stream receipt changed for {arm}")
                append(ledger, {"id": UID, "parent": item["parent"], "arm": arm, "kind": kind, "repeat": None,
                                "status": "complete", "physical_input_arm": ingress, **record})
                counts[kind] += 1
        status(run, "complete", **fixed, counts=counts, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", **fixed, counts=counts, error=repr(error), traceback=traceback.format_exc())
        raise


def summarize(run):
    digest, stage, item, witness, historical = verify_panel(run)
    live = read(run / "status.json")
    ledger = load_rows(run / "requests.jsonl")
    schedule = [(kind, UID, arm, None) for kind, suite in (("qa", ARMS), ("gate", GATES)) for arm in suite]
    if (live["stage"] != "complete" or live["counts"] != COUNTS or live["freeze_sha256"] != digest
            or list(ledger) != schedule):
        raise ValueError("Slot intervention did not complete the frozen request ledger")
    rows = {arm: ledger["qa", UID, arm, None] for arm in ARMS}
    ingress = witness["rows"][0]["arms"]
    anchors = {arm: stock.qwen3.equal_fields(rows[arm], historical[arm], stock.REPLAY) for arm in (LOW, LABEL)}
    gates = {arm: stock.qwen3.equal_fields(rows[arm], ledger["gate", UID, arm, None], stock.REPLAY) for arm in GATES}
    if not all(all(values.values()) for values in (*anchors.values(), *gates.values())):
        raise ValueError("Runtime QA/gate and historical anchor did not replicate")
    prepost = {}
    for arm, row in rows.items():
        physical = LABEL if arm == LABEL else LOW
        if (row["parent"] != item["parent"] or row["physical_input_arm"] != physical or row["vision_calls"] != 1
                or row["truncated"] or not all(row[key] == value for key, value in ingress[physical].items())
                or row["consumed_streams_sha256"] != row["donor_streams_sha256"]
                or row["deepstack_injections_sha256"] != row["consumed_streams_sha256"][1:]
                or not all(stock.qwen3.equal_fields(rows[LOW], row, stock.qwen3.LANGUAGE_LAYOUT).values())
                or row["graft"]["loaded_post_merge_sha256_by_group"]["context"] !=
                   rows[LOW]["graft"]["loaded_post_merge_sha256_by_group"]["context"]):
            raise ValueError(f"Frozen raw prompt, visual geometry, or four-stream consumption was lost at {arm}")
        selected = row["graft"]["selected_slots"]
        for group, slots in stage["slots"].items():
            source = LABEL if set(slots) <= set(selected) else LOW
            if arm == LABEL:
                source = LABEL
            for boundary in ("loaded_pre_merge_sha256_by_group", "loaded_post_merge_sha256_by_group"):
                expected = LOW if boundary == "loaded_pre_merge_sha256_by_group" and arm.startswith("post_") else source
                if row["graft"][boundary][group] != rows[expected]["graft"][boundary][group]:
                    raise ValueError(f"Reported native group partition did not match {expected}/{group} at {arm}")
    for group in (*GROUPS, "all_local"):
        before, after = (rows[f"{boundary}_{group}"] for boundary in ("pre", "post"))
        prepost[group] = stock.qwen3.equal_fields(before, after, stock.REPLAY)
        if not all(prepost[group].values()):
            raise ValueError(f"Same-slot pre/post graft failed exact native merger equivalence at {group}")
    for boundary in ("pre", "post"):
        all_local = rows[f"{boundary}_all_local"]
        comparison = tuple(field for field in stock.REPLAY if field != "packed_pixels_sha256")
        if not all(stock.qwen3.equal_fields(all_local, rows[LABEL], comparison).values()):
            raise ValueError("Full local donor graft did not replay the label-only answer and logits")
    report = {"study_kind": STUDY, "scope": "one outcome-selected chart, no frequency inference",
              "model_training": False, "audit": {"freeze_sha256": digest, "ledger_sha256": sha(run / "requests.jsonl"),
                                                 "historical_ledger_sha256": SOURCE_LEDGER, "counts": COUNTS},
              "slots": stage["slots"], "exact_anchors": anchors, "exact_gates": gates,
              "exact_pre_post_native_merger_boundaries": prepost,
              "answers": {key: row["answer"] for key, row in rows.items()},
              "answer_ids": {key: row["token_ids"] for key, row in rows.items()},
              "four_streams": {key: row["graft"] for key, row in rows.items()}}
    save(run / "analysis/report.json", report)
    print("Exact pre/post slot effects", report["answers"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.start_frozen:
        digest, _, _, _, _ = verify_panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 Dogs slot tracing",
                      post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        cpu_entrance(run)
    elif args.worker:
        run_worker(run)
    else:
        summarize(run)
