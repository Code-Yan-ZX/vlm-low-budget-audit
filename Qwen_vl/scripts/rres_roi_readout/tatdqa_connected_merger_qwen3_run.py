"""Freeze and run the Qwen3 four-stream connected field merger intervention."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from inspect import getfile, signature
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as scoring
from scripts.rres_roi_readout import infovqa_qwen3_field_slots as dogs
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as stock
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as native
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = native.joint.ROOT
SOURCE = native.RUN
SOURCE_SHA = "1adfdd6b1205c8274aac068bb07fb8e58bc5b030b1181d4fb42a03590c9649c1"
PREFLIGHT = ROOT / "cpu_tatdqa_connected_merger_preflight_20261203"
PREFLIGHT_SHA = "f57c0644214a944e0e32c4911379cc9ef793c439454875d6e45e40dfb71f3a39"
RUN = ROOT / "tatdqa_connected_merger_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_merger_qwen3_run"
STUDY = "tatdqa_connected_qwen3_four_stream_native_merger"
LOW, REAL, SHAM = ANCHORS = native.ARMS
POST_LABEL, POST_NUMERAL, POST_REST, POST_SHAM, POST_FULL, PRE_LABEL = (
    "post_true_label", "post_true_numeral", "post_true_remainder", "post_sham_label", "post_true_full_local", "pre_true_label")
GRAFTS = {POST_LABEL: ("post", REAL, ("label",)), POST_NUMERAL: ("post", REAL, ("numeral",)),
          POST_REST: ("post", REAL, ("remainder",)), POST_SHAM: ("post", SHAM, ("label",)),
          POST_FULL: ("post", REAL, ("label", "numeral", "remainder")), PRE_LABEL: ("pre", REAL, ("label",))}
ARMS = (*ANCHORS, *GRAFTS)
COUNTS = {"qa": 144, "gate": 4}
K, SECONDS = 98, 900
SCORING = ("Report exact original answer, exact competing printed value, other, or incomplete per original question and order. "
           "Compare true label-slot against numeral-slot, remaining-local, and same-slot sham. The full-local and pre/post "
           "conditions are exact technical checks. Parents are the four historically exposed optical candidates.")


def fixtures(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], POST_LABEL]]


def schedule(items):
    gates = dict(fixtures(items))
    for item in items:
        uid = item["id"]
        for arm in ARMS:
            yield "qa", uid, arm, None
            if gates.get(uid) == arm:
                for repeat in range(2):
                    yield "gate", uid, arm, repeat


def physical_arm(arm):
    return arm if arm in ANCHORS else LOW


def bound_sources():
    if verify_freeze(PREFLIGHT) != PREFLIGHT_SHA or verify_freeze(SOURCE) != SOURCE_SHA:
        raise ValueError("Changed exact four-parent CPU feasibility or stock input lineage")
    plans = read(PREFLIGHT / "manifest.json")
    optics = read(PREFLIGHT / "report.json")
    _, _, source, cpu, _ = native.panel(SOURCE)
    ids = {row["id"]: row for row in plans["items"]}
    items = [{**row, "slots": ids[row["id"]]["merged_slot_groups"]} for row in source if row["strict_two_numbers_only"]]
    if (set(ids) != {item["id"] for item in items} or len(items) != 16 or plans["vlm_requests"] or plans["training"]
            or optics["model_outcomes_read"] or optics["learned_model_weights_loaded"] or optics["gpu_requests"]
            or len(optics["all_four_stream_cpu_order_checks"]) != 8):
        raise ValueError("Any enrollment outside the original four-page, outcome-free geometry is invalid")
    allowed = set(ids)
    rows = [row for row in cpu["rows"] if row["id"] in allowed]
    for item, ref in zip(items, rows, strict=True):
        plan = ids[item["id"]]
        slots = item["slots"]
        if (ref["id"] != item["id"] or plan["official_stock_layout_and_grid"] != ref["arms"][LOW]
                or set(slots["label"]) & set(slots["numeral"]) or sorted(sum(slots.values(), [])) != list(range(K))
                or scoring.classify(item, item["printed_number"]) != "correct"
                or scoring.classify(item, item["other_printed"]) != "other_field"):
            raise ValueError("Frozen native slot/gold mismatch")
    return items, {**cpu, "rows": rows, "cpu_packs": len(rows) * len(ANCHORS)}


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["outcomes_used_for_admission"] or manifest["source_freeze_sha256"] != SOURCE_SHA
            or stage["preparation_freeze_sha256"] != PREFLIGHT_SHA or manifest["scoring"] != SCORING
            or tuple(stage["arms"]) != ARMS or tuple(stage["anchor_arms"]) != ANCHORS
            or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != fixtures(items)
            or stage["max_new_tokens"] != stock.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_sha256"] != sha(pp) or proof["gpu_requests"] or proof["model_weights_loaded"]
            or proof["cpu_packs"] != len(items) * len(ANCHORS) or len(items) * len(ARMS) != COUNTS["qa"]
            or set(Counter(item["parent"] for item in items).values()) != {4}
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen stock four-stream run or its question/order contract changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(stock.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def cpu_entrance(run):
    def anchor_panel(path):
        digest, stage, items, proof, rest = panel(path)
        return digest, {**stage, "arms": ANCHORS}, items, proof, rest

    if "allow_truncated" not in signature(stock.qwen3.generate).parameters:
        raise RuntimeError("Run snapshot lacks the stock capped-completion archive path")
    stock.cpu_entrance(run, panel_loader=anchor_panel)


def freeze(run):
    items, proof = bound_sources()
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"items": items, "study_kind": STUDY, "source_freeze_sha256": SOURCE_SHA, "training": False,
              "outcomes_used_for_admission": False, "scoring": SCORING})
    save(pp, {**proof, "manifest_sha256": sha(mp)})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "anchor_arms": ANCHORS,
              "grafts": GRAFTS, "gate_fixtures": fixtures(items), "expected_counts": COUNTS,
              "image_slots": 3, "local_visual_k": [14, 14], "post_load_seconds": SECONDS,
              "max_new_tokens": stock.qwen3.CAP, "preparation_freeze_sha256": PREFLIGHT_SHA,
              "manifest_sha256": sha(mp), "processor_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(SOURCE / "snapshot", snap)
    current = Path(__file__).resolve().parents[2]
    for dependency in sorted(local_sources([Path(__file__).resolve()])):
        rel = dependency.relative_to(current)
        dst = snap / "Qwen_vl" / rel
        if not dst.exists() or dependency == Path(stock.qwen3.__file__).resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            copy2(dependency, dst)
    paths = {mp, pp, sp, PREFLIGHT / "freeze.json", SOURCE / "freeze.json", SOURCE / "manifest.json", SOURCE / "processor.json",
             *(p for p in snap.rglob("*") if p.is_file())}
    pins = {row["path"]: row for row in read(PREFLIGHT / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[name] for name in sorted(pins)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen connected four-stream merger {digest}: {COUNTS}, no GPU requests", flush=True)


def request(model, proc, packet, witness, deadline, torch, groups, arm, anchors):
    visual = model.model.visual
    mergers = (visual.merger, *visual.deepstack_merger_list)
    mode, source, names = GRAFTS.get(arm, ("anchor", None, ()))
    selected = sorted({slot for name in names for slot in groups[name]})
    other = sorted(set(range(K)) - set(selected))
    received_pre, received_post = {}, []

    def mix(receiver, donor, rows):
        merged = receiver.clone()
        merged[rows] = donor[rows]
        return merged

    def before(index, positional):
        first, = positional
        if first.ndim != 2 or first.shape[0] != 4 * K or index in received_pre:
            raise RuntimeError("Expected distinct 392-row native inputs for all four mergers")
        if mode != "anchor" and not torch.equal(first, anchors[LOW].pre[index]):
            raise RuntimeError("A graft's physical pre-merger receiver differs from native low")
        if mode == "pre":
            first = mix(first, anchors[source].pre[index], dogs.ordered_rows(selected, True))
        received_pre[index] = first.clone()
        return (first,)

    def after(_module, _positional, output):
        main, deep = output
        streams = [main, *deep]
        if received_post or len(streams) != 4 or any(x.ndim != 2 or x.shape[0] != K for x in streams):
            raise RuntimeError("Expected four native aligned 98-row merger outputs")
        if mode == "post":
            if any(not torch.equal(a, b) for a, b in zip(streams, anchors[LOW].post, strict=True)):
                raise RuntimeError("A graft's raw merged receiver differs from native low")
            streams = [mix(a, b, selected) for a, b in zip(streams, anchors[source].post, strict=True)]
        received_post.extend(x.clone() for x in streams)
        return streams[0], streams[1:]

    if len(mergers) != 4:
        raise RuntimeError("The checkpoint changed its expected four native mergers")
    with ExitStack() as hooks:
        for index, merger in enumerate(mergers):
            def capture(_module, args, index=index):
                return before(index, args)

            hooks.enter_context(merger.register_forward_pre_hook(capture))
        hooks.enter_context(visual.register_forward_hook(after))
        row = stock.qwen3.generate(model, proc, packet, witness, deadline, torch, allow_truncated=True)
    features = dogs.Features(tuple(received_pre[i] for i in range(4)), tuple(received_post))
    if mode != "anchor":
        for pre, values, low, donor in ((True, features.pre, anchors[LOW].pre, anchors[source].pre),
                                       (False, features.post, anchors[LOW].post, anchors[source].post)):
            take = dogs.ordered_rows(selected if mode == "pre" or not pre else [], pre)
            keep = dogs.ordered_rows(other if take else list(range(K)), pre)
            if any(not torch.equal(x[keep], a[keep]) or not torch.equal(x[take], b[take])
                   for x, a, b in zip(values, low, donor, strict=True)):
                raise RuntimeError("The exact graft modified an unselected row or failed to deliver its donor")
    if row["consumed_streams_sha256"] != [stock.tensor_sha(x, torch) for x in features.post]:
        raise RuntimeError("A registered graft did not reach the native language slots")
    graft = {"boundary": mode, "donor": source, "merged_rows": selected,
             "pre_sha256_by_group": dogs.partition_sha(features.pre, groups, True, torch),
             "post_sha256_by_group": dogs.partition_sha(features.post, groups, False, torch)}
    return {**row, "graft": graft}, features


def endpoints(rows):
    no_pixels = tuple(key for key in stock.REPLAY if key != "packed_pixels_sha256")
    claims = {"full_local_equals_true": stock.qwen3.equal_fields(rows[POST_FULL], rows[REAL], no_pixels),
              "pre_label_equals_post_label": stock.qwen3.equal_fields(rows[PRE_LABEL], rows[POST_LABEL], stock.REPLAY)}
    if not all(all(values.values()) for values in claims.values()):
        raise RuntimeError("The full-local endpoint or native same-slot pre/post identity failed")
    return claims


def execute(run):
    from transformers import Qwen3VLForConditionalGeneration

    digest, stage, items, cpu, _ = panel(run)
    if any((run / file).exists() for file in ("status.json", "requests.jsonl", "runtime.json")):
        raise FileExistsError("Preserving the independent merger run")
    proc, cfg, cls, torch, versions = stock.initialize(cpu)
    plans = {item["id"]: item for item in items}
    expected = {ref["id"]: ref["arms"] for ref in cpu["rows"]}
    common = {"study_kind": STUDY, "freeze_sha256": digest, "training": False, "expected_counts": COUNTS,
              "strict_parents": 4, "cpu_packs": cpu["cpu_packs"], "stage_sha256": sha(run / "stage.json")}
    counts = dict.fromkeys(COUNTS, 0)
    status(run, "loading", **common, counts=counts)
    try:
        model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
            stock.qwen3.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
            low_cpu_mem_usage=True, output_loading_info=True, device_map={"": "cuda:0"})
        model.eval().requires_grad_(False)
        if (any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                or model.model.visual.deepstack_visual_indexes != cpu["qwen3_deepstack_visual_indexes"]
                or model.config._attn_implementation != "sdpa"):
            raise RuntimeError("Unexpected learned checkpoint, attention mode, or four merger streams")
        torch.cuda.synchronize()
        save(run / "runtime.json", {**versions, "model_source": getfile(type(model)), "dtype": "bfloat16",
                                    "attn_implementation": "sdpa", "training": False, "natural_greedy": True,
                                    "max_new_tokens": stage["max_new_tokens"], "archived_capped_as_incomplete": True,
                                    "loading_info": loading, "deepstack_visual_indexes": cpu["qwen3_deepstack_visual_indexes"]})
        start = time.perf_counter()
        status(run, "running", **common, counts=counts)
        current, anchors, rows, gates = None, {}, {}, {}
        with torch.inference_mode():
            for kind, uid, arm, repeat in schedule(items):
                if uid != current:
                    current, anchors, rows = uid, {}, {}
                item = plans[uid]
                physical = physical_arm(arm)
                key = {"kind": kind, "id": uid, "parent": item["parent"], "arm": arm,
                       "repeat": repeat, "physical_input_arm": physical}
                try:
                    packet, witness = stock.verify_stock_pack(item, physical, expected, proc, cfg, cls, torch)
                    row, features = request(model, proc, packet, witness, start + SECONDS, torch, item["slots"], arm, anchors)
                    if kind == "qa":
                        rows[arm] = row
                        if arm in ANCHORS:
                            anchors[arm] = features
                    else:
                        checks = stock.qwen3.equal_fields(rows[arm], row, stock.REPLAY)
                        if not all(checks.values()) or rows[arm]["graft"] != row["graft"]:
                            raise RuntimeError("Repeated stock generation or group receipt differs")
                        gates[f"{uid}/{arm}/{repeat}"] = checks
                except BaseException as error:
                    append(run / "requests.jsonl", {**key, "status": "failed", "error": repr(error)})
                    raise
                append(run / "requests.jsonl", {**key, **row, "status": "complete"})
                counts[kind] += 1
                if kind == "qa" and arm == PRE_LABEL:
                    endpoints(rows)
                    print(f"Connected merger {counts['qa'] // len(ARMS)}/16 original question/order groups", flush=True)
                    status(run, "running", **common, counts=counts)
        if counts != COUNTS:
            raise RuntimeError("Incomplete frozen four-stream schedule")
        save(run / "gpu_gates.json", {"passed": True, "checks": gates})
        status(run, "complete", **common, counts=counts, post_load_seconds=time.perf_counter() - start)
    except BaseException as error:
        status(run, "failed", **common, counts=counts, error=repr(error), traceback=traceback.format_exc())
        raise


def report(run):
    digest, stage, items, proof, _ = panel(run)
    state, runtime, gates = (read(run / file) for file in ("status.json", "runtime.json", "gpu_gates.json"))
    ledger = run / "requests.jsonl"
    raw = load_rows(ledger)
    if (state["stage"] != "complete" or state["counts"] != COUNTS or state["freeze_sha256"] != digest
            or not 0 < state["post_load_seconds"] <= SECONDS or state["stage_sha256"] != sha(run / "stage.json")
            or any(runtime[key] != value for key, value in proof["runtime"].items())
            or runtime["training"] or not runtime["archived_capped_as_incomplete"]
            or runtime["max_new_tokens"] != stage["max_new_tokens"]
            or list(raw) != list(schedule(items))):
        raise RuntimeError("The frozen four-stream roster, provenance or runtime was incomplete")
    gate_checks = {}
    for uid, arm in stage["gate_fixtures"]:
        for repeat in range(2):
            ref, row = raw["qa", uid, arm, None], raw["gate", uid, arm, repeat]
            check = stock.qwen3.equal_fields(ref, row, stock.REPLAY)
            if not all(check.values()) or ref["graft"] != row["graft"]:
                raise RuntimeError("Independent gate replay failed")
            gate_checks[f"{uid}/{arm}/{repeat}"] = check
    if gates != {"passed": True, "checks": gate_checks}:
        raise RuntimeError("Gate archive disagrees with independent replay")
    results = []
    for item, processor in zip(items, proof["rows"], strict=True):
        family = {arm: raw["qa", item["id"], arm, None] for arm in ARMS}
        low = family[LOW]
        classes = {}
        for arm, row in family.items():
            physical = physical_arm(arm)
            if (row["physical_input_arm"] != physical or row["parent"] != item["parent"] or row["vision_calls"] != 1
                    or any(row[key] != value for key, value in processor["arms"][physical].items())
                    or not all(stock.qwen3.equal_fields(low, row, stock.qwen3.LANGUAGE_LAYOUT).values())
                    or row["consumed_streams_sha256"] != row["donor_streams_sha256"]
                    or row["deepstack_injections_sha256"] != row["consumed_streams_sha256"][1:]
                    or row["truncated"] and row["generated_tokens"] != stock.qwen3.CAP
                    or row["graft"]["post_sha256_by_group"]["context"] != low["graft"]["post_sha256_by_group"]["context"]):
                raise RuntimeError(f"Packed, cached, or native stream provenance failed for {item['id']}/{arm}")
            boundary, giver, groups = GRAFTS.get(arm, ("anchor", None, ()))
            receipt = row["graft"]
            selected = sorted(slot for name in groups for slot in item["slots"][name])
            if receipt["boundary"] != boundary or receipt["donor"] != giver or receipt["merged_rows"] != selected:
                raise RuntimeError("The graft used a different native support than registered")
            if giver is not None:
                for name in item["slots"]:
                    for label, can_graft in (("pre_sha256_by_group", boundary == "pre"), ("post_sha256_by_group", True)):
                        expected = family[giver if name in groups and can_graft else LOW]["graft"][label][name]
                        if receipt[label][name] != expected:
                            raise RuntimeError("Independent group provenance checksum does not match its registered source")
            classes[arm] = "incomplete" if row["truncated"] or not row["answer"].strip() else scoring.classify(item, row["answer"])
        results.append({"id": item["id"], "parent": item["parent"], "crop_order": item["image_order"], "question": item["question"],
                        "answers": item["answers"], "competing_printed_value": item["other_printed"], "classes": classes,
                        "responses": {arm: {key: row[key] for key in ("answer", "truncated", "generated_tokens")}
                                      for arm, row in family.items()}, "exact_endpoints": endpoints(family)})
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"study_kind": STUDY, "scoring": SCORING, "counts": COUNTS, "ledger_sha256": sha(ledger),
                  "strict_parents": 4, "rows": results, "by_arm": {arm: dict(Counter(r["classes"][arm] for r in results))
                                                                for arm in ARMS}})
    print(f"Audited {COUNTS['qa']} four-stream connected merger requests", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    flags = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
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
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 connected merger",
                      post_load_seconds=SECONDS)
