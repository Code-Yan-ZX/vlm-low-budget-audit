"""Check the unchanged image segments of the exact TAT-DQA native Qwen3 vision route."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from inspect import getfile
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_v2_run as original
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = original.RUN.with_name("tatdqa_selective_digit_vision_isolation_qwen3_20261203")
SOURCE_SHA = "02ef4efb550ebf1a55599d6849a208c230daff5e93d4bf84801466147829c136"
MODULE = "scripts.rres_roi_readout.tatdqa_selective_digit_vision_isolation"
STUDY = "tatdqa_selective_digit_qwen3_native_vision_image_isolation"
stock = original.WORKER
LOW, REAL, SHAM = ARMS = original.original.ARMS
ORDER = "as_registered"
STREAMS = ("main", "deepstack_8", "deepstack_16", "deepstack_24")
ROLES = ("whole_page", "edited_local", "unedited_local")
PAIRS = ((LOW, REAL), (LOW, SHAM), (REAL, SHAM))
GROUPS = 24
SECONDS = 200
EXPECTED = {"visual_forward": GROUPS * len(ARMS)}
PREFIX = "model.visual."


def source_items():
    digest, _, items, proof, _ = original.panel(original.RUN)
    chosen = [item for item in items if item["image_order"] == ORDER]
    if (digest != SOURCE_SHA or len(items) != 48 or len(chosen) != GROUPS
            or Counter(row["actual_visual_k"] for row in chosen) != {86: 22, 80: 2}):
        raise ValueError("Expected the immutable original 48-group panel and all first-order digit directions")
    pairs = defaultdict(set)
    for row in chosen:
        pairs[row["parent"]].add(row["selected_original_id"])
    if len(pairs) != 12 or {len(group) for group in pairs.values()} != {2}:
        raise ValueError("The first-order subset must retain both selected fields of all twelve parents")
    ids = {row["id"] for row in chosen}
    rows = [row for row in proof["rows"] if row["id"] in ids]
    return chosen, {**proof, "rows": rows, "cpu_packs": EXPECTED["visual_forward"]}


def weights(source_run):
    index = stock.qwen3.MODEL / "model.safetensors.index.json"
    source = read(source_run / "freeze.json")["files"]
    pins = {row["path"]: row for row in source if Path(row["path"]).is_relative_to(stock.qwen3.MODEL)}
    document = read(index)
    selected = {key: name for key, name in document["weight_map"].items() if key.startswith(PREFIX)}
    if len(selected) != 351 or not selected:
        raise ValueError("The frozen Qwen3 model index does not expose the expected full visual tower")
    for name in set(selected.values()):
        witness = pins[str(stock.qwen3.MODEL / name)]
        if not witness.get("verified_weight_stat") or not witness.get("sha256"):
            raise ValueError("Visual weight shard lacks verified source checkpoint custody")
    return selected, pins


def role_map(item):
    selected = item["selected_image_slot"] - 1
    if selected not in (1, 2) or item["ordered_original_ids"][selected - 1] != item["selected_original_id"]:
        raise ValueError("The physical edit slot must correspond to its registered original number")
    return {"whole_page": 0, "edited_local": selected, "unedited_local": 3 - selected}


def tensor_parts(tensor, grid, pre):
    sizes = [prod(shape) // (1 if pre else 4) for shape in grid]
    if tensor.ndim != 2 or sum(sizes) != tensor.shape[0] or any(n <= 0 for n in sizes):
        raise ValueError("The stock tensor cannot be split at the 3 physical image boundaries")
    return tensor.split(sizes, dim=0)


def compare_tensors(left, right, torch):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("A comparable visual slice must keep identical shape and dtype")
    if left.dtype != torch.bfloat16:
        raise ValueError("The native Qwen3 visual route must stay BF16")
    different = left.contiguous().view(torch.int16) != right.contiguous().view(torch.int16)
    return {"bitwise_equal": not bool(different.any()), "different_rows": int(different.any(dim=1).sum().item()),
            "left_sha256": stock.tensor_sha(left, torch), "right_sha256": stock.tensor_sha(right, torch),
            "shape": list(left.shape)}


def registered_packs(item, by_id, cfg):
    processor, model_config, cls, torch = cfg
    rows = {arm: stock.verify_stock_pack(item, arm, by_id, processor, model_config, cls, torch) for arm in ARMS}
    grid = rows[LOW][1]["image_grid_thw"]
    roles = role_map(item)
    if ([prod(shape) // 4 for shape in grid[1:]] != [8, 8] or sum(prod(shape) for shape in grid) != item["actual_visual_k"] * 4
            or any(receipt["image_grid_thw"] != grid for _, receipt in rows.values())):
        raise ValueError("The actual Qwen3 grid does not match the earlier prompt input or fixed local budgets")
    chunks = {arm: tensor_parts(packet.pixel_values.bfloat16(), grid, True) for arm, (packet, _) in rows.items()}
    input_match = {}
    for first, second in PAIRS:
        key = f"{first}_vs_{second}"
        compared = {role: compare_tensors(chunks[first][idx], chunks[second][idx], torch) for role, idx in roles.items()}
        if (not all(compared[role]["bitwise_equal"] for role in ("whole_page", "unedited_local"))
                or compared["edited_local"]["bitwise_equal"]):
            raise ValueError("The frozen RGB intervention did not edit precisely one of the three BF16 input chunks")
        input_match[key] = compared
    receipt = {"id": item["id"], "grid_thw": grid, "pre_patch_rows_by_view": [prod(x) for x in grid],
               "merged_token_rows_by_view": [prod(x) // 4 for x in grid], "view_by_role": roles,
               "input": input_match}
    return rows, receipt


def capture(visual, packet, grid, torch, device):
    pre, mergers = {}, (visual.merger, *visual.deepstack_merger_list)
    if len(mergers) != len(STREAMS):
        raise ValueError("Expected exactly the main merger and three DeepStack mergers")
    with ExitStack() as hooks, torch.inference_mode():
        for index, merger in enumerate(mergers):
            def visible(_module, args, index=index):
                if len(args) != 1 or index in pre:
                    raise ValueError("Expected one native before-merger capture per stream")
                pre[index] = args[0].detach()

            hooks.enter_context(merger.register_forward_pre_hook(visible))
        main, deepstack = visual(packet.pixel_values.to(device=device, dtype=torch.bfloat16),
                                 grid_thw=packet.image_grid_thw.to(device=device))
    post = (main, *deepstack)
    if len(pre) != len(STREAMS) or len(post) != len(STREAMS):
        raise ValueError("Missing actual native pre-merger input or post-merger output")
    return {"pre_merger": {name: tensor_parts(pre[index], grid, True) for index, name in enumerate(STREAMS)},
            "post_merger": {name: tensor_parts(tensor, grid, False) for name, tensor in zip(STREAMS, post, strict=True)}}


def features(item, visual, packs, input_proof, torch, device):
    captures = {arm: capture(visual, packet, input_proof["grid_thw"], torch, device)
                for arm, (packet, _) in packs.items()}
    reports = {}
    for first, second in PAIRS:
        a, b = captures[first], captures[second]
        compared = {name: {stream: {role: compare_tensors(a[name][stream][position], b[name][stream][position], torch)
                                   for role, position in input_proof["view_by_role"].items()} for stream in STREAMS}
                    for name in a}
        reports[f"{first}_vs_{second}"] = compared
    return {"id": item["id"], "parent": item["parent"], "selected_original_id": item["selected_original_id"],
            "comparisons": reports, "actual_visual_k": item["actual_visual_k"], "visual_forwards": len(packs)}


def tiny_visual(config, torch):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    shape = deepcopy(config.vision_config)
    shape.hidden_size, shape.intermediate_size, shape.out_hidden_size, shape.num_heads = 32, 64, 64, 4
    shape._attn_implementation = "sdpa"
    torch.manual_seed(9127)
    return Qwen3VLVisionModel._from_config(shape).to(torch.bfloat16).eval().requires_grad_(False)


def actual_visual(config, torch, names):
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    config.vision_config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLVisionModel._from_config(config.vision_config)
    files = defaultdict(list)
    for original_name, shard in names.items():
        files[shard].append(original_name)
    tensors = {}
    for shard, keys in files.items():
        with safe_open(stock.qwen3.MODEL / shard, framework="pt", device="cpu") as archive:
            tensors.update({key.removeprefix(PREFIX): archive.get_tensor(key) for key in keys})
    if set(tensors) != set(model.state_dict()) or {tensor.dtype for tensor in tensors.values()} != {torch.bfloat16}:
        raise ValueError("The full native visual module does not match all expected BF16 checkpoint tensors")
    model.load_state_dict(tensors, strict=True, assign=True)
    model = model.eval().requires_grad_(False).to("cuda:0")
    if (model.config._attn_implementation != "sdpa" or model.deepstack_visual_indexes != [8, 16, 24]
            or any(param.is_meta or param.dtype != torch.bfloat16 for param in model.parameters())):
        raise ValueError("Could not realize exactly the true stock Qwen3 visual tower")
    return model


def panel(run):
    digest = verify_freeze(run)
    stage, manifest, cpu = [read(run / name) for name in ("stage.json", "manifest.json", "processor.json")]
    items = manifest["items"]
    if (stage["study_kind"] != STUDY or stage["training"] or stage["generates_text"] or manifest["source_freeze_sha256"] != SOURCE_SHA
            or stage["expected_counts"] != EXPECTED or stage["post_load_seconds"] != SECONDS or tuple(stage["arms"]) != ARMS
            or len(items) != GROUPS or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or [row["id"] for row in items] != [row["id"] for row in cpu["rows"]]
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["processor_sha256"] != sha(run / "processor.json")
            or verify_freeze(Path(manifest["source_run_directory"])) != SOURCE_SHA):
        raise ValueError("Frozen native vision experiment contract changed")
    return digest, stage, items, cpu


def command(run, action):
    return [str(stock.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run):
    items, proc = source_items()
    model_map, pins = weights(original.RUN)
    processor, config, cls, torch, _ = stock.initialize(proc)
    torch.set_num_threads(3)
    tiny = tiny_visual(config, torch)
    refs = {row["id"]: row["arms"] for row in proc["rows"]}
    by_grid, cpu_proofs = {}, []
    for item in items:
        packets, observed = registered_packs(item, refs, (processor, config, cls, torch))
        cpu_proofs.append(observed)
        sig = tuple(map(tuple, observed["grid_thw"]))
        if sig not in by_grid:
            by_grid[sig] = features(item, tiny, packets, observed, torch, "cpu")
    if torch.cuda.is_initialized() or len(cpu_proofs) != GROUPS:
        raise ValueError("CPU registration unexpectedly initialized CUDA or dropped a question group")
    for trial in by_grid.values():
        for by_stage in trial["comparisons"].values():
            if not all(row[role]["bitwise_equal"] for stage in by_stage.values() for row in stage.values()
                       for role in ("whole_page", "unedited_local")):
                raise ValueError("Stock random reduced-width model did not respect the visual split")
    run.mkdir(exist_ok=False)
    m, p, s = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    save(m, {"items": items, "source_freeze_sha256": SOURCE_SHA, "source_run_directory": str(original.RUN),
             "selection": "All parents, both selected digits, as_registered only",
             "model_answer_files_read": False, "training": False})
    save(p, {**proc, "input_image_split": cpu_proofs, "smoke_forward_by_actual_grid": list(by_grid.values()),
             "smoke_scope": "Upstream vision module, 27 layers, 3 original DeepStack indices, BF16 CPU, reduced random width; no checkpoint weights",
             "vision_weight_keys_by_shard": dict(Counter(model_map.values()))})
    save(s, {"study_kind": STUDY, "training": False, "generates_text": False, "arms": ARMS,
             "comparison_groups": [list(pair) for pair in PAIRS], "expected_counts": EXPECTED, "post_load_seconds": SECONDS,
             "model_source": str(stock.qwen3.MODEL), "manifest_sha256": sha(m), "processor_sha256": sha(p),
             "boundary_proof": "Direct stock outputs for post-merger; four read-only native input merger hooks for pre-merger."})
    snapshot, entry = run / "snapshot", Path(__file__).resolve()
    copytree(original.RUN / "snapshot", snapshot)
    copy2(entry, snapshot / "Qwen_vl" / entry.relative_to(entry.parents[2]))
    base = {row["path"]: row for row in read(original.RUN / "freeze.json")["files"]
            if not Path(row["path"]).is_relative_to(original.RUN / "snapshot")}
    files = {m, p, s, original.RUN / "freeze.json", original.RUN / "manifest.json", original.RUN / "processor.json",
             original.RUN / "stage.json", Path(getfile(type(tiny))).resolve(), *(f for f in snapshot.rglob("*") if f.is_file())}
    base.update(pins)
    base.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [base[key] for key in sorted(base)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen {GROUPS} native per-image isolation groups, no CPU model weight loads or GPU: {digest}", flush=True)


def cpu_entrance(run):
    _, _, items, proc = panel(run)
    processor, cfg, cls, torch, _ = stock.initialize(proc)
    torch.set_num_threads(3)
    by_id = {row["id"]: row["arms"] for row in proc["rows"]}
    for item, ref in zip(items, proc["input_image_split"], strict=True):
        _, observed = registered_packs(item, by_id, (processor, cfg, cls, torch))
        if observed != ref:
            raise ValueError("The snapshot did not replay its exact stock RGB/BF16 image boundaries")
    if torch.cuda.is_initialized():
        raise ValueError("CPU packet replay unexpectedly used GPU")
    print(f"Stock CPU replay verified {EXPECTED['visual_forward']} packets", flush=True)


def execute(run):
    digest, _, items, proc = panel(run)
    if any((run / name).exists() for name in ("requests.jsonl", "status.json", "runtime.json")):
        raise FileExistsError("A previous visual-tower run already exists")
    processor, config, cls, torch, versions = stock.initialize(proc)
    names, _ = weights(Path(read(run / "manifest.json")["source_run_directory"]))
    counts = {"visual_forward": 0}
    seal = {"study_kind": STUDY, "freeze_sha256": digest, "training": False, "generates_text": False,
            "expected_counts": EXPECTED, "stage_sha256": sha(run / "stage.json")}
    status(run, "loading", **seal, counts=counts)
    try:
        visual = actual_visual(config, torch, names)
        torch.cuda.synchronize()
        start = time.perf_counter()
        save(run / "runtime.json", {**versions, "vision_class": getfile(type(visual)), "vision_weights_loaded_exactly": len(names),
                                    "vision_weight_keys_by_shard": dict(Counter(names.values())), "attention": "sdpa",
                                    "dtype": "bfloat16", "language_weights_loaded": False, "text_generated": False,
                                    "actual_deepstack_layers": visual.deepstack_visual_indexes})
        by_id = {row["id"]: row["arms"] for row in proc["rows"]}
        for item, earlier in zip(items, proc["input_image_split"], strict=True):
            packs, current = registered_packs(item, by_id, (processor, config, cls, torch))
            if earlier != current or time.perf_counter() - start >= SECONDS:
                raise RuntimeError("A frozen visual input changed or the bounded run elapsed")
            row = features(item, visual, packs, current, torch, "cuda:0")
            append(run / "requests.jsonl", row)
            counts["visual_forward"] += row["visual_forwards"]
            status(run, "running", **seal, counts=counts)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if elapsed > SECONDS or counts != EXPECTED:
            raise RuntimeError("Native vision forwards did not complete within fixed budget")
        status(run, "complete", **seal, counts=counts, elapsed_seconds=elapsed)
    except BaseException as error:
        status(run, "failed", **seal, counts=counts, error=repr(error), traceback=traceback.format_exc())
        raise


def report(run):
    import json

    digest, _, items, proc = panel(run)
    state, runtime = [read(run / name) for name in ("status.json", "runtime.json")]
    ledger = run / "requests.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (state["stage"] != "complete" or state["counts"] != EXPECTED or state["freeze_sha256"] != digest
            or state["stage_sha256"] != sha(run / "stage.json") or state["elapsed_seconds"] > SECONDS
            or runtime["vision_weight_keys_by_shard"] != proc["vision_weight_keys_by_shard"] or runtime["language_weights_loaded"]
            or runtime["text_generated"] or [row["id"] for row in rows] != [row["id"] for row in items]):
        raise ValueError("The native Qwen3 vision-only ledger did not match its exact frozen contract")
    counts = defaultdict(Counter)
    for row in rows:
        for pair, levels in row["comparisons"].items():
            for boundary, streams in levels.items():
                for stream, roles in streams.items():
                    for role, result in roles.items():
                        if result["bitwise_equal"] != (result["different_rows"] == 0) or result["bitwise_equal"] != (
                                result["left_sha256"] == result["right_sha256"]):
                            raise ValueError("Digest and raw BF16 equality disagree")
                        key = f"{pair}/{boundary}/{stream}/{role}"
                        counts[key]["same" if result["bitwise_equal"] else "different"] += 1
    destination = run / "analysis/report.json"
    if destination.exists():
        raise FileExistsError(destination)
    result = {"study_kind": STUDY, "ledger_sha256": sha(ledger), "run_freeze_sha256": digest,
              "parent_count": 12, "visual_groups": GROUPS, "counts": EXPECTED, "summary": dict(counts),
              "training": False, "text_generated": False, "rows": rows}
    save(destination, result)
    print("Audited Qwen3 vision-only isolation", sha(destination), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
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
                      "Qwen3 isolated native vision tower", post_load_seconds=SECONDS)
