"""Measure stock visual encoding and receiver effects on nested low-pixel crops."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import traceback

from PIL import Image

from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_natural_roi.worker import PROMPT
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_same_pixel_external.worker import LIVE_OUTPUTS, NOOP_FIELDS


PARENTS = 64
VIEWS = ("native16", "native64", "pixel64")
ARMS = (*VIEWS, "repeat64", "center16", "mean16")
GATE_ARMS = tuple(f"{view}_{mode}" for view in VIEWS[:2] for mode in ("stock", "replay"))
PREVIOUS = {"low16": "native16", "low64": "native64"}
REFERENCE_FREEZE = "f953d375f2b9c2c8920f3702e73387721097e088473bf6a7ef01d22db2d1f5ef"
RUNTIME_LINEAGE = ("model_path", "model_metadata_sha256", "upstream_commit", "torch_version", "transformers_version",
                   "qwen_vl_utils_version", "dtype", "attn_implementation", "processor_config",
                   "base_generation_config", "checkpoint_loading_info")
CAP = crossover.CAP
DESTINATION_FIELDS = (*crossover.DESTINATION_FIELDS, "attention_mask_sha256")
LAYOUT_FIELDS = tuple(field for field in DESTINATION_FIELDS if field not in {"receiver_rgb_sha256", "receiver_packed_sha256"})
NATIVE_FIELDS = (*NOOP_FIELDS, "attention_mask_sha256", "donor_source_sha256", "receiver_source_sha256", "prompt_tokens")
ARM_WIRING = {"native16": ("native16", "native16", "AA_stock"),
              "native64": ("native64", "native64", "AA_stock"),
              "pixel64": ("pixel64", "pixel64", "AA_stock"),
              "repeat64": ("native16", "pixel64", "AB"),
              "center16": ("native64", "native16", "BA"),
              "mean16": ("native64", "native16", "BA")}


def map_witnesses(witness):
    small, large = [1, 8, 8], [1, 16, 16]
    repeat = crossover.nearest_centers(small, large)
    center = crossover.nearest_centers(large, small)
    cells = [[index for index, owner in enumerate(repeat) if owner == target] for target in range(16)]
    expected = {"merged_small_grid": [4, 4], "merged_large_grid": [8, 8],
                "small_donors_at_large_slots": repeat, "large_nearest_donors_at_small_slots": center,
                "large_members_per_small_cell": cells}
    if (any(witness[key] != value for key, value in expected.items()) or any(len(cell) != 4 for cell in cells)
            or [repeat[index] for index in center] != list(range(16))):
        raise ValueError("Frozen receiver map differs from stock nested merger-grid geometry")
    return {"native16": list(range(16)), "native64": list(range(64)), "pixel64": list(range(64)),
            "repeat64": repeat, "center16": center, "mean16": [index for cell in cells for index in cell]}


def prepare(manifest, *, independent=False):
    panel = read(manifest)
    if independent and (panel.get("previously_answered_formal_parents") is not False or panel.get("historical")):
        raise ValueError("Independent readout requires an outcome-unexposed roster without historical results")
    maps = map_witnesses(panel["receiver_map"])
    items, fixtures = [], []
    for key, group, count in (("items", items, PARENTS), ("fixtures", fixtures, 2)):
        if len(panel[key]) != count:
            raise ValueError(f"Expected {count} rows in frozen {key}")
        for entry in panel[key]:
            uid, parent = entry["id"], entry["parent"]
            if not uid or not parent or entry["prompt"] != PROMPT or set(entry["views"]) != set(VIEWS):
                raise ValueError(f"Invalid frozen nested ROI: {uid}")
            views, images = {}, {}
            for name in VIEWS:
                view, image = load_input(manifest.parent, entry["views"][name], materialized=True)
                grid, k, area = budget(view)
                expected_k = 16 if name == "native16" else 64
                side = 112 if expected_k == 16 else 224
                if (grid != view["grid"] or grid != [1, side // 14, side // 14] or k != expected_k
                        or area != view["requested_pixels"] or image.size != (side, side)):
                    raise ValueError(f"Unexpected materialized nested lattice: {uid}/{name}")
                views[name], images[name] = {**view, "area": area, "k": k}, image
            repeated = images["native16"].resize(images["pixel64"].size, Image.Resampling.NEAREST)
            if rgb_sha(repeated) != views["pixel64"]["rgb_sha256"]:
                raise ValueError(f"Pixel64 is not the exact native16 RGB repetition: {uid}")
            group.append({"id": uid, "parent": parent, "prompt": PROMPT, "views": views})
    roster = [*items, *fixtures]
    if any(len({item[key] for item in roster}) != len(roster) for key in ("id", "parent")):
        raise ValueError("Formal and reserve image parents must be distinct")
    return items, fixtures, maps


def verify_reference(reference):
    terminal = read(reference / "status.json")
    freeze_sha = sha(reference / "freeze.json")
    if (freeze_sha != REFERENCE_FREEZE or terminal["stage"] != "complete"
            or terminal["counts"] != {"gate": 4, "qa": 256} or terminal["max_new_tokens"] != CAP):
        raise ValueError("Reference is not the frozen complete Qwen2.5 natural crop run")
    return {"reference_status_sha256": sha(reference / "status.json"), "reference_freeze_sha256": freeze_sha}


def load_history(reference, items):
    refs = {}
    by_id = {item["id"]: item for item in items}
    with (reference / "requests.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] != "qa" or row["arm"] not in PREVIOUS:
                continue
            uid, name = row["id"], PREVIOUS[row["arm"]]
            item = by_id[uid]
            view = item["views"][name]
            if ((uid, name) in refs or row["parent"] != item["parent"] or row["status"] != "complete"
                    or row["truncated"] or row["vision_calls"] != 1 or not all(row["runtime_integrity"].values())
                    or row["grid_thw"] != [view["grid"]] or row["visual_k"] != view["k"]
                    or row["receiver_source_sha256"] != view["sha256"] or row["receiver_rgb_sha256"] != view["rgb_sha256"]
                    or row["prompt_sha256"] != crossover.digest_text(item["prompt"])):
                raise ValueError(f"Historical request no longer binds its native crop: {uid}/{name}")
            refs[uid, name] = row
    if refs.keys() != {(uid, name) for uid in by_id for name in PREVIOUS.values()}:
        raise ValueError("Historical native requests must cover all formal parents on both lattices")
    return refs


def cpu_inputs(roster, history):
    processor = crossover.load_cpu_processor(MODEL, UPSTREAM)
    from qwen_vl_utils import process_vision_info
    import torch

    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    result = {}
    for item in roster:
        uid, prompt = item["id"], item["prompt"]
        entries = {}
        for name, view in item["views"].items():
            batch = crossover.pack(processor, process_vision_info, view, prompt)
            ids, mask = batch.input_ids, batch.attention_mask
            length, k = ids.shape[1], view["k"]
            if ids.shape[0] != 1 or int(ids.eq(image_token).sum()) != k or not bool((mask == 1).all()):
                raise ValueError(f"Expected one unpadded stock image/prompt sequence: {uid}/{name}")
            entry = {"pixel_sha256": view["rgb_sha256"], "packed_pixels_sha256": tensor_sha(batch.pixel_values.bfloat16(), torch),
                     "pixel_values_shape": list(batch.pixel_values.shape), "grid_thw": batch.image_grid_thw.tolist(),
                     "input_ids_sha256": tensor_sha(ids, torch), "attention_mask_sha256": tensor_sha(mask, torch),
                     "prompt_sha256": crossover.digest_text(prompt), "text_prompt_tokens": length - k,
                     "rendered_prompt_sha256": crossover.digest_text(crossover.render(processor, view["path"], prompt, view["area"])),
                     "prompt_tokens": length, "prefill_cache_length_before": 0, "prefill_cache_length": length}
            previous = history.get((uid, name))
            if previous:
                historical = {**previous, "pixel_sha256": previous["receiver_rgb_sha256"],
                              "packed_pixels_sha256": previous["receiver_packed_sha256"],
                              "pixel_values_shape": previous["receiver_pixel_values_shape"]}
                if not all(crossover.compare(entry, historical, entry.keys()).values()):
                    raise ValueError(f"CPU stock processor disagrees with the frozen native ingress: {uid}/{name}")
            entries[name] = entry
        fixed = tuple(key for key in entries["native64"] if key not in {"pixel_sha256", "packed_pixels_sha256"})
        if not all(crossover.compare(entries["native64"], entries["pixel64"], fixed).values()):
            raise ValueError(f"Stock high-grid inputs differ in language layout: {uid}")
        result[uid] = entries
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
    return result


def equal_area(features, selector):
    """Accumulate the four physical children per receiver at FP32 before the stock cast."""
    groups = features.index_select(0, selector).reshape(-1, 4, features.shape[-1])
    return groups.float().mean(dim=1)


def fixed_comparisons(rows):
    checks = {}
    for left, right, fields in (("native16", "repeat64", crossover.DONOR_FIELDS),
                                ("native64", "center16", crossover.DONOR_FIELDS),
                                ("native64", "mean16", crossover.DONOR_FIELDS),
                                ("pixel64", "repeat64", DESTINATION_FIELDS),
                                ("native16", "center16", DESTINATION_FIELDS),
                                ("native16", "mean16", DESTINATION_FIELDS),
                                ("native64", "pixel64", LAYOUT_FIELDS)):
        checks[f"{left}_{right}"] = crossover.compare(rows[left], rows[right], fields)
    return checks


class Study(crossover.Study):
    def __init__(self, engine, run, inputs, history, maps, roster, seconds):
        self.inputs, self.history, self.maps = inputs, history, maps
        refs = {}
        unknown = {field: None for field in (*LIVE_OUTPUTS[1:], "final_merger_sha256")}
        for item in roster:
            uid = item["id"]
            for arm, (donor, receiver, internal) in ARM_WIRING.items():
                sides = internal.removesuffix("_stock")
                for side, view in zip(sides, (donor, receiver), strict=True):
                    refs[(f"{uid}:{arm}", side)] = {**inputs[uid][view], **unknown}
        super().__init__(engine, run, refs, seconds)

    def call(self, item, arm, kind):
        condition = arm.split("_")[0]
        donor, receiver, internal = ARM_WIRING[condition]
        if arm.endswith("_replay"):
            internal = internal.removesuffix("_stock")
        sides = internal.removesuffix("_stock")
        indices = self.maps[condition]
        uid = item["id"]
        request = {"id": f"{uid}:{condition}", "prompt": item["prompt"], "maps": {sides: indices},
                   "views": {side: item["views"][view] for side, view in zip(sides, (donor, receiver), strict=True)}}
        engine, observed = self.engine, []
        mode = {"repeat64": "repeat", "center16": "nearest", "mean16": "equal_area"}.get(condition, "identity")
        receipt = {"mode": mode, "indices": indices, "shape": [16, 4] if mode == "equal_area" else [len(indices)],
                   "selector_sha256": crossover.map_sha(indices)}
        row = {"id": uid, "parent": item["parent"], "arm": arm, "kind": kind, "donor_view": donor,
               "receiver_view": receiver, "condition": condition, "transport": receipt}

        def observe_mask(_module, _args, kwargs):
            if kwargs.get("pixel_values") is not None:
                observed.append(tensor_sha(kwargs["attention_mask"], engine.torch))

        def transport(features, selector):
            average = equal_area(features, selector)
            result = average.to(features.dtype)
            receipt["fp32_mean_sha256"] = tensor_sha(average, engine.torch)
            receipt["bf16_mean_sha256"] = tensor_sha(result, engine.torch)
            receipt["input_dtype"] = str(features.dtype)
            receipt["accumulator_dtype"] = str(average.dtype)
            return result

        try:
            with engine.model.model.register_forward_pre_hook(observe_mask, with_kwargs=True):
                row.update(self.invoke(request, internal, "qa", transport=transport if mode == "equal_area" else None))
            row["attention_mask_sha256"] = observed[0] if len(observed) == 1 else None
            row["reference_checks"] = {key: matched for key, matched in row["reference_checks"].items() if key not in LIVE_OUTPUTS}
            checks = row["interface_checks"]
            checks["frozen_actual_attention_mask"] = row["attention_mask_sha256"] == self.inputs[uid][receiver]["attention_mask_sha256"]
            checks["named_operator_selector"] = row["map_sha256"] == receipt["selector_sha256"]
            if mode == "equal_area":
                checks["fp32_mean_cast_and_consumed"] = (receipt["input_dtype"] == "torch.bfloat16"
                    and receipt["accumulator_dtype"] == "torch.float32"
                    and receipt["bf16_mean_sha256"] == row["mapped_features_sha256"] == row["consumed_features_sha256"])
            previous = self.history.get((uid, donor))
            row["history_checks"] = crossover.compare(row, previous, crossover.DONOR_FIELDS) if previous else {}
            if previous and donor == receiver:
                row["history_checks"].update(crossover.compare(row, previous, NATIVE_FIELDS))
            sections = ("runtime_integrity", "reference_checks", "interface_checks", "history_checks")
            failed = [f"{section}.{key}" for section in sections for key, passed in row[section].items() if not passed]
            if failed:
                raise RuntimeError(f"ROI readout request failed at {uid}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, fixtures):
        report = {"passed": False, "expected_count": 2 * len(GATE_ARMS), "comparisons": {}}
        for item in fixtures:
            rows = {arm: self.call(item, arm, "gate") for arm in GATE_ARMS}
            comparisons = {f"{view}_stock_replay": crossover.compare(rows[f"{view}_stock"], rows[f"{view}_replay"], NATIVE_FIELDS)
                           for view in VIEWS[:2]}
            report["comparisons"][item["id"]] = comparisons
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (self.counts["gate"] == report["expected_count"]
                            and all(all(checks.values()) for group in report["comparisons"].values() for checks in group.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("At least one full stock/mapped diagonal identity failed")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--independent", action="store_true", help="Use fresh formal parents without historical answer replay")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, reference, run = args.manifest.resolve(strict=True), args.reference.resolve(strict=True), args.run_dir.resolve()
    items, fixtures, maps = prepare(manifest, independent=args.independent)
    roster = [*items, *fixtures]
    lineage = verify_reference(reference)
    if args.independent:
        history = {}
        runtime_path = reference / "runtime.json"
        runtime_reference = read(runtime_path)
        lineage.update(reference_runtime_sha256=sha(runtime_path), previously_answered_formal_parents=False,
                       expected_historical_native_requests=0)
    else:
        history = load_history(reference, items)
        lineage["reference_requests_sha256"] = sha(reference / "requests.jsonl")
    planned = {"gate": len(fixtures) * len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "reference": str(reference), **lineage,
             "parents": len(items), "gates": [item["id"] for item in fixtures],
             "arms": list(ARMS), "gate_arms": list(GATE_ARMS), "expected_counts": planned, "max_new_tokens": CAP,
             "seconds": args.seconds, "map_sha256": {arm: crossover.map_sha(indices) for arm, indices in maps.items()}}
    run.mkdir(parents=True, exist_ok=True)
    path = run / "worker_preflight.json"
    if args.preflight:
        if path.exists():
            raise FileExistsError(f"Preserving archived CPU inputs: {path}")
        inputs = cpu_inputs(roster, history)
        save(path, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"ROI readout CPU preflight passed {len(items)} formal parents and {len(fixtures)} reserve parents", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated run: {run}")
    preflight = read(path)
    if any(preflight[key] != value for key, value in setup.items()):
        raise ValueError("Live ROI readout setup differs from archived CPU inputs")
    setup["worker_preflight_sha256"] = sha(path)
    status(run, "loading", **setup, counts={})
    study, completed = None, 0
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", engine.metadata)
        if args.independent:
            checks = crossover.compare(engine.metadata, runtime_reference, RUNTIME_LINEAGE)
            save(run / "runtime_lineage.json", checks)
            if not all(checks.values()):
                raise RuntimeError(f"Independent readout runtime differs from the frozen checkpoint lineage: {checks}")
        study = Study(engine, run, preflight["inputs"], history, maps, roster, args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(fixtures)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            failed = [name for name, checks in fixed_comparisons(rows).items() if not all(checks.values())]
            if failed:
                raise RuntimeError(f"Fixed donor or target layout failed: {item['id']}: {failed}")
            completed += 1
            if completed % 8 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"ROI readout {completed}/{len(items)} parents complete", flush=True)
        if dict(study.counts) != planned:
            raise RuntimeError(f"Unexpected completed request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
