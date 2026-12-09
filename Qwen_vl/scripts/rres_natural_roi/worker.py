"""Measure stock known-word OCR on fixed low- and source-pixel crops."""

from argparse import ArgumentParser
from collections import Counter
import math
from pathlib import Path
import traceback

from scripts.rres_budget_boundary import collision_worker as stock
from scripts.rres_natural_boundary.worker import render
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("low16", "source16", "low64", "source64")
MATCHED = (("low16", "source16"), ("low64", "source64"))
PROMPT = "Transcribe the word in the image. Return only the word."
GATE_VIEWS = ("low16", "source64")
GATE_ARMS = tuple(f"{view}_{mode}" for view in GATE_VIEWS for mode in ("stock", "replay"))
MATCHED_LAYOUT = (*stock.LIVE_LAYOUT, "attention_mask_sha256")
MAX_PARENTS, FIXTURES = 64, 4
crossover, external = stock.crossover, stock.external


def prepare(manifest, *, allow_fixture_only=False):
    frozen = read(manifest)
    groups = (frozen["items"], frozen["fixtures"])
    if (len(groups[0]) > MAX_PARENTS or (not groups[0] and not allow_fixture_only)
            or len(groups[1]) != FIXTURES):
        raise ValueError("Expected a bounded formal panel and four separate processor/replay fixtures")
    items, fixtures = [], []
    for group, output in zip(groups, (items, fixtures), strict=True):
        for entry in group:
            uid, parent, roi, height = (entry[key] for key in ("id", "parent", "roi_normalized_xyxy", "native_height"))
            if (not isinstance(uid, str) or not uid or not isinstance(parent, str) or not parent
                    or entry["prompt"] != PROMPT or set(entry["views"]) != set(ARMS)
                    or not isinstance(entry["word"], str) or not entry["word"].strip()
                    or not math.isfinite(height) or height <= 0 or len(roi) != 4 or not all(math.isfinite(x) for x in roi)
                    or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1)):
                raise ValueError(f"Invalid natural word identity, native height, shared ROI or prompt: {uid}")
            views = {}
            for arm in ARMS:
                view, _ = load_input(manifest.parent, entry["views"][arm], materialized=True)
                grid, k, area = budget(view)
                patch_side = 8 if arm.endswith("16") else 16
                expected_grid = [1, patch_side, patch_side]
                if (view["grid"] != grid or grid != expected_grid or area != view["requested_pixels"]
                        or view.get("actual_pixels", area) != area):
                    raise ValueError(f"Actual crop lattice and budget differ from the frozen arm: {uid}/{arm}")
                views[arm] = {**view, "k": k, "area": area}
            # Keep annotated text and ROI coordinates outside every live request.
            output.append({"id": uid, "parent": parent, "prompt": PROMPT, "views": views})
    roster = [*items, *fixtures]
    if len({item["id"] for item in roster}) != len(roster) or len({item["parent"] for item in roster}) != len(roster):
        raise ValueError("Formal and fixture image parents must be mutually distinct")
    return items, fixtures


def key(item, view):
    return f"{item['id']}:{view}"


def cpu_inputs(roster):
    processor = crossover.load_cpu_processor(MODEL, UPSTREAM)
    from qwen_vl_utils import process_vision_info
    import torch

    image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    inputs = {}
    for item in roster:
        rows = {}
        for arm, view in item["views"].items():
            packet = crossover.pack(processor, process_vision_info, view, item["prompt"])
            ids = packet.input_ids
            length, k = ids.shape[1], view["k"]
            if (ids.shape[0] != 1 or int(ids.eq(image_token).sum()) != k or not bool((packet.attention_mask == 1).all())):
                raise ValueError(f"Expected one stock image and an unpadded crop prompt: {item['id']}/{arm}")
            rows[arm] = {"pixel_sha256": view["rgb_sha256"], "packed_pixels_sha256": tensor_sha(packet.pixel_values.bfloat16(), torch),
                         "pixel_values_shape": list(packet.pixel_values.shape), "grid_thw": packet.image_grid_thw.tolist(),
                         "input_ids_sha256": tensor_sha(ids, torch), "attention_mask_sha256": tensor_sha(packet.attention_mask, torch),
                         "prompt_sha256": crossover.digest_text(item["prompt"]),
                         "rendered_prompt_sha256": crossover.digest_text(render(processor, view["path"], item["prompt"], view["area"])),
                         "prompt_tokens": length, "text_prompt_tokens": length - k, "prefill_cache_length_before": 0,
                         "prefill_cache_length": length}
        fixed = (*stock.TEXT_LAYOUT, "attention_mask_sha256", "grid_thw", "pixel_values_shape")
        if not all(all(crossover.compare(rows[a], rows[b], fixed).values()) for a, b in MATCHED):
            raise ValueError(f"Low/source crops on a shared lattice differ in stock text layout: {item['id']}")
        inputs[item["id"]] = rows
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
    return inputs


class Study:
    def __init__(self, engine, run, frozen, roster, seconds):
        self.inputs = frozen["inputs"]
        receipts = {key(item, view): {"A": self.inputs[item["id"]][view]} for item in roster for view in ARMS}
        self.native = external.Study(engine, run, receipts, seconds)
        self.run = run
        self.counts = Counter()

    def call(self, item, view_name, arm, kind):
        view = item["views"][view_name]
        request = {"id": key(item, view_name), "prompt": item["prompt"], "views": {"A": view},
                   "maps": {"AA": list(range(view["k"]))}}
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind,
               "view": view_name, "condition": view_name}
        observed = []
        engine = self.native.engine

        def observe_mask(_module, _args, kwargs):
            if kwargs.get("pixel_values") is not None:
                observed.append(tensor_sha(kwargs["attention_mask"], engine.torch))

        try:
            with engine.model.model.register_forward_pre_hook(observe_mask, with_kwargs=True):
                row.update(self.native.invoke(request, "AA_stock", "qa"))
            row["attention_mask_sha256"] = observed[0] if len(observed) == 1 else None
            row["interface_checks"]["frozen_actual_attention_mask"] = (
                row["attention_mask_sha256"] == self.inputs[item["id"]][view_name]["attention_mask_sha256"])
            sections = ("runtime_integrity", "reference_checks", "interface_checks", "external_checks")
            if (any(not row[section] or not all(row[section].values()) for section in sections)
                    or row["visual_k"] != view["k"] or row["receiver_source_sha256"] != view["sha256"]):
                failed = [f"{section}.{name}" for section in sections for name, checked in row[section].items() if not checked]
                raise RuntimeError(f"Native crop intake or generation failed: {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, fixtures):
        report = {"passed": False, "expected_count": len(GATE_ARMS), "comparisons": {}}
        for item, view in zip(fixtures[:2], GATE_VIEWS, strict=True):
            a, b = (self.call(item, view, f"{view}_{mode}", "gate") for mode in ("stock", "replay"))
            report["comparisons"][item["id"]] = {f"{view}_stock_replay": crossover.compare(a, b, (*external.NOOP_FIELDS, "attention_mask_sha256"))}
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (self.counts["gate"] == len(GATE_ARMS) and len(report["comparisons"]) == len(GATE_VIEWS)
                            and all(all(checks.values()) for group in report["comparisons"].values() for checks in group.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("At least one natural stock duplicate replay was different")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items, fixtures = prepare(manifest, allow_fixture_only=args.preflight)
    roster = [*items, *fixtures]
    totals = {"gate": len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    gate_ids = [item["id"] for item in fixtures[:2]]
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "parents": len(items),
             "fixtures": [item["id"] for item in fixtures], "gates": gate_ids, "gate_views": dict(zip(gate_ids, GATE_VIEWS, strict=True)),
             "arms": list(ARMS), "gate_arms": list(GATE_ARMS), "expected_counts": totals,
             "max_new_tokens": crossover.CAP, "seconds": args.seconds, "actual_visual_budgets": [16, 64]}
    run.mkdir(parents=True, exist_ok=True)
    preflight_path = run / "worker_preflight.json"
    if args.preflight:
        if preflight_path.exists():
            raise FileExistsError(f"Preserving existing CPU witnesses: {preflight_path}")
        inputs = cpu_inputs(roster)
        save(preflight_path, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"Natural ROI CPU preflight passed {len(items)} parents and {len(fixtures)} reserve fixtures", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh isolated inference run: {run}")
    archived = read(preflight_path)
    if any(archived[key] != value for key, value in setup.items()):
        raise ValueError("Live natural crop run differs from its archived CPU inputs")
    setup["worker_preflight_sha256"] = sha(preflight_path)
    status(run, "loading", **setup, counts={})
    study, complete = None, 0
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        save(run / "runtime.json", engine.metadata)
        study = Study(engine, run, archived, roster, args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(fixtures)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(crossover.compare(rows[a], rows[b], MATCHED_LAYOUT).values()) for a, b in MATCHED):
                raise RuntimeError(f"Low/source crops on the same grid differ in language layout: {item['id']}")
            complete += 1
            if complete % 8 == 0 or complete == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=complete)
                print(f"Natural ROI {complete}/{len(items)} parents complete", flush=True)
        if dict(study.counts) != totals:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=complete)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=complete,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
