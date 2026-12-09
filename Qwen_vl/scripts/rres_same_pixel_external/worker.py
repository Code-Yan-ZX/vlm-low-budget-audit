"""Run fixed-layout same-pixel donor comparisons on a frozen external OCR panel."""

from argparse import ArgumentParser
from pathlib import Path
import traceback

from PIL import Image

from scripts.rres_foveated_canvas.data import geometry_fields
from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_merger_crossover.transport import nearest_centers
from scripts.rres_natural_boundary.worker import render
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("AA", "BB", "AB")
GATE_ARMS = ("AA_stock", "BB_stock", *ARMS)
MAX_PARENTS = 128
DATASET = "ZoomGainBench"
REVISION = "cf77d2f028920a3cac51a7931e88688b1df52bf6"
PROMPT_SUFFIX = "\nPut only the transcription in <answer>...</answer>. Preserve capitalization, spacing, punctuation, and symbols."
LIVE_OUTPUTS = ("donor_features", "first_logits_sha256", "answer", "token_ids", "generated_tokens", "final_cache_length")
NOOP_FIELDS = (*crossover.DESTINATION_FIELDS, *crossover.DONOR_FIELDS, "map_sha256", "answer", "token_ids",
               "generated_tokens", "truncated", "final_cache_length", "decode_position_ids_sha256", "first_logits_sha256",
               "step_logits_sha256", "consumed_features_sha256", "mapped_features_sha256")


def prepare(manifest):
    source = read(manifest)
    roster = source["items"]
    if (source["schema"] != 1 or source["dataset"] != DATASET or source["dataset_revision"] != REVISION
            or not 2 <= len(roster) <= MAX_PARENTS):
        raise ValueError("Expected a bounded roster from the pinned external OCR release")
    items, raw_hashes = [], set()
    for entry in roster:
        uid, parent, question, prompt = (entry[key] for key in ("id", "parent", "question", "prompt"))
        if (not isinstance(uid, str) or not uid or not isinstance(parent, str) or not parent
                or not isinstance(question, str) or not question or prompt != question + PROMPT_SUFFIX
                or entry["dataset"] != DATASET or entry["language"] != "en" or entry["stratum"] != "external_ocr"
                or parent != f"{DATASET}:image:{entry['source_image_id']}"
                or set(entry["views"]) != set(crossover.VIEW.values())):
            raise ValueError(f"Invalid external OCR input or original English prompt: {uid}")
        raw, raw_rgb = load_input(manifest.parent, entry["raw"], materialized=False)
        views, images = {}, {}
        for side, scale in crossover.VIEW.items():
            view, image = load_input(manifest.parent, entry["views"][scale], materialized=True)
            grid, k, area = budget(view)
            if view["grid"] != grid or type(view["requested_pixels"]) is not int or view["requested_pixels"] <= 0:
                raise ValueError(f"Raster geometry differs from the frozen Qwen grid: {uid}/{side}")
            views[side], images[side] = {**view, "k": k, "area": area}, image
        a, b = (views[side] for side in "AB")
        expected_a = raw_rgb.resize(images["A"].size, Image.Resampling.BICUBIC)
        expected_b = images["A"].resize(images["B"].size, Image.Resampling.BICUBIC)
        if (raw["rgb_sha256"] in raw_hashes or a["k"] >= b["k"]
                or not all(low < high for low, high in zip(a["grid"][1:], b["grid"][1:], strict=True))
                or rgb_sha(expected_a) != a["rgb_sha256"] or rgb_sha(expected_b) != b["rgb_sha256"]):
            raise ValueError(f"Expected a unique source, native R-res and exact bicubic enlargement: {uid}")
        raw_hashes.add(raw["rgb_sha256"])
        maps = {arm: nearest_centers(views[arm[0]]["grid"], views[arm[1]]["grid"]) for arm in ARMS}
        if (maps["AA"] != list(range(a["k"])) or maps["BB"] != list(range(b["k"]))
                or len(maps["AB"]) != b["k"] or set(maps["AB"]) != set(maps["AA"])):
            raise ValueError(f"Expected stock diagonal identities and full A donor coverage at B: {uid}")
        # Drop reference labels and evidence boxes before building any request.
        items.append({"id": uid, "parent": parent, "prompt": prompt, "raw_wh": raw["wh"], "views": views, "maps": maps})
    if len(items) != len({item["id"] for item in items}) or len(items) != len({item["parent"] for item in items}):
        raise ValueError("Expected one official question per independent image parent")
    first = items[0]
    different_geometry = next((item for item in items[1:] if any(
        item["views"][side]["grid"] != first["views"][side]["grid"] for side in "AB")), items[1])
    return items, [first["id"], different_geometry["id"]]


def cpu_inputs(processor, process_vision_info, smart_resize, items, torch):
    receipts = {}
    for item in items:
        ideal = geometry_fields(smart_resize, item["raw_wh"])
        views = {}
        for side, target in (("A", "A"), ("B", "C")):
            view = item["views"][side]
            if (view["grid"] != ideal[f"{target}_grid"] or view["requested_pixels"] != ideal[f"{target}_pixels"]):
                raise ValueError(f"Resizing geometry differs from the pinned native/+18% recipe: {item['id']}/{side}")
            batch = crossover.pack(processor, process_vision_info, view, item["prompt"])
            ids = batch.input_ids
            native_image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
            if (ids.shape[0] != 1 or int((ids == native_image_token).sum()) != view["k"]
                    or not bool((batch.attention_mask == 1).all())):
                raise ValueError(f"Stock image token count or text mask differs from the frozen layout: {item['id']}/{side}")
            text = render(processor, view["path"], item["prompt"], view["area"])
            prompt_tokens = ids.shape[1]
            views[side] = {"pixel_sha256": view["rgb_sha256"], "packed_pixels_sha256": tensor_sha(batch.pixel_values.bfloat16(), torch),
                           "pixel_values_shape": list(batch.pixel_values.shape), "grid_thw": [view["grid"]],
                           "input_ids_sha256": tensor_sha(ids, torch), "prompt_sha256": crossover.digest_text(item["prompt"]),
                           "rendered_prompt_sha256": crossover.digest_text(text), "prompt_tokens": prompt_tokens,
                           "text_prompt_tokens": prompt_tokens - view["k"], "prefill_cache_length_before": 0,
                           "prefill_cache_length": prompt_tokens}
        if views["A"]["text_prompt_tokens"] != views["B"]["text_prompt_tokens"]:
            raise ValueError(f"Changing visual K changed the count of stock text tokens: {item['id']}")
        receipts[item["id"]] = views
    return receipts


def verify_arms(rows):
    checks = {"same_B_language_layout": crossover.compare(rows["AB"], rows["BB"], crossover.DESTINATION_FIELDS),
              "same_A_visual_donor": crossover.compare(rows["AA"], rows["AB"], crossover.DONOR_FIELDS)}
    a, b = (rows[arm]["decode_position_ids_sha256"] for arm in ("AB", "BB"))
    checks["same_B_language_layout"]["first_decode_position_when_present"] = a is None or b is None or a == b
    return checks


class Study(crossover.Study):
    def __init__(self, engine, run, receipts, seconds):
        # The inherited request observer accepts historical reference records.
        # This external panel has only CPU input witnesses before first inference.
        unknown = {key: None for key in (*LIVE_OUTPUTS[1:], "final_merger_sha256")}
        refs = {(uid, side): {**receipt, **unknown} for uid, views in receipts.items() for side, receipt in views.items()}
        super().__init__(engine, run, refs, seconds)

    def invoke(self, item, arm, kind):
        # Gate replay uses the full natural generation and identical stop rule.
        row = super().invoke(item, arm, "qa")
        checks = row["reference_checks"]
        row["reference_checks"] = {key: passed for key, passed in checks.items() if key not in LIVE_OUTPUTS}
        origin, target = arm.removesuffix("_stock")
        donor, receiver = (self.refs[item["id"], side] for side in (origin, target))
        if kind == "gate":
            row["map_indices"] = item["maps"][origin + target]
        row["external_checks"] = {
            "donor_cpu_ingress": row["donor_grid_thw"] == donor["grid_thw"]
                                 and row["donor_pixel_values_shape"] == donor["pixel_values_shape"],
            "receiver_cpu_ingress": row["receiver_grid_thw"] == receiver["grid_thw"]
                                    and row["receiver_pixel_values_shape"] == receiver["pixel_values_shape"],
            "consumed_exact_mapped_features": row["consumed_features_sha256"] == row["mapped_features_sha256"],
            "diagonal_features_unchanged": origin != target or row["consumed_features_sha256"] == row["donor_features_sha256"],
        }
        return row

    def call(self, item, arm, kind):
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind}
        try:
            row.update(self.invoke(item, arm, kind))
            failed = [f"{section}.{name}" for section in ("reference_checks", "interface_checks", "external_checks")
                      for name, passed in row[section].items() if not passed]
            if failed:
                raise RuntimeError(f"External control failed at {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids):
        by_id = {item["id"]: item for item in items}
        report = {"passed": False, "expected_count": len(gate_ids) * len(GATE_ARMS), "comparisons": {}}
        for uid in gate_ids:
            rows = {arm: self.call(by_id[uid], arm, "gate") for arm in GATE_ARMS}
            checks = verify_arms(rows)
            for arm in ("AA", "BB"):
                checks[f"{arm}_stock_identity"] = crossover.compare(rows[arm], rows[f"{arm}_stock"], NOOP_FIELDS)
            checks["AB_uses_different_features_from_BB"] = {"active_AB": rows["AB"]["consumed_features_sha256"]
                                                           != rows["BB"]["consumed_features_sha256"]}
            report["comparisons"][uid] = checks
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (len(report["comparisons"]) == len(gate_ids) and self.counts["gate"] == report["expected_count"]
                            and all(all(values.values()) for fixture in report["comparisons"].values()
                                    for values in fixture.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Stock no-op gates or the fixed-layout donor intervention failed")


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, run = args.manifest.resolve(strict=True), args.run_dir.resolve()
    items, gate_ids = prepare(manifest)
    planned = {"gate": len(gate_ids) * len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "dataset": DATASET, "dataset_revision": REVISION,
             "parents": len(items), "gates": gate_ids, "arms": list(ARMS), "gate_arms": list(GATE_ARMS),
             "expected_counts": planned, "max_new_tokens": crossover.CAP, "seconds": args.seconds}
    run.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        processor = crossover.load_cpu_processor(args.model, args.upstream)
        from qwen_vl_utils import process_vision_info, smart_resize
        import torch

        inputs = cpu_inputs(processor, process_vision_info, smart_resize, items, torch)
        save(run / "worker_preflight.json", {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"External CPU preflight passed for {len(items)} parents and {2 * len(items)} actual raster packs", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh inference run: {run}")
    preflight_file = run / "worker_preflight.json"
    preflight = read(preflight_file)
    frozen_fields = ("manifest_sha256", "dataset", "dataset_revision", "gates", "expected_counts", "max_new_tokens")
    if (any(preflight[key] != setup[key] for key in frozen_fields)
            or set(preflight["inputs"]) != {item["id"] for item in items}):
        raise ValueError("Live external inputs differ from the archived CPU preflight")
    setup["worker_preflight_sha256"] = sha(preflight_file)
    status(run, "loading", **setup, counts={})
    study, completed = None, 0
    try:
        engine = crossover.Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        study = Study(engine, run, preflight["inputs"], args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(values.values()) for values in verify_arms(rows).values()):
                raise RuntimeError(f"External donor or language layout differs across matched controls: {item['id']}")
            completed += 1
            if completed % 8 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"External comparison completed {completed}/{len(items)} parents", flush=True)
        if dict(study.counts) != planned:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
