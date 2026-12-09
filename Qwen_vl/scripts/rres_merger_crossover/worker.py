"""Cross full-image Qwen2.5 visual donors and native receiver layouts."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import struct
import time
import traceback
from unittest.mock import patch

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.rres_merger_crossover.transport import nearest_centers
from scripts.rres_natural_boundary.worker import IMAGE, PROMPT_SUFFIX, digest_text, load_cpu_processor, one_rendered, render
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("AA", "BA", "AB", "BB")
GATE_ARMS = ("AA_stock", "BB_stock", *ARMS)
VIEW = {"A": "native", "B": "same_pixels"}
REFERENCE_ARM = {"A": "A", "B": "B0"}
PARENTS, CAP = 305, 2048
DESTINATION_FIELDS = (
    "receiver_grid_thw", "visual_k", "receiver_rgb_sha256", "receiver_packed_sha256",
    "receiver_pixel_values_shape", "input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256",
    "text_prompt_tokens", "image_slots", "prefill_position_ids_sha256", "prefill_cache_position_sha256",
    "rope_deltas_sha256", "next_decode_position_ids_sha256", "prefill_cache_length_before",
    "prefill_cache_length",
)
DONOR_FIELDS = ("donor_grid_thw", "vision_grid_thw", "donor_k", "donor_rgb_sha256", "donor_packed_sha256",
                "donor_pixel_values_shape", "donor_features_sha256", "vision_calls", "image_feature_calls")


def map_sha(indices):
    return sha256(struct.pack(f"<{len(indices)}q", *indices)).hexdigest()


def prepare(manifest, geometry_path):
    geometry = read(geometry_path)
    transport = Path(__file__).with_name("transport.py")
    rows = geometry["rows"]
    by_id = {row["id"]: row for row in rows}
    if (geometry["manifest_sha256"] != sha(manifest) or not geometry["identity_and_native_roundtrip_exact"]
            or geometry["implementation_sha256"] != sha(transport)
            or len(rows) != len(by_id) or len(rows) != geometry["parents"] or len(rows) != PARENTS):
        raise ValueError("Geometry artifact does not bind this frozen roster and map")
    items, gate_ids, strata = [], [], set()
    for entry in read(manifest)["items"]:
        uid, parent, stratum = (entry[key] for key in ("id", "parent", "stratum"))
        if (not uid or not parent or stratum not in {"small", "shoulder", "guard"}
                or entry["prompt"] != entry["question"] + PROMPT_SUFFIX):
            raise ValueError(f"Malformed frozen natural question: {uid}")
        views, images = {}, {}
        for side, scale in VIEW.items():
            view, image = load_input(manifest.parent, entry["views"][scale], materialized=True)
            grid, k, area = budget(view)
            if view["grid"] != grid:
                raise ValueError(f"Stored geometry differs from actual verified raster: {uid}/{side}")
            views[side], images[side] = {**view, "k": k, "area": area}, image
        a, b = (views[side] for side in "AB")
        if rgb_sha(images["A"].resize(images["B"].size, Image.Resampling.BICUBIC)) != b["rgb_sha256"]:
            raise ValueError(f"B is not the frozen bicubic enlargement of A: {uid}")
        maps = {arm: nearest_centers(views[arm[0]]["grid"], views[arm[1]]["grid"]) for arm in ARMS}
        witness = by_id[uid]
        if (witness["parent"] != parent or witness["native_grid"] != a["grid"] or witness["dense_grid"] != b["grid"]
                or witness["native_k"] != a["k"] or witness["dense_k"] != b["k"]
                or witness["native_to_dense"] != maps["AB"] or witness["dense_to_native"] != maps["BA"]
                or a["k"] >= b["k"]):
            raise ValueError(f"Frozen geometry does not match A, B and their maps: {uid}")
        items.append({"id": uid, "parent": parent, "prompt": entry["prompt"], "views": views, "maps": maps})
        if stratum not in strata and len(gate_ids) < 2:
            strata.add(stratum)
            gate_ids.append(uid)
    if (len(items) != PARENTS or {item["id"] for item in items} != set(by_id)
            or len({item["parent"] for item in items}) != PARENTS or len(gate_ids) != 2):
        raise ValueError("Expected all frozen parents and two fixture strata")
    return items, gate_ids


def read_reference(directory, manifest_sha, items):
    terminal = read(directory / "status.json")
    if (terminal["stage"] != "complete" or terminal["candidate_manifest_sha256"] != manifest_sha
            or terminal["counts"] != {"gate": 14, "qa": 1525} or terminal["max_new_tokens"] != CAP):
        raise ValueError("Reference policy run is not the frozen terminal result for this roster")
    wanted = {arm: side for side, arm in REFERENCE_ARM.items()}
    refs = {}
    with (directory / "requests.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] == "qa" and row["arm"] in wanted:
                key = (row["id"], wanted[row["arm"]])
                if (key in refs or row["status"] != "complete" or row["vision_calls"] != 1
                        or row["truncated"] or not all(row["runtime_integrity"].values())):
                    raise ValueError(f"Unqualified policy reference: {key}")
                refs[key] = row
    keys = {(item["id"], side) for item in items for side in VIEW}
    if refs.keys() != keys:
        raise ValueError("Reference A and B0 do not cover the 305-parent roster")
    for item in items:
        for side, view in item["views"].items():
            row = refs[item["id"], side]
            if (row["parent"] != item["parent"] or row["grid_thw"] != [view["grid"]]
                    or row["visual_k"] != view["k"] or row["pixel_sha256"] != view["rgb_sha256"]
                    or row["source_sha256"] != view["sha256"] or row["prompt_sha256"] != digest_text(item["prompt"])):
                raise ValueError(f"Reference image or text mismatch: {item['id']}/{side}")
    return refs


def prompt_witnesses(processor, items, refs):
    for item in items:
        for side, view in item["views"].items():
            text = render(processor, view["path"], item["prompt"], view["area"])
            image_token = processor.image_token
            if text.count(image_token) != 1:
                raise ValueError(f"Invalid source chat template: {item['id']}/{side}")
            ids = processor.tokenizer([text.replace(image_token, image_token * view["k"])],
                                      padding=True, return_tensors="np")["input_ids"]
            ref = refs[item["id"], side]
            if (digest_text(text) != ref["rendered_prompt_sha256"] or ids.shape[1] != ref["prompt_tokens"]
                    or sha256(ids.tobytes()).hexdigest() != ref["input_ids_sha256"]):
                raise ValueError(f"Prior and live stock tokenization differ: {item['id']}/{side}")


def pack(processor, process_vision_info, view, prompt):
    message = [{"role": "user", "content": [
        {"type": "image", "image": "file://" + str(view["path"]),
         "min_pixels": view["area"], "max_pixels": view["area"]},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info([message])
    if (images is None or len(images) != 1 or videos or images[0].mode != "RGB"
            or list(images[0].size) != view["wh"] or rgb_sha(images[0]) != view["rgb_sha256"]):
        raise ValueError(f"Stock preprocessing changed the donor RGB: {view['path']}")
    batch = processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
    if batch.image_grid_thw.tolist() != [view["grid"]] or batch.pixel_values.shape[0] != 4 * view["k"]:
        raise ValueError(f"Stock preprocessing changed the donor grid: {view['path']}")
    return batch


def compare(left, right, fields):
    return {key: left[key] == right[key] for key in fields}


def verify_factorial(rows):
    checks = {
        "same_A_receiver": compare(rows["AA"], rows["BA"], DESTINATION_FIELDS),
        "same_B_receiver": compare(rows["AB"], rows["BB"], DESTINATION_FIELDS),
        "same_A_donor": compare(rows["AA"], rows["AB"], DONOR_FIELDS),
        "same_B_donor": compare(rows["BA"], rows["BB"], DONOR_FIELDS),
    }
    for names in (("AA", "BA"), ("AB", "BB")):
        first, second = (rows[arm]["decode_position_ids_sha256"] for arm in names)
        checks[f"{'_'.join(names)}_decode"] = {"common_first_decode_position": first is None or second is None or first == second}
    return checks


class Study:
    def __init__(self, engine, run, refs, seconds):
        self.engine, self.run, self.refs = engine, run, refs
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()

    def invoke(self, item, arm, kind, *, transport=None):
        engine, torch = self.engine, self.engine.torch
        names = arm.removesuffix("_stock")
        donor_side, receiver_side = names
        donor, receiver = (item["views"][side] for side in names)
        donor_ref, receiver_ref = (self.refs[item["id"], side] for side in names)
        core, prompt = engine.model.model, item["prompt"]
        visual = core.visual
        trace, decode, steps = {}, [], []
        indices = item["maps"][names]
        cross = donor_side != receiver_side
        stock = arm.endswith("_stock")
        if stock and transport is not None:
            raise ValueError("A stock request cannot take a custom feature transport")
        batch = pack(engine.processor, engine.process_vision_info, donor, prompt).to(engine.device) if cross else None
        original = core.get_image_features

        def splice(pixel_values, image_grid_thw=None):
            if "mapped" in trace or image_grid_thw is None:
                raise ValueError("Expected one stock receiver image-feature call")
            actual_pixels, actual_grid = (batch.pixel_values, batch.image_grid_thw) if cross else (pixel_values, image_grid_thw)
            features = original(actual_pixels, actual_grid)
            if features.ndim != 2 or features.shape[0] != donor["k"]:
                raise ValueError("Post-merger donor rows differ from the verified lattice")
            selector = torch.as_tensor(indices, dtype=torch.long, device=features.device)
            trace["mapped"] = (features.index_select(0, selector) if transport is None else transport(features, selector))
            trace["map_sha256"] = tensor_sha(selector, torch)
            return trace["mapped"]

        def receiver_input(_module, _args, kwargs):
            pixels = kwargs.get("pixel_values")
            if pixels is None:
                return
            if "receiver" in trace:
                raise ValueError("Receiver pixels must enter only once during prefill")
            trace["receiver"] = (kwargs["input_ids"], kwargs["image_grid_thw"], kwargs["attention_mask"], pixels)

        def donor_input(_module, args, kwargs):
            if "donor" in trace:
                raise ValueError("Vision encoder was called again for the same request")
            trace["donor"] = (args[0], kwargs["grid_thw"])

        def language_input(_module, _args, kwargs):
            positions, cache_position = kwargs["position_ids"], kwargs["cache_position"]
            past = kwargs.get("past_key_values")
            cache_length = int(past.get_seq_length()) if past is not None else 0
            if "prefill" in trace:
                decode.append((positions.detach().clone(), cache_position.detach().clone(), cache_length))
                return
            ids = trace["receiver"][0]
            mask = ids[0] == engine.model.config.image_token_id
            embeddings = kwargs["inputs_embeds"][0][mask]
            trace["prefill"] = (positions, cache_position, cache_length, embeddings)

        def logits_output(_module, _args, output):
            steps.append(tensor_sha(output[0, -1], torch))

        for view in (donor, receiver) if cross else (receiver,):
            if sha(view["path"]) != view["sha256"]:
                raise ValueError(f"Changed frozen source file: {view['path']}")
        gate = kind == "gate"
        with ExitStack() as stack:
            observed = stack.enter_context(watch_request(engine, receiver["path"], gate=True))
            stack.enter_context(core.register_forward_pre_hook(receiver_input, with_kwargs=True))
            stack.enter_context(visual.register_forward_pre_hook(donor_input, with_kwargs=True))
            stack.enter_context(core.language_model.register_forward_pre_hook(language_input, with_kwargs=True))
            stack.enter_context(engine.model.lm_head.register_forward_hook(logits_output))
            if not stock:
                stack.enter_context(patch.object(core, "get_image_features", new=splice))
            result = engine.answer(receiver["path"], prompt, max_new_tokens=1 if gate else CAP,
                                   force_length=gate, gate_mode=gate, return_first_logits=True,
                                   deadline=self.deadline, variant="full", min_pixels=receiver["area"],
                                   max_pixels=receiver["area"])
        if result["status"] != "complete" or result["deadline_exceeded_on_return"]:
            raise RuntimeError(f"Stock generation failed or exceeded the deadline: {result['status']}")
        features = observed["embeddings"]
        image = observed["image"]
        donor_pixels, donor_grid = trace["donor"]
        ids, receiver_grid, receiver_mask, receiver_pixels = trace["receiver"]
        positions, cache_position, cache_before, consumed = trace["prefill"]
        mapped = features if stock else trace["mapped"]
        actual_map = map_sha(indices) if stock else trace["map_sha256"]
        with torch.inference_mode():
            expected_positions, expected_delta = core.get_rope_index(ids, receiver_grid, attention_mask=receiver_mask)
            next_decode = (ids.shape[1] + expected_delta).view(1, 1, 1).expand(3, 1, 1)
            for offset, (decode_positions, decode_cache, decode_length) in enumerate(decode):
                if (not torch.equal(decode_positions, next_decode + offset) or decode_cache.tolist() != [ids.shape[1] + offset]
                        or decode_length != ids.shape[1] + offset):
                    raise ValueError("Cached decoding did not use the receiver's stock position sequence")
            typed_receiver_pixels = receiver_pixels.type(visual.dtype)
        runtime = result["runtime"]
        first_logits = result["first_logits_cpu"]
        row = {
            "answer": result["text"], "token_ids": result["output_token_ids"], "generated_tokens": result["generated_tokens"],
            "truncated": result["truncated"], "donor_grid_thw": donor_grid.tolist(),
            "vision_grid_thw": donor_grid.tolist(), "receiver_grid_thw": receiver_grid.tolist(),
            "grid_thw": receiver_grid.tolist(), "visual_k": result["actual_keep_tokens"], "donor_k": features.shape[0],
            "vision_calls": observed["vision_calls"], "image_feature_calls": int(stock or "mapped" in trace),
            "image_slots": one_rendered(result["rendered_prompt"]).count(IMAGE),
            "donor_source_sha256": donor["sha256"], "receiver_source_sha256": receiver["sha256"],
            "donor_rgb_sha256": donor["rgb_sha256"] if cross else rgb_sha(image), "receiver_rgb_sha256": rgb_sha(image),
            "donor_packed_sha256": tensor_sha(donor_pixels, torch), "receiver_packed_sha256": tensor_sha(typed_receiver_pixels, torch),
            "donor_pixel_values_shape": list(donor_pixels.shape), "receiver_pixel_values_shape": list(receiver_pixels.shape),
            "prompt_sha256": digest_text(result["prompt"]), "rendered_prompt_sha256": digest_text(one_rendered(result["rendered_prompt"])),
            "input_ids_sha256": result["input_ids_sha256"], "prompt_tokens": result["original_prompt_tokens"],
            "text_prompt_tokens": result["original_prompt_tokens"] - receiver["k"],
            "prefill_position_ids_sha256": tensor_sha(positions, torch),
            "prefill_cache_position_sha256": tensor_sha(cache_position, torch),
            "decode_position_ids_sha256": tensor_sha(decode[0][0], torch) if decode else None,
            "next_decode_position_ids_sha256": tensor_sha(next_decode, torch),
            "rope_deltas_sha256": tensor_sha(core.rope_deltas, torch),
            "prefill_cache_length_before": cache_before, "prefill_cache_length": runtime["prefill_cache_length"],
            "final_cache_length": runtime["cache_sequence_length"],
            "runtime_integrity": result["runtime_integrity"], "step_logits_sha256": steps,
            "first_logits_sha256": tensor_sha(first_logits, torch), "donor_features_sha256": tensor_sha(features, torch),
            "consumed_features_sha256": tensor_sha(consumed, torch), "mapped_features_sha256": tensor_sha(mapped, torch),
            "map_sha256": actual_map, "elapsed_seconds": result["elapsed_seconds"],
        }
        if gate:
            row["map_indices"] = indices
        reference = {
            "donor_rgb": row["donor_rgb_sha256"] == donor_ref["pixel_sha256"],
            "donor_pack": row["donor_packed_sha256"] == donor_ref["packed_pixels_sha256"],
            "donor_features": row["donor_features_sha256"] == donor_ref["final_merger_sha256"],
            "receiver_rgb": row["receiver_rgb_sha256"] == receiver_ref["pixel_sha256"],
            "receiver_pack": row["receiver_packed_sha256"] == receiver_ref["packed_pixels_sha256"],
            **compare(row, receiver_ref, ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256", "prompt_tokens",
                                         "text_prompt_tokens", "prefill_cache_length_before", "prefill_cache_length")),
        }
        if not cross:
            reference["first_logits_sha256"] = row["first_logits_sha256"] == receiver_ref["first_logits_sha256"]
            if not gate:
                reference.update(compare(row, receiver_ref, ("answer", "token_ids", "generated_tokens", "final_cache_length")))
        row["reference_checks"] = reference
        row["interface_checks"] = {
            "expected_map": actual_map == map_sha(indices),
            "language_consumed_map": torch.equal(consumed, mapped),
            "donor_grid": row["donor_grid_thw"] == [donor["grid"]] and donor_pixels.shape[0] == 4 * donor["k"],
            "receiver_grid": row["receiver_grid_thw"] == [receiver["grid"]] == result["image_grid_thw"]
                             and receiver_pixels.shape[0] == 4 * receiver["k"],
            "receiver_k": row["visual_k"] == consumed.shape[0] == receiver["k"],
            "donor_k": row["donor_k"] == donor["k"],
            "vision_once": row["vision_calls"] == row["image_feature_calls"] == 1,
            "fresh_cache": cache_before == 0 and runtime["prefill_cache_length"] == ids.shape[1],
            "stock_mrope": torch.equal(positions, expected_positions) and torch.equal(core.rope_deltas, expected_delta),
            "stock_cache_position": cache_position.tolist() == list(range(ids.shape[1])),
            "receiver_rgb_geometry": image.mode == "RGB" and list(image.size) == receiver["wh"],
            "single_image_template": row["image_slots"] == 1,
            "generation_complete": bool(row["token_ids"]) and not row["truncated"]
                                   and len(steps) == row["generated_tokens"] and steps[0] == row["first_logits_sha256"],
            "engine_integrity": bool(row["runtime_integrity"]) and all(row["runtime_integrity"].values()),
        }
        return row

    def call(self, item, arm, kind):
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind}
        try:
            row.update(self.invoke(item, arm, kind))
            failed = [key for checks in ("reference_checks", "interface_checks") for key, passed in row[checks].items() if not passed]
            if failed:
                raise RuntimeError(f"Request failed at {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids):
        report = {"passed": False, "expected_count": len(gate_ids) * len(GATE_ARMS), "comparisons": {}}
        diagonal_fields = (*DESTINATION_FIELDS, *DONOR_FIELDS, "answer", "token_ids", "step_logits_sha256",
                           "first_logits_sha256", "consumed_features_sha256", "final_cache_length")
        for item in items:
            if item["id"] not in gate_ids:
                continue
            rows = {arm: self.call(item, arm, "gate") for arm in GATE_ARMS}
            comparisons = verify_factorial(rows)
            for arm in ("AA", "BB"):
                comparisons[f"{arm}_stock_identity"] = compare(rows[arm], rows[f"{arm}_stock"], diagonal_fields)
            report["comparisons"][item["id"]] = comparisons
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (len(report["comparisons"]) == 2 and self.counts["gate"] == report["expected_count"]
                            and all(all(values.values()) for fixture in report["comparisons"].values()
                                    for values in fixture.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("The stock diagonal and fixed-layout gates did not pass")


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "reference", "run-dir"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seconds", type=int, default=2400)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--model", type=Path, default=MODEL)
    cli.add_argument("--upstream", type=Path, default=UPSTREAM)
    cli.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    if args.seconds < 1:
        cli.error("--seconds must be positive")
    run = args.run_dir.resolve()
    manifest, geometry, reference = (path.resolve(strict=True) for path in (args.manifest, args.geometry, args.reference))
    items, gate_ids = prepare(manifest, geometry)
    manifest_sha = sha(manifest)
    refs = read_reference(reference, manifest_sha, items)
    planned = {"gate": len(gate_ids) * len(GATE_ARMS), "qa": len(items) * len(ARMS)}
    setup = {"manifest": str(manifest), "manifest_sha256": manifest_sha, "geometry": str(geometry), "geometry_sha256": sha(geometry),
             "reference": str(reference), "reference_requests_sha256": sha(reference / "requests.jsonl"),
             "parents": len(items), "gates": gate_ids, "arms": list(ARMS), "gate_arms": list(GATE_ARMS),
             "expected_counts": planned, "max_new_tokens": CAP, "seconds": args.seconds}
    run.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        processor = load_cpu_processor(args.model, args.upstream)
        from qwen_vl_utils import process_vision_info
        import torch
        prompt_witnesses(processor, items, refs)
        fixture_packs = {}
        for item in items:
            if item["id"] not in gate_ids:
                continue
            fixture_packs[item["id"]] = {}
            for side, view in item["views"].items():
                batch = pack(processor, process_vision_info, view, item["prompt"])
                digest = tensor_sha(batch.pixel_values.to(dtype=torch.bfloat16), torch)
                if digest != refs[item["id"], side]["packed_pixels_sha256"]:
                    raise ValueError(f"CPU donor pack differs from frozen BF16 stock pack: {item['id']}/{side}")
                fixture_packs[item["id"]][side] = digest
        save(run / "worker_preflight.json", {**setup, "fixture_packs": fixture_packs, "prompt_witnesses": len(refs),
                                              "model_weights_loaded": False, "gpu_launched": False})
        print(f"CPU preflight passed for {len(items)} parents and {len(refs)} A/B tokenizations", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh inference run: {run}")
    preflight = read(run / "worker_preflight.json")
    for key in ("manifest_sha256", "geometry_sha256", "reference_requests_sha256", "gates", "expected_counts"):
        if preflight[key] != setup[key]:
            raise ValueError(f"Crossover launch has changed frozen preflight metadata: {key}")
    status(run, "loading", **setup, counts={})
    study = None
    completed = 0
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        prompt_witnesses(engine.processor, items, refs)
        study = Study(engine, run, refs, args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for item in items:
            shift = int(digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(values.values()) for values in verify_factorial(rows).values()):
                raise RuntimeError(f"Crossover fixed-layout or fixed-donor witness failed: {item['id']}")
            completed += 1
            if completed % 8 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"Completed {completed}/{len(items)} parents", flush=True)
        if dict(study.counts) != planned:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
