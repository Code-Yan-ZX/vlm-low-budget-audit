"""Run the frozen natural-photo pixel-source and location-hint comparison."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import sys
import time
import traceback

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.rres_natural_readout.worker import load_input
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("A", "B0", "B1", "B2", "C0", "C1", "C2")
GATE_ARMS = (*ARMS, "A_raw", "C0_raw")
POLICY_ARMS = ("A", "B0", "B1", "B2", "C0")
POLICY_STUDY = "prediction_policy"
VIEW = {"A": "native", "B": "same_pixels", "C": "source"}
GROUPS = ("retained", "source", "guard", "unresolved")
POLICY_GROUPS = ("guard", "unresolved")
ROWS, COLUMNS = ("upper", "middle", "lower"), ("left", "center", "right")
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
HINT = "\nLocation hint: The relevant text is in the {region} area of the image."
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
TOP_LOGITS = 10
MAX_PARENTS = 224
MAX_POLICY_PARENTS = 305


def digest_text(value):
    return sha256(value.encode("utf-8")).hexdigest()


def location_prompts(entry):
    question, original = entry["question"], entry["prompt"]
    if not isinstance(question, str) or not question.strip() or original != question + PROMPT_SUFFIX:
        raise ValueError(f"Expected the intact TextVQA question and stock prompt suffix: {entry['id']}")
    cell = {}
    for name in ("cue_true", "cue_wrong"):
        pair = entry[f"{name}_cell"]
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(axis) is not int or not 0 <= axis < 3 for axis in pair)):
            raise ValueError(f"Invalid location cells for {entry['id']}")
        row, column = pair
        if entry[name] != f"{ROWS[row]} {COLUMNS[column]}":
            raise ValueError(f"Location label does not match its frozen cell: {entry['id']}/{name}")
        cell[name] = pair
    width, height = entry["views"]["native"]["wh"]
    x0, y0, x1, y1 = entry["bbox_native"]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Invalid source word-box geometry: {entry['id']}")
    center = [int(3 * (y0 + y1) / (2 * height)), int(3 * (x0 + x1) / (2 * width))]
    wrong_row, wrong_col = cell["cue_wrong"]
    wrong_overlaps = (x0 < (wrong_col + 1) * width / 3 and x1 > wrong_col * width / 3
                      and y0 < (wrong_row + 1) * height / 3 and y1 > wrong_row * height / 3)
    if cell["cue_true"] != center or cell["cue_true"] == cell["cue_wrong"] or wrong_overlaps:
        raise ValueError(f"The true cue must contain the target center and the remote cue cannot overlap it: {entry['id']}")
    return {"neutral": original,
            "correct": question + HINT.format(region=entry["cue_true"]) + PROMPT_SUFFIX,
            "remote": question + HINT.format(region=entry["cue_wrong"]) + PROMPT_SUFFIX}


def condition(arm):
    materialized = arm.removesuffix("_raw")
    cue = {"0": "neutral", "1": "correct", "2": "remote"}
    return VIEW[materialized[0]], cue[materialized[-1]] if materialized != "A" else "neutral"


def panel_arms(selection):
    study = selection.get("study_kind")
    if study is None:
        return ARMS
    if study == POLICY_STUDY:
        return POLICY_ARMS
    raise ValueError(f"Unrecognized frozen study kind: {study!r}")


def prepare(manifest, panel):
    selection = read(panel)
    arms = panel_arms(selection)
    allowed_groups = POLICY_GROUPS if arms == POLICY_ARMS else GROUPS
    max_parents = MAX_POLICY_PARENTS if arms == POLICY_ARMS else MAX_PARENTS
    manifest_sha = sha(manifest)
    if selection["candidate_manifest_sha256"] != manifest_sha:
        raise ValueError("Panel was selected from a different candidate manifest")
    candidate_rows = read(manifest)["items"]
    by_id = {entry["id"]: entry for entry in candidate_rows}
    selected = selection["items"]
    selected_ids = {entry["id"] for entry in selected}
    if (len(by_id) != len(candidate_rows) or not 2 <= len(selected) <= max_parents
            or len(selected_ids) != len(selected) or not selected_ids <= by_id.keys()
            or (arms == POLICY_ARMS and selected_ids != by_id.keys())):
        raise ValueError("Expected a unique and bounded natural-photo panel")
    items, gate_ids, seen_groups = [], [], set()
    for member in selected:
        entry = by_id[member["id"]]
        uid, parent = entry["id"], entry["parent"]
        group = member["group"]
        if (not isinstance(uid, str) or not uid or not isinstance(parent, str) or not parent
                or group not in allowed_groups or set(entry["views"]) != set(VIEW.values())):
            raise ValueError(f"Invalid natural-photo path or panel group: {uid}")
        prompts = location_prompts(entry)
        raw, raw_rgb = load_input(manifest.parent, entry["raw"], materialized=False)
        views, rasters = {}, {}
        for scale in VIEW.values():
            view, raster = load_input(manifest.parent, entry["views"][scale], materialized=True)
            grid, k, area = budget(view)
            if (grid != view["grid"] or type(view["requested_pixels"]) is not int
                    or view["requested_pixels"] <= 0):
                raise ValueError(f"Invalid exact input grid or requested pixel area: {uid}/{scale}")
            views[scale] = {**view, "k": k, "area": area}
            rasters[scale] = raster
        low, same, source = (views[scale] for scale in VIEW.values())
        if same["grid"] != source["grid"] or same["requested_pixels"] != source["requested_pixels"] or source["k"] <= low["k"]:
            raise ValueError(f"Expected matched larger B/C grids and a smaller native grid: {uid}")
        expected_rgb = {
            "native": raw_rgb.resize(rasters["native"].size, Image.Resampling.BICUBIC),
            "same_pixels": rasters["native"].resize(rasters["same_pixels"].size, Image.Resampling.BICUBIC),
            "source": raw_rgb.resize(rasters["source"].size, Image.Resampling.BICUBIC),
        }
        if any(rgb_sha(image) != views[scale]["rgb_sha256"] for scale, image in expected_rgb.items()):
            raise ValueError(f"Unexpected A/B/C RGB provenance: {uid}")
        # Groups, golds, boxes, and reader strings stay outside the request item.
        items.append({"id": uid, "parent": parent, "prompts": prompts, "raw": raw, "views": views})
        if group not in seen_groups and len(gate_ids) < 2:
            gate_ids.append(uid)
            seen_groups.add(group)
    if len({item["parent"] for item in items}) != len(items) or len(gate_ids) != 2:
        raise ValueError("Expected one question per parent and two gate fixtures from distinct panel groups")
    return items, gate_ids


def render(processor, path, prompt, pixels):
    message = [{"role": "user", "content": [
        {"type": "image", "image": "file://" + str(path), "min_pixels": pixels, "max_pixels": pixels},
        {"type": "text", "text": prompt},
    ]}]
    rendered = processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
    return one_rendered(rendered)


def one_rendered(rendered):
    if isinstance(rendered, str):
        rendered = [rendered]
    if not rendered or len(rendered) != 1 or rendered[0].count(IMAGE) != 1:
        raise ValueError("Expected one actual stock chat-template image slot")
    return rendered[0]


def prompt_witnesses(processor, item, arms=ARMS):
    encoded = {}
    for arm in arms:
        scale, cue = condition(arm)
        view, prompt = item["views"][scale], item["prompts"][cue]
        rendered = render(processor, view["path"], prompt, view["area"])
        image_token = processor.image_token
        if rendered.count(image_token) != 1:
            raise ValueError(f"Expected one raw image token before stock expansion: {item['id']}/{arm}")
        expanded = rendered.replace(image_token, image_token * view["k"])
        ids = processor.tokenizer([expanded], padding=True, return_tensors="np")["input_ids"]
        encoded[arm] = {"prompt_sha256": digest_text(prompt), "rendered_prompt_sha256": digest_text(rendered),
                        "input_ids_sha256": sha256(ids.tobytes()).hexdigest(), "prompt_tokens": int(ids.shape[1]),
                        "text_prompt_tokens": int(ids.shape[1]) - view["k"]}
    hint_sides = ("B",) if arms == POLICY_ARMS else ("B", "C")
    matched_sources = (0,) if arms == POLICY_ARMS else (0, 1, 2)
    for prefix in hint_sides:
        correct, remote = (encoded[f"{prefix}{index}"] for index in (1, 2))
        if correct["prompt_tokens"] != remote["prompt_tokens"] or correct["input_ids_sha256"] == remote["input_ids_sha256"]:
            raise ValueError(f"Actual matched-grid correct/remote tokenization differs in length or is identical: {item['id']}/{prefix}")
    if any(encoded[f"B{i}"] != encoded[f"C{i}"] for i in matched_sources):
        raise ValueError(f"B/C tokenization must be identical under each shared prompt: {item['id']}")
    return encoded


class Study:
    def __init__(self, engine, output, seconds, cap, witnesses):
        self.engine, self.output, self.cap, self.witnesses = engine, output, cap, witnesses
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()

    def call(self, item, arm, kind):
        gate, raw = kind == "gate", arm.endswith("_raw")
        scale, cue = condition(arm)
        view, prompt = item["views"][scale], item["prompts"][cue]
        materialized = arm.removesuffix("_raw")
        source = item["raw"] if raw else view
        request_pixels = view["requested_pixels"] if raw else view["area"]
        request = ({"variant": "rres20"} if arm == "A_raw" else
                   {"variant": "full", "min_pixels": request_pixels, "max_pixels": request_pixels})
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind,
               "view": scale, "cue": cue, "source_sha256": source["sha256"], "source_path": str(source["path"])}
        torch = self.engine.torch
        packed = {}

        def verify_packing(_module, arguments, keywords):
            tensor = arguments[0]
            if packed or keywords["grid_thw"].tolist() != [view["grid"]] or tensor.shape[0] != 4 * view["k"]:
                raise ValueError("Expected exactly one stock packed visual input and the frozen grid")
            packed["sha256"] = tensor_sha(tensor, torch)

        try:
            if sha(source["path"]) != source["sha256"]:
                raise ValueError(f"Input file identity changed: {source['path']}")
            vision = self.engine.model.model.visual
            with vision.register_forward_pre_hook(verify_packing, with_kwargs=True), watch_request(
                    self.engine, source["path"], gate=True) as trace:
                result = self.engine.answer(source["path"], prompt, max_new_tokens=1 if gate else self.cap,
                                            force_length=gate, gate_mode=gate, return_first_logits=True,
                                            deadline=self.deadline, **request)
            image = trace.get("image")
            rgb = rgb_sha(image) if image is not None else None
            logits, embedding = result.get("first_logits_cpu"), trace.get("embeddings")
            top = []
            if logits is not None:
                values, ids = logits.float().topk(TOP_LOGITS)
                ids = ids.tolist()
                pieces = self.engine.processor.tokenizer.convert_ids_to_tokens(ids)
                top = [{"id": i, "token": token, "logit": float(value)}
                       for i, token, value in zip(ids, pieces, values.tolist(), strict=True)]
            rendered = one_rendered(result["rendered_prompt"])
            prefill = result["runtime"]["prefill"] or {}
            actual_tokens = result["original_prompt_tokens"]
            row.update(answer=result["text"], token_ids=result["output_token_ids"],
                       generated_tokens=result["generated_tokens"], truncated=result["truncated"],
                       grid_thw=result["image_grid_thw"], visual_k=result["actual_keep_tokens"],
                       vision_calls=trace["vision_calls"], image_slots=rendered.count(IMAGE), pixel_sha256=rgb,
                       image_wh=list(image.size) if image is not None else None,
                       packed_pixels_sha256=packed.get("sha256"), pixel_values_shape=result["pixel_values_shape"],
                       prompt_sha256=digest_text(result["prompt"]), rendered_prompt_sha256=digest_text(rendered),
                       prompt_tokens=actual_tokens, input_ids_sha256=result["input_ids_sha256"],
                       text_prompt_tokens=actual_tokens - view["k"] if actual_tokens is not None else None,
                       first_logits_topk=top, first_logits_sha256=tensor_sha(logits, torch) if logits is not None else None,
                       final_merger_sha256=tensor_sha(embedding, torch) if embedding is not None else None,
                       prefill_cache_length_before=prefill.get("cache_length_before"),
                       prefill_cache_length=result["runtime"].get("prefill_cache_length"),
                       final_cache_length=result["runtime"].get("cache_sequence_length"),
                       runtime_integrity=result["runtime_integrity"], runtime=result["runtime"] if gate else None,
                       elapsed_seconds=result["elapsed_seconds"], first_token_seconds=result["first_token_seconds"])
            text_expected = self.witnesses[item["id"]][materialized]
            if (result["status"] != "complete" or result["deadline_exceeded_on_return"]
                    or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not row["token_ids"] or row["vision_calls"] != 1 or row["image_slots"] != 1
                    or row["grid_thw"] != [view["grid"]] or row["visual_k"] != view["k"]
                    or result["initial_visual_tokens"] != view["k"] or row["prefill_cache_length_before"] != 0
                    or rgb != view["rgb_sha256"] or image.mode != "RGB" or row["image_wh"] != view["wh"]
                    or row["pixel_values_shape"][0] != 4 * view["k"] or "sha256" not in packed
                    or embedding is None or embedding.ndim != 2 or embedding.shape[0] != view["k"]
                    or not top or not all(math.isfinite(token["logit"]) for token in top)
                    or any(row[key] != expected for key, expected in text_expected.items())
                    or (gate and result["generated_tokens"] != 1)
                    or (raw and (result["min_pixels"] != view["requested_pixels"]
                                 or result["max_pixels"] != view["requested_pixels"]))):
                raise RuntimeError(f"Natural evidence-boundary request failed runtime or prompt identity: {item['id']}/{arm}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.output / "requests.jsonl", row)
            raise
        append(self.output / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids, gate_arms=GATE_ARMS):
        fields = (*VISUAL, *TEXT, "answer", "token_ids", "first_logits_sha256", "runtime", "runtime_integrity")
        report = {"passed": False, "comparisons": {}}
        for item in items:
            if item["id"] not in gate_ids:
                continue
            rows = {arm: self.call(item, arm, "gate") for arm in gate_arms}
            comparisons = verify_factorial(rows)
            for arm in ("A", "C0"):
                comparisons[f"{arm}_vs_raw"] = {key: rows[arm][key] == rows[f"{arm}_raw"][key] for key in fields}
            report["comparisons"][item["id"]] = comparisons
            save(self.output / "gpu_gates.json", report)
        report["passed"] = (len(report["comparisons"]) == 2 and all(
            all(checks.values()) for group in report["comparisons"].values() for checks in group.values()))
        save(self.output / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Raw/materialized and cue-control identity failed")


VISUAL = ("grid_thw", "visual_k", "vision_calls", "image_slots", "pixel_sha256", "image_wh",
          "packed_pixels_sha256", "pixel_values_shape", "final_merger_sha256")
TEXT = ("prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "prompt_tokens", "text_prompt_tokens")


def verify_factorial(rows):
    observed = set(rows) - {"A_raw", "C0_raw"}
    if observed == set(ARMS):
        hint_sides = ("B", "C")
        matched_sources = (0, 1, 2)
    elif observed == set(POLICY_ARMS):
        hint_sides = ("B",)
        matched_sources = (0,)
    else:
        raise ValueError(f"Unexpected complete set of source and cue controls: {sorted(observed)}")
    result = {}
    for prefix in hint_sides:
        result[f"{prefix}_same_vision"] = {key: rows[prefix + "0"][key] == rows[prefix + "1"][key]
                                          == rows[prefix + "2"][key] for key in VISUAL}
        result[f"{prefix}_match_hint_lengths"] = {key: rows[prefix + "1"][key] == rows[prefix + "2"][key]
                                                  for key in ("prompt_tokens", "text_prompt_tokens")}
    for i in matched_sources:
        result[f"B{i}_C{i}_same_text_and_grid"] = {key: rows[f"B{i}"][key] == rows[f"C{i}"][key]
                                                  for key in (*TEXT, "grid_thw", "visual_k")}
    result["neutral_prompt"] = {"prompt_sha256": rows["A"]["prompt_sha256"] == rows["B0"]["prompt_sha256"]
                                == rows["C0"]["prompt_sha256"]}
    return result


def load_cpu_processor(model, upstream):
    runtime = (upstream / ".runtime/python").resolve(strict=True)
    sys.path.insert(0, str(runtime))
    import transformers

    if transformers.__version__ != "4.52.0" or not Path(transformers.__file__).resolve().is_relative_to(runtime):
        raise ValueError("Expected the pinned local Qwen tokenizer and template environment")
    return transformers.AutoProcessor.from_pretrained(str(model), local_files_only=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=2400)
    parser.add_argument("--cap", type=int, default=2048)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1 or args.cap < 1:
        parser.error("--seconds and --cap must be positive")
    run = args.run_dir.resolve()
    manifest, panel_path = (path.resolve(strict=True) for path in (args.candidate_manifest, args.panel))
    arms = panel_arms(read(panel_path))
    gate_arms = GATE_ARMS if arms == ARMS else (*arms, "A_raw", "C0_raw")
    run.mkdir(parents=True, exist_ok=True)
    items, gate_ids = prepare(manifest, panel_path)
    planned = {"gate": len(gate_ids) * len(gate_arms), "qa": len(items) * len(arms)}
    setup = {"candidate_manifest": str(manifest), "candidate_manifest_sha256": sha(manifest),
             "panel": str(panel_path), "panel_sha256": sha(panel_path), "parents": len(items),
             "gates": gate_ids, "arms": list(arms), "expected_counts": planned,
             "max_new_tokens": args.cap, "seconds": args.seconds}
    if arms == POLICY_ARMS:
        setup["study_kind"] = POLICY_STUDY
    if args.preflight:
        processor = load_cpu_processor(args.model, args.upstream)
        witnesses = {item["id"]: prompt_witnesses(processor, item, arms) for item in items}
        save(run / "worker_preflight.json", {**setup, "prompt_witnesses": witnesses,
                                              "model_weights_loaded": False, "gpu_launched": False})
        print(f"CPU preflight passed for {len(items)} parents and {planned['qa']} frozen question/arm pairs", flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a new isolated inference run: {run}")
    status(run, "loading", **setup, counts={})
    study = None
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        witnesses = {item["id"]: prompt_witnesses(engine.processor, item, arms) for item in items}
        preflight = run / "worker_preflight.json"
        if preflight.is_file():
            frozen = read(preflight)
            if (frozen["candidate_manifest_sha256"] != setup["candidate_manifest_sha256"]
                    or frozen["panel_sha256"] != setup["panel_sha256"] or frozen["prompt_witnesses"] != witnesses):
                raise ValueError("Live GPU tokenizer differs from frozen CPU preflight")
        study = Study(engine, run, args.seconds, args.cap, witnesses)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids, gate_arms)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=0)
        for number, item in enumerate(items, 1):
            shift = int(digest_text(item["id"]), 16) % len(arms)
            rows = {arm: study.call(item, arm, "qa") for arm in arms[shift:] + arms[:shift]}
            if not all(all(check.values()) for check in verify_factorial(rows).values()):
                raise RuntimeError(f"Per-parent source and location-control identity failed: {item['id']}")
            if number % 8 == 0 or number == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=number)
                print(f"Completed {number}/{len(items)} parents", flush=True)
        if dict(study.counts) != planned:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=len(items))
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {},
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
