"""Replay stock AA with the archived and shortened ZoomGainBench prompts."""

from argparse import ArgumentParser
import json
from pathlib import Path
import traceback

from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_natural_boundary.worker import render
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_same_pixel_external import worker as external


ARMS = ("original", "clean")
PARENTS = 24
SALT = "rres-prompt-check-20261202/"
AUTHOR_SUFFIX = ("\nIMPORTANT: End with exactly <answer>TEXT</answer>, where TEXT is only the transcription—"
                 "no explanation, Markdown, or quotation marks. Preserve the original capitalization, spacing, punctuation, and symbols.")
CLEAN_SUFFIX = "\nTranscribe the requested content. Give only the answer, preserving the original capitalization, spacing, and punctuation."
EXPECTED = {"qa": PARENTS * len(ARMS)}
REPLAY = (*external.NOOP_FIELDS, "donor_source_sha256", "receiver_source_sha256", "prompt_tokens")
VISUAL = ("receiver_grid_thw", "grid_thw", "visual_k", "image_slots", "receiver_rgb_sha256", "receiver_source_sha256",
          "receiver_packed_sha256", "receiver_pixel_values_shape", "map_sha256", "consumed_features_sha256",
          *crossover.DONOR_FIELDS, "donor_source_sha256")
RUNTIME_FIELDS = ("model_path", "upstream_commit", "torch_version", "transformers_version", "qwen_vl_utils_version", "dtype",
                  "attn_implementation", "base_generation_config", "processor_config", "model_metadata_sha256",
                  "author_generation_kwargs", "local_files_only")


def prepare(manifest, reference):
    items, _ = external.prepare(manifest)
    historical = read(reference / "status.json")
    if (len(items) != 128 or historical["stage"] != "complete" or historical["counts"] != {"gate": 10, "qa": 384}
            or historical["completed_parents"] != len(items) or historical["manifest_sha256"] != sha(manifest)
            or historical["max_new_tokens"] != crossover.CAP or not read(reference / "gpu_gates.json")["passed"]):
        raise ValueError("Expected the complete official external run on this frozen 128-parent roster")
    raw = {item["id"]: item for item in read(manifest)["items"]}
    picked = sorted(items, key=lambda item: (crossover.digest_text(SALT + item["id"]), item["id"]))[:PARENTS]
    prior = {}
    with (reference / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] == "qa" and row["arm"] == "AA":
                if row["id"] in prior or row["status"] != "complete" or row["truncated"]:
                    raise ValueError(f"Unqualified original AA reference {row['id']}")
                prior[row["id"]] = row
    if set(prior) != set(raw):
        raise ValueError("Original AA rows do not cover all 128 eligible parents")
    for item in picked:
        uid = item["id"]
        question = raw[uid]["question"]
        body = question.removesuffix(AUTHOR_SUFFIX)
        if (body == question or not body.strip() or item["parent"] != prior[uid]["parent"]
                or prior[uid]["prompt_sha256"] != crossover.digest_text(item["prompt"])):
            raise ValueError(f"Invalid or altered archived question for {uid}")
        item.update(question_body=body, prompts={"original": item["prompt"], "clean": body + CLEAN_SUFFIX})
    return picked, prior


def witness(processor, process_vision_info, item, prompt, torch):
    view = item["views"]["A"]
    batch = crossover.pack(processor, process_vision_info, view, prompt)
    ids = batch.input_ids
    image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    image_slots = torch.nonzero(ids[0] == image_token_id).flatten().tolist()
    count = ids.shape[1]
    if ids.shape[0] != 1 or len(image_slots) != view["k"] or not bool((batch.attention_mask == 1).all()):
        raise ValueError(f"A stock image token count or text mask changed: {item['id']}")
    rendered = render(processor, view["path"], prompt, view["area"])
    record = {"pixel_sha256": view["rgb_sha256"], "packed_pixels_sha256": tensor_sha(batch.pixel_values.bfloat16(), torch),
              "pixel_values_shape": list(batch.pixel_values.shape), "grid_thw": [view["grid"]],
              "input_ids_sha256": tensor_sha(ids, torch), "prompt_sha256": crossover.digest_text(prompt),
              "rendered_prompt_sha256": crossover.digest_text(rendered), "prompt_tokens": count,
              "text_prompt_tokens": count - view["k"], "prefill_cache_length_before": 0, "prefill_cache_length": count,
              "visual_token_positions": image_slots}
    return record


def cpu_preflight(model, upstream, items, prior):
    processor = crossover.load_cpu_processor(model, upstream)
    from qwen_vl_utils import process_vision_info
    import torch

    records = {}
    for item in items:
        uid = item["id"]
        rows = {arm: witness(processor, process_vision_info, item, item["prompts"][arm], torch) for arm in ARMS}
        original, clean = (rows[arm] for arm in ARMS)
        if any(value != prior[uid][key] for key, value in original.items() if key not in {
                "visual_token_positions", "pixel_sha256", "packed_pixels_sha256", "pixel_values_shape"}):
            raise ValueError(f"Original CPU layout differs from the completed AA row for {uid}")
        for key, field in (("pixel_sha256", "receiver_rgb_sha256"), ("packed_pixels_sha256", "receiver_packed_sha256"),
                           ("pixel_values_shape", "receiver_pixel_values_shape")):
            if original[key] != prior[uid][field]:
                raise ValueError(f"Original CPU raster or pack differs from archived AA for {uid}/{key}")
        fixed = ("pixel_sha256", "packed_pixels_sha256", "pixel_values_shape", "grid_thw", "visual_token_positions")
        if (any(original[key] != clean[key] for key in fixed) or original["input_ids_sha256"] == clean["input_ids_sha256"]
                or original["rendered_prompt_sha256"] == clean["rendered_prompt_sha256"]):
            raise ValueError(f"CPU fixture changed pixels or failed to change text for {uid}")
        records[uid] = rows
    return records


def call(study, item, arm, prior, run):
    uid = item["id"]
    prompt = item["prompts"][arm]
    row = {"id": uid, "parent": item["parent"], "arm": arm, "kind": "qa", "prompt": prompt, "question_body": item["question_body"]}
    try:
        measured = study.invoke({**item, "prompt": prompt}, "AA_stock", "qa")
        measured.pop("arm", None)
        row.update(measured)
        if arm == "original":
            row["original_replay"] = crossover.compare(row, prior, REPLAY)
        fixed = crossover.compare(row, prior, VISUAL)
        checks = {"visual_matches_original": all(fixed.values()),
                  "prompt_matches_frozen_arm": row["prompt_sha256"] == crossover.digest_text(prompt),
                  "original_or_changed_input_ids": (row["input_ids_sha256"] == prior["input_ids_sha256"]) == (arm == "original")}
        row["same_raster_prompt_check"] = checks
        sections = ("reference_checks", "interface_checks", "external_checks", "same_raster_prompt_check")
        if arm == "original":
            sections += ("original_replay",)
        failed = [f"{section}.{key}" for section in sections for key, passed in row[section].items() if not passed]
        if failed:
            raise RuntimeError(f"Stock prompt diagnostic failed at {uid}/{arm}: {failed}")
        row["status"] = "complete"
    except BaseException as error:
        row.update(status="failed", error=repr(error))
        append(run / "requests.jsonl", row)
        raise
    append(run / "requests.jsonl", row)
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("manifest", "reference", "run-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=420)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    manifest, reference = (path.resolve(strict=True) for path in (args.manifest, args.reference))
    run = args.run_dir.resolve()
    items, prior = prepare(manifest, reference)
    setup = {"manifest": str(manifest), "manifest_sha256": sha(manifest), "reference": str(reference),
             "reference_requests_sha256": sha(reference / "requests.jsonl"), "reference_runtime_sha256": sha(reference / "runtime.json"),
             "ids": [item["id"] for item in items], "parents": len(items), "arms": list(ARMS), "expected_counts": EXPECTED,
             "max_new_tokens": crossover.CAP, "seconds": args.seconds, "salt": SALT}
    run.mkdir(parents=True, exist_ok=True)
    preflight = run / "worker_preflight.json"
    if args.preflight:
        if preflight.exists():
            raise FileExistsError(f"Preserving existing CPU witnesses: {preflight}")
        inputs = cpu_preflight(MODEL, UPSTREAM, items, prior)
        save(preflight, {**setup, "inputs": inputs, "model_weights_loaded": False, "gpu_launched": False})
        print(f"Pinned CPU stock packs and prompt-only change verified for {len(items)} parents", flush=True)
        return
    if any((run / filename).exists() for filename in ("requests.jsonl", "runtime.json", "status.json")):
        raise FileExistsError(f"Preserving existing diagnostic run at {run}")
    frozen = read(preflight)
    if any(frozen[name] != value for name, value in setup.items()) or set(frozen["inputs"]) != set(setup["ids"]):
        raise ValueError("Live diagnostic does not bind frozen CPU inputs and budget")
    setup["worker_preflight_sha256"] = sha(preflight)
    status(run, "loading", **setup, counts={})
    total = completed = 0
    try:
        engine = crossover.Engine(MODEL, device="cuda:0", upstream_path=UPSTREAM)
        old_runtime = read(reference / "runtime.json")
        match = crossover.compare(engine.metadata, old_runtime, RUNTIME_FIELDS)
        save(run / "runtime.json", {**engine.metadata, "historical_runtime_identity": match})
        if not all(match.values()):
            raise ValueError("Model weights, input processing or stock generation configuration changed")
        studies = {arm: external.Study(engine, run, {item["id"]: {"A": frozen["inputs"][item["id"]][arm]} for item in items},
                                       args.seconds) for arm in ARMS}
        status(run, "running", **setup, counts={"qa": 0}, completed_parents=0)
        for item in items:
            arms = ARMS if int(crossover.digest_text(item["id"]), 16) % 2 == 0 else ARMS[::-1]
            for arm in arms:
                call(studies[arm], item, arm, prior[item["id"]], run)
                total += 1
            completed += 1
            status(run, "running", **setup, counts={"qa": total}, completed_parents=completed)
            print(f"Prompt diagnostic completed {completed}/{len(items)} parents", flush=True)
        status(run, "complete", **setup, counts={"qa": total}, completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts={"qa": total}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
