"""Audit equal-token coordinate assignments at the original frozen three-image inputs."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import re
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout.source_lowfail_positions_qwen3_worker import stock_pack_images
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = native.ROOT
OUT = ROOT / "cpu_tatdqa_slidevqa_page_crop_binding_cue_20261203"
SOURCES = {
    "tatdqa": ("tatdqa_selective_digit_context_qwen3_20261203_v2", "cpu_tatdqa_numeric_only_intake_20261203"),
    "slidevqa": ("slidevqa_selective_digit_context_qwen3_20261203_v2", "cpu_slidevqa_numeric_only_intake_20261203_v2"),
}
CUES = ("true", "reversed", "neutral")
PHYSICAL = ("anchor_low", "digit_real", "digit_sham")
SYMBOLS = "ABCDEFGH"
HEADER = (
    "The first image is the whole page. A and B refer to the two closeups in display order. "
    "X and Y are page locations listed without a closeup assignment. "
    "For each coordinate, the first letter gives the band and the second gives its subdivision. "
    "Bands and subdivisions have equal extent and use A through H. "
    "Rows run top to bottom and columns run left to right. "
)
VISUAL = ("image_grid_thw", "actual_visual_k", "image_slots", "image_wh", "pixel_values_shape", "packed_pixels_sha256",
          "roi_bf16_sha256", "context_bf16_sha256", "rgb_sha256", "visual_token_positions_sha256")
TOKEN_LAYOUT = ("attention_mask_sha256", "same_prompt_tokens", "text_prompt_tokens",
                "cpu_mrope_position_ids_sha256", "cpu_mrope_deltas_sha256")
DESIGN = {
    "comparison": "Same original observed images and prompts. Only the assignment tags in balanced appended cues change.",
    "information": "The two page coordinates use the same spatial ordering and occur in every cue. "
                   "The neutral cue declares locations unpaired. Neither numbered value, semantic field name nor target answer is provided.",
    "test": "On digit_real, count selection of the already registered restored value for both original questions. "
            "A true-versus-reversed increase for its own question coupled to a decrease for its paired rival question "
            "supports question-dependent binding to the offered coordinates. Neutral is the location-information control. "
            "Poor true-cue performance cannot separate inaccessible labels from difficulty following grid instructions. "
            "Both physical slot orders must agree in direction, and parent-page summaries are primary.",
    "scope": "Exposed TAT-DQA and SlideVQA pages. The cue is an oracle spatial relation, and the assay tests cue-assisted binding.",
    "nuisance": "Repeated scalar values, cue-following without reading all fields, and failure to resolve the grid "
                "can limit interpretation. Indiscriminate reporting of a legible crop would not give the paired sign reversal.",
    "unmatched_design_rejected": "Do not say which closeup contains the answer or name the two semantic fields in the cue.",
}


def location(source, page, renderer):
    original = source["raw"]["wh"]
    fit = renderer.fitted_size(*original, page)
    origin = [(outer - inner) // 2 for outer, inner in zip(page, fit, strict=True)]
    x, y, width, height = source["value"]["bbox"]
    point = [origin[i] + value * fit[i] / original[i] for i, value in enumerate((x + width / 2, y + height / 2))]
    column, row = (int(64 * xy / length) for xy, length in zip(point, page, strict=True))
    if not (0 <= row < 64 and 0 <= column < 64):
        raise ValueError("Registered numeral is outside the actual whole-page image")
    return row, column


def coordinate(index):
    return f"{SYMBOLS[index // 8]} {SYMBOLS[index % 8]}"


def texts(positions, physical_order):
    spatial = sorted(positions, key=positions.__getitem__)
    if len(set(positions.values())) != 2:
        raise ValueError("The declared grid does not distinguish both printed numeral fields")
    correct = {uid: tag for uid, tag in zip(physical_order, "AB", strict=True)}
    tags = (correct, {uid: "B" if tag == "A" else "A" for uid, tag in correct.items()}, dict(zip(spatial, "XY", strict=True)))
    return {arm: HEADER + "Page positions. " + " ".join(
        f"{mapping[uid]} at row {coordinate(positions[uid][0])}, column {coordinate(positions[uid][1])}."
        for uid in spatial) for arm, mapping in zip(CUES, tags, strict=True)}


def live_inputs(run):
    records = {}
    with (run / "requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "qa":
                key = row["id"], row["arm"]
                if key in records or row["status"] != "complete":
                    raise ValueError("The prior run lacks a unique completed input witness")
                records[key] = {field: row[field] for field in VISUAL}
    return records


def pack_case(item, stimulus, frozen, observed, cues, cfg):
    processor, _, _, torch = cfg
    images = [read_rgb(view) for view in item["arms"][stimulus]["views"]]
    baseline, stock = stock_pack_images(images, item["prompt"], *cfg, local_visual_k=(8, 8))
    if stock != frozen or observed != {field: stock[field] for field in VISUAL}:
        raise ValueError("Original replay did not reproduce the actual prior model input")
    close = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    end = int(torch.nonzero(baseline.input_ids[0] == close).flatten()[-1])
    prefix = baseline.input_ids[:, :end]
    tag_ids = {name: processor.tokenizer.encode(f" {name} at", add_special_tokens=False)[0] for name in "ABXY"}
    if len(set(tag_ids.values())) != 4:
        raise ValueError("Assignment tags must remain distinct single tokens")
    packets, tokens = {}, {}
    for arm, cue in cues.items():
        full_prompt = item["prompt"] + " " + cue
        batch, packets[arm] = stock_pack_images(images, full_prompt, *cfg, local_visual_k=(8, 8))
        if (not torch.equal(prefix, batch.input_ids[:, :end]) or not torch.equal(baseline.pixel_values, batch.pixel_values)
                or any(stock[field] != packets[arm][field] for field in VISUAL)):
            raise ValueError("The question/system token positions or exact three-image payload changed")
        tokens[arm] = batch.input_ids[0].tolist()
    reference = packets["true"]
    if any(any(packet[field] != reference[field] for field in TOKEN_LAYOUT) for packet in packets.values()):
        raise ValueError("Cue conditions differ in token count or multimodal position layout")
    changes = {}
    for arm in ("reversed", "neutral"):
        changed = [(i, left, right) for i, (left, right) in enumerate(zip(tokens["true"], tokens[arm], strict=True)) if left != right]
        if (len(changed) != 2 or any(i < end or left not in (tag_ids["A"], tag_ids["B"]) for i, left, _ in changed)
                or {right for _, _, right in changed} != {tag_ids[tag] for tag in ("AB" if arm == "reversed" else "XY")}):
            raise ValueError("Unexpected tokenizer difference outside the two assignment tags")
        changes[arm] = changed
    original_vis = {field: stock[field] for field in VISUAL}
    return {"old_visual": original_vis, "question_and_role_prefix_token_count": end,
            "changes_vs_true": changes, "cue_packets": packets}


def audit(output):
    import torch

    processor, config, cls = native.load_processor("qwen3")
    torch.set_num_threads(4)
    cfg = processor, config, cls, torch
    renderer = native.frozen_renderer()
    rows, design_cases, dependencies = [], {}, set()
    for dataset, (run_name, source_name) in SOURCES.items():
        run, intake = ROOT / run_name, ROOT / source_name
        run_freeze, intake_freeze = verify_freeze(run), verify_freeze(intake)
        if read(run / "qualification.json")["intake_freeze_sha256"] != intake_freeze:
            raise ValueError("The registered physical source is not the one used in the completed run")
        if read(run / "status.json")["stage"] != "complete":
            raise ValueError("Expected the original completed three-image run")
        dependencies.update((run / "freeze.json", run / "manifest.json", run / "processor.json", run / "requests.jsonl",
                             run / "status.json", intake / "freeze.json", intake / "manifest.json"))
        manifest = read(run / "manifest.json")["items"]
        sources = {item["id"]: item for item in read(intake / "manifest.json")["items"]}
        stock_proof = {row["id"]: row["arms"] for row in read(run / "processor.json")["rows"]}
        observed = live_inputs(run)
        groups = defaultdict(list)
        for row in manifest:
            groups[row["parent"], row["selected_original_id"], row["image_order"]].append(row)
        variants = {}
        for (parent, digit, order), pair in groups.items():
            if len(pair) != 2 or any(row["arms"] != pair[0]["arms"] for row in pair):
                raise ValueError("Two original questions cannot share a diagnostic with different images")
            registered = pair[0]["arms"][PHYSICAL[0]]["views"]
            views = [view["role"] for view in registered[1:]]
            field_ids = list(dict.fromkeys(row["original_id"] for row in manifest if row["parent"] == parent))
            if views != (["local_0", "local_1"] if order == "as_registered" else ["local_1", "local_0"]):
                raise ValueError("Frozen role names disagree with the stated original field order")
            by_role = {f"local_{i}": uid for i, uid in enumerate(field_ids)}
            local_order = [by_role[role] for role in views]
            page = registered[0]["wh"]
            positions = {uid: location(sources[uid], page, renderer) for uid in local_order}
            cue = texts(positions, local_order)
            if re.search(r"\d", cue["true"]):
                raise ValueError("Numeric answer text cannot enter coordinate cues")
            variants[parent, digit, order] = cue
            for row in pair:
                dependencies.update(Path(view["path"]) for name in PHYSICAL for view in row["arms"][name]["views"])
                for stimulus in PHYSICAL:
                    proof = pack_case(row, stimulus, stock_proof[row["id"]][stimulus],
                                      observed[row["id"], stimulus], cue, cfg)
                    rows.append({"dataset": dataset, "id": row["id"], "parent": parent, "field_role": row["role"],
                                 "order": order, "visual_condition": stimulus, "original_question": row["question"], **proof})
        for (parent, digit, order), cue in variants.items():
            if order == "as_registered":
                reverse = variants[parent, digit, "reversed"]
                if (cue["true"], cue["reversed"], cue["neutral"]) != (reverse["reversed"], reverse["true"], reverse["neutral"]):
                    raise ValueError("Swapping local views did not exactly counterbalance cue text")
        design_cases[dataset] = {"source_run_freeze_sha256": run_freeze, "source_intake_freeze_sha256": intake_freeze,
                                 "parents": len({key[0] for key in groups}), "original_cells": len(manifest),
                                 "families": [{"parent": parent, "selected_field_id": digit, "order": order, "cue": cue}
                                              for (parent, digit, order), cue in variants.items()]}
    if len(rows) != 192 or torch.cuda.is_initialized():
        raise ValueError("Expected all observed cases and a strictly CPU-only preflight")
    output.mkdir(exist_ok=False)
    script = Path(copy2(__file__, output / Path(__file__).name))
    save(output / "design.json", {**DESIGN, "conditions": CUES, "fixed_input_inventory": design_cases,
                                  "first_gpu_design": "Use digit_real for 64 original question/order/selected-slot cells across "
                                                      "eight existing pages. Three cue conditions would total 192 QA.", "training": False})
    save(output / "processor.json", {"matched_original_visual_inputs": len(rows), "equivalent_cue_packs": len(rows) * len(CUES),
                                     "all_visual_tensors_bitwise_equal": True, "gpu_requests": 0, "weights_loaded": False,
                                     "model_answers_used_to_generate_cues": False, "rows": rows})
    dependencies.update((script, output / "design.json", output / "processor.json"))
    save(output / "freeze.json", {"files": [pin(path) for path in sorted(dependencies)]})
    print("Frozen balanced position cues", verify_freeze(output), len(rows), "four-way original plus cue CPU packet checks", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    audit(args.out.resolve())
