"""Verify two new 98-token connected-field pages through the stock Qwen3 CPU processor."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_fresh_connected_fields as fresh
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as connectivity
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as probe
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = fresh.ROOT / "cpu_tatdqa_fresh_native_connected_qwen3_preflight_20261203"
RASTER_SHA = "273a5ea43a2ebdca91b751febcb833717363fdfa402170fae3973bd8511fd519"


def stock(variants, fields, prompt, config):
    *_, torch = config
    pixels, receipts = {}, {}
    for arm, views in variants.items():
        loaded = [read_rgb(view) for view in views]
        input_pack, receipt = worker.stock_pack_images(loaded, prompt, *config, local_visual_k=connectivity.LOCAL_K)
        receipts[arm], pixels[arm] = receipt, input_pack.pixel_values.bfloat16()
    low = receipts[prior.LOW]
    if (low["actual_visual_k"] != 98 or low["image_grid_thw"][0] != [1, 20, 14]
            or any(witness[k] != low[k] for witness in receipts.values() for k in prior.LAYOUT)):
        raise ValueError("Label arms do not share the frozen stock 70+14+14 processor layout")
    allowed, digits = connectivity.patch_rows(loaded[0], loaded[1:], fields)
    untouched = sorted(set(range(len(pixels[prior.LOW]))) - allowed)
    for arm in (prior.REAL, prior.SHAM):
        if (not torch.equal(pixels[arm][untouched], pixels[prior.LOW][untouched])
                or torch.equal(pixels[arm][sorted(allowed)], pixels[prior.LOW][sorted(allowed)])):
            raise ValueError("A visual arm did not act on just the registered label patches")
    return receipts, {"mutable_label_patch_rows": sorted(allowed), "literal_answer_patch_rows": sorted(digits),
                      "both_exact_native_answer_patch_bf16": worker.tensor_sha(pixels[prior.LOW][sorted(digits)], torch)}


def freeze(raster, out):
    if out.exists() or verify_freeze(raster) != RASTER_SHA:
        raise ValueError("Expected the independently frozen two-page fresh roster and a new output")
    joint_sha, _, _, standard, _ = joint.panel(joint.RUN)
    if joint_sha != prior.JOINT_SHA:
        raise ValueError("Stock configuration differs from the earlier Qwen3 CPU pipeline")
    cases = read(raster / "views.json")["items"]
    if len(cases) != 2 or sum(v["strict_two_numbers_only"] for v in cases) != 1:
        raise ValueError("Expected one strict alphabetic and one date-cue sensitivity page")
    p, c, cls, torch, versions = worker.initialize(standard)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    manifest, processor = {}, {}
    for case in cases:
        parent, variant = case["parent"], case["variant"]
        for order, indices in joint.original.ORDERS.items():
            fields = [case["fields"][i] for i in indices]
            variants = {arm: [case["context"], *(field["arms"][arm] for field in fields)] for arm in prior.ARMS}
            common = {"parent": parent, "variant": variant, "image_order": order,
                      "strict_two_numbers_only": case["strict_two_numbers_only"],
                      "armed_field_order": [field["original_id"] for field in fields]}
            audits = []
            for index, field in enumerate(case["fields"]):
                uid = f"{field['original_id']}/fresh-connected/{order}"
                prompt = f"{prior.FIXTURE_PROMPT}\n{field['question']}\nAnswer the question using a single word or phrase."
                witness, physical = stock(variants, fields, prompt, cfg)
                audits.append(witness)
                arms = {arm: {"views": variants[arm], "grid_thw": row["image_grid_thw"], "actual_visual_k": 98}
                        for arm, row in witness.items()}
                rival = case["fields"][1-index]
                item = {**common, "id": uid, "prompt": prompt, "arms": arms, "original_id": field["original_id"],
                        "question": field["question"], "printed_number": field["printed_number"],
                        "other_printed": rival["printed_number"], "answers": field["answers"]}
                if (prior.qa_score.classify(item, item["printed_number"]) != "correct"
                        or prior.qa_score.classify(item, item["other_printed"]) != "other_field"):
                    raise ValueError("Fresh authored answer aliases overlap or fail literal scoring")
                manifest.setdefault("qa", []).append(item)
                processor.setdefault("qa", []).append({"id": uid, "arms": witness, **physical})
            uid = f"{parent}/fresh-connected-transcribe/{order}"
            witness, physical = stock(variants, fields, probe.PROMPT, cfg)
            if any(witness[arm][key] != prev[arm][key] for prev in audits for arm in prior.ARMS for key in probe.EXACT_VISUAL):
                raise ValueError("The independent ordinal probe does not present the same visual array")
            manifest.setdefault("transcribe", []).append({**common, "id": uid, "prompt": probe.PROMPT, "arms": arms,
                                                          "ordered_printed_values": [f["printed_number"] for f in fields]})
            processor.setdefault("transcribe", []).append({"id": uid, "arms": witness, **physical})
    if len(manifest["qa"]) != 8 or len(manifest["transcribe"]) != 4 or torch.cuda.is_initialized():
        raise ValueError("Incomplete fresh stock QA/ordinal panel or CUDA started unexpectedly")
    out.mkdir(exist_ok=False)
    mp, pp = out / "manifest.json", out / "processor.json"
    save(mp, {"studies": manifest, "actual_visual_k": 98, "raster_freeze_sha256": RASTER_SHA,
              "development_or_fresh": "fresh", "vlm_requests": 0, "training": False})
    save(pp, {"studies": processor, "cpu_packs": {name: len(rows) * len(prior.ARMS) for name, rows in processor.items()},
              "runtime": versions, "qwen3_deepstack_visual_indexes": c.vision_config.deepstack_visual_indexes,
              "gpu_requests": 0, "model_weights_loaded": False})
    dependencies = [mp, pp, Path(copy2(__file__, out / Path(__file__).name)), raster / "freeze.json", joint.RUN / "freeze.json"]
    pinned = {row["path"]: row for row in read(raster / "freeze.json")["files"]}
    pinned.update({str(path): pin(path) for path in dependencies})
    save(out / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    print("Fresh connected 98K fixed 24 QA + 12 ordinal CPU packing checks", verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--raster", type=Path, default=fresh.OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    freeze(args.raster.resolve(strict=True), args.out.resolve())
