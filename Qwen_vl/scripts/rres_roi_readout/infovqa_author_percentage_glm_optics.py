"""Check an 86-token GLM native rendering of the independent InfoVQA author panels."""

from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_author_percentage_joint_score as joint
from scripts.rres_roi_readout import tatdqa_author_target_dose_glm_run as glm_author
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = joint.OUT.parent
OUT = ROOT / "cpu_infovqa_author_percentage_glm_optics86_20261203"
NATIVE = glm_author.native
LOW, REAL, SHAM = joint.ARMS
SOURCES = {
    "first_four": (
        ROOT / "cpu_infovqa_unasked_percentage_distractor_intake86_20261203",
        ROOT / "cpu_infovqa_unasked_percentage_distractor_optics86_20261203",
    ),
    "followup_nine": (
        ROOT / "cpu_infovqa_unasked_percentage_followup24_intake86_20261203",
        ROOT / "cpu_infovqa_unasked_percentage_followup24_optics86_20261203",
    ),
}


def target_doses(images, optical, reader):
    base = np.asarray(images[LOW], dtype=np.int16)
    delta = np.asarray(images[REAL], dtype=np.int16) - base
    x, y, x1, y1 = optical["guard_xyxy"]
    support = np.zeros(base.shape[:2], dtype=bool)
    support[y:y1, x:x1] = True
    if np.any(delta[~support]) or not np.any(delta):
        raise ValueError("Native target residual escaped the registered digit support")
    tight = glm_author.numeric_region(optical)
    views, receipts = {}, {}
    norm = np.linalg.norm(delta)
    for level in joint.LEVELS:
        residual = np.rint(delta * (level / 8)).astype(np.int16)
        image = Image.fromarray((base + residual).astype(np.uint8))
        recognized = NATIVE.ocr.witness.transcribe(*reader, image.crop(tight))
        if (
            level in (0, 8)
            and recognized != optical["digit_ocr"][LOW if level == 0 else REAL]
        ):
            raise ValueError(
                "Native target endpoint OCR differed from the unchanged optical witness"
            )
        receipts[str(level)] = {
            "ocr": recognized,
            "trusted": NATIVE.ocr.trusted(optical["value"], recognized),
            "rms_relative_to_full": float(np.linalg.norm(residual) / norm),
        }
        views[level] = image
    return views, receipts


def test_native_packets(parent, prompt, context, doses, rivals, runtime):
    results = []
    for order in joint.ORDERS:
        target_slot = 1 if order == "as_registered" else 2
        for level in joint.LEVELS:
            packets = {}
            for arm in joint.ARMS:
                pair = [doses[level], rivals[arm]]
                if target_slot == 2:
                    pair.reverse()
                item = {
                    "prompt": prompt,
                    "actual_visual_k": 86,
                    "arms": {arm: [context, *pair]},
                }
                _, packets[arm] = NATIVE.pack(item, arm, runtime)
            if (
                any(
                    packets[arm][key] != packets[LOW][key]
                    for arm in (REAL, SHAM)
                    for key in NATIVE.LAYOUT
                )
                or len({p["view_bf16_sha256"][0] for p in packets.values()}) != 1
                or len({p["view_bf16_sha256"][target_slot] for p in packets.values()})
                != 1
                or len(
                    {p["view_bf16_sha256"][3 - target_slot] for p in packets.values()}
                )
                != 3
            ):
                raise ValueError(
                    f"The native GLM processor confounded the rival edit at {parent}"
                )
            results.append(
                {"image_order": order, "dose_eighths": level, "arms": packets}
            )
    return results


def check():
    parents, digests = joint.load_inputs()
    if parents != read(joint.OUT / "protocol.json")["registered_parents"]:
        raise ValueError("Unexpected parent registration")
    OUT.mkdir(exist_ok=False)
    renderer = NATIVE.digit.native.frozen_renderer()
    model, reader_pins = NATIVE.ocr.model_files()
    reader = NATIVE.ocr.recognizer(model)
    runtime = NATIVE.stock.make_processor(NATIVE.stock.MODEL)
    runtime[2].set_num_threads(2)
    raws, inputs, summary = set(), [], []
    for name, module, _, _ in joint.PANELS:
        intake, optical = SOURCES[name]
        for source in (intake, optical):
            verify_freeze(source)
        original = {row["parent"]: row for row in read(intake / "roster.json")["items"]}
        cases = {row["parent"]: row for row in read(optical / "report.json")["cases"]}
        prompts = defaultdict(set)
        for item in read(module.RUN / "manifest.json")["items"]:
            prompts[item["parent"]].add(item["prompt"])
        inputs.extend(
            (
                module.RUN / "freeze.json",
                intake / "freeze.json",
                optical / "freeze.json",
            )
        )
        for parent in sorted(prompts):
            row, case = original[parent], cases[parent]
            raw_path = Path(case["source_archive"])
            raws.add(raw_path)
            if (
                sha(raw_path) != case["source_identity"]["image_sha256"]
                or not case["both_gates_passed"]
            ):
                raise ValueError(
                    "The admitted native source raster changed or lost original optical qualification"
                )
            with Image.open(raw_path) as opened:
                raw = opened.convert("RGB")
            dims = NATIVE.physical.canvas_size(row["context70"]["canvas_wh"], 70)
            fit = renderer.fitted_size(*raw.size, dims)
            context, offset = renderer.canvas(raw, dims, fit)
            transform = {"context_fitted_wh": fit, "context_origin_xy": offset}
            target, target_trace = NATIVE.raster(
                raw,
                context,
                transform,
                row["target"],
                row["competitor"],
                renderer,
                reader,
            )
            rivals, rival_trace = NATIVE.raster(
                raw,
                context,
                transform,
                row["competitor"],
                row["target"],
                renderer,
                reader,
            )
            result = {
                "parent": parent,
                "cohort": name,
                "original_source_sha256": sha(raw_path),
                "target": target_trace,
                "rival": rival_trace,
                "passes_both_optical_gates": target_trace["eligible"]
                and rival_trace["eligible"],
            }
            summary.append(result)
            if not result["passes_both_optical_gates"]:
                continue
            doses, witnesses = target_doses(target, target_trace, reader)
            result["target_dose"] = witnesses
            result["target_25_percent_trusted"] = witnesses["2"]["trusted"]
            folder = OUT / case["uid"]
            folder.mkdir()
            ctx = NATIVE.digit.native.view_spec(
                context, "whole_context", folder / "context.png", NATIVE.PATCH
            )
            target_views = {
                level: NATIVE.digit.native.view_spec(
                    im, "target", folder / f"target_{level}.png", NATIVE.PATCH
                )
                for level, im in doses.items()
            }
            rival_views = {
                arm: NATIVE.digit.native.view_spec(
                    im, "rival", folder / f"rival_{arm}.png", NATIVE.PATCH
                )
                for arm, im in rivals.items()
            }
            (prompt,) = prompts[parent]
            result["cpu_native_packet_proofs"] = test_native_packets(
                parent, prompt, ctx, target_views, rival_views, runtime
            )
    if runtime[2].cuda.is_initialized() or len(summary) != len(parents):
        raise ValueError("Only complete CPU optics are in scope")
    report = OUT / "report.json"
    save(
        report,
        {
            "scope": "Unasked in this project before frozen native Qwen runs. GLM geometry uses identical original boxes with its native 14-pixel patch size, not equal image tensors across models.",
            "registered_input_freezes": digests,
            "training": False,
            "gpu_requests": 0,
            "model_outcome_reads": 0,
            "counts": Counter(
                (row["cohort"] + "_qualified")
                if row["passes_both_optical_gates"]
                else (row["cohort"] + "_unqualified")
                for row in summary
            ),
            "cpu_packets": sum(
                len(row.get("cpu_native_packet_proofs", [])) * 3 for row in summary
            ),
            "parents": summary,
        },
    )
    files = {
        report,
        Path(copy2(__file__, OUT / Path(__file__).name)),
        joint.OUT / "freeze.json",
        *inputs,
        *reader_pins,
        *raws,
        *OUT.glob("*/*.png"),
    }
    save(OUT / "freeze.json", {"files": [pin(path) for path in sorted(files)]})
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    check()
