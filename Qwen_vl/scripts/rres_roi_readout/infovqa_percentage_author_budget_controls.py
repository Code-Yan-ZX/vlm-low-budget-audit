"""Freeze matched-budget Qwen3 controls for the four independent author questions."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from math import ceil, floor, log
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import connected_whole_quality_run as whole
from scripts.rres_roi_readout import infovqa_unasked_percentage_author_dose_qwen3_run as author
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


BASE = author.RUN.parent
ROOT = BASE / "infovqa_percentage_author_budget_controls_20261203"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "independent_author_question_qwen3_budget_controls"
AUTHOR_PIN = "a3ca75b15cee992b6b0ccce26d86f312342e2a7529d3ca6c0750598e33502031"
BUDGET = 86
SLOTS = {"whole": (), "target_only": (8, 8)}
ARM = "answer"
WORKER = author.WORKER


def budget_choice(image):
    candidates = []
    for requested in range(1, 2 * BUDGET + 1):
        width, height = whole.native_wh(image, requested)
        cells = width * height // 32**2
        if cells <= BUDGET:
            aspect_error = abs(log(width * image.height / (height * image.width)))
            candidates.append((-cells, aspect_error, requested))
    _, _, requested = min(candidates)
    return requested


def project_box(box, source_wh, canvas_wh):
    x, y, width, height = box
    sx, sy = (output / source for source, output in zip(source_wh, canvas_wh, strict=True))
    return floor(x * sx), floor(y * sy), ceil((x + width) * sx), ceil((y + height) * sy)


def marks(canvas, raw, fields):
    """Mark equal-sized window outlines without overwriting either numeral."""
    boxes = {
        role: project_box(fields[role]["author_ocr"]["bbox"], raw.size, canvas.size)
        for role in ("target", "competitor")
    }
    width = max(x1 - x0 for x0, _, x1, _ in boxes.values()) + 8
    height = max(y1 - y0 for _, y0, _, y1 in boxes.values()) + 8
    base = np.asarray(canvas)
    variants = {}
    for role, (x0, y0, x1, y1) in boxes.items():
        left = min(max(0, (x0 + x1 - width) // 2), canvas.width - width)
        top = min(max(0, (y0 + y1 - height) // 2), canvas.height - height)
        bounds = (left, top, left + width - 1, top + height - 1)
        mask = Image.new("L", canvas.size)
        ImageDraw.Draw(mask).rectangle(bounds, outline=255, width=2)
        support = np.asarray(mask) != 0
        if any(support[v0:v1, u0:u1].any() for u0, v0, u1, v1 in boxes.values()):
            raise ValueError(f"The equal-size {role} marker covers protected numeral pixels")
        result = canvas.copy()
        ImageDraw.Draw(result).rectangle(bounds, outline=(255, 0, 255), width=2)
        changed = np.any(np.asarray(result) != base, axis=2)
        if not changed.any() or (changed & ~support).any():
            raise ValueError("Marker has no visible support or changes pixels outside its border")
        variants[role] = (result, {
            "border_xyxy_inclusive": bounds,
            "border_color_rgb": [255, 0, 255],
            "border_width_px": 2,
            "border_support_pixels": int(support.sum()),
            "changed_pixels": int(changed.sum()),
            "protected_numeral_boxes_xyxy": boxes,
        })
    if len({item[1]["border_support_pixels"] for item in variants.values()}) != 1:
        raise ValueError("Target and rival markers must have identical support size")
    return variants


def load_source():
    digest, stage, items, proof, _ = author.panel(author.RUN)
    if digest != AUTHOR_PIN or stage["expected_counts"] != {"qa": 72, "gate": 4}:
        raise ValueError("Use the exact frozen, pre-outcome four-question author run")
    selected, _ = author.admission(
        author.RUN, BASE / "cpu_infovqa_unasked_percentage_distractor_blind86_20261203/review.json"
    )
    cases = {case["parent"]: case for case, _ in selected}
    if set(cases) != {row["parent"] for row in items}:
        raise ValueError("Whole controls must preserve the complete admitted cohort")
    return cases, items, proof


def freeze_whole(run, cases, references, cfg):
    items, rows = [], []
    for reference in references:
        if reference["image_order"] != "as_registered" or reference["dose_eighths"] != 0:
            continue
        case = cases[reference["parent"]]
        question, prompt = reference["question"], reference["prompt"]
        raw_spec = author.view(Path(case["source_archive"]))
        raw = read_rgb(raw_spec)
        near_request = budget_choice(raw)
        triggered = whole.locator.question_hints(question)["text_readout"]
        selected_request = whole.FINE_REQUEST if triggered else whole.NATIVE_REQUEST
        stock = {
            request: whole.stock_whole(raw, prompt, request, cfg)
            for request in {near_request, whole.NATIVE_REQUEST, selected_request}
        }
        low = reference["arms"][author.LOW]["views"][0]
        _, low_proof = WORKER.stock_pack_images([read_rgb(low)], prompt, *cfg, local_visual_k=())
        near, near_proof = stock[near_request]
        if near_proof["actual_visual_k"] > BUDGET or low_proof["actual_visual_k"] != 70:
            raise ValueError("Single-view baseline exceeds its registered native budget")
        variants = {
            "whole_context70": (None, low_proof, 70, None),
            "stock_whole_atmost86": (*stock[near_request], near_request, None),
            "rres_native": (*stock[whole.NATIVE_REQUEST], whole.NATIVE_REQUEST, None),
            "question_uniform118": (*stock[selected_request], selected_request, None),
        }
        for role, (raster, marker) in marks(near, raw, case["fields"]).items():
            _, proof = WORKER.stock_pack_images([raster], prompt, *cfg, local_visual_k=())
            if any(proof[key] != near_proof[key] for key in (
                "image_grid_thw", "input_ids_sha256", "cpu_mrope_position_ids_sha256"
            )):
                raise ValueError("A marker changed the single-view stock grid or language input")
            variants[f"stock_whole_marked_{role}"] = (raster, proof, near_request, marker)

        # Aliased policies dispatch one request if the complete stock receipt is byte-identical.
        seen = {}
        for policy, (raster, proof, requested, marker) in variants.items():
            provenance = {"policy": policy, "requested_visual_k": requested, "marker": marker}
            key = (proof["packed_pixels_sha256"], proof["input_ids_sha256"])
            if key in seen:
                item, previous = seen[key]
                if previous != proof:
                    raise ValueError("Aliased policies differ on the full stock receipt")
                item["policies"].append(provenance)
                continue
            uid = f"{case['uid']}/one-view/{policy}"
            view = low if raster is None else whole.image_io.view_spec(
                raster, "whole_context", run / "images" / f"{case['uid']}-{policy}.png", patch=16
            )
            item = {
                **{name: reference[name] for name in (
                    "parent", "question", "prompt", "expected", "competitor", "original_question_id"
                )},
                "id": uid,
                "policies": [provenance],
                "question_route_triggers": triggered,
                "raw_source": raw_spec,
                "actual_visual_k": proof["actual_visual_k"],
                "arms": {ARM: {"views": [view]}},
            }
            seen[key] = (item, proof)
            items.append(item)
            rows.append({"id": uid, "arms": {ARM: proof}})
    return items, rows


def freeze_target_only(run, references, source_proof, cfg):
    source_by_id = {row["id"]: row["arms"][author.LOW] for row in source_proof["rows"]}
    neutral = whole.image_io.view_spec(
        Image.new("RGB", (128, 64), (128, 128, 128)),
        "neutral_rival_canvas", run / "images" / "neutral_rival.png", patch=16
    )
    items, rows = [], []
    for reference in references:
        uid = reference["id"]
        prompt = reference["prompt"]
        original = reference["arms"][author.LOW]["views"]
        rival_slot = 2 if reference["image_order"] == "as_registered" else 1
        controls = original.copy()
        controls[rival_slot] = neutral
        reference_packet, original_proof = WORKER.stock_pack_images(
            [read_rgb(v) for v in original], prompt, *cfg, local_visual_k=SLOTS["target_only"]
        )
        packed, proof = WORKER.stock_pack_images(
            [read_rgb(v) for v in controls], prompt, *cfg, local_visual_k=SLOTS["target_only"]
        )
        original_rope, original_parts = author.BASE.visual_positions(reference_packet, original_proof, cfg)
        rope, parts = author.BASE.visual_positions(packed, proof, cfg)
        if (original_proof != source_by_id[uid] or rope != original_rope
                or proof["input_ids_sha256"] != original_proof["input_ids_sha256"]
                or proof["actual_visual_k"] != BUDGET
                or [index for index, pair in enumerate(zip(parts, original_parts, strict=True))
                    if pair[0] != pair[1]] != [rival_slot]):
            raise ValueError("Neutral ablation must preserve all positions and change only rival-slot BF16")
        item = {
            **{key: value for key, value in reference.items() if key not in ("arms", "id")},
            "id": f"{uid}/neutral-rival",
            "reference_id": uid,
            "rival_slot_zero_based": rival_slot,
            "unchanged_context_and_target_bf16": True,
            "actual_visual_k": proof["actual_visual_k"],
            "arms": {ARM: {"views": controls}},
        }
        items.append(item)
        rows.append({"id": item["id"], "arms": {ARM: proof}})
    return items, rows


def fixtures(items):
    return [[items[0]["id"], ARM], [items[-1]["id"], ARM]]


def command(run, mode):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{mode}"]


def freeze(run, mode):
    cases, references, source_proof = load_source()
    *cfg, versions = WORKER.initialize(source_proof)
    cfg[-1].set_num_threads(4)
    (run / "images").mkdir(parents=True, exist_ok=False)
    if mode == "whole":
        items, rows = freeze_whole(run, cases, references, cfg)
    else:
        items, rows = freeze_target_only(run, references, source_proof, cfg)
    if cfg[-1].cuda.is_initialized():
        raise RuntimeError("This freeze must complete on CPU")
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {
        "study_kind": STUDY,
        "mode": mode,
        "source_run_frozen_sha256": AUTHOR_PIN,
        "training": False,
        "eligible_model_outcomes_consulted": 0,
        "budget_reference": BUDGET,
        "scope": (
            "Stock single-image comparison with the identical original author prompt. "
            "The historical nominal-96 and question +18% policies use Qwen3 native geometry."
            if mode == "whole" else
            "Exact 86-token known-target-crop control. Gray replaces only the original "
            "rival canvas and still consumes eight visual tokens. All three target doses and both orders."
        ),
        "items": items,
    })
    save(pp, {
        "rows": rows,
        "runtime": versions,
        "cpu_packs": len(rows),
        "gpu_requests": 0,
        "model_weights_loaded": False,
        "qwen3_deepstack_visual_indexes": source_proof["qwen3_deepstack_visual_indexes"],
    })
    save(sp, {
        "study_kind": STUDY,
        "training": False,
        "mode": mode,
        "arms": [ARM],
        "image_slots": 1 + len(SLOTS[mode]),
        "local_visual_k": SLOTS[mode],
        "expected_counts": {"qa": len(items), "gate": 4},
        "gate_fixtures": fixtures(items),
        "max_new_tokens": author.CAP,
        "post_load_seconds": author.SECONDS,
        "manifest_sha256": sha(mp),
        "processor_report_sha256": sha(pp),
        "preparation_freeze_sha256": AUTHOR_PIN,
    })
    snapshot = run / "snapshot"
    copytree(author.RUN / "snapshot", snapshot)
    destination = snapshot / "Qwen_vl/scripts/rres_roi_readout"
    for module in (__file__, whole.__file__):
        copy2(module, destination)
    dependencies = {
        mp, pp, sp, author.RUN / "freeze.json", author.RUN / "manifest.json",
        author.RUN / "processor.json",
        *(path for path in snapshot.rglob("*") if path.is_file()),
        *(Path(view["path"]) for item in items for view in item["arms"][ARM]["views"]),
        *(Path(item["raw_source"]["path"]) for item in items if "raw_source" in item),
    }
    old = (
        item for item in read(author.RUN / "freeze.json")["files"]
        if Path(item["path"]).is_relative_to(WORKER.qwen3.MODEL) or "/site-packages/" in item["path"]
    )
    pins = {entry["path"]: entry for entry in old}
    pins.update((str(path), pin(path)) for path in dependencies)
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    work = snapshot / "Qwen_vl"
    subprocess.run(command(run, "cpu-entrance"), cwd=work,
                   env=dict(environment(work), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"{mode}: {verify_freeze(run)}", flush=True)


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, expected, stage = map(read, (mp, pp, sp))
    mode, items = manifest["mode"], manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY
            or stage["mode"] != mode or stage["training"]
            or stage["image_slots"] != 1 + len(SLOTS[mode])
            or tuple(stage["local_visual_k"]) != SLOTS[mode]
            or stage["expected_counts"] != {"qa": len(items), "gate": 4}
            or stage["arms"] != [ARM] or stage["gate_fixtures"] != fixtures(items)
            or sha(mp) != stage["manifest_sha256"] or sha(pp) != stage["processor_report_sha256"]
            or [item["id"] for item in items] != [row["id"] for row in expected["rows"]]
            or len({item["parent"] for item in items}) != 4 or expected["gpu_requests"]
            or expected["cpu_packs"] != len(items) or expected["model_weights_loaded"]):
        raise ValueError("Frozen budget controls changed")
    return digest, stage, items, expected, ()


def report(run):
    with patch.object(WORKER.qwen3, "CAP", author.CAP):
        items, outputs, _, _, receipt = author.BASE.auditor.audit(
            run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM
        )
    rows = []
    by_policy = {}
    for item in items:
        reply = outputs[item["id"]][ARM]
        target, rival = (author.percent(item[key]) for key in ("expected", "competitor"))
        results = {
            "literal_percent": author.classify(reply, target, rival, False),
            "bare_percentage_sensitivity": author.classify(reply, target, rival, True),
        }
        roles = [rule["policy"] for rule in item["policies"]] if "policies" in item else [
            f"neutral_rival_dose-{item['dose_eighths']}"
        ]
        for policy in roles:
            by_policy.setdefault(policy, Counter())[results["literal_percent"]] += 1
        rows.append({
            **{key: value for key, value in item.items() if key != "arms"},
            "answer": reply["answer"],
            "classification": results,
        })
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"audit": receipt, "literal_percent_counts_by_policy": by_policy, "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(SLOTS), default="whole")
    parser.add_argument("--run-dir", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        actions.add_argument(f"--{action}", action="store_true")
    options = parser.parse_args()
    run = (options.run_dir or ROOT / options.mode).resolve()
    if options.freeze_only:
        freeze(run, options.mode)
    elif options.cpu_entrance:
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif options.worker:
        with (patch.object(WORKER.qwen3, "CAP", author.CAP),
              patch.object(WORKER.qwen3, "generate", partial(
                  WORKER.qwen3.generate, allow_truncated=True
              ))):
            WORKER.execute(run, panel_loader=panel)
    elif options.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 independent original-question budget controls", author.SECONDS)


if __name__ == "__main__":
    main()
