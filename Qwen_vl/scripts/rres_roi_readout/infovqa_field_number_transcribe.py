"""Freeze targeted numeral transcription on the same three-image Qwen3 holdout packets."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2
import subprocess
from types import SimpleNamespace
import unicodedata

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import SOURCE as SOURCE_ROOT, local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap_run as swap
from scripts.rres_roi_readout import infovqa_field_two_roi_run as natural
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


MODULE = "scripts.rres_roi_readout.infovqa_field_number_transcribe"
STUDY = "infovqa_qwen3_position_only_number_transcription"
NATURAL = natural.ROOT / "infovqa_field_natural_holdout_two_roi_qwen3_20261203"
SWAP = natural.ROOT / "infovqa_field_natural_holdout_label_swap_qwen3_20261203"
REGISTRIES = {"natural": (natural.LOW, natural.VALUE), "swap": swap.ARMS}
SECONDS = 420
POSITION_WORDS = (
    "zero", "five", "ten", "fifteen", "twenty", "twenty-five", "thirty", "thirty-five",
    "forty", "forty-five", "fifty", "fifty-five", "sixty", "sixty-five", "seventy",
    "seventy-five", "eighty", "eighty-five", "ninety", "ninety-five", "one hundred",
)
VISUAL_FIELDS = (
    "image_grid_thw", "actual_visual_k", "image_slots", "image_wh", "pixel_values_shape",
    "packed_pixels_sha256", "roi_bf16_sha256", "context_bf16_sha256", "rgb_sha256",
    "visual_token_positions_sha256",
)


def location_prompt(layout, slot):
    left, top, right, bottom = layout["projected_boxes"]["value"]
    width, height = layout["canvas_wh"]
    x, y = round(10 * (left + right) / width), round(10 * (top + bottom) / height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height
            and layout["guard_xyxy"]["value"][0] <= x * width / 20 < layout["guard_xyxy"]["value"][2]
            and layout["guard_xyxy"]["value"][1] <= y * height / 20 < layout["guard_xyxy"]["value"][3]
            and all(not any(char.isdecimal() for char in word["text"])
                    for word in layout["other_ocr_in_guards"]["value"])):
        raise ValueError(f"Position cue is ambiguous near the registered number in {layout['original_id']}")
    image = {2: "second", 3: "third"}[slot]
    return (
        f"Look only at the {image} image in this message. Copy the printed number nearest the point "
        f"about {POSITION_WORDS[x]} percent across from the left edge and {POSITION_WORDS[y]} percent "
        "down from the top edge. Preserve punctuation and symbols attached to the numeral as printed, "
        "but omit any separate unit words. Respond with just the printed number, or UNREADABLE."
    ), [5 * x, 5 * y]


def visual_mrope(batch, processor, config, model_class, torch):
    slots = batch.input_ids[0] == processor.image_token_id
    positions, _ = model_class.get_rope_index(
        SimpleNamespace(config=config), batch.input_ids, batch.image_grid_thw,
        attention_mask=batch.attention_mask,
    )
    return tensor_sha(positions[..., slots], torch)


def build_items(source, source_proof, natural_items, arms, cfg):
    proofs = {row["id"]: row["arms"] for row in source_proof["rows"]}
    parents = defaultdict(list)
    for item in source:
        parents[item["parent"]].append(item)
    layouts = {item["parent"]: item["layout"] for item in natural_items}
    items, rows = [], []
    for parent, questions in parents.items():
        if len(questions) != 2 or questions[0]["arms"] != questions[1]["arms"]:
            raise ValueError(f"Two original questions do not share a frozen visual input at {parent}")
        anchor = questions[0]
        by_id = {item["id"]: item for item in questions}
        layout = layouts[parent]
        if len(layout) != 2 or {view["original_id"] for view in layout} != set(by_id):
            raise ValueError(f"Physical second and third image order is not registered at {parent}")
        images, original_visual_mrope = {}, {}
        for arm in arms:
            images[arm] = [read_rgb(view) for view in anchor["arms"][arm]["views"]]
            packet, original = worker.stock_pack_images(
                images[arm], anchor["prompt"], *cfg, local_visual_k=natural.LOCAL_VISUAL_K,
            )
            if original != proofs[anchor["id"]][arm]:
                raise ValueError(f"Original prompt failed full CPU replay at {parent}/{arm}")
            if any(original[key] != proofs[questions[1]["id"]][arm][key] for key in VISUAL_FIELDS):
                raise ValueError(f"Original questions have different registered visual inputs at {parent}/{arm}")
            original_visual_mrope[arm] = visual_mrope(packet, *cfg)
        for slot, region in enumerate(layout, 2):
            uid = region["original_id"]
            printed = by_id[uid]["printed_number"]
            if factorial.numeric(printed, "percent") is None:
                raise ValueError(f"Unrecognized registered printed numeric format at {uid}: {printed!r}")
            prompt, point = location_prompt(region, slot)
            item = {
                "id": f"{anchor['id']}/image{slot}", "parent": parent, "reference_qa_id": uid,
                "pack_reference_id": anchor["id"], "image_ordinal": slot, "cue_xy_percent": point,
                "projected_value_box": region["projected_boxes"]["value"], "printed_number": printed,
                "prompt": prompt, "arms": {arm: anchor["arms"][arm] for arm in arms},
            }
            receipts = {}
            for arm in arms:
                packet, new = worker.stock_pack_images(
                    images[arm], prompt, *cfg, local_visual_k=natural.LOCAL_VISUAL_K,
                )
                prior = proofs[anchor["id"]][arm]
                if (any(new[key] != prior[key] for key in VISUAL_FIELDS)
                        or visual_mrope(packet, *cfg) != original_visual_mrope[arm]
                        or new["prompt_sha256"] == prior["prompt_sha256"]):
                    raise ValueError(f"New position prompt changed visual inputs at {item['id']}/{arm}")
                receipts[arm] = new
            items.append(item)
            rows.append({"id": item["id"], "arms": receipts,
                         "matched_source_visual_mrope_sha256": original_visual_mrope})
    return items, rows


def gate_fixtures(items, arms):
    return [[items[0]["id"], arms[0]], [items[-1]["id"], arms[-1]]]


def panel(run):
    digest = verify_freeze(run)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (manifest_path, proof_path, stage_path))
    items, arms = manifest["items"], REGISTRIES[manifest["registry"]]
    fixtures = gate_fixtures(items, arms)
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or proof["gpu_requests"] or proof["model_weights_loaded"]
            or tuple(stage["arms"]) != arms or tuple(manifest["arms"]) != arms
            or stage["image_slots"] != natural.IMAGE_SLOTS or stage["local_visual_k"] != list(natural.LOCAL_VISUAL_K)
            or len({item["id"] for item in items}) != len(items)
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]
            or stage["manifest_sha256"] != sha(manifest_path) or proof["manifest_sha256"] != sha(manifest_path)
            or stage["processor_report_sha256"] != sha(proof_path) or stage["gate_fixtures"] != fixtures
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["expected_counts"] != {"qa": len(items) * len(arms), "gate": 2 * len(fixtures)}
            or proof["cpu_packs"] != stage["expected_counts"]["qa"]):
        raise ValueError("Frozen position-only transcription panel drifted")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, registry, natural_run, swap_run):
    if run.exists():
        raise FileExistsError(f"Use a new independent run directory: {run}")
    natural_pin, _, natural_items, source_proof, _ = natural.panel(natural_run)
    dependencies = [natural_run]
    source, source_pin = natural_items, natural_pin
    if registry == "swap":
        source_pin, stage, source, source_proof, _ = swap.panel(swap_run)
        if not stage["prospective"] or stage["natural_run_freeze_sha256"] != natural_pin:
            raise ValueError("Swap sources are not the prospective arms of the registered natural panel")
        dependencies.append(swap_run)
    processor, config, model_class, torch, runtime = worker.initialize(source_proof)
    torch.set_num_threads(4)
    arms = REGISTRIES[registry]
    items, rows = build_items(source, source_proof, natural_items, arms, (processor, config, model_class, torch))
    if torch.cuda.is_initialized():
        raise ValueError("Stock CPU transcription unexpectedly initialized CUDA")
    run.mkdir(exist_ok=False)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(manifest_path, {"study_kind": STUDY, "registry": registry, "arms": arms, "items": items,
                         "training": False, "original_run_freeze_sha256": source_pin,
                         "executed_model_outcomes_used": False,
                         "interpretation": "Successful transcription establishes accessibility under a position cue. "
                                           "Failure can also reflect localization, attention, or response format."})
    save(proof_path, {"rows": rows, "runtime": runtime, "cpu_packs": len(items) * len(arms),
                      "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(manifest_path),
                      "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    fixtures = gate_fixtures(items, arms)
    save(stage_path, {"study_kind": STUDY, "training": False, "arms": arms, "gate_fixtures": fixtures,
                      "image_slots": natural.IMAGE_SLOTS, "local_visual_k": natural.LOCAL_VISUAL_K,
                      "manifest_sha256": sha(manifest_path), "processor_report_sha256": sha(proof_path),
                      "preparation_freeze_sha256": source_pin, "max_new_tokens": worker.qwen3.CAP,
                      "post_load_seconds": SECONDS,
                      "expected_counts": {"gate": 2 * len(fixtures), "qa": len(items) * len(arms)}})
    snapshot = run / "snapshot/Qwen_vl"
    metric, navigation = (snapshot.parent / name for name in ("metric", "navigation"))
    metric.mkdir(parents=True)
    navigation.mkdir()
    files = {manifest_path, proof_path, stage_path, *(dependency / "freeze.json" for dependency in dependencies)}
    files.update(Path(copy2(path, metric / path.name)) for path in (natural_run / "snapshot/metric").iterdir()
                 if path.is_file())
    files.add(Path(copy2(SOURCE_ROOT.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md")))
    for source_path in sorted(local_sources([Path(__file__).resolve()])):
        target = snapshot / source_path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source_path, target)))
    pins = {record["path"]: record for dependency in dependencies for record in read(dependency / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen {registry} transcription panel {digest}: {len(items)} slot prompts, no GPU requests", flush=True)


def normalized_text(text):
    return unicodedata.normalize("NFKC", text).strip().replace("−", "-")


def report(run):
    manifest = read(run / "manifest.json")
    arms = tuple(manifest["arms"])
    items, qa, _, _, audited = audit.audit(
        run, panel_loader=panel, require_untruncated=False, layout_reference_arm=arms[0],
    )
    parents = defaultdict(list)
    for item in items:
        printed = normalized_text(item["printed_number"])
        parsed = factorial.numeric(printed, "percent")
        arms_scored = {}
        for arm in arms:
            response = qa[item["id"]][arm]["answer"]
            arms_scored[arm] = {"answer": response, "truncated": qa[item["id"]][arm]["truncated"],
                                "literal": normalized_text(response) == printed,
                                "number_without_percent_or_grouping": factorial.numeric(response, "percent") == parsed}
        parents[item["parent"]].append({**{key: item[key] for key in
            ("id", "image_ordinal", "reference_qa_id", "printed_number")}, "scores": arms_scored})
    summary = {
        arm: {metric: {"individual_slots_correct": sum(row["scores"][arm][metric] for rows in parents.values() for row in rows),
                       "both_slots_correct_parents": sum(all(row["scores"][arm][metric] for row in rows)
                                                         for rows in parents.values())}
              for metric in ("literal", "number_without_percent_or_grouping")}
        for arm in arms
    }
    factorial.save_cpu_report(run / "analysis/report.json", {
        "study_kind": STUDY, "training": False, "registry": manifest["registry"], "audit": audited,
        "parent_count": len(parents), "slot_count": len(items), "summary": summary, "parents": dict(parents),
        "interpretation": manifest["interpretation"],
    }, run, Path(__file__).resolve())
    print(f"Position-only transcription complete for {len(parents)} parents: {summary}", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--registry", choices=REGISTRIES)
    cli.add_argument("--natural-run", type=Path, default=NATURAL)
    cli.add_argument("--swap-run", type=Path, default=SWAP)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        if args.registry is None:
            cli.error("--registry is required for --freeze-only")
        freeze(run, args.registry, args.natural_run.resolve(strict=True), args.swap_run.resolve())
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 position-only transcription", post_load_seconds=SECONDS)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
