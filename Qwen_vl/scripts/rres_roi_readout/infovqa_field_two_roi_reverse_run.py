"""Reverse the two unchanged local image slots in the exposed natural Qwen3 holdout."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess
from types import SimpleNamespace

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import SOURCE as SOURCE_ROOT, local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as factorial
from scripts.rres_roi_readout import infovqa_field_two_roi_run as original
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


MODULE = "scripts.rres_roi_readout.infovqa_field_two_roi_reverse_run"
STUDY = "infovqa_qwen3_reverse_local_view_order"
SOURCE_RUN = original.ROOT / "infovqa_field_natural_holdout_two_roi_qwen3_20261203"
RUN = original.ROOT / "infovqa_field_natural_holdout_reversed_two_roi_qwen3_20261203"
ARMS = original.ARMS
PERMUTATION = (0, 2, 1)
SECONDS = original.SECONDS
SCOPE = "Same 16 now-exposed natural holdout charts, with no model outcomes used for roster selection."
FIXED = (
    "image_slots", "actual_visual_k", "pixel_values_shape", "context_bf16_sha256",
    "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "attention_mask_sha256",
    "same_prompt_tokens", "text_prompt_tokens", "visual_token_positions_sha256",
)


def positions(batch, processor, config, model_class):
    slots = batch.input_ids[0] == processor.image_token_id
    mrope, _ = model_class.get_rope_index(
        SimpleNamespace(config=config), batch.input_ids, batch.image_grid_thw,
        attention_mask=batch.attention_mask,
    )
    visual_sizes = [prod(grid) // 4 for grid in batch.image_grid_thw.tolist()]
    return mrope[..., slots].split(visual_sizes, dim=-1)


def reorder_item(item, prior_arms, cfg):
    processor, config, model_class, torch = cfg
    result, receipts, comparison = {}, {}, {}
    for arm in ARMS:
        reference = item["arms"][arm]
        views = reference["views"]
        images = [read_rgb(view) for view in views]
        source, before = worker.stock_pack_images(images, item["prompt"], *cfg, local_visual_k=original.LOCAL_VISUAL_K)
        reversed_views = [views[index] for index in PERMUTATION]
        reversed_images = [images[index] for index in PERMUTATION]
        reversed_pack, after = worker.stock_pack_images(
            reversed_images, item["prompt"], *cfg, local_visual_k=original.LOCAL_VISUAL_K,
        )
        if before != prior_arms[arm] or any(after[key] != before[key] for key in FIXED):
            raise ValueError(f"Prompt, visual token positions, budget or source receipt diverged at {item['id']}/{arm}")
        for field in ("image_grid_thw", "image_wh", "rgb_sha256"):
            if after[field] != [before[field][index] for index in PERMUTATION]:
                raise ValueError(f"Reversed slot {field} changed unexpectedly at {item['id']}/{arm}")
        before_pixels = source.pixel_values.bfloat16().split([prod(grid) for grid in before["image_grid_thw"]])
        after_pixels = reversed_pack.pixel_values.bfloat16().split([prod(grid) for grid in after["image_grid_thw"]])
        before_rope = positions(source, processor, config, model_class)
        after_rope = positions(reversed_pack, processor, config, model_class)
        for slot, previous_slot in enumerate(PERMUTATION):
            previous, current = before_rope[previous_slot], after_rope[slot]
            if (not torch.equal(before_pixels[previous_slot], after_pixels[slot])
                    or not torch.equal(previous - previous[..., :1], current - current[..., :1])
                    or (slot == 0 and not torch.equal(previous, current))):
                raise ValueError(f"Reordered slot pixels or relative coordinates changed at {item['id']}/{arm}/{slot}")
        receipts[arm] = after
        result[arm] = {"views": reversed_views, "grid_thw": after["image_grid_thw"],
                       "actual_visual_k": after["actual_visual_k"]}
        comparison[arm] = {
            "before_grid_thw": before["image_grid_thw"], "after_grid_thw": after["image_grid_thw"],
            "before_rgb_sha256": before["rgb_sha256"], "after_rgb_sha256": after["rgb_sha256"],
            "before_image_bf16_sha256": [tensor_sha(block, torch) for block in before_pixels],
            "after_image_bf16_sha256": [tensor_sha(block, torch) for block in after_pixels],
            "before_visual_mrope_sha256": [tensor_sha(block, torch) for block in before_rope],
            "after_visual_mrope_sha256": [tensor_sha(block, torch) for block in after_rope],
            "before_visual_mrope_starts": [block[..., 0].flatten().tolist() for block in before_rope],
            "after_visual_mrope_starts": [block[..., 0].flatten().tolist() for block in after_rope],
            "before_whole_mrope_sha256": before["cpu_mrope_position_ids_sha256"],
            "after_whole_mrope_sha256": after["cpu_mrope_position_ids_sha256"],
            "before_mrope_delta_sha256": before["cpu_mrope_deltas_sha256"],
            "after_mrope_delta_sha256": after["cpu_mrope_deltas_sha256"],
        }
    reordered = [item["layout"][index - 1] for index in PERMUTATION[1:]]
    return {**item, "arms": result, "layout": reordered}, {"id": item["id"], "arms": receipts, "comparison": comparison}


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    fixtures = factorial.gate_fixtures(items)
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or tuple(manifest["arms"]) != ARMS or tuple(stage["arms"]) != ARMS
            or tuple(manifest["image_slot_permutation"]) != PERMUTATION
            or stage["image_slots"] != original.IMAGE_SLOTS
            or stage["local_visual_k"] != list(original.LOCAL_VISUAL_K)
            or len(items) != 32 or set(Counter(i["parent"] for i in items).values()) != {2}
            or len({item["id"] for item in items}) != len(items)
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]
            or proof["gpu_requests"] or proof["model_weights_loaded"]
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or stage["gate_fixtures"] != fixtures
            or stage["preparation_freeze_sha256"] != manifest["source_run_freeze_sha256"]
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["expected_counts"] != {"qa": len(items) * len(ARMS), "gate": 2 * len(fixtures)}
            or proof["cpu_packs"] != stage["expected_counts"]["qa"]):
        raise ValueError("The frozen reverse-order panel drifted")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, source_run):
    if run.exists():
        raise FileExistsError(f"Use an independent run directory: {run}")
    source_pin, _, src, proof, _ = original.panel(source_run)
    processor, config, model_class, torch, runtime = worker.initialize(proof)
    torch.set_num_threads(4)
    items, rows = [], []
    for item, prior in zip(src, proof["rows"], strict=True):
        reordered, receipt = reorder_item(item, prior["arms"], (processor, config, model_class, torch))
        items.append(reordered)
        rows.append(receipt)
    by_parent = defaultdict(list)
    for row, item in zip(rows, items, strict=True):
        visual_positions = {arm: evidence["after_visual_mrope_sha256"] for arm, evidence in row["comparison"].items()}
        by_parent[item["parent"]].append((visual_positions, item["arms"], item["layout"]))
    if len(by_parent) != 16 or any(len(group) != 2 or group[0] != group[1] for group in by_parent.values()):
        raise ValueError("Two original prompts did not share the same reordered physical views")
    if torch.cuda.is_initialized():
        raise ValueError("The stock reverse-order CPU replay initialized CUDA")

    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "arms": ARMS, "items": items, "training": False, "scope": SCOPE,
              "source_run": str(source_run), "source_run_freeze_sha256": source_pin,
              "image_slot_permutation": PERMUTATION,
              "admission_used_model_outcomes": False,
              "intended_changes": "Only the two local image slots, their grid order and associated absolute positions "
                                  "are permuted. Context, prompt, total K and each image's pixel tensor and relative "
                                  "visual mRoPE coordinates are exactly preserved."})
    save(pp, {"rows": rows, "runtime": runtime, "cpu_packs": len(items) * len(ARMS),
              "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(mp),
              "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    fixtures = factorial.gate_fixtures(items)
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "gate_fixtures": fixtures,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": source_pin,
              "image_slots": original.IMAGE_SLOTS, "local_visual_k": original.LOCAL_VISUAL_K,
              "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS,
              "expected_counts": {"qa": len(items) * len(ARMS), "gate": 2 * len(fixtures)}})

    snapshot = run / "snapshot/Qwen_vl"
    source_snapshot = source_run / "snapshot/Qwen_vl"
    metric, navigation = (snapshot.parent / name for name in ("metric", "navigation"))
    metric.mkdir(parents=True)
    navigation.mkdir()
    files = {mp, pp, sp, source_run / "freeze.json"}
    files.update(Path(copy2(path, metric / path.name)) for path in (source_run / "snapshot/metric").iterdir()
                 if path.is_file())
    files.add(Path(copy2(SOURCE_ROOT.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md")))
    for path in sorted(local_sources([Path(__file__).resolve()])):
        relative = path.relative_to(SOURCE_ROOT)
        target, historical = snapshot / relative, source_snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(historical if historical.is_file() else path, target)))
    pins = {row["path"]: row for row in read(source_run / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen reversed-order chart panel {digest}, {len(items)} questions, zero GPU requests", flush=True)


def report(run):
    manifest = read(run / "manifest.json")
    source_run = Path(manifest["source_run"])
    if verify_freeze(source_run) != manifest["source_run_freeze_sha256"]:
        raise ValueError("Original-order source freeze changed")
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False)
    old_items, old_qa, _, _, old_proof = audit.audit(source_run, panel_loader=original.panel, require_untruncated=False)
    before, after, by_parent = [], [], defaultdict(list)
    visual = ("image_grid_thw", "image_slots", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256",
              "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
    for old, new in zip(old_items, items, strict=True):
        uid = new["id"]
        if old["id"] != uid or old["prompt"] != new["prompt"]:
            raise ValueError("Original question order or prompt changed")
        old_slot = next(slot for slot, view in enumerate(old["layout"], 2) if view["original_id"] == uid)
        new_slot = next(slot for slot, view in enumerate(new["layout"], 2) if view["original_id"] == uid)
        if old_slot + new_slot != 5:
            raise ValueError(f"Question did not change image ordinal at {uid}")
        before.append({**factorial.score_item(old, old_qa[uid]), "question_image_slot": old_slot})
        after.append({**factorial.score_item(new, qa[uid]), "question_image_slot": new_slot})
        by_parent[new["parent"]].append(uid)
    for uids in by_parent.values():
        first, second = (qa[uid] for uid in uids)
        if any(first[arm][key] != second[arm][key] for arm in ARMS for key in visual):
            raise ValueError("The two original prompts did not see identical reordered visual streams")
    transitions = {
        arm: {
            f"{old_slot}_to_{5 - old_slot}": Counter(
                f"{old['classes'][arm]}->{new['classes'][arm]}"
                for old, new in zip(before, after, strict=True) if old["question_image_slot"] == old_slot
            )
            for old_slot in (2, 3)
        }
        for arm in ARMS
    }
    save(run / "analysis/report.json", {
        "study_kind": STUDY, "training": False, "scope": SCOPE, "audit": proof, "original_order_audit": old_proof,
        "slot_transitions": transitions, "original_order": factorial.summary(before),
        "reversed_order": factorial.summary(after), "original_order_rows": before, "reversed_order_rows": after,
    })
    print(f"Audited stock Qwen3 local slot reversal on {len(by_parent)} parent charts", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source_run.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 reverse local field order", post_load_seconds=SECONDS)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
