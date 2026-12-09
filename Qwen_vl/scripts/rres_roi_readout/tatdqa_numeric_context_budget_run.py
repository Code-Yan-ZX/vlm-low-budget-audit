"""Test digit competition with more whole-page context and fixed local rasters."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from inspect import signature
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import selective_digit_context_run as base
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = base.native.ROOT
SOURCE = ROOT / "tatdqa_selective_digit_confirmation_qwen3_20261203"
INTAKE = ROOT / "cpu_tatdqa_numeric_confirmation_intake_20261203"
RUN = ROOT / "tatdqa_numeric_context_budget_qwen3_20261203_v2"
MODULE = "scripts.rres_roi_readout.tatdqa_numeric_context_budget_run"
STUDY = "tatdqa_digit_competition_context_budget_on_exposed_pages"
GRID = {216: (12, 18), 432: (18, 24)}
LOCAL = (8, 8)
LOW, REAL, SHAM = ARMS = base.ARMS
WORKER = base.old.worker
SECONDS = 900
FIXED = ("image_grid_thw", "actual_visual_k", "input_ids_sha256", "attention_mask_sha256",
         "visual_token_positions_sha256", "cpu_mrope_position_ids_sha256", "context_bf16_sha256")
VISUAL = ("image_grid_thw", "actual_visual_k", "packed_pixels_sha256", "rgb_sha256", "donor_streams_sha256",
          "consumed_streams_sha256", "deepstack_injections_sha256")


def gate_fixtures(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], REAL]]


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def panel(run):
    digest = verify_freeze(run)
    paths = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    manifest, cpu, stage = map(read, paths)
    items = manifest["items"]
    per_page = Counter((item["parent"], item["context_k"]) for item in items)
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["training"]
            or tuple(stage["arms"]) != ARMS or tuple(stage["local_visual_k"]) != LOCAL
            or stage["gate_fixtures"] != gate_fixtures(items) or len(per_page) != 24 or set(per_page.values()) != {8}
            or set(item["context_k"] for item in items) != set(GRID)
            or [item["id"] for item in items] != [row["id"] for row in cpu["rows"]]
            or stage["expected_counts"] != {"qa": 576, "gate": 4} or cpu["cpu_packs"] != 576
            or stage["manifest_sha256"] != sha(paths[0]) or stage["processor_report_sha256"] != sha(paths[1])):
        raise ValueError("Frozen Qwen3 context sweep changed")
    return digest, stage, items, cpu, ()


def prepare_items(run, previous, previous_cpu, raw_by_parent):
    processor, config, model_class, torch, runtime = WORKER.initialize(previous_cpu)
    torch.set_num_threads(4)
    cfg = (processor, config, model_class, torch)
    renderer = base.native.frozen_renderer()
    lookup = {case["id"]: case["arms"] for case in previous_cpu["rows"]}
    parents = list(dict.fromkeys(item["parent"] for item in previous["items"]))
    if len(parents) != 12 or len(previous["items"]) != 96:
        raise ValueError("The prior 12-parent paired roster changed")
    images = run / "images"
    images.mkdir()
    items, receipts = [], []
    for k, (columns, rows) in GRID.items():
        for number, parent in enumerate(parents):
            original = read_rgb(raw_by_parent[parent])
            width, height = columns * 32, rows * 32
            wh = (width, height) if original.width <= original.height else (height, width)
            context, _ = renderer.canvas(original, wh, renderer.fitted_size(*original.size, wh))
            context_view = base.native.view_spec(context, "whole_context", images / f"p{number:02d}_k{k}.png", 16)
            for item in (row for row in previous["items"] if row["parent"] == parent):
                uid = f"{item['id']}/context{k}"
                arms, proofs = {}, {}
                for arm in ARMS:
                    local = item["arms"][arm]["views"][1:]
                    reference = lookup[item["id"]][arm]
                    _, proof = WORKER.stock_pack_images([context, *(read_rgb(view) for view in local)],
                                                        item["prompt"], *cfg, local_visual_k=LOCAL)
                    if (proof["actual_visual_k"] != k + sum(LOCAL)
                            or proof["roi_bf16_sha256"] != reference["roi_bf16_sha256"]
                            or proof["rgb_sha256"][1:] != reference["rgb_sha256"][1:]):
                        raise ValueError("Changing context altered a frozen local visual input")
                    proofs[arm] = proof
                    arms[arm] = {"views": [context_view, *local], "actual_visual_k": proof["actual_visual_k"],
                                 "grid_thw": proof["image_grid_thw"]}
                if any(proofs[arm][key] != proofs[LOW][key] for arm in ARMS for key in FIXED):
                    raise ValueError("The three arms require equal context, grid, and language positions")
                items.append({**item, "id": uid, "source_id": item["id"], "context_k": k, "arms": arms})
                receipts.append({"id": uid, "arms": proofs})
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized CUDA")
    return items, receipts, runtime, config


def freeze(run):
    source_digest, intake_digest = verify_freeze(SOURCE), verify_freeze(INTAKE)
    previous_status = read(SOURCE / "status.json")
    if previous_status["stage"] != "complete" or previous_status["counts"] != {"qa": 288, "gate": 4}:
        raise ValueError("Prior panel must have completed in full")
    previous = read(SOURCE / "manifest.json")
    intake = read(INTAKE / "manifest.json")["items"]
    raw = {row["parent"]: row["raw"] for row in intake}
    run.mkdir(exist_ok=False)
    items, rows, runtime, config = prepare_items(run, previous, read(SOURCE / "processor.json"), raw)
    mp, pp, sp = [run / name for name in ("manifest.json", "processor.json", "stage.json")]
    save(mp, {"study_kind": STUDY, "items": items, "training": False,
              "scope": "All 12 already exposed TAT-DQA parents, original questions and frozen local numeral edits."})
    save(pp, {"rows": rows, "runtime": runtime, "cpu_packs": len(rows) * 3, "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp),
              "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes})
    save(sp, {"study_kind": STUDY, "expected_counts": {"qa": 576, "gate": 4}, "training": False,
              "arms": ARMS, "image_slots": 3, "local_visual_k": LOCAL, "gate_fixtures": gate_fixtures(items),
              "whole_context_k": sorted(GRID), "source_run_freeze_sha256": source_digest, "intake_freeze_sha256": intake_digest,
              "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp), "preparation_freeze_sha256": source_digest,
              "max_new_tokens": WORKER.qwen3.CAP, "post_load_seconds": SECONDS})
    snapshot = run / "snapshot"
    copytree(SOURCE / "snapshot", snapshot)
    entry = Path(__file__).resolve()
    copy2(entry, snapshot / "Qwen_vl/scripts/rres_roi_readout" / entry.name)
    copy2(WORKER.qwen3.__file__, snapshot / "Qwen_vl/scripts/rres_budget_boundary/qwen3_collision.py")
    task_root = entry.parents[3]
    for doc in ("RESEARCH_CURRENT.md", "rres_roi_selective_digit_20261203.md"):
        copy2(task_root / "docs" / doc, snapshot / "navigation")
    pins = {row["path"]: row for row in read(SOURCE / "freeze.json")["files"]
            if not Path(row["path"]).is_relative_to(SOURCE / "snapshot")}
    inputs = (mp, pp, sp, SOURCE / "freeze.json", SOURCE / "status.json", INTAKE / "freeze.json",
              INTAKE / "manifest.json", *snapshot.rglob("*"), *(run / "images").glob("*.png"))
    pins.update({str(path): pin(path) for path in inputs if path.is_file()})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Frozen 576 paired Qwen3 context requests", digest, flush=True)


def summarize(rows):
    pairs = defaultdict(list)
    for row in rows:
        if row["role"] == "rival":
            pairs[row["parent"], row["original_id"]].append(row)
    both_correct, strict_new = [], []
    for (parent, question), orders in pairs.items():
        if {row["image_order"] for row in orders} != set(base.ORDERS) or len(orders) != 2:
            raise RuntimeError("A paired rival direction lost crop order")
        if all(row["classes"][LOW] == "correct" for row in orders):
            both_correct.append((parent, question))
            if all(row["classes"][REAL] == "other_field" and row["classes"][SHAM] == "correct" for row in orders):
                strict_new.append((parent, question))
    counts = Counter()
    for row in rows:
        low, real, sham = (row["classes"][arm] for arm in ARMS)
        if "incomplete" in (low, real, sham):
            counts["at_least_one_incomplete"] += 1
            continue
        if row["role"] == "own":
            counts["own_true_rescued_against_both"] += low != "correct" and real == "correct" and sham != "correct"
        elif low == "correct":
            counts["rival_low_correct"] += 1
            counts["rival_true_induced_with_sham_correct"] += real == "other_field" and sham == "correct"
            counts["rival_sham_induced"] += sham == "other_field"
        elif low != "other_field":
            counts["rival_redirected_from_prior_error_against_both"] += real == "other_field" and sham != "other_field"
    return {"registered_directions": len(pairs), "low_correct_both_order_questions": both_correct,
            "low_correct_both_order_parent_count": len({parent for parent, _ in both_correct}),
            "strict_new_competition_questions": strict_new, "strict_new_competition_parent_count": len({p for p, _ in strict_new}),
            "count_by_question_order": counts}


def report(run):
    items, qa, _, _, audit = base.old.audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    groups, rows = defaultdict(list), []
    for item in items:
        uid = item["id"]
        groups[item["context_k"], item["parent"], item["selected_original_id"], item["image_order"]].append(uid)
        answers = {arm: qa[uid][arm]["answer"] for arm in ARMS}
        classes = {arm: "incomplete" if qa[uid][arm]["truncated"] or not answers[arm].strip()
                   else base.old.classify(item, answers[arm]) for arm in ARMS}
        rows.append({key: value for key, value in item.items() if key != "arms"} | {"answers_generated": answers, "classes": classes})
    for left, right in groups.values():
        if any(qa[left][arm][key] != qa[right][arm][key] for arm in ARMS for key in VISUAL):
            raise RuntimeError("The original question pair did not receive identical GPU vision streams")
    data = {k + sum(LOCAL): summarize([row for row in rows if row["context_k"] == k]) for k in GRID}
    save(run / "analysis/report.json", {"study_kind": STUDY, "audit": audit, "by_actual_visual_k": data, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        if "allow_truncated" not in signature(WORKER.qwen3.generate).parameters:
            raise ValueError("The frozen generation adapter must record cap-reached replies")
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        with patch.object(WORKER.qwen3, "generate", partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 digit competition with more page context", post_load_seconds=SECONDS)
