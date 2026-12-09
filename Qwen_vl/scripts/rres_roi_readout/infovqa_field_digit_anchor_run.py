"""Run the unedited digit anchors for both orders of the two-chart matched-sham pilot."""

from argparse import ArgumentParser
from math import prod
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham as preparation
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as digit
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = digit.three.ROOT / "infovqa_field_reserve_digit_anchors_qwen3_20261203"
STUDY = "infovqa_qwen3_low_digit_no_edit_anchors"
MODULE = "scripts.rres_roi_readout.infovqa_field_digit_anchor_run"
ARMS = dict(anchor_low=native.LOW, anchor_labels=native.LABEL)


def make_packets(source, prepared, cfg):
    manifest, proof = read(source / "manifest.json"), read(prepared / "report.json")
    items, rows = [], []
    for original in manifest["items"]:
        uid = original["id"]
        first, second = (row for row in proof["rows"] if row["parent"] == original["parent"])
        for order, order_indexes in preparation.ORDERS.items():
            item_id = f"{uid}/{order}"
            arms, receipts = {}, {}
            for arm, source_arm in ARMS.items():
                context, *locals_ = original["arms"][source_arm]
                views = [context, *(locals_[i] for i in order_indexes)]
                images = [read_rgb(view) for view in views]
                packet, evidence = digit.worker.stock_pack_images(
                    images, original["prompt"], *cfg, local_visual_k=digit.three.LOCAL_VISUAL_K,
                )
                comparisons = tuple(row["orders"][order]["cpu_receipts"][uid]["packets"][arm]
                                    for row in (first, second))
                nrows = [prod(dim) for dim in evidence["image_grid_thw"]]
                interpreted = {key: evidence[key] for key in ("image_grid_thw", "input_ids_sha256",
                                                               "attention_mask_sha256", "rgb_sha256", "image_slots")}
                interpreted.update(mrope_sha256=evidence["cpu_mrope_position_ids_sha256"],
                                   mrope_deltas_sha256=evidence["cpu_mrope_deltas_sha256"],
                                   visual_slots_sha256=evidence["visual_token_positions_sha256"],
                                   image_bf16_sha256=[tensor_sha(block, cfg[-1]) for block in
                                                        packet.pixel_values.bfloat16().split(nrows)],
                                   total_visual_k=evidence["actual_visual_k"], context_visual_k=nrows[0] // 4,
                                   local_visual_k=[n // 4 for n in nrows[1:]])
                if any(compare != interpreted for compare in comparisons):
                    raise ValueError(f"Unedited anchor differs from the frozen pilot input at {item_id}/{arm}")
                arms[arm] = {"views": views, "grid_thw": evidence["image_grid_thw"],
                             "actual_visual_k": evidence["actual_visual_k"]}
                receipts[arm] = evidence
            items.append({**original, "id": item_id, "original_id": uid, "image_order": order, "arms": arms})
            rows.append({"id": item_id, "arms": receipts})
    return items, rows


def panel(run):
    digest = verify_freeze(run)
    manifest, proof, stage = [read(run / name) for name in ("manifest.json", "processor.json", "stage.json")]
    items, rows = manifest["items"], proof["rows"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY
            or tuple(stage["arms"]) != tuple(ARMS) or not items or len(items) != 8
            or stage["expected_counts"] != {"qa": 16, "gate": 4} or len(stage["gate_fixtures"]) != 2
            or [row["id"] for row in rows] != [item["id"] for item in items]):
        raise ValueError("Frozen no-edit input contract drifted")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(digit.worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run):
    import torch

    prepared, source = preparation.OUTPUT, preparation.SOURCE
    prepared_pin, source_pin = verify_freeze(prepared), verify_freeze(source)
    if read(prepared / "report.json")["source_freeze_sha256"] != source_pin:
        raise ValueError("Anchor preparation and source do not match")
    torch.set_num_threads(4)
    cfg = (*native.load_processor("qwen3"), torch)
    items, rows = make_packets(source, prepared, cfg)
    if torch.cuda.is_initialized():
        raise ValueError("Anchor preflight unexpectedly initialized CUDA")
    run.mkdir(exist_ok=False)
    manifest, proof, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(manifest, {"items": items, "study_kind": STUDY, "training": False, "arms": list(ARMS),
                    "scope": "Same two already answered pilot charts. Both numerical fields remain low quality."})
    save(proof, {"rows": rows, "runtime": digit.worker.qwen3.versions(cfg[0]), "cpu_packs": 16,
                 "gpu_requests": 0, "model_weights_loaded": False, "manifest_sha256": sha(manifest),
                 "qwen3_deepstack_visual_indexes": cfg[1].vision_config.deepstack_visual_indexes})
    save(stage, {"study_kind": STUDY, "training": False, "arms": list(ARMS),
                 "gate_fixtures": [[items[0]["id"], "anchor_low"], [items[-1]["id"], "anchor_labels"]],
                 "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                 "preparation_freeze_sha256": prepared_pin, "image_slots": 3, "local_visual_k": [8, 8],
                 "max_new_tokens": digit.worker.qwen3.CAP, "post_load_seconds": digit.SECONDS,
                 "expected_counts": {"qa": 16, "gate": 4}})
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    docs = digit.SOURCE_ROOT.parent / "docs"
    files = {manifest, proof, stage, prepared / "freeze.json", source / "freeze.json"}
    for name in ("RESEARCH_CURRENT.md", "rres_roi_selective_digit_20261203.md"):
        files.add(Path(copy2(docs / name, navigation / name)))
    metric = snapshot.parent / "metric"
    metric.mkdir()
    files.update(Path(copy2(path, metric / path.name)) for path in (digit.RUN / "snapshot/metric").iterdir()
                 if path.is_file())
    for path in sorted(local_sources([Path(__file__).resolve()])):
        dest = snapshot / path.relative_to(digit.SOURCE_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, dest)))
    pins = {row["path"]: row for directory in (prepared, source) for row in read(directory / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen no-edit anchors {digest}, zero GPU requests", flush=True)


def report(run):
    items, qa, _, _, proof = digit.audit.audit(run, panel_loader=panel, require_untruncated=False,
                                             layout_reference_arm="anchor_low")
    rows = []
    for item in items:
        decoded = qa[item["id"]]
        answers = {arm: decoded[arm]["answer"] for arm in ARMS}
        rows.append({"parent": item["parent"], "original_id": item["original_id"], "image_order": item["image_order"],
                     "answers": answers, "classes": {arm: digit.classify(item, answer) for arm, answer in answers.items()}})
    save(run / "analysis/report.json", {"study_kind": STUDY, "audit": proof, "rows": rows})
    print(f"Audited {len(rows)} no-edit anchor pairs", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.start_frozen:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "Qwen3 untouched digit anchors", post_load_seconds=digit.SECONDS)
    elif args.cpu_entrance:
        digit.worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        digit.worker.execute(run, panel_loader=panel)
    else:
        report(run)


if __name__ == "__main__":
    main()
