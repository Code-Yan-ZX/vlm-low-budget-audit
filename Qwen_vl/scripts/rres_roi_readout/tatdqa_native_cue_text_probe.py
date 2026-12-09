"""Check if Qwen3 itself can copy the restored visual role labels."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as band
from scripts.rres_roi_readout import tatdqa_joint_digit_transcribe_run as numeral_probe
from scripts.rres_roi_readout.infovqa_field_ocr_strata import witness
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ORIGINAL = band.joint.ROOT / "tatdqa_native_cue_text_probe_qwen3_20261203"
OUT = ORIGINAL.with_name(ORIGINAL.name + "_v2")
SOURCE = band.TRANSCRIBE_RUN
MODULE = "scripts.rres_roi_readout.tatdqa_native_cue_text_probe"
STUDY = "tatdqa_qwen3_native_label_access_stock_98k"
COUNTS = {"qa": 30, "gate": 4}


def positional_prompt(points):
    one, two = points
    return ("Copy two printed labels from the fourth image, in the following order. "
            f"The first label is near {one[0]}% from the left and {one[1]}% from the top. "
            f"The second is near {two[0]}% from the left and {two[1]}% from the top. "
            "Measure both positions within the fourth image. Return only the two labels separated by a vertical bar.")


def panel(run):
    digest = verify_freeze(run)
    manifest, stage, proof = (read(run / filename) for filename in ("manifest.json", "stage.json", "processor.json"))
    items = manifest["items"]
    if (manifest["study_kind"] != stage["study_kind"] or stage["study_kind"] != STUDY
            or len(items) != 10 or len({item["id"] for item in items}) != 10 or proof["cpu_packs"] != COUNTS["qa"]
            or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != band.gates(items)
            or stage["arms"] != list(band.ARMS) or stage["local_visual_k"] != list(band.LOCAL_K) or stage["image_slots"] != 4
            or stage["processor_report_sha256"] != sha(run / "processor.json")
            or stage["manifest_sha256"] != sha(run / "manifest.json") or stage["training"] is not False):
        raise ValueError("Role label access assay roster or physical input changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(band.worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run):
    source_pin, source_stage, items, proof, _ = band.panel(SOURCE)
    original_pin = verify_freeze(ORIGINAL)
    previous_status = read(ORIGINAL / "status.json")
    if previous_status["stage"] != "failed" or previous_status["counts"] != {"qa": 20, "gate": 4}:
        raise ValueError("Retain the exact original partial label-access receipt")
    geometry = {page["parent"]: next(g for g in page["bands"] if g["visual_k"] == 12 and g["eligible"])
                for page in read(band.BAND / "report.json")["pages"] if page["parent"] in {q["parent"] for q in items}}
    cfg = band.worker.initialize(proof)[:4]
    cfg[-1].set_num_threads(4)
    source_proofs = {row["id"]: row for row in proof["rows"]}
    roster, prepared = [], []
    for item in items:
        shape = geometry[item["parent"]]
        width, height = shape["canvas_wh"]
        fields = {row["original_id"]: row for row in shape["cue_lines"]}
        labels = [fields[uid] for uid in item["armed_field_order"]]
        points = [[round(50 * (box[0] + box[2]) / width), round(50 * (box[1] + box[3]) / height)]
                  for box in (row["bbox_xyxy"] for row in labels)]
        if (points[0] == points[1] or len({witness.normalize(row["text"]) for row in labels}) != 2
                or any(not row["real_exact_confident"] for row in labels)):
            raise ValueError("Role labels must be optically distinguishable before a stock accessibility probe")
        prompt = positional_prompt(points)
        packets = {arm: band.pack(item["arms"][arm]["views"], prompt, cfg) for arm in band.ARMS}
        old = source_proofs[item["id"]]
        if any(chunks != old["four_bf16_view_hashes"][arm]
               or any(packet[key] != old["arms"][arm][key] for key in numeral_probe.VISUAL)
               or any(packet[key] != packets[band.LOW][0][key] for key in band.LAYOUT)
               for arm, (packet, chunks) in packets.items()):
            raise ValueError("Role probe cannot change any numerical or label tensor, or vary layout by arm")
        uid = item["id"] + "/label-copy"
        roster.append({**item, "id": uid, "prompt": prompt, "source_probe_id": item["id"], "cue_positions_pct": points,
                       "expected_labels": [row["text"] for row in labels]})
        prepared.append({"id": uid, "arms": {arm: packet for arm, (packet, _) in packets.items()}})
    if cfg[-1].cuda.is_initialized() or len(roster) * len(band.ARMS) != COUNTS["qa"]:
        raise ValueError("CPU setup must cover all ten original label/view orders")
    run.mkdir(exist_ok=False)
    manifest_path, stage_path, proof_path = (run / name for name in ("manifest.json", "stage.json", "processor.json"))
    if roster != read(ORIGINAL / "manifest.json")["items"]:
        raise ValueError("The cap-tolerant observation must preserve all original label-copy prompts and images")
    save(manifest_path, {"study_kind": STUDY, "items": roster, "training": False, "source": str(SOURCE),
                         "failed_root": str(ORIGINAL), "failed_original_freeze_sha256": original_pin,
                         "scope": "Position-only label copying from exact four original views, with no question or answer hint"})
    save(proof_path, {**proof, "rows": prepared, "manifest_sha256": sha(manifest_path)})
    save(stage_path, {**source_stage, "study_kind": STUDY, "gate_fixtures": band.gates(roster),
                      "manifest_sha256": sha(manifest_path), "processor_report_sha256": sha(proof_path),
                      "preparation_freeze_sha256": source_pin})
    snapshot = run / "snapshot"
    copytree(SOURCE / "snapshot", snapshot)
    dest = snapshot / "Qwen_vl/scripts/rres_roi_readout"
    for file in (Path(__file__), Path(numeral_probe.__file__)):
        copy2(file, dest)
    generator = Path(band.worker.qwen3.__file__)
    copy2(generator, dest.parent / "rres_budget_boundary" / generator.name)
    proof_files = {path for path in snapshot.rglob("*") if path.is_file()} | {manifest_path, stage_path, proof_path,
        SOURCE / "freeze.json", ORIGINAL / "freeze.json", ORIGINAL / "status.json", ORIGINAL / "requests.jsonl"}
    pins = {line["path"]: line for line in read(SOURCE / "freeze.json")["files"]}
    pins.update({str(file): pin(file) for file in proof_files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Frozen position-only field cue access", checksum, flush=True)


def score(run, output):
    items, outputs, _, _, audit = band.audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=band.LOW)
    previous_path = Path(read(run / "manifest.json")["failed_root"]) / "requests.jsonl"
    original = [json.loads(line) for line in previous_path.read_text(encoding="utf-8").splitlines()]
    if Counter(row["status"] for row in original) != {"complete": 24, "failed": 1}:
        raise ValueError("Prior first-pass ledger should contain 24 completed rows and one failed request record")
    previous = {(row["kind"], row["id"], row["arm"], row["repeat"]): row for row in original if row["status"] == "complete"}
    replayed = load_rows(run / "requests.jsonl")
    if len(previous) != 24 or any(not all(band.worker.qwen3.equal_fields(row, replayed[key], band.worker.REPLAY).values())
                                  for key, row in previous.items()):
        raise ValueError("Original 24 completed generations did not replay byte-for-byte")
    rows = []
    for item in items:
        record = {arm: outputs[item["id"]][arm]["answer"] for arm in band.ARMS}
        expected = list(map(witness.normalize, item["expected_labels"]))
        matches = {}
        for arm, text in record.items():
            parsed = list(map(witness.normalize, text.split("|") if "|" in text else text.splitlines()))
            matches[arm] = ("incomplete" if outputs[item["id"]][arm]["truncated"] or not text.strip()
                            else "exact" if parsed == expected else "reversed" if parsed == expected[::-1] else "other")
        rows.append({"id": item["id"], "parent": item["parent"], "image_order": item["image_order"], "expected": expected,
                     "responses": record, "classes": matches})
    target = output / "report.json"
    if target.exists():
        raise FileExistsError("Preserving the original label-copy score")
    counts = {arm: Counter(row["classes"][arm] for row in rows) for arm in band.ARMS}
    save(target, {"study_kind": STUDY, "audit": audit, "rows": rows, "counts": counts,
                  "original_completed_trace_exact_replays": len(previous)})
    script = Path(copy2(__file__, output))
    save(output / "freeze.json", {"files": [pin(path) for path in
        (target, script, previous_path, *(run / name for name in ("freeze.json", "status.json", "requests.jsonl")))]})
    print(counts, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--report-out", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        options.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        band.worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        generator = partial(band.worker.qwen3.generate, allow_truncated=True)
        with patch.object(band.worker.qwen3, "generate", generator):
            band.worker.execute(run, panel_loader=panel)
    elif args.report:
        score(run, (args.report_out or run / "analysis").resolve())
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 same-input label copying", band.SECONDS)
