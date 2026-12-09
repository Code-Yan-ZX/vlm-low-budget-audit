"""Freeze four-image Qwen3 QA and independent numeral readout on the native label band."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as number_score
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as qa_score
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


BAND = joint.ROOT / "cpu_tatdqa_native_cue_band_20261203"
RUN = joint.ROOT / "tatdqa_native_cue_band_qwen3_20261203"
TRANSCRIBE_RUN = joint.ROOT / "tatdqa_native_cue_band_transcribe_qwen3_20261203"
BAND_SHA = "5e0afb35e071847a7e96c44ae148c815fd7779312fde80deb3fc4d88d5810d90"
JOINT_SHA = "333cb696c06ff1ab7d90fb3155e92234a70e2431e4e3c7744398957279d9bf18"
MODULE = "scripts.rres_roi_readout.tatdqa_native_cue_band_qwen3_run"
STUDY = "tatdqa_qwen3_native_label_band_fixed_98_visual_tokens"
LOW, REAL, SHAM = ARMS = ("low", "real", "sham")
LOCAL_K = (8, 8, 12)
SECONDS = 280
FIXTURE_PROMPT = "The first image is the full page, and the other images show parts of that page."
TRANSCRIBE = ("The first image is the whole page. Read the main printed numeral from the second image and then "
              "the main printed numeral from the third image. Return only those two numerals in that order, "
              "with a vertical bar between them. The fourth image is another part of the page.")
COUNTS = {"qa": {"qa": 60, "gate": 4}, "transcribe": {"qa": 30, "gate": 4}}
LAYOUT = (*worker.qwen3.TEXT_LAYOUT, "visual_token_positions_sha256", "cpu_mrope_position_ids_sha256",
          "cpu_mrope_deltas_sha256", "pixel_values_shape", "context_bf16_sha256", "image_wh")


def pack(views, prompt, cfg):
    *_, torch = cfg
    packet, proof = worker.stock_pack_images([read_rgb(view) for view in views], prompt, *cfg, local_visual_k=LOCAL_K)
    chunks = packet.pixel_values.bfloat16().split([prod(grid) for grid in proof["image_grid_thw"]])
    return proof, [worker.tensor_sha(chunk, torch) for chunk in chunks]


def make_item(earlier, band, earlier_proof, prompt, cfg):
    base = earlier["arms"][joint.REAL]
    old_cpu = earlier_proof["arms"][joint.REAL]
    old_chunks = earlier_proof["local_and_context_bf16_sha256"][joint.REAL]
    views = {arm: [*base["views"], band[arm]] for arm in ARMS}
    packets = {arm: pack(views[arm], prompt, cfg) for arm in ARMS}
    receipt = {arm: packet[0] for arm, packet in packets.items()}
    hashes = {arm: packet[1] for arm, packet in packets.items()}
    if (base["actual_visual_k"] != 86 or len({value[-1] for value in hashes.values()}) != len(ARMS)
            or any(chunks[:3] != old_chunks for chunks in hashes.values())
            or any(proof["image_grid_thw"][:3] != old_cpu["image_grid_thw"]
                   or proof["rgb_sha256"][:3] != old_cpu["rgb_sha256"] or proof["actual_visual_k"] != 98
                   or any(proof[key] != receipt[LOW][key] for key in LAYOUT) for proof in receipt.values())):
        raise ValueError("Four-image band pack changed original pixels or armwise language geometry")
    arms = {arm: {"views": views[arm], "grid_thw": receipt[arm]["image_grid_thw"], "actual_visual_k": 98} for arm in ARMS}
    return arms, receipt, hashes


def source_items(band, source, mode):
    if verify_freeze(band) != BAND_SHA:
        raise ValueError("Expected exact native cue-band input freezer")
    source_hash, _, earlier, before, _ = joint.panel(source)
    if source_hash != JOINT_SHA:
        raise ValueError("Expected exact independently frozen three-image joint digit phase")
    report = read(band / "report.json")
    selected = {page["parent"]: page["staged_views"] for page in report["pages"]
                if page["semantics"] == "role_distinct" and "staged_views" in page}
    if report["selected_k"] != 12 or len(selected) != 5:
        raise ValueError("Unexpected native band admissions")
    p, c, cls, torch, versions = worker.initialize(before)
    torch.set_num_threads(4)
    cfg = p, c, cls, torch
    lookup = {row["id"]: row for row in before["rows"]}
    references = {item["original_id"]: item["printed_number"] for item in earlier}
    families = defaultdict(list)
    for item in earlier:
        if item["parent"] in selected:
            families[item["parent"], item["image_order"]].append(item)
    items, rows, roster = [], [], {}
    for (parent, order), pair in families.items():
        first, second = pair
        if (first["arms"][joint.REAL] != second["arms"][joint.REAL]
                or first["armed_field_order"] != second["armed_field_order"]):
            raise ValueError("The two original questions use different joint digit views")
        for old in (pair if mode == "qa" else pair[:1]):
            prompt = f"{FIXTURE_PROMPT}\n{old['prompt']}" if mode == "qa" else TRANSCRIBE
            arms, proof, chunks = make_item(old, selected[parent], lookup[old["id"]], prompt, cfg)
            if roster.setdefault((parent, order), chunks) != chunks:
                raise ValueError("Different four-image packets across the same two original questions")
            fields = ("parent", "image_order", "armed_field_order")
            row = {key: old[key] for key in fields}
            if mode == "qa":
                row.update({key: old[key] for key in ("original_id", "question", "answers", "printed_number", "other_printed")})
                uid = old["id"] + "/native-band"
                row["original_prompt"] = old["prompt"]
            else:
                uid = f"{parent}/native-band-transcribe/{order}"
                row["ordered_printed_values"] = [references[field] for field in row["armed_field_order"]]
            items.append({**row, "id": uid, "prompt": prompt, "arms": arms,
                          "original_joint_ids": [item["id"] for item in pair]})
            rows.append({"id": uid, "arms": proof, "four_bf16_view_hashes": chunks,
                         "original_three_view_bf16_verified": True})
    for parent in selected:
        a, b = (roster[parent, order] for order in joint.ORDERS)
        if any(b[arm] != [a[arm][0], a[arm][2], a[arm][1], a[arm][3]] for arm in ARMS):
            raise ValueError("The existing local-slot order reversal affected context or band inputs")
    if torch.cuda.is_initialized() or len(items) * len(ARMS) != COUNTS[mode]["qa"]:
        raise ValueError("Unexpected roster or device initialization during CPU preparation")
    return items, rows, versions, c.vision_config.deepstack_visual_indexes


def gates(items):
    return [[items[0]["id"], LOW], [items[-1]["id"], REAL]]


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    mode, items = manifest["mode"], manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["native_band_freeze_sha256"] != BAND_SHA or stage["preparation_freeze_sha256"] != BAND_SHA
            or manifest["source_joint_freeze_sha256"] != JOINT_SHA or stage["mode"] != mode
            or stage["expected_counts"] != COUNTS[mode] or stage["gate_fixtures"] != gates(items)
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["image_slots"] != 4 or stage["local_visual_k"] != list(LOCAL_K) or tuple(stage["arms"]) != ARMS
            or len({item["id"] for item in items}) != len(items) or len(items) * len(ARMS) != COUNTS[mode]["qa"]
            or set(Counter(item["parent"] for item in items).values()) != {4 if mode == "qa" else 2}
            or len({item["parent"] for item in items}) != 5
            or stage["manifest_sha256"] != sha(mp) or proof["manifest_sha256"] != sha(mp)
            or stage["processor_report_sha256"] != sha(pp) or proof["cpu_packs"] != COUNTS[mode]["qa"]
            or proof["gpu_requests"] or proof["model_weights_loaded"]
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]):
        raise ValueError("Frozen 98-token label-band input contract changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, band, source, mode):
    items, rows, versions, indexes = source_items(band, source, mode)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "mode": mode, "training": False, "native_band_freeze_sha256": BAND_SHA,
              "source_joint_freeze_sha256": JOINT_SHA, "items": items, "outcomes_used_for_admission": False,
              "scope": "Five exposed role-distinct pages with both numeric views restored, fixed fourth native label band, 98 visual tokens.",
              "prompt_change": FIXTURE_PROMPT if mode == "qa" else TRANSCRIBE})
    save(pp, {"rows": rows, "runtime": versions, "cpu_packs": COUNTS[mode]["qa"], "gpu_requests": 0,
              "model_weights_loaded": False, "manifest_sha256": sha(mp), "qwen3_deepstack_visual_indexes": indexes})
    save(sp, {"study_kind": STUDY, "mode": mode, "training": False, "arms": ARMS, "gate_fixtures": gates(items),
              "image_slots": 4, "local_visual_k": LOCAL_K, "expected_counts": COUNTS[mode],
              "preparation_freeze_sha256": BAND_SHA, "max_new_tokens": worker.qwen3.CAP,
              "post_load_seconds": SECONDS, "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snap = run / "snapshot"
    copytree(source / "snapshot", snap)
    copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    added = {mp, pp, sp, source / "freeze.json", band / "freeze.json", *(p for p in snap.rglob("*") if p.is_file())}
    pinned = {row["path"]: row for root in (source, band) for row in read(root / "freeze.json")["files"]}
    pinned.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [pinned[key] for key in sorted(pinned)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen native-band {mode}: {COUNTS[mode]}, {checksum}", flush=True)


def transcription_class(item, answer):
    values = answer.strip().split("|") if "|" in answer else answer.strip().splitlines()
    numbers = [number_score.numeric(value, "") for value in values]
    expected = [number_score.numeric(value, "") for value in item["ordered_printed_values"]]
    if len(numbers) != 2 or None in numbers:
        return "unparsed"
    if numbers == expected:
        return "both_correct_in_order"
    if numbers == expected[::-1]:
        return "exact_reversal"
    if numbers[0] == numbers[1] and numbers[0] in expected:
        return "one_registered_value_repeated"
    return "different_pair"


def report(run):
    items, qa, _, _, evidence = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    mode = read(run / "manifest.json")["mode"]
    classify = qa_score.classify if mode == "qa" else transcription_class
    rows = []
    for item in items:
        rows.append({**{k: v for k, v in item.items() if k != "arms"},
                     "answers_by_band": {arm: qa[item["id"]][arm]["answer"] for arm in ARMS},
                     "classes": {arm: "incomplete" if row["truncated"] or not row["answer"].strip()
                                 else classify(item, row["answer"]) for arm, row in qa[item["id"]].items()}})
    parents = sorted({row["parent"] for row in rows})
    by_parent = {parent: [r for r in rows if r["parent"] == parent] for parent in parents}
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserving the existing native band report")
    save(target, {"study_kind": STUDY, "mode": mode, "audit": evidence, "training": False,
                  "classes_by_band": {arm: dict(Counter(r["classes"][arm] for r in rows)) for arm in ARMS},
                  "true_vs_control_transitions": {arm: {parent: dict(Counter(f"{r['classes'][arm]}->{r['classes'][REAL]}"
                                                                             for r in by_parent[parent]))
                                                       for parent in parents} for arm in (LOW, SHAM)},
                  "rows": rows})
    print("Qwen3 native-band completed", mode, len(rows) * len(ARMS), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--band", type=Path, default=BAND)
    cli.add_argument("--source", type=Path, default=joint.RUN)
    cli.add_argument("--mode", choices=tuple(COUNTS), default="qa")
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = (args.run_dir or (RUN if args.mode == "qa" else TRANSCRIBE_RUN)).resolve()
    if args.freeze_only:
        freeze(run, args.band.resolve(strict=True), args.source.resolve(strict=True), args.mode)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        checksum, stage, *_ = panel(run)
        execute_bound(run, checksum, command(run, "worker"), command(run, "report"),
                      f"Qwen3 native label band {stage['mode']}", post_load_seconds=SECONDS)
