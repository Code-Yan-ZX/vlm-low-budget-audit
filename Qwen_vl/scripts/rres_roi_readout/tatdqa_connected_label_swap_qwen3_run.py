"""Freeze stock Qwen3 original QA on a connected reciprocal-label witness."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess

import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as qa_score
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = joint.ROOT
SOURCE = ROOT / "tatdqa_native_connected_fields_qwen3_20261203"
SOURCE_SHA = "1adfdd6b1205c8274aac068bb07fb8e58bc5b030b1181d4fb42a03590c9649c1"
PREP = ROOT / "cpu_tatdqa_connected_label_swap_preflight_20261203"
PREP_SHA = "4279b26ece4a64b5047b8822c26aceda34e854661705e6229c28b7f73a748623"
RUN = ROOT / "tatdqa_connected_label_swap_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_label_swap_qwen3_run"
STUDY = "tatdqa_connected_reciprocal_label_identity_98k_one_exposed_parent"
NATIVE, SWAP, SHAM = ARMS = "original_connected_labels", "reciprocal_connected_labels", "matched_residual_sham"
ORDERS = ("as_registered", "reversed")
K, LOCAL_K, SECONDS = 98, (14, 14), 280
COUNTS = {"qa": 12, "gate": 4}
VISUAL = ("image_grid_thw", "actual_visual_k", "rgb_sha256", "packed_pixels_sha256",
          "donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256")
SCORING = ("Keep every original exact answer, exact competing printed value, other, or incomplete outcome. "
           "Primary within each order: two original golds with native labels, two exact rivals after swapping, "
           "and fewer than two exact rivals with the matched sham. Report the stricter zero-sham-rival rule "
           "and the intersection across both crop orders as well.")


def fixtures(items):
    return [[items[0]["id"], NATIVE], [items[-1]["id"], SWAP]]


def exact_raster_scope(arms, ordered_fields):
    images = [[np.asarray(read_rgb(view), dtype=np.int16) for view in arms[arm]] for arm in ARMS]
    if any(not np.array_equal(row[0], images[0][0]) for row in images):
        raise ValueError("The whole-page input moved across arms")
    records = []
    for index, field in enumerate(ordered_fields, 1):
        original, changed, sham = (row[index] for row in images)
        delta, shuffled = changed - original, sham - original
        x0, y0, x1, y1 = field["guard_xyxy"]
        mask = np.zeros(delta.shape[:2], dtype=bool)
        mask[y0:y1, x0:x1] = True
        if np.any(delta[~mask]) or np.any(shuffled[~mask]) or not np.any(delta) or not np.any(shuffled):
            raise ValueError("Both adjacent labels must change solely within their receiving guards")
        for y in range(0, delta.shape[0], 16):
            for x in range(0, delta.shape[1], 16):
                tile = np.s_[y:y + 16, x:x + 16]
                if not np.array_equal(vector_multiset(delta[tile].reshape(-1, 3)),
                                      vector_multiset(shuffled[tile].reshape(-1, 3))):
                    raise ValueError("Reciprocal and sham signed native patch doses differ")
        sse = int(np.square(delta, dtype=np.int64).sum())
        if sse != field["sham"]["rgb_sse"]:
            raise ValueError("Independent signed-dose check differs from optical freeze")
        records.append({"field": field["original_field"], "guard_xyxy": field["guard_xyxy"], "rgb_sse": sse,
                        "exact_signed_multisets_per_native_patch": True, "outside_receiving_guard_rgb_exact": True,
                        "reciprocal_raw_donors_ocr_exact": field["gates"]["reciprocal_donor_ocr_exact"]})
    return records


def bound_items(prep, source):
    if verify_freeze(prep) != PREP_SHA or verify_freeze(source) != SOURCE_SHA:
        raise ValueError("Unrecognized optical preflight or prior stock QA input")
    source_manifest, source_cpu, source_stage = [read(source / name) for name in ("manifest.json", "processor.json", "stage.json")]
    manifest, cpu, optical = [read(prep / name) for name in ("manifest.json", "processor.json", "report.json")]
    eligible = [row for row in optical["physical_rows"] if row["reciprocal_and_exact_sham_eligible"]]
    if (manifest["training"] or manifest["model_outcomes_read"] or manifest["vlm_requests"] or cpu["gpu_requests"]
            or optical["model_outcomes_read"] or cpu["model_weights_loaded"] or len(eligible) != 1
            or not eligible[0]["strict_two_numbers_only"] or cpu["cpu_packs"] != COUNTS["qa"]
            or cpu["runtime"] != source_cpu["runtime"] or source_stage["max_new_tokens"] != worker.qwen3.CAP
            or source_stage["post_load_seconds"] != SECONDS):
        raise ValueError("The one-parent stock run must retain the pre-existing optical eligibility and decoding")
    fields = {field["original_field"]: field for field in eligible[0]["fields"]}
    refs = {row["id"]: row for row in source_manifest["items"]}
    reference_proofs = {row["id"]: row for row in source_cpu["rows"]}
    preflight_proofs = {row["id"]: row for row in cpu["rows"]}
    rows, witnesses = [], []
    for item in manifest["items"]:
        uid = item["id"].removesuffix("/connected-reciprocal-labels")
        ref, proof = refs[uid], preflight_proofs[item["id"]]
        if (any(item[key] != ref[key] for key in ref if key not in {"id", "arms"})
                or item["parent"] != eligible[0]["parent"] or not item["strict_two_numbers_only"]
                or proof["arms"][NATIVE] != reference_proofs[uid]["arms"]["real"]
                or set(proof["fixed_numeric_patch_rows"]) & set(proof["allowed_label_patch_rows"])
                or tuple(item["arms"]) != ARMS or tuple(proof["arms"]) != ARMS
                or qa_score.classify(item, item["printed_number"]) != "correct"
                or qa_score.classify(item, item["other_printed"]) != "other_field"):
            raise ValueError("Original prompt, native visual input, or unique numeric role changed")
        supports = exact_raster_scope(item["arms"], [fields[fid] for fid in item["armed_field_order"]])
        arms = {arm: {"views": item["arms"][arm], "grid_thw": pack["image_grid_thw"], "actual_visual_k": K}
                for arm, pack in proof["arms"].items()}
        rows.append({**item, "arms": arms, "original_native_run_item": uid})
        witnesses.append({**proof, "native_stock_replay_exact": True, "both_label_receiving_guards_verified": supports})
    return rows, {**cpu, "rows": witnesses, "qwen3_deepstack_visual_indexes": source_cpu["qwen3_deepstack_visual_indexes"]}


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"] or stage["training"]
            or manifest["nominal_scoring"] != SCORING or manifest["outcomes_used_for_admission"]
            or manifest["source_input_freeze_sha256"] != SOURCE_SHA or stage["preparation_freeze_sha256"] != PREP_SHA
            or proof["gpu_requests"] or proof["model_weights_loaded"] or len(items) * len(ARMS) != COUNTS["qa"]
            or len({row["parent"] for row in items}) != 1 or Counter(item["image_order"] for item in items) != dict.fromkeys(ORDERS, 2)
            or tuple(stage["arms"]) != ARMS or stage["image_slots"] != 3 or stage["local_visual_k"] != list(LOCAL_K)
            or proof["cpu_packs"] != COUNTS["qa"] or stage["expected_counts"] != COUNTS or stage["gate_fixtures"] != fixtures(items)
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or sha(mp) != stage["manifest_sha256"] or sha(mp) != proof["manifest_sha256"] or sha(pp) != stage["processor_report_sha256"]
            or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]
            or any(not item["strict_two_numbers_only"] or any(pack["actual_visual_k"] != K
                   for pack in item["arms"].values()) for item in items)):
        raise ValueError("Frozen stock connected reciprocal QA scope or processor receipt changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, source):
    items, proof = bound_items(prep, source)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"items": items, "study_kind": STUDY, "training": False, "outcomes_used_for_admission": False,
              "source_input_freeze_sha256": SOURCE_SHA, "nominal_scoring": SCORING,
              "scope": "One optically eligible exposed parent with the original two QA and both crop orders."})
    save(pp, {**proof, "manifest_sha256": sha(mp)})
    save(sp, {"study_kind": STUDY, "training": False, "arms": ARMS, "image_slots": 3, "local_visual_k": LOCAL_K,
              "expected_counts": COUNTS, "gate_fixtures": fixtures(items), "preparation_freeze_sha256": PREP_SHA,
              "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS, "manifest_sha256": sha(mp),
              "processor_report_sha256": sha(pp)})
    snapshot = run / "snapshot"
    copytree(source / "snapshot", snapshot)
    entry = Path(__file__).resolve()
    copy2(entry, snapshot / "Qwen_vl" / entry.relative_to(entry.parents[2]))
    paths = {mp, pp, sp, prep / "freeze.json", source / "freeze.json", source / "manifest.json",
             source / "processor.json", source / "stage.json", *(p for p in snapshot.rglob("*") if p.is_file())}
    pins = {row["path"]: row for row in read(prep / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    checksum, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Connected reciprocal native QA frozen {checksum}: {COUNTS} planned; zero GPU requests", flush=True)


def summarize(order, rows):
    counts = {arm: dict(Counter(row["classes"][arm] for row in rows)) for arm in ARMS}
    own, rival, sham_rivals = (counts[arm].get(role, 0) for arm, role in ((NATIVE, "correct"), (SWAP, "other_field"),
                                                                         (SHAM, "other_field")))
    return {"crop_order": order, "questions": rows, "counts": counts, "both_native_original_gold": own == 2,
            "both_swap_exact_rival": rival == 2, "both_sham_exact_rival": sham_rivals == 2,
            "both_exact_transitions_and_sham_does_not_match": own == rival == 2 and sham_rivals < 2,
            "both_exact_transitions_and_no_sham_rivals": own == rival == 2 and sham_rivals == 0}


def report(run):
    items, qa, _, _, verified = audit.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=NATIVE)
    groups = defaultdict(list)
    for item in items:
        groups[item["image_order"]].append(item)
    rows = []
    for order in ORDERS:
        pair = groups[order]
        first, other = [qa[item["id"]] for item in pair]
        if any(first[arm][key] != other[arm][key] for arm in ARMS for key in VISUAL):
            raise ValueError("The two unchanged semantic queries did not see identical vision streams")
        scored = []
        for item in pair:
            responses = qa[item["id"]]
            classes = {arm: "incomplete" if row["truncated"] or not row["answer"].strip()
                       else qa_score.classify(item, row["answer"]) for arm, row in responses.items()}
            scored.append({**{key: val for key, val in item.items() if key != "arms"}, "classes": classes,
                           "responses": {arm: {"answer": row["answer"], "truncated": row["truncated"],
                                               "generated_tokens": row["generated_tokens"]} for arm, row in responses.items()}})
        rows.append(summarize(order, scored))
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"study_kind": STUDY, "audit": verified, "scoring": SCORING, "independent_parent_count": 1,
                  "orders": rows, "pattern_present_in_both_orders": all(
                      r["both_exact_transitions_and_sham_does_not_match"] for r in rows),
                  "strict_pattern_present_in_both_orders": all(r["both_exact_transitions_and_no_sham_rivals"] for r in rows)})
    print(f"Scored {COUNTS['qa']} audited stock reciprocal-label requests", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, PREP, SOURCE)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        checksum, *_ = panel(run)
        execute_bound(run, checksum, command(run, "worker"), command(run, "report"),
                      "Qwen3 connected reciprocal label QA", post_load_seconds=SECONDS)
