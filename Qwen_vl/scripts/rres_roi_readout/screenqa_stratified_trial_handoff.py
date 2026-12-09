"""Bind optical ScreenQA source records to their exact shared inputs for stock CPU checking."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_stratified_trial_optics as trial
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = trial.trial.ROOT / "cpu_screenqa_validation32_digit_handoff_20261203"


def stage(out):
    source, optics = trial.trial.ACQUIRED, trial.DIGIT_OUT
    source_sha, optics_sha = verify_freeze(source), verify_freeze(optics)
    report = read(optics / "report.json")
    assigned = read(optics / "shared_exact_inputs.json")
    if report["source_freeze_sha256"] != source_sha or report["outcomes_consulted"] or assigned["vlm_requests"]:
        raise ValueError("Expected the original outcome-blind and visual-only optical trial")
    original = {row["parent"]: row for row in read(source / "report.json")["pages"]}
    candidates = {row["parent"]: row for row in report["candidate_attempts"]}
    review_index = read(optics / "review/pair_index.json")
    blind_by_ids = {tuple(row["blind_ids"]): row for row in review_index["pairs"]}
    items = []
    for assignment in assigned["items"]:
        parent = assignment["parent"]
        source_row, candidate = original[parent], candidates[parent]
        fields = []
        for i, (field, target, receipt) in enumerate(zip(source_row["registered_pair"], candidate["original_number_source_probes"],
                                                          candidate["input_optical_receipts"], strict=True)):
            uid = f"{parent}/original/{i}"
            if field["question"] != assignment["original_questions"][i] or field["registered_text"] != target["printed"]:
                raise ValueError("An author question or registered printed numeral changed")
            blind_id = "TQ-" + trial.optical.PRESENT.stable(uid)[:12].upper()
            fields.append({"id": uid, "question": field["question"], "answers": field["official_aliases"],
                           "printed_number": field["registered_text"], "blind_id": blind_id,
                           "source_xyxy": target["source_digit_xyxy"], "guard_xyxy": receipt["guard_xyxy"],
                           "tight_ocr_xyxy": receipt["tight_ocr_xyxy"],
                           "low_local_exact": receipt["low_exact"], "low_context_exact": receipt["context_exact"],
                           "nominal_role": i})
        poses = assignment["shared_question_input_assignments"]
        for pose in poses:
            selected = pose["selected_original_question_index"]
            if tuple(pose["arms"]) != trial.digit.ARMS or pose["original_question_indices"] != [0, 1]:
                raise ValueError("One selected input must serve both original questions")
            pose["guard_xyxy"] = fields[selected]["guard_xyxy"]
            pose["selected_original_id"] = fields[selected]["id"]
            pose["original_ids"] = [f["id"] for f in fields]
        blind = blind_by_ids.pop(tuple(field["blind_id"] for field in fields))
        items.append({**assignment, "original_questions": fields, "optical_stratum": candidate["admission"],
                      "target_spatial_stratum": source_row["target_spatial_stratum"], "raw": source_row["source_file"],
                      "blind_pair_id": blind["blind_pair_id"], "blind_parent_id": blind["blind_parent_id"]})
    if blind_by_ids:
        raise ValueError("A published blind pair was absent from the optical assignments")
    out.mkdir(exist_ok=False)
    output = out / "shared_exact_inputs.json"
    save(output, {"items": items, "source_acquired_dir": str(source), "source_freeze_sha256": source_sha,
                  "optical_dir": str(optics), "optical_freeze_sha256": optics_sha, "blind_or_referent_review_pending": True,
                  "decoded_source_is_exposure_free_in_project_registry_only": True, "vlm_requests": 0, "outcomes_consulted": False})
    deps = [output, source / "freeze.json", optics / "freeze.json", optics / "review/pair_index.json",
            Path(copy2(__file__, out / Path(__file__).name))]
    save(out / "freeze.json", {"files": [pin(path) for path in deps]})
    print("ScreenQA shared trial input handoff", len(items), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    stage(parser.parse_args().out.resolve())
