"""Replay the six-arm source intervention on independently admitted infographics."""

from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_repair.common import read, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_worker as core
from scripts.rres_roi_readout.source_lowfail_worker import bound_asset, validate_arms
from scripts.rres_roi_readout.stvqa_transfer_worker import PROMPT_SUFFIX


STUDY = "infovqa_source_lowfail_budget96_20261202"
WINDOW = "cpu_source_lowfail_infovqa_budget96_window_20261202"
INTAKE = "cpu_source_lowfail_infovqa_budget96_intake_20261202"
BLIND = "cpu_source_lowfail_infovqa_budget96_blind_20261202"
PREP = "cpu_source_lowfail_infovqa_budget96_positions_20261202_v2"
RUN = "source_lowfail_infovqa_budget96_20261202"
ARMS, CROPS, SECONDS = core.ARMS, core.CROPS, core.SECONDS
NATIVE, TOPIC, LOW, SOURCE, INSIDE, OUTSIDE = ARMS
BANDS = ("strict_geometry", "other_geometry")
WINDOW_PIN = "d592444f1ab80191515e71fbdabf94389415d5e7b165f286fce52c21e62bcebb"
audit_rows, request_schedule = core.audit_rows, core.request_schedule


def load_manifest(prep):
    prep_pin = verify_freeze(prep)
    manifest = prep / "manifest.json"
    window = prep.parent / WINDOW
    intake, blind = (prep.parent / name for name in (INTAKE, BLIND))
    intake_file, blind_file = intake / "private_index.json", blind / "merged_review.json"
    pins = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    required = (manifest, window / "window.json", window / "freeze.json", intake / "freeze.json",
                intake_file, blind / "freeze.json", blind_file)
    if any(pins.get(path) != sha(path) for path in required):
        raise ValueError("Source preparation is missing a frozen lineage dependency")
    dataset = read(manifest)
    if (dataset["study_kind"] != STUDY or dataset["arms"] != list(ARMS) or dataset["vlm_requests"] != 0
            or dataset["training"] or dataset["window_freeze_sha256"] != WINDOW_PIN
            or sha(window / "freeze.json") != WINDOW_PIN
            or dataset["intake_freeze_sha256"] != sha(intake / "freeze.json")
            or dataset["blind_freeze_sha256"] != sha(blind / "freeze.json")):
        raise ValueError("Infographic preparation is outside the prospectively frozen lineage")
    registered = {row["id"]: row for row in read(window / "window.json")["items"]}
    physical = read(intake_file)["items"]
    reviews = read(blind_file)["decisions"]
    decisions = {row["candidate_id"]: row for row in reviews}
    if ({row["candidate_id"] for row in physical} != decisions.keys()
            or len(decisions) != len(physical) or len(registered) != 76 or not physical):
        raise ValueError("Blind roster does not match the exposure-screened intake")
    accepted = [(row, decisions[row["candidate_id"]]) for row in physical
                if decisions[row["candidate_id"]]["status"] == "accept"]
    if [row["id"] for row, _ in accepted] != [row["id"] for row in dataset["items"]]:
        raise ValueError("Prepared roster does not include every blind acceptance in the frozen order")
    items = {}
    for item, (original, decision) in zip(dataset["items"], accepted, strict=True):
        uid = item["id"]
        locked = registered[uid]
        unchanged = ("parent", "source_wh", "source_encoded_sha256", "question", "answers", "layout",
                     "ocr_annotation_id", "ocr_bbox_xywh", "strict_geometry_flag", "historical_fingerprint_scan_known")
        band = BANDS[0] if locked["strict_geometry_flag"] else BANDS[1]
        if (any(item[key] != original[key] or item[key] != locked[key] for key in unchanged)
                or item["blind_referent"] != {**decision, "decision": "accept"}
                or item["raw"] != original["raw"] or item["raw"]["wh"] != item["source_wh"]
                or item["raw"]["sha256"] != item["source_encoded_sha256"]
                or item["height_band"] != band or len(item["answers"]) != 1
                or item["answers"] != item["original_answer_aliases"] or not item["answers"][0].strip()
                or item["prompt"] != item["question"] + PROMPT_SUFFIX
                or item["topic_upsampled"] is not bool(question_hints(item["question"])["text_readout"])):
            raise ValueError(f"Official identity, blind referent, or original task changed at {uid}")
        if not item["stroke_ring_grid"]["physics_qualified"]:
            continue
        arms = item["arms"]
        validate_arms({**item, "arms": {arm: arms[arm] for arm in core.anchor.ARMS}})
        base = arms[NATIVE]["views"][0]
        h = item["source_wh"][1]
        glyph = item["ocr_bbox_xywh"][3]
        if (base["requested_pixels"] != 96 * 784 or not 80 <= item["native_visual_k"] <= 91
                or item["native_visual_k"] != locked["native"]["actual_visual_k"]
                or not isclose(item["glyph_height_native"], glyph * base["wh"][1] / h, abs_tol=1e-7)
                or not isclose(item["glyph_height_context"], glyph * item["context_fit_wh"][1] / h, abs_tol=1e-7)
                or set(arms) != set(ARMS)
                or any(spec["views"][0] != arms[LOW]["views"][0]
                       or spec["grid_thw"] != arms[LOW]["grid_thw"]
                       or spec["actual_visual_k"] != arms[LOW]["actual_visual_k"]
                       or spec["views"][1]["grid"] != [1, 8, 8] for spec in (arms[arm] for arm in CROPS))):
            raise ValueError(f"Measured whole or crop geometry differs from the frozen comparison at {uid}")
        for spec in arms.values():
            for view in spec["views"]:
                bound_asset(view, prep, pins)
        items[uid] = {**item, "raw_path": str(bound_asset(item["raw"], prep, pins))}
    band_counts = Counter(row["height_band"] for row in items.values())
    if set(band_counts) != set(BANDS) or len(items) != len({row["parent"] for row in items.values()}):
        raise ValueError("The admitted cross-domain roster needs both fixed geometry groups and unique parents")
    gates = [min((uid for uid, item in items.items() if item["height_band"] == band),
                 key=lambda uid: core.selection_key(f"infovqa/{band}/{uid}")) for band in BANDS]
    panel = {"study_kind": STUDY, "manifest_sha256": sha(manifest), "source_freeze_sha256": prep_pin,
             "parents": len(items), "blind_accepted_before_physics": len(accepted), "window_parents": len(registered),
             "by_height_band": dict(band_counts), "gate_ids": gates, "arms": list(ARMS), "nominal_native_k": 96,
             "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def load_inputs(prep, run):
    return core.load_inputs(prep, run, roster_loader=load_manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    action = core.run if args.run else core.preflight
    action(args.prep_dir.resolve(strict=True), args.out.resolve(), roster_loader=load_manifest)
