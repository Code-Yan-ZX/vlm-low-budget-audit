"""Replay fixed-footprint InfographicVQA residual controls through the stock encoder."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.rres_repair.common import read, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_worker as core
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_worker as external
from scripts.rres_roi_readout import stroke_ring_worker as ring
from scripts.rres_roi_readout.source_lowfail_worker import bound_asset


STUDY = "infovqa_source_lowfail_budget96_reciprocal_residual_20261202"
PREP = "cpu_source_lowfail_infovqa_budget96_residual_20261202"
RUN = "source_lowfail_infovqa_residual_20261202"
PREP_PIN = "02c96f7118ff3a13b5f51e100e60a1b062a4955e396cde14b29866971fb0fe91"
MIN_RELOCATED_SHARE = .75
LOW, SOURCE = external.LOW, external.SOURCE
RESTORE, SHAM_RESTORE = "target_true_restore", "target_permuted_restore"
REMOVE, SHAM_REMOVE = "target_true_remove", "target_permuted_remove"
ARMS = (LOW, SOURCE, RESTORE, SHAM_RESTORE, REMOVE, SHAM_REMOVE)
BANDS, SECONDS = external.BANDS, core.SECONDS
request_schedule = core.request_schedule


def load_manifest(prep):
    prep_pin = verify_freeze(prep)
    document = read(prep / "manifest.json")
    original_dir = prep.parent / external.PREP
    originals, reference = external.load_manifest(original_dir)
    if (prep_pin != PREP_PIN or document["study_kind"] != STUDY or document["arms"] != list(ARMS)
            or document["training"] or document["vlm_requests"] != 0
            or document["original_panel_freeze_sha256"] != reference["source_freeze_sha256"]
            or document["original_panel_sha256"] != reference["manifest_sha256"]
            or [item["id"] for item in document["items"]] != list(originals)):
        raise ValueError("The residual study did not preserve all independent qualified pairs")
    pins = {Path(row["path"]): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    items = {}
    for item in document["items"]:
        uid, audit = item["id"], item["residual_spatial_control"]
        original = originals[uid]
        arms = item["arms"]
        low = arms[LOW]
        energy, changed = audit["rgb_squared_difference"], audit["changed_pixels"]
        if (any(item[key] != original[key] for key in ("parent", "question", "prompt", "raw", "answers", "layout",
                "height_band", "historical_fingerprint_scan_known"))
                or any(arms[arm] != original["arms"][arm] for arm in (LOW, SOURCE))
                or audit["tight_roi_xyxy"] != original["layout"]["target_xyxy"]
                or not audit["signed_forward_reverse_exact"] or not audit["patch_and_footprint_exact"]
                or not audit["no_clipping_in_both_directions"] or not energy or set(arms) != set(ARMS)):
            raise ValueError(f"Residual source identity, footprint or reciprocal support changed at {uid}")
        for arm in ARMS:
            spec = arms[arm]
            if (spec["views"][0] != low["views"][0]
                    or {key: value for key, value in spec.items() if key != "views"}
                    != {key: value for key, value in low.items() if key != "views"}):
                raise ValueError(f"A residual changed the receiving layout at {uid}/{arm}")
            for view in spec["views"]:
                bound_asset(view, prep, pins)
            if arm not in (LOW, SOURCE):
                evidence = audit["arms"][arm]
                if (evidence["rgb_sha256"] != spec["views"][1]["rgb_sha256"]
                        or evidence["source_low_rgb_squared_difference"] != energy or evidence["changed_pixels"] != changed
                        or evidence["changed_outside_tight_pixels"] or evidence["clipped_values"]):
                    raise ValueError(f"A residual dose or support does not match the CPU proof at {uid}/{arm}")
        items[uid] = {**item, "raw_path": original["raw_path"]}
    gates = [min((uid for uid, item in items.items() if item["height_band"] == band),
                 key=lambda uid: core.selection_key(f"infovqa-residual/{band}/{uid}")) for band in BANDS]
    panel = {"study_kind": STUDY, "manifest_sha256": sha(prep / "manifest.json"), "source_freeze_sha256": prep_pin,
             "parents": len(items), "blind_accepted_before_physics": reference["blind_accepted_before_physics"],
             "window_parents": reference["window_parents"], "nominal_native_k": 96,
             "by_height_band": dict(Counter(row["height_band"] for row in items.values())),
             "gate_ids": gates, "arms": list(ARMS),
             "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def verify_layout(uid, rows, item, *, live):
    ring.verify_layout(uid, rows, live=live)


def load_inputs(prep, run):
    return core.load_inputs(prep, run, roster_loader=load_manifest, layout_audit=verify_layout)


def audit_rows(item, rows, expected, kind):
    core.audit_rows(item, rows, expected, kind, layout_audit=verify_layout)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    action = core.run if args.run else core.preflight
    action(args.prep_dir.resolve(strict=True), args.out.resolve(), roster_loader=load_manifest, layout_audit=verify_layout)
