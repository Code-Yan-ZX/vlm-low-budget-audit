"""Use identical native QA and readout packets to summarize connected role labels."""

from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import tatdqa_native_connected_fields_qwen3_run as connected
from scripts.rres_roi_readout import tatdqa_native_cue_band_diagnostic as separated
from scripts.rres_roi_readout.stroke_filter_prepare import pin


RUNS = (connected.RUN, connected.TRANSCRIBE_RUN)
OUT = connected.joint.ROOT / "cpu_tatdqa_native_connected_fields_diagnostic_20261203"


def summarize(pages):
    orders = [cell for same_page in pages.values() for cell in same_page.values()]
    return {"pages": len(pages), "page_orders": len(orders),
            "both_readable_page_orders_by_arm": {arm: sum(c["transcription_classes"][arm] == "both_correct_in_order"
                                                          for c in orders) for arm in connected.ARMS},
            "both_readable_all_arms_page_orders": sum(c["all_arms_exact_dual_transcript"] for c in orders),
            "qa_classes": {arm: Counter(q["classes"][arm] for c in orders for q in c["questions"]) for arm in connected.ARMS},
            "rival_repaired_by_real_against_both_controls_with_both_readable": sum(q["real_only_fixes_rival"] for c in orders
                                                                                  if c["all_arms_exact_dual_transcript"]
                                                                                  for q in c["questions"]),
            "rival_repaired_by_real_against_both_controls_all_questions": sum(q["real_only_fixes_rival"] for c in orders
                                                                           for q in c["questions"])}


def main():
    qa, probes = [connected.audit.audit(root, panel_loader=connected.panel, require_untruncated=False,
                                        layout_reference_arm=connected.prior.LOW) for root in RUNS]
    by_id = {item["id"]: item for item in qa[0]}
    strict = set()
    manifest = []
    for item in probes[0]:
        refs = [by_id[uid] for uid in item["original_qa_ids"]]
        if len(refs) != 2 or any((row["parent"], row["image_order"], row["strict_two_numbers_only"]) !=
                                (item["parent"], item["image_order"], item["strict_two_numbers_only"]) or
                                row["armed_field_order"] != refs[0]["armed_field_order"] for row in refs):
            raise ValueError("Transcription roster changed official question identity, ordering, or eligibility")
        if item["strict_two_numbers_only"]:
            strict.add(item["parent"])
        manifest.append({**item, "armed_field_order": refs[0]["armed_field_order"]})
    all_parents, pages = separated.report(*qa[:2], manifest, probes[1])
    if len(strict) != 4 or len(pages) != 5:
        raise ValueError("The connected studies must disclose the distinct four plus one cohorts")
    OUT.mkdir(exist_ok=False)
    path = OUT / "report.json"
    save(path, {"scope": "Previously exposed development panel; both original roles and crop orders retained.",
                "same_endpoints_as_disconnected_geometry": str(separated.OUT / "freeze.json"),
                "input_audit": [qa[-1], probes[-1]], "all_parents": all_parents,
                "strict_parents": summarize({parent: cell for parent, cell in pages.items() if parent in strict}),
                "sensitivity_parent": summarize({parent: cell for parent, cell in pages.items() if parent not in strict}),
                "pages": pages})
    script = Path(copy2(__file__, OUT))
    sources = [root / filename for root in RUNS for filename in ("freeze.json", "status.json", "requests.jsonl")]
    save(OUT / "freeze.json", {"files": [pin(file) for file in [script, path, Path(separated.__file__), *sources]]})
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
