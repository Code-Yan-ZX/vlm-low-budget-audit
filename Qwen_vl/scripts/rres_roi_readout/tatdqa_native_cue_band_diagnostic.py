"""Compare visual-label restoration on the exact packets used for numeral transcription."""

from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
import sys

from scripts.rres_repair.common import save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as band
from scripts.rres_roi_readout.tatdqa_joint_digit_diagnostic import answer_class
from scripts.rres_roi_readout.tatdqa_joint_digit_transcribe_run import VISUAL
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = band.joint.ROOT / "cpu_tatdqa_native_cue_band_diagnostic_20261203"
RUNS = (band.RUN, band.TRANSCRIBE_RUN)
CONTROLS = (band.LOW, band.SHAM)


def report(qa_items, qa, probes, transcriptions):
    pairs = defaultdict(list)
    for item in qa_items:
        pairs[item["parent"], item["image_order"]].append(item)
    pages = defaultdict(dict)
    for probe in probes:
        parent, order = probe["parent"], probe["image_order"]
        items = pairs.pop((parent, order))
        if len(items) != 2 or order in pages[parent]:
            raise ValueError("Expected two original questions at each exposed parent and image order")
        raw = transcriptions[probe["id"]]
        classes = {arm: "incomplete" if raw[arm]["truncated"] or not raw[arm]["answer"].strip()
                   else band.transcription_class(probe, raw[arm]["answer"]) for arm in band.ARMS}
        both_readable = all(label == "both_correct_in_order" for label in classes.values())
        questions = []
        for item in items:
            answers = qa[item["id"]]
            if (item["arms"] != probe["arms"] or item["armed_field_order"] != probe["armed_field_order"]
                    or any(answers[arm][key] != raw[arm][key] for arm in band.ARMS for key in (*VISUAL, *band.joint.VISION))):
                raise ValueError(f"Different pixels or vision features with QA and ordinal probe at {item['id']}")
            qa_classes = {arm: answer_class(item, answers[arm]) for arm in band.ARMS}
            both_controls_rival = all(qa_classes[arm] == "other_field" for arm in CONTROLS)
            questions.append({"original_id": item["original_id"], "question": item["question"], "classes": qa_classes,
                              "answers": {arm: answers[arm]["answer"] for arm in band.ARMS},
                              "real_only_fixes_rival": both_controls_rival and qa_classes[band.REAL] == "correct"})
        pages[parent][order] = {"transcription_classes": classes, "all_arms_exact_dual_transcript": both_readable,
                                "questions": questions}
    if pairs or len(pages) != 5 or any(set(orders) != set(band.joint.ORDERS) for orders in pages.values()):
        raise ValueError("Incomplete registered five-page label-band panel")
    cells = [cell for orders in pages.values() for cell in orders.values()]
    summary = {"registered_pages": len(pages), "registered_page_orders": len(cells), "registered_question_orders": 2 * len(cells),
               "both_values_readable_in_all_arms_page_orders": sum(cell["all_arms_exact_dual_transcript"] for cell in cells),
               "readable_page_orders_by_arm": {arm: sum(c["transcription_classes"][arm] == "both_correct_in_order" for c in cells)
                                                for arm in band.ARMS},
               "original_question_transitions": {control: Counter(q["classes"][control] + "->" + q["classes"][band.REAL]
                                                                   for cell in cells for q in cell["questions"])
                                                 for control in CONTROLS},
               "fixed_rival_against_both_controls_with_all_arms_readable": sum(q["real_only_fixes_rival"] for c in cells
                                                                             if c["all_arms_exact_dual_transcript"]
                                                                             for q in c["questions"]),
               "fixed_rival_same_q_both_orders_with_all_arms_readable": {parent: sorted(set.intersection(*(
                   {q["original_id"] for q in cell["questions"] if cell["all_arms_exact_dual_transcript"] and q["real_only_fixes_rival"]}
                   for cell in orders.values()))) for parent, orders in pages.items()}}
    return summary, dict(pages)


def main():
    snapshot = OUT / Path(__file__).name
    if sys.argv[1:] == ["--register"]:
        if any((root / "requests.jsonl").exists() for root in RUNS):
            raise ValueError("Scoring must be registered before the first model request")
        OUT.mkdir(exist_ok=False)
        copy2(__file__, snapshot)
        save(OUT / "freeze.json", {"files": [pin(path) for path in [snapshot, *(root / "freeze.json" for root in RUNS)]]})
        print(verify_freeze(OUT), flush=True)
        return
    if sys.argv[1:] != ["--score"] or sha(snapshot) != sha(__file__) or (OUT / "report.json").exists():
        raise ValueError("Run the frozen analysis once with --score after --register")
    digest = verify_freeze(OUT)
    qa, probe = [band.audit.audit(root, panel_loader=band.panel, require_untruncated=False, layout_reference_arm=band.LOW)
                 for root in RUNS]
    summary, pages = report(*qa[:2], *probe[:2])
    save(OUT / "report.json", {"definition_sha256": digest, "source_audits": [qa[-1], probe[-1]], "summary": summary, "pages": pages,
                               "scope": "Exposed development parents; ordinal access is an independently prompted, descriptive probe"})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
