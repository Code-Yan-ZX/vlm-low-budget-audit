"""Join faithful ordinal transcription and native original-question runs by physical input."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as digit
from scripts.rres_roi_readout import infovqa_field_factorial_run as numeric
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as standard
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_joint_digit_transcribe_run as transcribe
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUTPUT = joint.ROOT / "cpu_tatdqa_joint_digit_diagnostic_20261203"
SOURCE_RUNS = (joint.SOURCE, joint.RUN, transcribe.RUN)


def register(out):
    if any((run / "requests.jsonl").exists() for run in SOURCE_RUNS[1:]):
        raise ValueError("Joint analysis can only be registered before either new ledger exists")
    out.mkdir(exist_ok=False)
    script = Path(copy2(__file__, out / Path(__file__).name))
    stores = [run / "freeze.json" for run in SOURCE_RUNS]
    protocol = out / "protocol.json"
    save(protocol, {"scope": "All 12 previously exposed financial-report parents, two orders, two original questions",
                    "source_freezes": {str(path): sha(path) for path in stores},
                    "fixed_code_sha256": sha(script),
                    "identity": "Live packed pixels and four visual streams must match both original questions and the ordinal probe",
                    "endpoints": ["Both values transcribed in physical order", "Both readable with an exact rival QA answer",
                                  "Same original question gives exact rival QA answer with both readable in both crop orders",
                                  "Rival answer after one restored value becomes correct, stays rival, or changes otherwise when both are restored"],
                    "interpretation": "Access via a separate ordinal prompt on the same visual input. Descriptive conditioning keeps all 24 page-orders visible."})
    save(out / "freeze.json", {"files": [pin(path) for path in [script, protocol, *stores]]})
    print(verify_freeze(out), flush=True)


def answer_class(item, reply):
    if reply["truncated"] or not reply["answer"].strip():
        return "incomplete"
    return digit.classify(item, reply["answer"])


def joined_pages(single_items, singles, joint_items, pairs, transcript_items, transcripts):
    single_rivals = {(item["parent"], item["original_id"], item["image_order"]): item for item in single_items
                     if item["selected_original_id"] != item["original_id"]}
    qa_items = {item["id"]: item for item in joint_items}
    visited = set()
    pages = defaultdict(dict)
    for cell in transcript_items:
        parent, order = cell["parent"], cell["order"]
        raw = transcripts[cell["id"]][transcribe.ARM]
        expected = [numeric.numeric(value, "") for value in cell["ordered_printed_values"]]
        accessible = (not raw["truncated"] and transcribe.parse(raw["answer"]) == expected)
        if order in pages[parent] or expected[0] is None or expected[1] is None or expected[0] == expected[1]:
            raise ValueError(f"Invalid parent/order or printed numeral pair at {cell['id']}")
        questions = []
        for uid in cell["source_joint_qa_ids"]:
            item = qa_items[uid]
            own_id = item["original_id"]
            real = pairs[uid][joint.REAL]
            single = single_rivals[parent, own_id, order]
            if (item["parent"] != parent or item["image_order"] != order or uid in visited
                    or item["armed_field_order"] != cell["ordered_original_ids"]
                    or item["arms"][joint.REAL] != cell["arms"][transcribe.ARM]
                    or any(real[key] != raw[key] for key in (*transcribe.VISUAL, *joint.VISION))
                    or single["selected_original_id"] != next(fid for fid in cell["ordered_original_ids"] if fid != own_id)):
                raise ValueError(f"Live matched visual identity or original question binding differs at {uid}")
            visited.add(uid)
            question = {"id": own_id, "question": item["question"], "single_rival_request_id": single["id"],
                        "single_rival_answer": singles[single["id"]][joint.SOURCE_REAL]["answer"],
                        "single_rival_class": answer_class(single, singles[single["id"]][joint.SOURCE_REAL]),
                        "joint_answers": {arm: entry["answer"] for arm, entry in pairs[uid].items()},
                        "joint_classes": {arm: answer_class(item, entry) for arm, entry in pairs[uid].items()}}
            questions.append(question)
        if {q["id"] for q in questions} != set(cell["ordered_original_ids"]) or len(questions) != 2:
            raise ValueError(f"Missing one official question for {cell['id']}")
        pages[parent][order] = {"exact_dual_transcript": accessible, "transcript": raw["answer"],
                                "transcript_truncated": raw["truncated"], "questions": questions}
    if len(pages) != 12 or visited != set(qa_items) or any(set(orders) != set(joint.ORDERS) for orders in pages.values()):
        raise ValueError("The join must retain all 12 pages, 24 page-orders and 48 original-question cases")
    return dict(pages)


def summarize(pages):
    readable_parents, persistent = [], {}
    readable_cells = 0
    tables = {access: {"qa": Counter(), "single_rival_to_joint": Counter()} for access in ("both_transcribed", "others")}
    for parent, orders in pages.items():
        rival_questions = []
        for cell in orders.values():
            accessible = cell["exact_dual_transcript"]
            readable_cells += accessible
            table = tables["both_transcribed" if accessible else "others"]
            rivals = {question["id"] for question in cell["questions"] if question["joint_classes"][joint.REAL] == "other_field"}
            rival_questions.append(rivals if accessible else set())
            for question in cell["questions"]:
                release = question["joint_classes"][joint.REAL]
                table["qa"][release] += 1
                if question["single_rival_class"] == "other_field":
                    table["single_rival_to_joint"][release] += 1
        if all(cell["exact_dual_transcript"] for cell in orders.values()):
            readable_parents.append(parent)
        repeat = sorted(set.intersection(*rival_questions))
        if repeat:
            persistent[parent] = repeat
    return {"parents": len(pages), "page_orders": 2 * len(pages), "both_readable_page_orders": readable_cells,
            "both_readable_parents_both_orders": readable_parents, "persistent_rival_while_readable": persistent,
            "by_transcription": tables}


def run(out):
    definition = verify_freeze(out)
    if sha(Path(__file__)) != read(out / "protocol.json")["fixed_code_sha256"] or (out / "report.json").exists():
        raise ValueError("Scoring code changed or the original diagnostic already exists")
    panels = (joint.original.panel, joint.panel, transcribe.panel)
    arms = (joint.SOURCE_LOW, joint.LOW, transcribe.ARM)
    records = [standard.audit(root, panel_loader=panel, require_untruncated=False, layout_reference_arm=arm)
               for root, panel, arm in zip(SOURCE_RUNS, panels, arms, strict=True)]
    pages = joined_pages(*(entry for record in records for entry in record[:2]))
    summary = summarize(pages)
    save(out / "report.json", {"definition_sha256": definition, "audit": [record[-1] for record in records],
                               "summary": summary, "pages": pages, "training": False, "scoring_gpu_requests": 0})
    print(summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--score", action="store_true")
    args = parser.parse_args()
    (register if args.register else run)(args.out.resolve())


if __name__ == "__main__":
    main()
