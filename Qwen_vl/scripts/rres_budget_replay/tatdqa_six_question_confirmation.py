"""Materialize a source-report-disjoint six-question confirmation workload on CPU."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from shutil import copy2
import sys
from zipfile import ZipFile

from scripts.rres_budget_replay import tatdqa_six_question_score as score
from scripts.rres_budget_replay import tatdqa_six_question_sessions as workload
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze


ROOT = workload.OUT.parent
OUT = ROOT / "cpu_tatdqa_six_question_confirmation_20261203"
SCORE_PIN = "3b79b4a2106eed7addfffc45cd709cbae78d1865f6416c890af6a5c0750d1d92"
RESERVE_COUNTS = {"mixed": 32, "all_native": 4, "all_high": 2}
SELECT_COUNTS = {"mixed": 16, "all_native": 4, "all_high": 2}


def source_inputs():
    if verify_freeze(workload.OUT) != score.WORKLOAD_SHA or verify_freeze(score.OUT) != SCORE_PIN:
        raise ValueError("The original six-question reservation or scoring contract changed")
    if any(sha(Path(module.__file__)) != sha(folder / Path(module.__file__).name)
           for module, folder in ((workload, workload.OUT / "snapshot"), (score, score.OUT))):
        raise ValueError("The workload helpers must exactly match their previous CPU snapshots")
    receipt = read(workload.DEV / "release_receipt.json")
    if receipt != {"url": workload.PUBLISHER, "files": workload.SOURCE_PINS} or any(
        sha(workload.DEV / name) != digest for name, digest in workload.SOURCE_PINS.items()
    ):
        raise ValueError("The original publisher input changed")
    reserve_path = workload.OUT / "confirmation_reserve.json"
    reserve = read(reserve_path)
    rows = reserve["items"]
    if (reserve["true_input_pixels_saved"] or reserve["qa_results_read"]
            or Counter(r["stratum"] for r in rows) != RESERVE_COUNTS
            or len({r["source_report"] for r in rows}) != len(rows)):
        raise ValueError("The outcome-blind, report-disjoint reserve has changed")
    pilot = list(read(workload.OUT / "manifest.json")["items"].values())
    for field in ("source_report", "source_rgb_dimensions_sha256", "pdf_sha256"):
        if {r[field] for r in pilot} & {r[field] for r in rows}:
            raise ValueError(f"The original reservation overlaps the pilot in {field}")
    pairs = {r["doc"]["uid"]: r for r in read(workload.DEV / "tatdqa_dataset_dev.json")}
    for row in rows:
        uid = row["id"]
        authored = pairs[uid]
        ids = [f"TATDQA_DEV:{q['uid']}" for q in authored["questions"]]
        original = [q["question"] for q in authored["questions"]]
        if (row["source_report"] != authored["doc"]["source"] or ids != [q["id"] for q in row["questions"]]
                or original != [q["question"] for q in row["questions"]] or len(set(ids)) != 6
                or row["rank_sha256"] != workload.rank(f"confirmation/{row['stratum']}", uid)[0]
                or row["chronologies"] != {kind: [q["id"] for q in order] for kind, order in workload.cases(row).items()}):
            raise ValueError(f"The reserved author event linkage changed: {uid}")
    return rows, pairs, pilot


def select(rows):
    reserved = {}
    for stratum, count in SELECT_COUNTS.items():
        candidates = sorted((row for row in rows if row["stratum"] == stratum), key=lambda r: r["rank_sha256"])
        for row in candidates[:count]:
            reserved[row["id"]] = row | {"questions": [q | {"prompt": score.prompt_for(q["question"])} for q in row["questions"]]}
    picked = list(reserved.values())
    remaining = [row for row in rows if row["id"] not in reserved]
    if Counter(row["stratum"] for row in picked) != SELECT_COUNTS or len(remaining) != 16:
        raise ValueError("The fixed verification cohort could not be isolated from its reserve")
    return picked, remaining


def audit_events(out, selected, cases):
    expected = {f"{row['id']}/{order}": uids for row in selected for order, uids in row["chronologies"].items()}
    if set(cases) != set(expected) or len(cases) != 38:
        raise ValueError("A frozen chronological session is missing or duplicated")
    targets = read(out / "targets_private.json")
    for uid, row in cases.items():
        ids = []
        for event in row["events"]:
            path = out / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError(f"Event packet bytes changed: {uid}")
            payload = read(path)
            if (set(payload) != {"id", "question", "prompt", "stock_action"}
                    or payload["prompt"] != score.prompt_for(payload["question"])):
                raise ValueError(f"The delivered prompt is not an outcome-blind author input: {uid}")
            ids.append(payload["id"])
        if ids != expected[uid] or len(ids) != 6 or not set(ids) <= set(targets):
            raise ValueError(f"The frozen event order or private grading map changed: {uid}")
    if len(targets) != 132 or set().union(*(set(ids) for ids in expected.values())) != set(targets):
        raise ValueError("Only the 132 selected author questions may have grading references")


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize
    from qwen_vl_utils import vision_process

    rows, pairs, pilot = source_inputs()
    selected, remaining = select(rows)
    if any(workload.runner.geometry(row["source_wh"], smart_resize) != row["geometry"] for row in rows):
        raise ValueError("Reserved stock input geometry did not reproduce")
    questions = {uid: row["questions"] for uid, row in pairs.items()}
    out.mkdir(parents=True)
    with ZipFile(workload.DEV / "tatdqa_docs_dev.zip") as archive:
        cases = workload.write_panel(out, archive, selected, remaining, questions)
    audit_events(out, selected, cases)
    source_manifest = read(out / "manifest.json")
    source_manifest["confirmation_parents"] = source_manifest.pop("pilot_parents")
    source_manifest["confirmation_policy"] = source_manifest.pop("pilot_policy")
    save(out / "manifest.json", source_manifest)
    workload.cpu_preflight(out, cases)
    report = {
        "scope": "CPU-only preparation from the preregistered 38-page reserve. Selection is the first 16 mixed pages by the original rank and all six same-grid controls. No re-ranking based on answers.",
        "inputs": {"original_workload_freeze": score.WORKLOAD_SHA, "publisher_evaluator_freeze": SCORE_PIN},
        "pilot_and_confirmation_disjoint": {key: not bool({r[key] for r in pilot} & {r[key] for r in selected})
                                              for key in ("source_report", "pdf_sha256", "source_rgb_dimensions_sha256")},
        "selected": workload.geometry_census(selected), "unused_reserve": workload.geometry_census(remaining),
        "registered_chronologies": dict(Counter(r["chronology"] for r in cases.values())),
        "distinct_qa": 132, "events_per_chronology": 6, "chronology_events": 6 * len(cases),
        "cpu_packets": read(out / "cpu_preflight.json")["cpu_packets"], "read_pilot_inference_outputs": False,
        "training": False, "weights_loaded": False, "gpu_requests": 0,
        "runtime_note": "Event and input schema match six-question runner. The pilot hard-coded census is different. No cache capacities, runtime launch or scorer changes are issued here.",
        "independence_note": "Source reports are disjoint from the pilot and the recorded project source exclusions, but selected reports appear in official TRAIN. Base-model training exposure is unknown.",
    }
    save(out / "feasibility.json", report)
    snapshot = out / "snapshot"
    snapshot.mkdir()
    for source in (__file__, workload.__file__, score.__file__, workload.locator.__file__, workload.runner.__file__, vision_process.__file__):
        copy2(source, snapshot / Path(source).name)
    copy2(Path(__file__).resolve().parents[3] / "docs/RESEARCH_CURRENT.md", snapshot / "RESEARCH_CURRENT.md")
    upstream = {
        workload.OUT / "manifest.json", workload.OUT / "confirmation_reserve.json", workload.OUT / "freeze.json", score.OUT / "freeze.json",
        workload.DEV / "release_receipt.json", *(workload.DEV / name for name in workload.SOURCE_PINS),
        *(path.resolve() for path in MODEL.iterdir() if path.suffix == ".json" and path.is_file()),
    }
    paths = upstream | {p for p in out.rglob("*") if p.is_file()}
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p), "size": p.stat().st_size} for p in sorted(paths)]})
    digest = verify_freeze(out)
    status(out, "cpu_prepared", freeze_sha256=digest, selected_parents=len(selected), selected_chronologies=len(cases),
           gpu_requests=0, inference_launched=False, training=False)
    print(digest, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out.resolve())
