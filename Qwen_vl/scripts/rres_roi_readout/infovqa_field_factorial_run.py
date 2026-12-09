"""Freeze, execute, and audit numeric–label interventions on InfographicVQA."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import re
from shutil import copy2
from statistics import mean
import subprocess
import unicodedata

import numpy as np

from scripts.rres_merger_crossover.launch import SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_prepare as prep
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.stvqa_transfer_report import anls


RUN = prep.ROOT / "infovqa_field_factorial_val_qwen3_20261202"
REFERENCE = prep.ROOT / "source_lowfail_infovqa_qwen3_20261202"
MODULE = "scripts.rres_roi_readout.infovqa_field_factorial_run"
PROTOCOL = "rres_roi_infovqa_field_factorial_20261202.md"
SECONDS = 720
LOW, VALUE, LABEL, BOTH, SOURCE = ARMS = prep.ARMS
NATURAL_NUMBER = re.compile(
    r"([+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?:\s*(%|percent|thousand|million|billion)s?)?"
)
PRINTED_DATE = re.compile(r"\d{1,4}\.\d{1,2}\.\d{2,4}")


def gate_fixtures(items):
    return [[item["id"], arm] for item, arm in zip(items[:2], (LOW, LABEL))]


def panel(run):
    digest = verify_freeze(run)
    manifest_path, proof_path, stage_path = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (manifest_path, proof_path, stage_path))
    items = manifest["items"]
    if (not items or len({row["id"] for row in items}) != len(items)
            or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
            or manifest["study_kind"] != stage["study_kind"] or stage["study_kind"] != prep.STUDY
            or manifest["training"] or stage["training"] or proof["gpu_requests"]
            or tuple(stage["arms"]) != ARMS or tuple(manifest["arms"]) != ARMS
            or sha(manifest_path) != stage["manifest_sha256"] or sha(proof_path) != stage["processor_report_sha256"]
            or proof["manifest_sha256"] != stage["manifest_sha256"]
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["gate_fixtures"] != gate_fixtures(items) or proof["cpu_packs"] != len(items) * len(ARMS)
            or stage["expected_counts"] != {"gate": 2 * len(gate_fixtures(items)), "qa": proof["cpu_packs"]}):
        raise ValueError("The frozen factorial panel or exact processor receipts changed")
    return digest, stage, items, proof, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), action]


def freeze(run, intake, blind):
    items, files = prep.prepare_qwen3(intake, blind, run)
    if not items:
        raise ValueError(f"No blind-admitted physical factorial. See {run / 'qualification.json'}")
    reference = verify_freeze(REFERENCE)
    stage = run / "stage.json"
    data_pin = sha(run / "manifest.json")
    save(stage, {"study_kind": prep.STUDY, "training": False, "arms": ARMS, "gate_fixtures": gate_fixtures(items),
                 "manifest_sha256": data_pin, "processor_report_sha256": sha(run / "processor.json"),
                 "preparation_freeze_sha256": sha(run / "qualification.json"), "checkpoint_reference_freeze_sha256": reference,
                 "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS,
                 "expected_counts": {"gate": 2 * len(gate_fixtures(items)), "qa": len(items) * len(ARMS)}})
    snapshot = run / "snapshot/Qwen_vl"
    metric = snapshot.parent / "metric"
    nav = snapshot.parent / "navigation"
    metric.mkdir(parents=True)
    nav.mkdir()
    docs = SOURCE_ROOT.parent / "docs"
    files.update({stage, RENDERER, REFERENCE / "freeze.json"})
    files.update(Path(copy2(docs / name, nav / name)) for name in (PROTOCOL, "RESEARCH_CURRENT.md"))
    files.update(Path(copy2(path, metric / path.name)) for path in (REFERENCE / "snapshot/metric").iterdir() if path.is_file())
    entry = SOURCE_ROOT / "scripts/rres_roi_readout/infovqa_field_factorial_run.py"
    for path in sorted(local_sources([entry])):
        target = snapshot / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(worker.qwen3.MODEL) or "/site-packages/" in row["path"]}
    pins.update({str(path): pin(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, _, _, _, _ = panel(run)
    subprocess.run(command(run, "--cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Frozen Qwen3 field factorial {digest} with {len(items)} requests per arm", flush=True)
    return digest


def numeric(answer, question):
    text = unicodedata.normalize("NFKC", answer).casefold().strip().replace("−", "-")
    if text.endswith("."):
        text = text[:-1].rstrip()
    if PRINTED_DATE.fullmatch(text):
        return tuple(int(part) for part in text.split(".")), "dot_separated_date"
    if match := NATURAL_NUMBER.fullmatch(text):
        value, unit = match.groups()
        q = question.casefold()
        if unit in ("%", "percent") and ("percent" in q or "%" in q):
            unit = None
        if unit in ("thousand", "million", "billion") and unit in q:
            unit = None
        return Decimal(value.replace(",", "")), unit
    return None


def score_item(item, family):
    question = item["question"]
    answers = {arm: row["answer"] for arm, row in family.items()}
    numeric_refs = {numeric(alias, question) for alias in item["answers"]}
    numeric_refs.discard(None)
    printed = numeric(item["printed_number"], question)
    if printed is None or printed not in numeric_refs:
        raise ValueError(f"The printed value and authors' aliases disagree at {item['id']}")
    alternatives = {numeric(value["printed"], question) for value in item["other_printed"]} - numeric_refs - {None}
    classes = {}
    for arm, answer in answers.items():
        value = numeric(answer, question)
        classes[arm] = "correct" if value in numeric_refs else "other_field" if value in alternatives else "other"
    changed = {f"{a}_to_{b}": [classes[a], classes[b]] for a, b in ((LOW, LABEL), (LOW, VALUE), (VALUE, BOTH), (LABEL, BOTH))}
    result = {key: item[key] for key in ("id", "parent", "original_id", "question", "answers", "printed_number",
              "other_printed", "asked_label", "case_type", "view_id", "own_local_scope", "layout")}
    return {**result, "value_type": "dot_separated_date" if printed[1] == "dot_separated_date" else "decimal",
            "predictions": answers, "classes": classes, "transitions": changed,
            "anls": {arm: anls(answer, item["answers"]) for arm, answer in answers.items()},
            "truncated": {arm: row["truncated"] for arm, row in family.items()}}


def summary(rows):
    parents = defaultdict(list)
    for row in rows:
        parents[row["parent"]].append(row)
    if not parents:
        return {"parents": 0, "questions": 0}
    arm_scores = {arm: Counter(row["classes"][arm] for row in rows) for arm in ARMS}
    contrasts = {}
    for a, b in ((LOW, LABEL), (LOW, VALUE), (VALUE, BOTH), (LABEL, BOTH), (LOW, SOURCE)):
        values = np.array([mean(int(r["classes"][b] == "correct") - int(r["classes"][a] == "correct") for r in group)
                           for group in parents.values()])
        draws = np.random.default_rng(20261202).integers(0, len(values), size=(20000, len(values)))
        interval = np.quantile(values[draws].mean(axis=1), [.025, .975])
        transitions = Counter(f"{r['classes'][a]}->{r['classes'][b]}" for r in rows)
        contrasts[f"{a}_to_{b}"] = {"parent_equal_numeric_accuracy_delta_pp": 100 * float(values.mean()),
                                    "ci95_pp": [100 * float(x) for x in interval],
                                    "question_transitions": transitions}
    return {"parents": len(parents), "questions": len(rows), "arm_classes": arm_scores, "contrasts": contrasts}


def save_cpu_report(target, result, run, code, *, additional_code=()):
    if target.exists():
        raise FileExistsError(f"Preserving previous computed result at {target}")
    save(target, result)
    if target.parent != run / "analysis":
        source = Path(copy2(code, target.parent / "reporter.py"))
        inputs = {target, source, run / "freeze.json", run / "status.json", run / "requests.jsonl"}
        scoring = Path(__file__).resolve()
        if scoring != code:
            inputs.add(Path(copy2(scoring, target.parent / "scoring.py")))
        inputs.update(Path(copy2(path, target.parent / path.name)) for path in additional_code)
        save(target.parent / "freeze.json", {"files": [pin(path) for path in sorted(inputs)]})
        print("Verified separate CPU report", verify_freeze(target.parent), flush=True)


def report(run, report_dir=None):
    items, qa, _, _, proof = audit.audit(run, panel_loader=panel, require_untruncated=False)
    rows = [score_item(item, qa[item["id"]]) for item in items]
    matched_groups = defaultdict(list)
    for item in items:
        matched_groups[item["parent"], item["view_id"]].append(item)
    visual_checks = ("rgb_sha256", "image_grid_thw", "packed_pixels_sha256", "actual_visual_k", "donor_streams_sha256")
    paired_visuals = []
    for group in matched_groups.values():
        if len(group) == 2:
            a, b = (qa[item["id"]] for item in group)
            if any(a[arm][key] != b[arm][key] for arm in ARMS for key in visual_checks):
                raise ValueError("Live question swap does not preserve actual vision streams")
            scores = [score_item(item, qa[item["id"]]) for item in group]
            paired_visuals.append({"parent": group[0]["parent"], "view_id": group[0]["view_id"],
                                   "question_scope_ids": [item["id"] for item in group],
                                   "both_questions_correct": {arm: all(row["classes"][arm] == "correct" for row in scores)
                                                              for arm in ARMS}})
    own = [row for row in rows if row["own_local_scope"]]
    decimals = [row for row in own if row["value_type"] == "decimal"]
    positive = [row["id"] for row in own if row["classes"][LOW] == "other_field" and row["classes"][LABEL] == "correct"]
    paired = [row for row in own if row["case_type"] != "single"]
    output = {"study_kind": prep.STUDY, "training": False, "scope": read(run / "qualification.json")["intake_scope"],
              "metrics": "single decimal or author-question unit; separate verbatim dotted-date secondary; raw-answer ANLS",
              "audit": proof,
              "cohorts": {"own_local": summary(own), "paired": summary(paired),
                          "own_local_decimal_only": summary(decimals),
                          "paired_decimal_only": summary([row for row in decimals if row["case_type"] != "single"]),
                          **{kind: summary([row for row in own if row["case_type"] == kind])
                             for kind in ("shared_pair", "crossed_pair", "single")},
                          "crossed_rival_prompt": summary([row for row in rows if not row["own_local_scope"]])},
              "label_rival_to_correct_ids": positive, "matched_question_swap_views": paired_visuals, "rows": rows}
    save_cpu_report((report_dir or run / "analysis") / "report.json", output, run, Path(__file__).resolve())
    print(f"Qwen3 field factorial terminal. {len(rows)} questions/scopes, {len(positive)} own alternate-to-correct label-only",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--intake-dir", type=Path, default=prep.INTAKE)
    parser.add_argument("--blind-dir", type=Path, default=prep.BLIND)
    parser.add_argument("--report-dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    for label in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        mode.add_argument(f"--{label}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.intake_dir.resolve(strict=True), args.blind_dir.resolve(strict=True))
    elif args.start_frozen:
        digest, _, _, _, _ = panel(run)
        execute_bound(run, digest, command(run, "--worker"), command(run, "--report"), "InfographicVQA label/numeric factorial",
                      post_load_seconds=SECONDS)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    else:
        report(run, args.report_dir.resolve() if args.report_dir else None)
