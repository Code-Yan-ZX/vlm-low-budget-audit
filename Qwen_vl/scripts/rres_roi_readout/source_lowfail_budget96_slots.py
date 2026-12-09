"""Freeze and audit target-group transplants on the strict budget96 exterior rescues."""

from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from shutil import copy2
from statistics import mean

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_report as budget
from scripts.rres_roi_readout import source_lowfail_early_slots_report as early
from scripts.rres_roi_readout import source_lowfail_slots_report as final
from scripts.rres_roi_readout import source_lowfail_slots_worker as slots
from scripts.rres_roi_readout.launch import PACKAGE
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.source_lowfail_report import exact
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


STUDY = "stvqa_source_lowfail_budget96_slots_20261202"
IN_SNAPSHOT = SOURCE.parent.name == "snapshot" and SOURCE.parents[2:4] == (
    SOURCE.parents[4] / "outputs" / PACKAGE, SOURCE.parents[4] / "outputs")
REPO_QWEN = SOURCE.parents[4] if IN_SNAPSHOT else SOURCE
OUTPUT = REPO_QWEN / "outputs" / PACKAGE
ARCHIVE = OUTPUT / "source_lowfail_budget96_20261202"
PREP = OUTPUT / "cpu_source_lowfail_budget96_positions_20261202"
RUN = OUTPUT / "source_lowfail_budget96_slots_20261202_v2"
PROTOCOL = "rres_roi_source_lowfail_budget96_slots_20261202.md"
LOW, OUTSIDE, FULL, TARGET, EXTERIOR = slots.ARMS
BLOCK7, PREM = "outside_target_block7", early.PRE_MERGER
STAGES = {BLOCK7: "block_7", PREM: "prem"}
ARMS = (*slots.ARMS, *STAGES)
REPLAY_KEYS = (*early.BASE_KEYS, "intermediate_splice")


def archive_inputs():
    items, qa, metric, proof = budget.audit(PREP, ARCHIVE)
    report = read(ARCHIVE / "analysis/report.json")
    cases = budget.score_rows(items, qa, PREP)
    paths = budget.paths(cases)
    recorded_proof, recorded_cases = report["audit"], report["rows"]
    # The earlier frozen reporter omitted these presentation fields.
    published_proof = {key: value for key, value in proof.items() if key in recorded_proof or key not in {
        "blind_accepted_before_physics", "nominal_native_k", "window_parents"}}
    same_cases = len(recorded_cases) == len(cases) and all(
        old == {key: value for key, value in new.items() if key != "cap_reached" or key in old}
        for old, new in zip(recorded_cases, cases))
    require(report["training"] is False and recorded_proof == published_proof and report["metric"] == metric
            and same_cases and report["paths"] == paths,
            "The completed budget96 report differs from exact stock replay and official-alias rescoring")
    require(paths["decision"]["advance_feature_route"],
            "Budget96 did not pass the predeclared 12 low-wrong / 6 full-source / 2 strict exterior floor")
    ids = paths["exterior_and_full_source_rescue_ids"]
    selected = {row["id"]: row for row in cases if row["id"] in ids}
    require(list(selected) == ids and len({items[uid]["parent"] for uid in ids}) == len(ids),
            "The slot replay must use every strict exterior parent in the frozen source order")
    panel = {"study_kind": STUDY, "training": False, "parents": len(ids), "case_ids": ids,
             "source_parents": len(items), "source_decision": paths["decision"],
             "source_path_counts": {key: paths[key] for key in
                                    ("low_wrong_count", "full_source_rescue_count", "exterior_and_full_source_rescue_count")},
             "gate_ids": ids[:1], "arms": list(ARMS), "intermediate_stages": STAGES,
             "counts": {"gate": len(ARMS), "qa": len(ids) * len(ARMS), "timing": 0}}
    preflight = read(ARCHIVE / "preflight.json")["resolved_questions"]
    historical = {uid: {arm: qa[uid][arm] for arm in (LOW, OUTSIDE)} for uid in ids}
    return {uid: items[uid] for uid in ids}, panel, {uid: preflight[uid] for uid in ids}, historical, selected


def archive_files():
    return (ARCHIVE / "analysis/report.json", ARCHIVE / "requests.jsonl", ARCHIVE / "status.json",
            ARCHIVE / "runtime.json", ARCHIVE / "preflight.json", ARCHIVE / "panel.json",
            ARCHIVE / "freeze.json", PREP / "freeze.json", PREP / "manifest.json")


def lineage(run, panel):
    snapshot = run / "snapshot"
    reference = snapshot / "runtime_reference.json"
    return {"training": False, "archive_run": str(ARCHIVE), "prep_dir": str(PREP),
            "archive_freeze_sha256": sha(ARCHIVE / "freeze.json"),
            "archive_report_sha256": sha(ARCHIVE / "analysis/report.json"),
            "archive_requests_sha256": sha(ARCHIVE / "requests.jsonl"),
            "prep_freeze_sha256": sha(PREP / "freeze.json"),
            "panel_sha256": sha(run / "panel.json"), "runtime_reference_sha256": sha(reference),
            "protocol_sha256": sha(snapshot / "navigation" / PROTOCOL),
            "post_load_seconds": max(slots.SECONDS, 4 * sum(panel["counts"].values()))}


def freeze(run):
    _, panel, _, _, _ = archive_inputs()
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "snapshot"
    nav, metric_dir = (snapshot / name for name in ("navigation", "metric"))
    nav.mkdir(parents=True)
    metric_dir.mkdir()
    docs = REPO_QWEN.parent / "docs"
    protocol = Path(copy2(docs / PROTOCOL, nav / PROTOCOL))
    reference = Path(copy2(ARCHIVE / "runtime.json", snapshot / "runtime_reference.json"))
    metric_files = {Path(copy2(file, metric_dir / file.name)) for file in (ARCHIVE / "snapshot/metric").iterdir()}
    stage, panel_path = run / "stage.json", run / "panel.json"
    save(panel_path, panel)
    save(stage, lineage(run, panel))
    paths = {*archive_files(), protocol, reference, stage, panel_path, *metric_files,
             Path(copy2(docs / "RESEARCH_CURRENT.md", nav / "RESEARCH_CURRENT.md"))}
    entry = SOURCE / "scripts" / PACKAGE / Path(__file__).name
    for path in sorted(local_sources([entry]) | {SOURCE / "model/pruner.py"}):
        target = snapshot / "Qwen_vl" / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, target)))
    pins = {row["path"]: row for row in read(ARCHIVE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    require(any(row.get("verified_weight_stat") for row in pins.values()), "Missing frozen checkpoint weights")
    pins.update({str(path): bind(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    return load_inputs(run)[1]["freeze_sha256"]


def load_inputs(run, archive=None):
    pin = verify_freeze(run)
    items, panel, expected, historic, _ = archive if archive is not None else archive_inputs()
    files = read(run / "freeze.json")["files"]
    bound = {Path(row["path"]).resolve(): row["sha256"] for row in files if "sha256" in row}
    stage, panel_path = (run / name for name in ("stage.json", "panel.json"))
    snapshot = run / "snapshot"
    reference = snapshot / "runtime_reference.json"
    code = snapshot / "Qwen_vl/scripts" / PACKAGE
    required = (*archive_files(), stage, panel_path, reference, snapshot / "navigation" / PROTOCOL,
                code / Path(__file__).name, code / Path(slots.__file__).name)
    require(all(bound.get(path) == sha(path) for path in required)
            and read(stage) == lineage(run, panel) and read(panel_path) == panel
            and sha(reference) == sha(ARCHIVE / "runtime.json"), "The budget96 slot replay no longer matches its frozen inputs")
    metric_files = [row for row in files if "sha256" in row]
    load_metric_source(snapshot / "metric/source.json", metric_files)
    return items, {**panel, "freeze_sha256": pin}, expected, historic


def score_case(item, family, registered):
    ids = final.slot_evidence(family, registered)
    out = final.score_case(item, family, registered, ids)
    matches = out["normalized_exact"]
    uid = item["id"]
    require(out["exterior_pixel_rescue"] and matches[FULL]
            and early.exact_keys(family[FULL], family[OUTSIDE], OLD_METRIC),
            f"Full transfer failed to reproduce the strict exterior rescue at {uid}")
    out["splices"] = {}
    refs = out["reference_aliases"]
    for arm, stage in STAGES.items():
        row = family[arm]
        splice = early.audit_splice(row, family[LOW], out, arm, stage, allow_unchanged=True)
        metadata = splice["intermediate_splice"]
        distinct = metadata["receiver_target_sha256"] != metadata["donor_target_sha256"]
        if not distinct:
            require(early.exact_keys(row, family[LOW], OLD_METRIC)
                    and not splice["final_target_changed_vs_low"] and not splice["final_exterior_changed_vs_low"],
                    f"An identical target splice changed features or generation at {uid}/{arm}")
        guess = row["answer"]
        out["splices"][arm] = {**splice, "donor_target_differs": distinct}
        out["predictions"][arm] = guess
        out["anls"][arm] = anls(guess, refs)
        out["anls_strict_boundary"][arm] = anls(guess, refs, include_half=False)
        matches[arm] = exact(guess, refs)
        out["anls_gain_over_actual_low_pp"][arm] = 100 * (out["anls"][arm] - out["anls"][LOW])
        out["visual_k"][arm] = row["visual_k"]
        out["truncated"][arm] = row["truncated"]
        out["feature_slot_audit"][arm] = row["feature_slot_audit"]
    fields = tuple(f"delivered_{region}_sha256" for region in final.REGIONS)
    require(early.exact_keys(family[PREM], family[TARGET], OLD_METRIC)
            and early.exact_keys(family[PREM]["feature_slot_audit"], family[TARGET]["feature_slot_audit"], fields),
            f"Merger-input and merger-output target splices differ at {uid}")
    return {**out, "source_pixel_rescue": True, "prem_matches_postmerger_delivery_and_output": True}


def audit(run):
    inputs = archive_inputs()
    items, panel, expected, historic = load_inputs(run, inputs)
    registered = inputs[-1]
    stage, state, runtime = (read(run / f"{name}.json") for name in ("stage", "status", "runtime"))
    snapshot = run / "snapshot"
    reference = read(snapshot / "runtime_reference.json")
    worker_code = snapshot / "Qwen_vl/scripts" / PACKAGE / Path(slots.__file__).name
    gates, counts = panel["gate_ids"], panel["counts"]
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == counts
            and all(state[key] == value for key, value in panel.items() if key != "counts")
            and read(run / "gpu_gates.json") == {"passed": True, "gate_ids": gates, "count": counts["gate"]}
            and isfinite(state["post_load_seconds"]) and 0 < state["post_load_seconds"] <= stage["post_load_seconds"]
            and runtime["study_kind"] == STUDY and runtime["training"] is False
            and runtime["reference_runtime_sha256"] == stage["runtime_reference_sha256"]
            and runtime["worker_sha256"] == sha(worker_code)
            and all(runtime[key] == reference[key] for key in MODEL_IDENTITY),
            "Incomplete budget96 slot run, stock model identity or replay gate")
    ledger = run / "requests.jsonl"
    records = load_rows(ledger)
    schedule = slots.request_schedule(items, panel)
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in schedule],
            "The budget96 slot ledger omits or reorders requests")
    results = []
    for kind, roster in (("gate", gates), ("qa", items)):
        for uid in roster:
            family = {arm: records[kind, uid, arm, None] for arm in ARMS}
            for arm, row in family.items():
                slots.audit_identity(row, items[uid], expected[uid])
                receiver = OUTSIDE if arm == OUTSIDE else LOW
                fields = (*OLD_INPUT, *OLD_METRIC) if arm in (LOW, OUTSIDE) else OLD_INPUT
                require(early.exact_keys(row, historic[uid][receiver], fields),
                        f"The raw receiver or stock replay differs from budget96 at {uid}/{arm}")
                if kind == "qa" and uid in gates:
                    previous = records["gate", uid, arm, None]
                    require(all(row.get(key) == previous.get(key) for key in REPLAY_KEYS),
                            f"The same-photo slot gate differs at {uid}/{arm}")
            case = score_case(items[uid], family, registered[uid])
            if kind == "qa":
                results.append(case)
    proof = {**panel, "ledger_sha256": sha(ledger), "archive_freeze_sha256": stage["archive_freeze_sha256"],
             "archive_report_sha256": stage["archive_report_sha256"], "archive_requests_sha256": stage["archive_requests_sha256"],
             "prep_freeze_sha256": stage["prep_freeze_sha256"], "gate_input_output_exact": counts["gate"],
             "archive_stock_anchor_exact": 2 * (len(items) + len(gates)), "pre_post_replay_qa": len(results),
             "post_load_seconds": state["post_load_seconds"]}
    return {"scope": "outcome_conditioned_slot_replay_on_all_independent_budget96_strict_exterior_cases",
            "training": False, "audit": proof, "metric": load_metric_source(snapshot / "metric/source.json"),
            "exact_by_arm": {arm: sum(row["normalized_exact"][arm] for row in results) for arm in ARMS},
            "anls_pct_by_arm": {arm: 100 * mean(row["anls"][arm] for row in results) for arm in ARMS},
            "noop_transfers": {arm: sum(not row["splices"][arm]["donor_target_differs"] for row in results) for arm in STAGES},
            "conditional_feature_paths": dict(Counter(row["conditional_feature_path"] for row in results)), "rows": results}


def markdown(report):
    proof, rows = report["audit"], report["rows"]
    labels = {**final.LABEL, BLOCK7: "零基视觉块 7 后换入目标组", PREM: "merger 入口换入目标组"}
    lines = ["# 低预算外围恢复的固定层间检验", "",
             f"独立的低预算面板共 {proof['source_parents']} 张父图。"
             f"其中 {len(rows)} 张同时满足实际低清错答、完整原图和只补外围都答对。"
             f"这些图全部进入七臂复查，完成 {proof['counts']['qa']} 条问答和 {proof['gate_input_output_exact']} 条精确重放。", "",
             "| 目标词 | " + " | ".join(labels[arm] for arm in ARMS) + " |",
             "| --- | " + " | ".join("---" for _ in ARMS) + " |"]
    for row in rows:
        values = [row["word_annotation"], *(row["predictions"][arm] for arm in ARMS)]
        lines.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") or "∅" for value in values) + " |")
    block_match = report["exact_by_arm"][BLOCK7]
    block_unchanged = report["noop_transfers"][BLOCK7]
    prem_unchanged = report["noop_transfers"][PREM]
    return "\n".join([*lines, "", f"块 7 后只移植目标组救回 {block_match}/{len(rows)} 道题。"
                      f"块 7 后与 merger 入口分别有 {block_unchanged} 和 {prem_unchanged} 道题的供体与接收目标组逐位相同。", "",
                      f"merger 入口与出口的整组目标替换在 {proof['pre_post_replay_qa']} 张图上"
                      "向语言模型送入逐位相同的视觉表示，并复现同一生成。块 7 后替换测试该测点的目标组能否经后续冻结计算恢复答复。"
                      "块 7 后的计算仍允许目标和外围之间继续传播。该结果以外围补采已能救回的独立题为条件。", "",
                      "[逐题特征、剂量和匹配结果](report.json) · [原始账本](../requests.jsonl)", ""])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    mode.add_argument("--worker", action="store_true")
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith("source_lowfail_budget96_slots_"):
        parser.error(f"Use an independent budget96 slot run directory under {OUTPUT}")
    if args.freeze_only:
        print(f"Frozen {freeze(run)}", flush=True)
    elif args.start_frozen:
        _, panel, _, _ = load_inputs(run)
        argv = [*BASE, f"scripts.{PACKAGE}.{Path(__file__).stem}", "--run-dir", str(run)]
        execute_bound(run, panel["freeze_sha256"], [*argv, "--worker"], [*argv, "--report"],
                      "ST-VQA budget96 exterior slots", post_load_seconds=read(run / "stage.json")["post_load_seconds"])
    elif args.worker:
        slots.run(run, input_loader=load_inputs, seconds=read(run / "stage.json")["post_load_seconds"])
    else:
        result = audit(run)
        if args.report:
            path = run / "analysis/report.json"
            if path.exists() or path.with_suffix(".md").exists():
                raise FileExistsError(f"Preserving existing audited slot report at {path}")
            save(path, result)
            path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
        print(result["exact_by_arm"], flush=True)


if __name__ == "__main__":
    main()
