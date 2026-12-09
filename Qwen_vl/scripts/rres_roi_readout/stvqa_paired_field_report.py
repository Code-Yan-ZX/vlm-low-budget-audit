"""Audit the frozen paired-field source run and score its directional contrasts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_report as ledger
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.stvqa_dual_union_worker import PACKED, TEXT, VISUAL, operational, question_items
from scripts.rres_roi_readout.stvqa_paired_field_preflight import ARMS, CROPS, prepare, verify_inputs
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import RESAMPLES, SEED, delta_stats
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import CHARACTER_MIN, MEAN_MIN
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


STUDY = "stvqa_paired_field_source_20261202"
COUNTS = {"gate": 24, "qa": 228, "timing": 0}
FIELDS = ("A", "B")
LAYOUTS = {"same_line": "同行", "adjacent_line": "相邻行"}
ARM_LABELS = dict(zip(ARMS, ("原生整图", "整图 +18%", "低清局部", "只恢复 A", "只恢复 B", "恢复 A 和 B"), strict=True))
WITNESS_KEYS = {*VISUAL, *TEXT, *PACKED, "view_rgb_sha256"}


def bound_input_roster(prep, rasters, preflight, run, digest):
    photos, sources = prepare(prep, rasters)
    manifest_sha = sha(prep / "manifest.json")
    salt = f"{STUDY}/gate"
    gates = sorted(photos, key=lambda uid: sha256(f"{salt}/{uid}".encode()).digest())[:2]
    panel = {"study_kind": STUDY, "manifest_sha256": manifest_sha,
             "source_freezes": {**sources, preflight.name: sha(preflight / "freeze.json")},
             "parents": 19, "questions": 38, "gate_ids": gates, "gate_rank_salt": salt,
             "counts": COUNTS, "arms": list(ARMS)}
    if len(photos) != 19 or read(run / "panel.json") != panel:
        raise ValueError("The 19-photo roster, six arms, or hashed gate selection changed")
    receipt = read(preflight / "report.json")
    expected = receipt["resolved_questions"]
    ids = {question["id"] for photo in photos.values() for question in photo["questions"]}
    if (receipt["stage"] != "exact_cpu_processor_replay" or receipt["source_freezes"] != sources
            or receipt["arms"] != list(ARMS) or receipt["gpu_requests"] != 0
            or receipt["parents"] != 19 or receipt["questions"] != 38
            or receipt["rgb_replays"] != 228 or receipt["packed_replays"] != 228
            or expected.keys() != ids or any(arms.keys() != set(ARMS) for arms in expected.values())
            or any(row.keys() != WITNESS_KEYS for arms in expected.values() for row in arms.values())):
        raise ValueError("The CPU witness must bind exactly the six arms and 38 original questions")
    state = read(run / "status.json")
    if (state["stage"] != "complete" or state["study_kind"] != STUDY or state["freeze_sha256"] != digest
            or state["manifest_sha256"] != manifest_sha or state["gate_ids"] != gates
            or state["panel_sha256"] != sha(run / "panel.json") or state["arms"] != list(ARMS)
            or state["parents"] != 19 or state["questions"] != 38
            or state["counts"] != COUNTS or state["expected_counts"] != COUNTS
            or read(run / "gpu_gates.json") != {"passed": True, "gate_ids": gates, "count": 24}
            or read(run / "runtime.json")["training"] is not False):
        raise ValueError("The frozen GPU study or the two actual gate photos did not complete as bound")
    return photos, panel, expected


def audit_ocr(ocr, photos, source_freezes):
    receipt = read(ocr / "report.json")
    rows = {row["id"]: row for row in receipt["rows"]}
    if (receipt["phase"] != "frozen before model results" or receipt["gpu_requests"] != 0
            or receipt["source_freezes"] != source_freezes or receipt["parents"] != len(photos)
            or len(receipt["rows"]) != len(photos) or receipt["ocr_requests"] != 152
            or rows.keys() != photos.keys()):
        raise ValueError("Pre-outcome OCR receipt does not match the source-restoration panel")
    totals = {arm: dict.fromkeys(("both_exact", "both_confident_exact", "q1_exact", "q2_exact"), 0) for arm in CROPS}
    for uid, photo in photos.items():
        row = rows[uid]
        if row["layout"] != photo["field_pair_layout"] or row["by_arm"].keys() != set(CROPS):
            raise ValueError(f"OCR no longer matches the layout or local arms at {uid}")
        for arm, observed in row["by_arm"].items():
            for question, recognized in zip(photo["questions"], observed, strict=True):
                refs = set(map(normalized_vote, question["answers"]))
                exact = normalized_vote(recognized["text"]) in refs
                mean, minimum = recognized["mean_ctc_confidence"], recognized["min_ctc_confidence"]
                confident = exact and mean is not None and minimum is not None and mean >= MEAN_MIN and minimum >= CHARACTER_MIN
                if (recognized["id"] != question["id"] or recognized["exact"] is not exact
                        or recognized["confident_exact"] is not confident):
                    raise ValueError(f"OCR field identity or result changed at {question['id']}/{arm}")
            a, b = observed
            totals[arm]["both_exact"] += a["exact"] and b["exact"]
            totals[arm]["both_confident_exact"] += a["confident_exact"] and b["confident_exact"]
            totals[arm]["q1_exact"] += a["exact"]
            totals[arm]["q2_exact"] += b["exact"]
    if totals != receipt["condition_counts"]:
        raise ValueError("OCR summary does not agree with the frozen per-field record")
    return rows, totals


def score_photo(photo, requests, ocr_row):
    questions = dict(zip(FIELDS, photo["questions"], strict=True))
    if {field: row["id"] for field, row in questions.items()} != photo["question_id_by_field"]:
        raise ValueError(f"Question order and A/B field mapping differ at {photo['id']}")
    aliases = {field: set(map(normalized_vote, row["answers"])) for field, row in questions.items()}
    arms = {}
    for arm in ARMS:
        scores = {}
        for field, other in (("A", "B"), ("B", "A")):
            row = requests[questions[field]["id"]][arm]
            output = row["answer"]
            normalized = normalized_vote(output)
            scores[field] = {"id": row["id"], "answer": output, "anls": anls(output, questions[field]["answers"]),
                             "own_exact": normalized in aliases[field], "other_exact": normalized in aliases[other],
                             "truncated": row["truncated"]}
        arms[arm] = {"questions": scores, "visual_k": requests[questions["A"]["id"]][arm]["visual_k"],
                     "both_exact": all(row["own_exact"] for row in scores.values()),
                     "swapped_exact": all(row["other_exact"] for row in scores.values())}
    return {"family_id": photo["id"], "parent": photo["parent"], "layout": photo["field_pair_layout"],
            "question_id_by_field": photo["question_id_by_field"],
            "reference_aliases": {field: row["answers"] for field, row in questions.items()},
            "target_text": {field: row["gold"] for field, row in questions.items()},
            "arms": arms, "ocr": ocr_row["by_arm"]}


def primary(rows):
    if not rows:
        return None
    n = len(rows)
    differences = np.array([
        [row["arms"][target]["questions"][field]["anls"] - row["arms"][other]["questions"][field]["anls"]
         for field, target, other in (("A", "only_a", "only_b"), ("B", "only_b", "only_a"))]
        for row in rows
    ])
    samples = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    q1, q2 = (delta_stats(values, values[samples].mean(axis=1)) for values in differences.T)
    average = differences.mean(axis=1)
    effect = delta_stats(average, average[samples].mean(axis=1))
    direction_passed = q1["delta_pp"] > 0 and q2["delta_pp"] > 0
    size_passed = effect["delta_pp"] >= 10 - 1e-9
    interval_passed = effect["ci95_pp"][0] > 0
    return {"n": n, "anls_pp": effect, "q1_anls_pp": q1, "q2_anls_pp": q2,
            "both_directions_positive": direction_passed, "minimum_10_pp": size_passed,
            "interval_lower_above_zero": interval_passed,
            "expand_gate_passed": direction_passed and size_passed and interval_passed}


def arm_stats(rows, arm):
    questions = [q for row in rows for q in row["arms"][arm]["questions"].values()]
    total = len(questions)
    other = sum(q["other_exact"] for q in questions)
    tokens = [row["arms"][arm]["visual_k"] for row in rows]
    return {"parents": len(rows), "questions": total,
            "anls_pct": 100 * sum(q["anls"] for q in questions) / total if total else None,
            "own_exact": sum(q["own_exact"] for q in questions), "other_exact": other,
            "other_exact_pct": 100 * other / total if total else None,
            "both_exact": sum(row["arms"][arm]["both_exact"] for row in rows),
            "swapped_exact": sum(row["arms"][arm]["swapped_exact"] for row in rows),
            "truncated": sum(q["truncated"] for q in questions),
            "visual_k_range": [min(tokens), max(tokens)] if tokens else None}


def ocr_stats(rows, metric):
    by_arm = {arm: [row for row in rows if all(q[metric] for q in row["ocr"][arm])] for arm in CROPS}
    common = [row for row in rows if all(all(q[metric] for q in row["ocr"][arm]) for arm in CROPS)]
    return {"both_words_readable_per_arm": {arm: arm_stats(group, arm) for arm, group in by_arm.items()},
            "both_words_readable_all_local_parents": len(common),
            "all_local_crop_scores": {arm: arm_stats(common, arm) for arm in CROPS},
            "all_local_primary_descriptive": primary(common)}


def audit(run, prep, rasters, preflight, ocr):
    digest = verify_freeze(run)
    frozen = read(run / "freeze.json")["files"]
    entries = {Path(row["path"]).resolve(): row.get("sha256") for row in frozen}
    bindings = {folder / "freeze.json": verify_freeze(folder) for folder in (prep, rasters, preflight, ocr)}
    bindings.update({run / name: sha(run / name) for name in ("panel.json", "stage.json")})
    if any(entries.get(path) != pin for path, pin in bindings.items()):
        raise ValueError("Run freeze does not bind every source receipt and the gate roster")
    metric = run / "snapshot" / "metric" / "source.json"
    scoring = load_metric_source(metric, frozen)
    photos, panel, expected = bound_input_roster(prep, rasters, preflight, run, digest)
    stage = read(run / "stage.json")
    if (stage["source_freezes"] != panel["source_freezes"]
            or stage["ocr_freeze_sha256"] != bindings[ocr / "freeze.json"]
            or stage["metric_sha256"] != sha(metric) or stage["training"] is not False):
        raise ValueError("Run stage does not bind the pre-outcome OCR and official scoring receipts")
    ocr_sources = {folder.name: bindings[folder / "freeze.json"] for folder in (prep, rasters)}
    ocr_rows, ocr_totals = audit_ocr(ocr, photos, ocr_sources)
    request_path = run / "requests.jsonl"
    records = ledger.load_rows(request_path)
    gates = panel["gate_ids"]
    targets = {("qa", question["id"], arm, None) for photo in photos.values()
               for question in photo["questions"] for arm in ARMS}
    targets.update(("gate", question["id"], arm, None) for uid in gates
                   for question in photos[uid]["questions"] for arm in ARMS)
    if records.keys() != targets or [key[0] for key in records] != ["gate"] * 24 + ["qa"] * 228:
        raise ValueError("Ledger does not contain precisely 24 gates before the 228 QA requests")
    rows = []
    for kind, ids in (("gate", gates), ("qa", photos)):
        for uid in ids:
            photo = photos[uid]
            requests = {}
            for item in question_items(photo):
                qid = item["id"]
                requests[qid] = {}
                for arm in ARMS:
                    row = records[kind, qid, arm, None]
                    ledger.check_ingress(row, item, arm)
                    if (row["family_id"] != uid or row["force_length"] is not False
                            or row["max_new_tokens"] != operational.CAP
                            or any(row[key] != value for key, value in expected[qid][arm].items())):
                        raise ValueError(f"Live generation or CPU input witness differs at {kind}/{qid}/{arm}")
                    requests[qid][arm] = row
            verify_inputs(requests)
            if kind == "qa":
                rows.append(score_photo(photo, requests, ocr_rows[uid]))
    strata = {layout: [row for row in rows if row["layout"] == layout] for layout in LAYOUTS}
    if [len(strata[layout]) for layout in LAYOUTS] != [12, 7]:
        raise ValueError("The frozen same-line and adjacent-line group sizes changed")
    readability = {metric: ocr_stats(rows, metric) for metric in ("exact", "confident_exact")}
    if [group["both_words_readable_all_local_parents"] for group in readability.values()] != [14, 9]:
        raise ValueError("The two frozen all-local OCR strata changed")
    return {"study_kind": STUDY, "scope": "Paired exploratory estimate on 19 frozen ST-VQA photos with given field boxes",
            "metric": {"source_url": scoring["source_url"], "sha256": sha(metric), "bootstrap_seed": SEED,
                       "bootstrap_resamples": RESAMPLES, "resampling_unit": "parent_photo"},
            "proof": {"freeze_sha256": digest, "requests_sha256": sha(request_path), "gate_ids": gates,
                      "source_freezes": {path.parent.name: pin for path, pin in bindings.items() if path.name == "freeze.json"},
                      "actual_requests": COUNTS, "training": False, "all_live_rows_match_cpu_witness": True},
            "scores": {"primary": primary(rows), "by_arm": {arm: arm_stats(rows, arm) for arm in ARMS}},
            "strata": {layout: {"primary_descriptive": primary(group), "by_arm": {arm: arm_stats(group, arm) for arm in ARMS}}
                       for layout, group in strata.items()},
            "ocr": {"frozen_condition_counts": ocr_totals, "groups": readability}, "per_family": rows}


def markdown(report):
    scores = report["scores"]
    primary_score = scores["primary"]
    lines = ["# 同图两原题的逐字段源像素恢复", "",
             f"{primary_score['n']} 张 ST-VQA 训练集父图，各含两道原题。先核对 24 条门禁请求，再生成 228 条正式答复。"
             f"ANLS 使用题面原始答复的别名集合。 [ST-VQA 评测协议]({report['metric']['source_url']})", "",
             "| 条件 | ANLS ×100 | 两题均精确答对 | 精确答成另一字段 |", "| --- | ---: | ---: | ---: |"]
    for arm, entry in scores["by_arm"].items():
        lines.append(f"| {ARM_LABELS[arm]} | {entry['anls_pct']:.2f} | {entry['both_exact']}/{entry['parents']} | "
                     f"{entry['other_exact']}/{entry['questions']} |")
    lines.extend(["", "| 父图配对对照 | ANLS 差值 | 双侧 95% 区间 | 提分／损分／持平 |", "| --- | ---: | ---: | ---: |"])
    comparisons = [("两道题的方向平均", primary_score["anls_pp"]),
                   ("A 题只恢复 A − 只恢复 B", primary_score["q1_anls_pp"]),
                   ("B 题只恢复 B − 只恢复 A", primary_score["q2_anls_pp"])]
    comparisons.extend((f"{LAYOUTS[layout]}图描述性平均（{entry['primary_descriptive']['n']} 张）",
                        entry["primary_descriptive"]["anls_pp"]) for layout, entry in report["strata"].items())
    for label, value in comparisons:
        lo, hi = value["ci95_pp"]
        lines.append(f"| {label} | {value['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{value['gain']}／{value['loss']}／{value['tie']} |")
    outcome = "达到" if primary_score["expand_gate_passed"] else "未达到"
    lines.extend(["", f"本轮{outcome}扩展门槛。门槛要求两道题的原始差值均为正，平均差值至少 +10 ANLS 点，"
                  "且双侧 95% 父图配对区间下界大于零。", "",
                  "| 条件 | 所有局部臂两词均转写正确的 14 图 | 所有局部臂两词均高置信正确的 9 图 |",
                  "| --- | ---: | ---: |"])
    for arm in CROPS:
        counts = [entry["all_local_crop_scores"][arm] for entry in report["ocr"]["groups"].values()]
        lines.append(f"| {ARM_LABELS[arm]}下精确答成另一字段 | " + " | ".join(
            f"{entry['other_exact']}/{entry['questions']}" for entry in counts) + " |")
    lines.extend(["", "词框转写分组在问答之前冻结。两种行布局合并只提供先导估计，待独立留出和不同冻结模型复验。", ""])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("prep-dir", "raster-dir", "preflight-dir", "ocr-dir", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run, prep, rasters, preflight, ocr = (path.resolve(strict=True) for path in (
        args.run_dir, args.prep_dir, args.raster_dir, args.preflight_dir, args.ocr_dir))
    output = run / "analysis"
    json_path, md_path = output / "report.json", output / "report.md"
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"Preserving the existing run reports in {output}")
    report = audit(run, prep, rasters, preflight, ocr)
    rendered = markdown(report)
    save(json_path, report)
    md_path.write_text(rendered, encoding="utf-8")
    print(f"Audited {COUNTS['qa']} QA and {COUNTS['gate']} gates. Report: {json_path}", flush=True)


if __name__ == "__main__":
    main()
