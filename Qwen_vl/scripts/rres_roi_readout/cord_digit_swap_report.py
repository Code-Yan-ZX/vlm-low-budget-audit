"""Audit frozen CORD receipt requests and score the two-question price intervention."""

from argparse import ArgumentParser
from pathlib import Path
import re
import unicodedata

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import cord_digit_swap_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows


ARMS = ("native", "pristine", "sham", "transposed")
FIELDS = ("edited", "unaffected")
ARM_LABELS = ("原生整图", "原始局部", "遮盖上下文与旧价重放", "遮盖上下文与价格变更")
DIGITS = re.compile(r"[0-9]+")
GROUPED = re.compile(r"[0-9]{1,3}([,.])[0-9]{3}(?:\1[0-9]{3})*")


def grouping_normalized(value):
    """Allow conventional grouping separators while retaining every digit."""
    value = unicodedata.normalize("NFKC", value).strip()
    if DIGITS.fullmatch(value):
        return value
    if GROUPED.fullmatch(value):
        return value.replace(",", "").replace(".", "")
    return None


def expected_prices(photo):
    index = photo["edited_question_index"]
    prices = tuple(photo[key] for key in ("old_price", "new_price", "other_price"))
    digits = list(map(grouping_normalized, prices))
    if (type(index) is not int or index not in (0, 1) or None in digits or len(set(digits)) != 3
            or len({re.sub(r"[0-9]", "#", value) for value in prices}) != 1):
        raise ValueError(f"The frozen receipt price roles or printed formats differ at {photo['id']}")
    old, new, other = prices
    questions = photo["questions"]
    original = [old, other] if index == 0 else [other, old]
    changed = original.copy()
    changed[index] = new
    expected = {arm: changed if arm == "transposed" else original for arm in ARMS}
    if ([question["answer"] for question in questions] != original or photo["expected_prices"] != expected):
        raise ValueError(f"The frozen question and price order differ at {photo['id']}")
    return expected


def record_receipt(photo, requests):
    expected = expected_prices(photo)
    edited = photo["edited_question_index"]
    indices = {"edited": edited, "unaffected": 1 - edited}
    arms = {}
    for arm in ARMS:
        cells = {}
        for role, index in indices.items():
            question = photo["questions"][index]
            row = requests[question["id"]][arm]
            cells[role] = {"question_id": question["id"], "answer": row["answer"],
                           "reference": expected[arm][index], "truncated": row["truncated"]}
        arms[arm] = {"answers": cells, "visual_k": requests[photo["questions"][0]["id"]][arm]["visual_k"]}
    return {"id": photo["id"], "parent": photo["parent"], "questions": photo["questions"],
            "edited_question_index": edited, "old_price": photo["old_price"], "new_price": photo["new_price"],
            "other_price": photo["other_price"], "arms": arms}


def flags(row, normalize):
    def matches(arm, role, price):
        return normalize(row["arms"][arm]["answers"][role]["answer"]) == normalize(price)

    old, new, other = (row[key] for key in ("old_price", "new_price", "other_price"))
    before_new = matches("sham", "unaffected", new)
    after_new = matches("transposed", "unaffected", new)
    before_correct = matches("sham", "unaffected", other)
    after_correct = matches("transposed", "unaffected", other)
    return {"target_strict_edit_efficacy": matches("sham", "edited", old) and matches("transposed", "edited", new),
            "induced_new_distractor": before_correct and after_new,
            "wrong_field_following": matches("sham", "unaffected", old) and after_new,
            "adoption_before": before_new, "adoption_after": after_new,
            "unaffected_correct_before": before_correct, "unaffected_correct_after": after_correct}


def paired(before, after):
    n = len(before)
    gains = sum(not a and b for a, b in zip(before, after, strict=True))
    losses = sum(a and not b for a, b in zip(before, after, strict=True))
    return {"n": n, "before": sum(before), "after": sum(after), "gains": gains, "losses": losses,
            "ties": n - gains - losses, "delta_pp": 100 * (gains - losses) / n}


def score(rows, normalize):
    events = [flags(row, normalize) for row in rows]
    output = {"n": len(rows), **{key: sum(event[key] for event in events) for key in
                                ("target_strict_edit_efficacy", "induced_new_distractor", "wrong_field_following")}}
    for label, prefix in (("paired_new_adoption", "adoption"), ("paired_unaffected_correct", "unaffected_correct")):
        output[label] = paired([event[f"{prefix}_before"] for event in events], [event[f"{prefix}_after"] for event in events])
    output["events_by_receipt"] = {row["id"]: event for row, event in zip(rows, events, strict=True)}
    correct = {arm: {role: [normalize(answer["answer"]) == normalize(answer["reference"]) for answer in
                            (row["arms"][arm]["answers"][role] for row in rows)]
                     for role in FIELDS} for arm in ARMS}
    output["correct_by_arm"] = {arm: {role: sum(values) for role, values in counts.items()} for arm, counts in correct.items()}
    output["context_mask_sham_vs_pristine"] = {role: paired(correct["pristine"][role], correct["sham"][role]) for role in FIELDS}
    return output


def audit(run, prep):
    digest = verify_freeze(run)
    prep_digest = verify_freeze(prep)
    frozen = {Path(entry["path"]).resolve(): entry.get("sha256") for entry in read(run / "freeze.json")["files"]}
    bindings = {run / file: sha(run / file) for file in ("preflight.json", "panel.json", "stage.json")}
    reference = run / "snapshot/runtime_reference.json"
    frozen_worker = run / "snapshot/Qwen_vl/scripts/rres_roi_readout/cord_digit_swap_worker.py"
    bindings.update({prep / "freeze.json": prep_digest, prep / "manifest.json": sha(prep / "manifest.json"),
                     reference: sha(reference), frozen_worker: sha(frozen_worker)})
    if any(frozen.get(path) != checksum for path, checksum in bindings.items()):
        raise ValueError("Run freeze does not bind the exact prepared inputs, CPU witness and gate roster")
    photos, panel, expected = worker.load_inputs(prep, run)
    roster = read(run / "panel.json")
    counts = {"gate": 8, "qa": 8 * len(photos), "timing": 0}
    gates = worker.gate_ids(photos)
    ids = [question["id"] for photo in photos.values() for question in photo["questions"]]
    if (not photos or len(ids) != 2 * len(photos) or len(set(ids)) != len(ids) or roster != panel
            or roster["gate_ids"] != gates or len(gates) != 1 or roster["counts"] != counts
            or roster["arms"] != list(ARMS) or roster["manifest_sha256"] != bindings[prep / "manifest.json"]
            or roster["source_freeze_sha256"] != prep_digest):
        raise ValueError("Prepared receipt identities, four arms or deterministic gate changed")
    stage = read(run / "stage.json")
    runtime = read(run / "runtime.json")
    pinned_runtime = read(reference)
    if (stage["panel_sha256"] != bindings[run / "panel.json"] or stage["preflight_sha256"] != bindings[run / "preflight.json"]
            or stage["source_freeze_sha256"] != prep_digest or stage["gate_ids"] != gates or stage["expected_counts"] != counts
            or stage["training"] is not False or runtime["training"] is not False or runtime["study_kind"] != worker.STUDY
            or runtime["worker_preflight_sha256"] != bindings[run / "preflight.json"]
            or runtime["worker_sha256"] != bindings[frozen_worker] or sha(Path(worker.__file__)) != bindings[frozen_worker]
            or runtime["reference_runtime_sha256"] != bindings[reference] or stage["runtime_reference_sha256"] != bindings[reference]
            or any(runtime[key] != pinned_runtime[key] for key in worker.MODEL_IDENTITY)):
        raise ValueError("The recorded GPU runtime and planned stage do not bind the CPU input or checkpoint")
    state = read(run / "status.json")
    if (state["stage"] != "complete" or state["study_kind"] != worker.STUDY or state["freeze_sha256"] != digest
            or state["manifest_sha256"] != roster["manifest_sha256"] or state["panel_sha256"] != bindings[run / "panel.json"]
            or state["parents"] != len(photos) or state["questions"] != len(ids)
            or state["gate_ids"] != gates or state["arms"] != list(ARMS) or state["counts"] != counts
            or state["expected_counts"] != counts
            or read(run / "gpu_gates.json") != {"passed": True, "gate_ids": gates, "count": counts["gate"]}):
        raise ValueError("The terminal GPU run does not match the frozen gate and QA contract")

    ledger_path = run / "requests.jsonl"
    records = load_rows(ledger_path)
    ordered = [(kind, uid, arm, None) for kind, parents in (("gate", gates), ("qa", photos))
               for parent in parents for uid, arm in worker.request_order(photos[parent], kind)]
    all_keys = {(kind, question["id"], arm, None) for kind, parents in (("gate", gates), ("qa", photos))
                for parent in parents for question in photos[parent]["questions"] for arm in ARMS}
    if len(ordered) != counts["gate"] + counts["qa"] or set(ordered) != all_keys or list(records) != ordered:
        raise ValueError("Ledger differs from the frozen ordered grid of eight gate and all QA requests")
    native_fields = ("answer", "token_ids", "generated_tokens", "truncated")
    for question in photos[gates[0]]["questions"]:
        uid = question["id"]
        gate, qa = (records[kind, uid, "native", None] for kind in ("gate", "qa"))
        if any(gate[key] != qa[key] for key in native_fields):
            raise ValueError(f"Native gate and QA generation differ at {uid}")
    rows = []
    for kind, parents in (("gate", gates), ("qa", photos)):
        for parent in parents:
            photo = photos[parent]
            answers = {question["id"]: {arm: records[kind, question["id"], arm, None] for arm in ARMS}
                       for question in photo["questions"]}
            worker.audit_family(photo, answers, expected, kind)
            if kind == "qa":
                rows.append(record_receipt(photo, answers))
    return {"study_kind": worker.STUDY, "scope": "Development CORD receipt pilot on preselected readable same-format fields",
            "proof": {"freeze_sha256": digest, "source_freeze_sha256": prep_digest,
                      "requests_sha256": sha(ledger_path), "actual_requests": counts, "gate_ids": gates,
                      "native_gate_repeat_exact_questions": 2,
                      "all_live_rows_match_cpu_witness": True, "training": False},
            "scores": {"exact_printed": score(rows, str.strip), "grouping_normalized": score(rows, grouping_normalized)},
            "per_receipt": rows}


def markdown(report):
    strict = report["scores"]["exact_printed"]
    relaxed = report["scores"]["grouping_normalized"]
    count = strict["n"]
    proof = report["proof"]["actual_requests"]
    lines = ["# CORD 同格式价格字段竞争先导", "",
             f"在 {count} 张预先筛选的开发收据上完成 {proof['gate']} 次真实门禁和 {proof['qa']} 次正式问答。"
             "各请求的视觉输入均已与冻结的 CPU 收据核对。模型权重冻结。", "",
             "| 条件 | 被改价商品答对 | 未改价商品答对 |", "| --- | ---: | ---: |"]
    for arm, name in zip(ARMS, ARM_LABELS, strict=True):
        correct = strict["correct_by_arm"][arm]
        lines.append(f"| {name} | {correct['edited']}/{count} | {correct['unaffected']}/{count} |")
    lines += ["", "| 收据级对照 | 印刷格式精确匹配 | 去分组符诊断 |", "| --- | ---: | ---: |"]
    for key, label in (("target_strict_edit_efficacy", "被改价商品从准确旧价切换到准确新价"),
                       ("induced_new_distractor", "未改价商品从正确价格切换到新干扰价"),
                       ("wrong_field_following", "未改价商品从旧干扰价跟随到新干扰价")):
        lines.append(f"| {label} | {strict[key]}/{count} | {relaxed[key]}/{count} |")
    adoption = [result["paired_new_adoption"] for result in (strict, relaxed)]
    lines.append("| 未改价问题命中新干扰价，由旧价重放到变更 | " + " | ".join(
        f"{entry['before']}/{count} → {entry['after']}/{count}" for entry in adoption) + " |")
    mask = strict["context_mask_sham_vs_pristine"]["unaffected"]
    lines += ["", f"原始局部到遮盖上下文的旧价重放，未改价问题答对数为 {mask['before']}/{count} → {mask['after']}/{count}。"
              "主对照的两个版本都使用同一遮盖。去分组符诊断保留前导零，并检验分组符的位置。"
              "各项计数限于当前开发收据。", ""]
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prep-dir", type=Path, required=True)
    args = parser.parse_args()
    run, prep = (path.resolve(strict=True) for path in (args.run_dir, args.prep_dir))
    output = run / "analysis"
    json_path, markdown_path = output / "report.json", output / "report.md"
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(f"Preserving the existing reports in {output}")
    report = audit(run, prep)
    rendered = markdown(report)
    save(json_path, report)
    markdown_path.write_text(rendered, encoding="utf-8")
    print(f"Audited CORD pilot: {json_path}", flush=True)


if __name__ == "__main__":
    main()
