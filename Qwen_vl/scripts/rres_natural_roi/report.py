"""Independently audit and score the four matched natural-text arms."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from scripts.rres_natural_roi.worker import ARMS, MATCHED, MATCHED_LAYOUT, external
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (token != other)))
        previous = current
    return previous[-1]


def verify_request(row, view, witness):
    k = view["wh"][0] ** 2 // 784
    fixed = {"visual_k": k, "receiver_grid_thw": [view["grid"]], "donor_grid_thw": [view["grid"]],
             "receiver_source_sha256": view["sha256"], "receiver_rgb_sha256": view["rgb_sha256"], "vision_calls": 1,
             "receiver_packed_sha256": witness["packed_pixels_sha256"], "donor_packed_sha256": witness["packed_pixels_sha256"],
             "receiver_pixel_values_shape": witness["pixel_values_shape"]}
    fixed.update({key: witness[key] for key in ("attention_mask_sha256", "input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256",
                                               "prefill_cache_length_before", "prefill_cache_length", "prompt_tokens")})
    if (any(row[key] != value for key, value in fixed.items()) or row["status"] != "complete"
            or row["donor_features_sha256"] != row["consumed_features_sha256"]
            or any(not row[name] or not all(row[name].values()) for name in ("interface_checks", "external_checks", "reference_checks", "runtime_integrity"))):
        raise ValueError(f"Stock visual/reference mismatch for {row['id']}/{row['arm']}")
    length = row["generated_tokens"]
    if not 0 < length == len(row["token_ids"]) == len(row["step_logits_sha256"]):
        raise ValueError(f"Incomplete natural output trace for {row['id']}/{row['arm']}")


def audit(run, manifest, prepared, verifier=verify_request, match_fields=MATCHED_LAYOUT,
          replay_fields=(*external.NOOP_FIELDS, "attention_mask_sha256")):
    terminal, cpu_path = read(run / "status.json"), run / "worker_preflight.json"
    cpu, rows_path = read(cpu_path), run / "requests.jsonl"
    roster = {r["id"]: r for r in prepared["items"]}
    reserve = {r["id"]: r for r in prepared["fixtures"]}
    expected_counts = {"qa": 4 * len(roster), "gate": 4}
    if (terminal["stage"] != "complete" or terminal["counts"] != expected_counts or terminal["completed_parents"] != len(roster)
            or terminal["manifest_sha256"] != sha(manifest) or cpu["manifest_sha256"] != sha(manifest)
            or terminal["worker_preflight_sha256"] != sha(cpu_path) or cpu["expected_counts"] != expected_counts
            or not read(run / "gpu_gates.json")["passed"]):
        raise ValueError("Model execution, original duplicate replays or the CPU-bound count is incomplete")
    gate_views = terminal["gate_views"]
    if len(gate_views) != 2 or set(gate_views.values()) != {"low16", "source64"} or not gate_views.keys() <= reserve.keys():
        raise ValueError("Unexpected real technical fixtures")
    planned_qa = {(uid, arm) for uid in roster for arm in ARMS}
    planned_gates = {(uid, f"{view}_{kind}") for uid, view in gate_views.items() for kind in ("stock", "replay")}
    accepted = {"qa": {}, "gate": {}}
    for serialized in rows_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(serialized)
        uid, arm, kind = row["id"], row["arm"], row["kind"]
        records, planned = (roster, planned_qa) if kind == "qa" else (reserve, planned_gates)
        view = arm if kind == "qa" else gate_views[uid]
        if (uid, arm) not in planned or (uid, arm) in accepted[kind] or row["parent"] != records[uid]["parent"] or row["view"] != view:
            raise ValueError(f"Ledger record differs from the specified plan: {uid}/{arm}")
        verifier(row, records[uid]["views"][view], cpu["inputs"][uid][view])
        accepted[kind][uid, arm] = row
    if accepted["qa"].keys() != planned_qa or accepted["gate"].keys() != planned_gates:
        raise ValueError("The complete four-way matched ledger is required for scoring")
    matches = ((accepted["qa"][uid, a], accepted["qa"][uid, b], match_fields) for uid in roster for a, b in MATCHED)
    replay = ((accepted["gate"][uid, f"{view}_stock"], accepted["gate"][uid, f"{view}_replay"], replay_fields)
              for uid, view in gate_views.items())
    for control in (matches, replay):
        for a, b, fields in control:
            if any(a[name] != b[name] for name in fields):
                raise ValueError(f"Recomputed position or natural stock identity differs for {a['id']}")
    checks = {"counts": expected_counts, "ledger_sha256": sha(rows_path), "manifest_sha256": sha(manifest),
              "freeze_sha256": verify_freeze(run), "paired_same_layouts_verified": len(roster) * 2, "complete_fixture_replays": 2}
    return accepted["qa"], checks


def score(roster, ledger):
    rows = []
    for item in roster:
        answers = {arm: ledger[item["id"], arm]["answer"].strip() for arm in ARMS}
        word = item["word"]
        rows.append({"id": item["id"], "parent": item["parent"], "word": word, "stratum": item["stratum"],
                     "native_height": item["native_height"], "answers": answers,
                     "casefold_exact": {k: a.casefold() == word.casefold() for k, a in answers.items()},
                     "strict_exact": {k: a == word for k, a in answers.items()},
                     "normalized_levenshtein_error": {k: edit_distance(a.casefold(), word.casefold())/len(word) for k, a in answers.items()},
                     "truncated": {arm: ledger[item["id"], arm]["truncated"] for arm in ARMS}})
    return rows


def summary(rows, metric):
    points = {arm: [row[metric][arm] for row in rows] for arm in ARMS}
    a, b = ([int(c) - int(d) for c, d in zip(points[f"source{k}"], points[f"low{k}"], strict=True)] for k in (16, 64))
    improvements = {f"gain{k}": paired(points[f"source{k}"], points[f"low{k}"]) for k in (16, 64)}
    return {"parents": len(rows), "correct": {arm: sum(values) for arm, values in points.items()}, **improvements,
            "gain64_minus_gain16": paired(b, a)}


def emit(run, prepared, ledger, proof):
    rows = score(prepared["items"], ledger)
    outcomes = {k: summary(rows, k) for k in ("casefold_exact", "strict_exact")}
    counts = sorted(Counter(r["stratum"] for r in rows))
    strata = {c: summary([r for r in rows if r["stratum"] == c], "casefold_exact") for c in counts}
    primary = outcomes["casefold_exact"]["gain64"]
    passed = primary["delta_pp"] >= 5. and primary["ci95_pp"][0] > 0.
    cer = {arm: sum(r["normalized_levenshtein_error"][arm] for r in rows) / len(rows) for arm in ARMS}
    result = {"audit": proof, "outcomes": outcomes, "strata": strata, "rows": rows, "mean_normalized_levenshtein_error": cer,
              "decision": "replicate_fixed_roi_source_effect" if passed else "source_effect_gate_not_met"}
    path = run / "analysis/report.json"
    save(path, result)
    c = outcomes["casefold_exact"]["correct"]
    n = len(rows)
    lines = ["# 未编辑词框的匹配取样结果", "", f"正式样本 {n} 张，固定位置与提示按四臂核验。", "",
             "| 接收 token | 低清答对 | 原图答对 | 原图减低清 | 95% 父图区间 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for k in (16, 64):
        paired_result = outcomes["casefold_exact"][f"gain{k}"]
        lo, hi = paired_result["ci95_pp"]
        lines.append(f"| {k} | {c[f'low{k}']}/{n} | {c[f'source{k}']}/{n} | {paired_result['delta_pp']:+.2f} pp | [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", f"预定主比较结果 `{result['decision']}`。", "",
                  "[结构化报告](report.json) · [逐题账本](../requests.jsonl)"])
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result["decision"], c, primary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    run, manifest = args.run_dir.resolve(), args.manifest.resolve(strict=True)
    prepared = read(manifest)
    ledger, proof = audit(run, manifest, prepared)
    emit(run, prepared, ledger, proof)


if __name__ == "__main__":
    main()
