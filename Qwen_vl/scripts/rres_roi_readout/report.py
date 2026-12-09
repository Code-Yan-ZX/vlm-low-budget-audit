"""Recompute the frozen six-arm natural ROI contrasts from the actual ledger."""

from argparse import ArgumentParser
import json
from pathlib import Path

from scripts.rres_merger_crossover.worker import DESTINATION_FIELDS, DONOR_FIELDS, map_sha
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_same_pixel_external.worker import NOOP_FIELDS


ARMS = ("native16", "native64", "pixel64", "repeat64", "center16", "mean16")
EXPECTED = {"qa": 384, "gate": 8}
LAYOUT = tuple(k for k in DESTINATION_FIELDS if k not in {"receiver_rgb_sha256", "receiver_packed_sha256"}) + ("attention_mask_sha256",)
REPLAY = (*NOOP_FIELDS, "attention_mask_sha256")
HISTORY_REPLAY = tuple(k for k in REPLAY if k not in {"map_sha256"})


def ledger(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["kind"], row["id"], row["arm"])
            if key in records or row["status"] != "complete":
                raise ValueError(f"Duplicate or incomplete request: {key}")
            records[key] = row
    return records


def equal(a, b, fields, label):
    differences = [key for key in fields if a[key] != b[key]]
    if differences:
        raise ValueError(f"Unexpected {label} differences for {a['id']}: {differences}")


def read_history(reference):
    status = read(reference / "status.json")
    result = read(reference / "analysis/report.json")
    path = reference / "requests.jsonl"
    if status["stage"] != "complete" or status["counts"] != {"qa": 256, "gate": 4} or result["audit"]["ledger_sha256"] != sha(path):
        raise ValueError("The previous low-crop reference is incomplete or changed")
    return ledger(path), result["audit"]


def check_actual(row, item, inputs, donor, receiver, indices):
    d, r = (item["views"][name] for name in (donor, receiver))
    witness_d, witness_r = (inputs[name] for name in (donor, receiver))
    condition = row["arm"].split("_")[0]
    mode = {"repeat64": "repeat", "center16": "nearest", "mean16": "equal_area"}.get(condition, "identity")
    transport = row["transport"]
    length = row["generated_tokens"]
    expected = {"parent": item["parent"], "vision_calls": 1, "image_slots": 1, "image_feature_calls": 1,
                "condition": condition, "donor_view": donor, "receiver_view": receiver,
                "donor_grid_thw": [d["grid"]], "receiver_grid_thw": [r["grid"]],
                "donor_rgb_sha256": d["rgb_sha256"], "receiver_rgb_sha256": r["rgb_sha256"],
                "donor_source_sha256": d["sha256"], "receiver_source_sha256": r["sha256"],
                "donor_packed_sha256": witness_d["packed_pixels_sha256"], "receiver_packed_sha256": witness_r["packed_pixels_sha256"],
                "attention_mask_sha256": witness_r["attention_mask_sha256"], "input_ids_sha256": witness_r["input_ids_sha256"],
                "donor_k": d["wh"][0] ** 2 // 784, "visual_k": r["wh"][0] ** 2 // 784,
                "map_sha256": map_sha(indices), "prefill_cache_length_before": 0}
    fields = [key for key, value in expected.items() if row[key] != value]
    if (fields or not 0 < length == len(row["token_ids"]) == len(row["step_logits_sha256"])
            or row["first_logits_sha256"] != row["step_logits_sha256"][0] or row["truncated"]
            or row["mapped_features_sha256"] != row["consumed_features_sha256"]
            or row["final_cache_length"] != row["prefill_cache_length"] + length - 1
            or any(not row[key] or not all(row[key].values()) for key in ("interface_checks", "reference_checks", "runtime_integrity"))):
        raise ValueError(f"Original visual intake or actual consumption differs at {item['id']}/{row['arm']}: {fields}")
    if donor == receiver and row["donor_features_sha256"] != row["consumed_features_sha256"]:
        raise ValueError(f"A native diagonal changed visual features for {item['id']}/{row['arm']}")
    if (transport["mode"] != mode or transport["indices"] != indices or transport["selector_sha256"] != expected["map_sha256"]
            or transport["shape"] != ([16, 4] if mode == "equal_area" else [len(indices)])):
        raise ValueError(f"Transport binding differs for {item['id']}/{row['arm']}")
    if mode == "equal_area" and (transport["input_dtype"] != "torch.bfloat16" or transport["accumulator_dtype"] != "torch.float32"
                                 or len(transport["fp32_mean_sha256"]) != 64 or
                                 transport["bf16_mean_sha256"] != row["consumed_features_sha256"]):
        raise ValueError(f"Equal-area mean consumed different bytes for {item['id']}/{row['arm']}")


def audit(run, manifest, reference, *, independent=False):
    data = read(manifest)
    status = read(run / "status.json")
    gates = read(run / "gpu_gates.json")
    preflight_path = run / "worker_preflight.json"
    preflight = read(preflight_path)
    if (status["stage"] != "complete" or status["counts"] != EXPECTED or status["manifest_sha256"] != sha(manifest)
            or preflight["manifest_sha256"] != sha(manifest) or preflight["expected_counts"] != EXPECTED
            or status["worker_preflight_sha256"] != sha(preflight_path) or not gates["passed"]):
        raise ValueError("The archived CPU or actual GPU evidence does not bind the complete formal run")
    reference_freeze = verify_freeze(reference)
    if len(data["items"]) != 64 or len(data["fixtures"]) != 2:
        raise ValueError("Expected 64 formal parents and two distinct technical fixtures")
    history = None
    if independent:
        runtime_lineage = read(run / "runtime_lineage.json")
        if not runtime_lineage or not all(runtime_lineage.values()):
            raise ValueError("Independent GPU runtime lineage did not match the original checkpoint")
        for record in (preflight, status):
            if (record["previously_answered_formal_parents"] is not False or record["expected_historical_native_requests"] != 0
                    or record["reference_freeze_sha256"] != reference_freeze
                    or record["reference_runtime_sha256"] != sha(reference / "runtime.json") or "reference_requests_sha256" in record):
                raise ValueError("An independent run must bind the model lineage without historical QA")
    else:
        history, identity = read_history(reference)
        if reference_freeze != identity["freeze_sha256"]:
            raise ValueError("The archived QA reference freeze differs from its analysis")
    path = run / "requests.jsonl"
    records = ledger(path)
    expected_qa = {("qa", item["id"], arm) for item in data["items"] for arm in ARMS}
    expected_gates = {("gate", item["id"], f"{view}_{mode}") for item in data["fixtures"]
                      for view in ("native16", "native64") for mode in ("stock", "replay")}
    if records.keys() != expected_qa | expected_gates:
        raise ValueError("Unexpected or missing formal or technical requests")
    if independent and any(row["history_checks"] for row in records.values()):
        raise ValueError("An independent request used a historical reply check")
    maps = data["receiver_map"]
    controls = {"native16": ("native16", "native16", list(range(16))), "native64": ("native64", "native64", list(range(64))),
                "pixel64": ("pixel64", "pixel64", list(range(64))),
                "repeat64": ("native16", "pixel64", maps["small_donors_at_large_slots"]),
                "center16": ("native64", "native16", maps["large_nearest_donors_at_small_slots"]),
                "mean16": ("native64", "native16", [j for group in maps["large_members_per_small_cell"] for j in group])}
    for item in data["fixtures"]:
        for view in ("native16", "native64"):
            stock, replay = (records["gate", item["id"], f"{view}_{mode}"] for mode in ("stock", "replay"))
            for row in (stock, replay):
                check_actual(row, item, preflight["inputs"][item["id"]], *controls[view])
            equal(stock, replay, REPLAY, "full diagonal identity")
    scored = []
    for item in data["items"]:
        uid = item["id"]
        rows = {arm: records["qa", uid, arm] for arm in ARMS}
        for arm, row in rows.items():
            check_actual(row, item, preflight["inputs"][uid], *controls[arm])
        if history is not None:
            for new, old in (("native16", "low16"), ("native64", "low64")):
                equal(rows[new], history["qa", uid, old], HISTORY_REPLAY, "archived natural replay")
        for anchor, others in (("native16", ("center16", "mean16")), ("native64", ("pixel64", "repeat64"))):
            for other in others:
                equal(rows[anchor], rows[other], LAYOUT, "same-budget receiver")
        equal(rows["pixel64"], rows["repeat64"], DESTINATION_FIELDS + ("receiver_source_sha256",), "identical receiver RGB")
        for anchor, others in (("native16", ("repeat64",)), ("native64", ("center16", "mean16"))):
            for other in others:
                equal(rows[anchor], rows[other], DONOR_FIELDS, "same original encoder output")
        answers = {arm: row["answer"].strip() for arm, row in rows.items()}
        gold = item["word"]
        scored.append({"id": uid, "parent": item["parent"], "word": gold, "answers": answers,
                       "exact": {a: x.casefold() == gold.casefold() for a, x in answers.items()},
                       "case_sensitive_exact": {a: x == gold for a, x in answers.items()}})
    proof = {"counts": EXPECTED, "ledger_sha256": sha(path), "manifest_sha256": sha(manifest),
             "freeze_sha256": verify_freeze(run), "archived_natural_replays": 0 if independent else 128,
             "complete_fixture_replays": 4}
    if independent:
        proof.update(previously_answered_formal_parents=False, reference_freeze_sha256=reference_freeze,
                     runtime_lineage_sha256=sha(run / "runtime_lineage.json"))
    else:
        proof["reference_ledger_sha256"] = identity["ledger_sha256"]
    return scored, proof


def result(rows, *, independent=False):
    pairs = (("pixel64", "native64"), ("repeat64", "pixel64"), ("native16", "repeat64"), ("native16", "center16"),
             ("native16", "mean16"), ("repeat64", "native64"), ("native16", "native64"), ("center16", "mean16"))
    gains = {f"{a}_minus_{b}": paired([r["exact"][a] for r in rows], [r["exact"][b] for r in rows]) for a, b in pairs}
    def passes(key):
        row = gains[key]
        return row["delta_pp"] >= 5 and row["ci95_pp"][0] > 0

    reversal = all(gains[f"native16_minus_{arm}"]["delta_pp"] > 0 for arm in ("center16", "mean16"))
    common = {"parents": len(rows), "correct": {arm: sum(r["exact"][arm] for r in rows) for arm in ARMS},
              "case_sensitive_correct": {arm: sum(r["case_sensitive_exact"][arm] for r in rows) for arm in ARMS},
              "comparisons": gains}
    if independent:
        decisions = {"encoding_and_mapping": passes("repeat64_minus_pixel64") and reversal,
                     "fixed_64_receiver_primary": passes("repeat64_minus_pixel64"), "both_reverse_signs": reversal}
        return {**common, "thresholds_passed": decisions,
                "scope": "independent confirmation on previously unanswered known natural word crops"}

    loss = [row for row in rows if row["exact"]["native16"] and not row["exact"]["native64"]]
    if len(loss) != 7 or any(row["exact"]["native64"] and not row["exact"]["native16"] for row in rows):
        raise ValueError("Expected the archived seven losses and zero repairs after exact replay")
    rescued = {arm: sum(r["exact"][arm] for r in loss) for arm in ARMS}
    decisions = {"pixel_path": passes("pixel64_minus_native64") and rescued["pixel64"] >= 4,
                 "encoding_and_mapping": passes("repeat64_minus_pixel64") and rescued["repeat64"] >= 4 and reversal,
                 "receiver_layout_with_repeated_features": passes("native16_minus_repeat64") and 7-rescued["repeat64"] >= 4}
    return {**common, "archived_loss_ids": [r["id"] for r in loss], "recovered_of_seven": rescued,
            "thresholds_passed": decisions, "scope": "mechanistic comparison on outcome-exposed natural crops"}


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "reference", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--independent", action="store_true")
    args = parser.parse_args()
    rows, proof = audit(args.run_dir.resolve(), args.manifest.resolve(), args.reference.resolve(), independent=args.independent)
    scored = result(rows, independent=args.independent)
    output = args.run_dir / "analysis/report.json"
    save(output, {"audit": proof, **scored, "rows": rows})
    lines = ["# 固定低清词框的像素与特征交叉", ""]
    if args.independent:
        lines.extend(["64 张先前未答题的自然词框。", "", "| 条件 | 严格整词 |", "| --- | ---: |"])
        lines.extend(f"| `{arm}` | {scored['correct'][arm]}/64 |" for arm in ARMS)
    else:
        lines.extend([f"64 张已接触词框，{proof['archived_natural_replays']} 道历史自然答复逐位重放。", "",
                      "| 条件 | 严格整词 | 旧七图中答对 |", "| --- | ---: | ---: |"])
        lines.extend(f"| `{arm}` | {scored['correct'][arm]}/64 | {scored['recovered_of_seven'][arm]}/7 |" for arm in ARMS)
    lines.extend(["", "| 对照 | 差值 pp | 95% 父图区间 pp |", "| --- | ---: | ---: |"])
    for name, contrast in scored["comparisons"].items():
        lo, hi = contrast["ci95_pp"]
        lines.append(f"| `{name}` | {contrast['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", "[门槛及逐图结果](report.json) · [实际请求](../requests.jsonl)"])
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(scored["correct"], scored["thresholds_passed"], flush=True)


if __name__ == "__main__":
    main()
