"""Freeze and score cross-architecture TAT-DQA author questions using terminal ledgers only."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_author_target_dose_glm_run as glm
from scripts.rres_roi_readout import (
    tatdqa_target_dose_original_question_qwen3_run as qwen,
)
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.tatdqa_fresh_connected_reserve_pair_score import (
    numeric_currency_sensitivity,
)


OUT = glm.ROOT / "cpu_tatdqa_author_dose_cross_arch_20261203_v2"
GLM_PIN = "51d2beea4f24a05d4bbc4136be924cdbf987e20752aafdba6de98c3a5bf5259a"
QWEN_PIN = glm.AUTHOR_PIN
QWEN_LEDGER = "1cb285164eb232ca4fc320b87575ae69f6787308c875bdf8cbe58e2091d64b60"
ARMS, LOW, REAL, SHAM = glm.ARMS, glm.LOW, glm.REAL, glm.SHAM
ORDERS = tuple(glm.native.ORDERS)
LEVELS = (2, 8)
QOPTICS = qwen.dose.OPTICS / "report.json"
GOPTICS = glm.native.OUT / "optics.json"
RAW = glm.native.INTAKE / "manifest.json"
MODELS = ("qwen3", "glm_4_1v")
MODES = ("strict", "legacy_dollar_prefix", "published_unit_format")
UNKNOWN = frozenset(("cap", "empty", "unparsed"))
POLICY = {
    "scope": "Four fixed, previously exposed original TAT-DQA pages with both selected directions, both "
    "view orders and 25%/100% target residuals. One joint inference condition is a page/target/dose/order group.",
    "comparability": "Exact source PDF page raster and digit/crop rectangles, verbatim author question, field binding, "
    "nominal dose and 86-token grid. Qwen3 uses native 16-pixel patches and greedy cap 128. "
    "GLM uses native 14-pixel patches, native seeded sampling and cap 2048. Visual tensors and decoding regimes differ.",
    "strict": "Use the original entire-answer numeric parser with an empty question, preserving any printed units. "
    "Numerical equality is exact after comma and decimal normalization. No rounding, scaling or multiple answers.",
    "legacy_dollar_prefix": "Reproduce the existing optional standalone leading dollar sign removal across the panel. "
    "The primary is unchanged and the legacy result contains unitless share-count groups.",
    "published_unit_format": "Permit only the optional leading dollar sign on monetary families established by their "
    "registered answer aliases. Allow a percent spelling only for explicit percent questions "
    "with two percent references. No suffix, scale, unit inference or rescaling.",
    "primary": "Both controls must be exact target under both architectures in a matched group. "
    "Then both true outputs must be resolved numeric to compare exact rival counts. "
    "Report both, Qwen-only, GLM-only and neither on that joint denominator, with unresolved coverage retained.",
    "missing": "Report capped, empty and unparsed arms on the full matched panel. A definite wrong parsed control "
    "settles ineligibility for the joint endpoint. If no control is wrong but one is missing, keep eligibility unresolved.",
    "repetition": "Compare orders separately; include same parent/field repeat across both only when both order cells are resolved.",
}


def register():
    q_digest, _, qitems, qproof, _ = qwen.panel(qwen.RUN)
    g_digest, gstage, gitems, gproof = glm.panel(glm.RUN)
    if (q_digest, g_digest) != (QWEN_PIN, GLM_PIN) or verify_freeze(
        glm.native.INTAKE
    ) != glm.native.INTAKE_SHA:
        raise ValueError("The frozen architecture input arms or common source changed")
    if (
        verify_freeze(QOPTICS.parent)
        != read(qwen.dose.RUN / "manifest.json")["dose_freeze_sha256"]
    ):
        raise ValueError(
            "Qwen target optical support is different from the frozen native ladder"
        )
    q_by_id = {row["id"]: row for row in qitems}
    q_packs = {row["id"]: row["arms"] for row in qproof["rows"]}
    q_optics = {
        (parent, field["original_id"]): field
        for parent, fields in read(QOPTICS)["parents"].items()
        for field in fields
    }
    g_optics = {
        row["parent"]: {field["value"]: field for field in row["fields"]}
        for row in read(GOPTICS)["parents"]
        if row["eligible"]
    }
    raw = {row["id"]: row for row in read(RAW)["items"]}
    g_manifest = read(glm.RUN / "manifest.json")
    money = {
        row["parent"]
        for row in gitems
        if any(
            numeric_currency_sensitivity(alias) != alias
            for alias in row["reference_aliases"]
        )
    }
    groups = []
    for g in gitems:
        q = q_by_id[g["qwen_author_id"]]
        target_id, rival_id = g["target_original_id"], g["selected_original_id"]
        order, dose, parent = g["image_order"], g["dose_eighths"], g["parent"]
        target, rival = g["printed_expected"], g["other_printed"]
        slot = g["asked_crop_slot"]
        if (
            tuple(
                g[key]
                for key in (
                    "parent",
                    "target_original_id",
                    "selected_original_id",
                    "image_order",
                    "dose_eighths",
                    "actual_visual_k",
                    "question",
                    "prompt",
                    "reference_aliases",
                )
            )
            != tuple(
                q[key]
                for key in (
                    "parent",
                    "target_original_id",
                    "selected_original_id",
                    "image_order",
                    "dose_eighths",
                    "actual_visual_k",
                    "question",
                    "prompt",
                    "reference_aliases",
                )
            )
            or g["source_group_id"] != q["original_group_id"]
            or q["asked_image_slot"] != slot
            or q["ordered_printed_values"][slot - 2] != target
            or q["ordered_printed_values"][3 - slot] != rival
            or q["prompt"]
            != q["question"] + qwen.ORIGINAL.source_panel.native.factorial.PROMPT_SUFFIX
        ):
            raise ValueError(
                f"Native author question or physical field IDs disagree at {g['id']}"
            )
        target_raw, rival_raw = raw[target_id], raw[rival_id]
        if (
            target_raw["parent"] != parent
            or rival_raw["parent"] != parent
            or target_raw["question"] != q["question"]
            or target_raw["raw"] != rival_raw["raw"]
            or target_raw["answers"] != q["reference_aliases"]
        ):
            raise ValueError(
                "The two roles did not come from the same parent raster and original author package"
            )
        fields = {}
        for field_id, word in ((target_id, target), (rival_id, rival)):
            common = raw[field_id]
            local = g_optics[parent][word]
            coords = common["value"]["bbox"]
            bbox = [coords[0], coords[1], coords[0] + coords[2], coords[1] + coords[3]]
            if (
                local["source_box_xyxy"] != common["layout"]["source_box"]
                or local["raw_digit_xyxy"] != bbox
                or word != common["value"]["text"]
                or not local["outside_numeric_guard_rgb_exact"]
                or not local["exact_native14_signed_vector_each_patch"]
                or not all(local["gates"].values())
            ):
                raise ValueError(
                    "The two native raster routes do not share the authentic registered numeral rectangle"
                )
            native_q = q_optics[parent, field_id]
            if native_q["printed_number"] != word:
                raise ValueError("The graded Qwen donor changed the printed role")
            fields[field_id] = {
                "printed": word,
                "common_source_crop_xyxy": local["source_box_xyxy"],
                "common_source_digit_xyxy": bbox,
                "glm_native_guard_xyxy": local["guard_xyxy"],
                "qwen_native_guard_xyxy": native_q["numeric_guard"],
                "native_glm_sham_signed_exact": local[
                    "exact_native14_signed_vector_each_patch"
                ],
            }
        qdose = q_optics[parent, target_id]["doses"][str(dose)]
        gdose = g_manifest["physical"][parent][target_id][str(dose)]
        if (
            gdose["printed_value"] != target
            or gdose["source_box_xyxy"] != fields[target_id]["common_source_crop_xyxy"]
            or not gdose["trusted"]
            or not qdose["trusted"]
            or qdose["source_residual_fraction"] != dose / 8
            or abs(gdose["measured_rgb_rms_relative_to_full"] - dose / 8) > 0.01
            or abs(qdose["measured_rgb_rms_relative_to_full"] - dose / 8) > 0.01
        ):
            raise ValueError("Registered target-dose optics or source support changed")
        native_support = {}
        for arm in ARMS:
            qviews = q["arms"][arm]["views"]
            gviews = g["arms"][arm]
            qp = q_packs[q["id"]][arm]
            gp = gproof["cases"][g["id"]]["arms"][arm]
            if (
                qviews[slot - 1] != qdose["view"]
                or [view["grid"] for view in qviews] != gp["grid_thw"]
                or gp["grid_thw"] != qp["image_grid_thw"]
                or gp["visual_k"] != 86
                or qp["actual_visual_k"] != 86
                or any(
                    [size * 7 // 8 for size in a["wh"]] != b["wh"]
                    for a, b in zip(qviews, gviews, strict=True)
                )
                or not gproof["cases"][g["id"]]["rival_only_allowed_native_bf16_rows"]
            ):
                raise ValueError(
                    "Native layout, token budget or registered donor differs"
                )
            native_support[arm] = {
                "qwen_rgb": qp["rgb_sha256"],
                "glm_rgb": gp["rgb_sha256"],
                "common_grid": gp["grid_thw"],
            }
        parser = qwen.ORIGINAL.score.numeric
        values = [parser(value, "") for value in (target, rival)]
        if (
            None in values
            or values[0] == values[1]
            or (parent in money and any(value[1] for value in values))
        ):
            raise ValueError("Exact units or registered scalar values differ")
        groups.append(
            {
                "parent": parent,
                "dose_eighths": dose,
                "order": order,
                "target_original_id": target_id,
                "rival_original_id": rival_id,
                "visual_tokens": 86,
                "question": q["question"],
                "source_prompt": q["prompt"],
                "expected": target,
                "rival": rival,
                "reference_aliases": q["reference_aliases"],
                "printed_unit": values[0][1],
                "monetary_family_by_author_alias": parent in money,
                "raw_source_page": target_raw["raw"],
                "raw_fields": fields,
                "native_visual_proofs": native_support,
                "target_dose_ocr_trusted": {
                    "qwen3": qdose["trusted"],
                    "glm_4_1v": gdose["trusted"],
                },
                "target_relative_rms": {
                    "qwen3": qdose["measured_rgb_rms_relative_to_full"],
                    "glm_4_1v": gdose["measured_rgb_rms_relative_to_full"],
                },
                "request_ids": {"qwen3": q["id"], "glm_4_1v": g["id"]},
            }
        )
    if (
        len(groups) != 32
        or len({row["request_ids"]["qwen3"] for row in groups}) != 32
        or len({row["parent"] for row in groups}) != 4
        or gstage["counts"] != {"probe": 96, "gate": 4}
    ):
        raise ValueError("Only the fixed matched 32 groups may enter this analysis")
    census = Counter(
        (r["parent"], r["target_original_id"], r["dose_eighths"], r["order"])
        for r in groups
    )
    for parent in {row["parent"] for row in groups}:
        targets = {r["target_original_id"] for r in groups if r["parent"] == parent}
        if len(targets) != 2 or any(
            census[parent, target, dose, order] != 1
            for target, dose, order in product(targets, LEVELS, ORDERS)
        ):
            raise ValueError(
                "The two directions and paired orders must be complete at both target doses"
            )
    return groups


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    groups = register()
    out.mkdir(exist_ok=False)
    plan = out / "plan.json"
    save(
        plan,
        {
            "policy": POLICY,
            "groups": groups,
            "input_fingerprints": {"qwen3": QWEN_PIN, "glm_4_1v": GLM_PIN},
            "glm_partial_answers_read": 0,
            "model_answers_used_for_matching": False,
        },
    )
    code = Path(copy2(__file__, out / Path(__file__).name))
    inputs = [plan, code, QOPTICS, GOPTICS, RAW]
    for run in (glm.RUN, qwen.RUN):
        inputs.extend(
            run / name
            for name in ("freeze.json", "manifest.json", "processor.json", "stage.json")
        )
    save(out / "freeze.json", {"files": [pin(path) for path in inputs]})
    print("Frozen author-Q cross-architecture plan", verify_freeze(out), flush=True)


def terminal_ready():
    states = {}
    for name, run in zip(MODELS, (qwen.RUN, glm.RUN), strict=True):
        state = read(run / "status.json")["stage"]
        if state == "complete" and not (run / "analysis/report.json").exists():
            state = "terminal_report_pending"
        states[name] = state
    return states


def terminal():
    _, qrows, _, _, qr = qwen.audit(qwen.RUN, qwen.panel, qwen.CAP)
    qreport = read(qwen.RUN / "analysis/report.json")
    if (
        qr != qreport["audit"]
        or qr["ledger_sha256"] != QWEN_LEDGER
        or qr["counts"] != qwen.COUNTS
        or qreport["count_exact_gpu_visual_mode_matches"] != 396
    ):
        raise ValueError(
            "The Qwen3 authored ledger or native four-stream/gate audit changed"
        )
    digest, stage, items, proof = glm.panel(glm.RUN)
    state, runtime = (read(glm.RUN / name) for name in ("status.json", "runtime.json"))
    native_report = read(glm.RUN / "analysis/report.json")
    ledger = glm.RUN / "requests.jsonl"
    if (
        state["stage"] != "complete"
        or state["freeze_sha256"] != digest
        or state["counts"] != stage["counts"]
        or runtime["native_decode"] != stage["decode"]
        or runtime["max_new_tokens"] != glm.CAP
        or runtime["training"]
        or sha(ledger) != native_report["ledger_sha256"]
    ):
        raise ValueError("Native GLM terminal ledger or actual decode receipt changed")
    raw = load_rows(ledger)
    if list(raw) != list(glm.native.schedule(stage, items)):
        raise ValueError("Native GLM terminal request census or order changed")
    for (_, uid, arm, _), row in raw.items():
        source = proof["cases"][uid]
        frozen = source["arms"][arm]
        if (
            row["vision_calls"] != 1
            or row["visual_k"] != 86
            or row["seed"] != source["seed"]
            or row["rgb_sha256"] != frozen["rgb_sha256"]
            or row["grids"] != frozen["grid_thw"]
            or not all(row["runtime_integrity"].values())
            or not 0
            < row["generated_tokens"]
            == len(row["generated_token_ids"])
            <= glm.CAP
            or (row["truncated"] and row["generated_tokens"] != glm.CAP)
            or any(
                row["actual_layout"][key] != frozen[key]
                for key in (*glm.native.stock.LAYOUT_FIELDS, "roi_bf16_sha256")
            )
        ):
            raise ValueError(
                "GLM actual visual layout, RNG seed or cap differs from the frozen native packet"
            )
    for uid, arm in stage["gates"]:
        anchor = raw["probe", uid, arm, None]
        if any(
            raw["gate", uid, arm, repeat][key] != anchor[key]
            for repeat in range(2)
            for key in glm.native.glm.REPLAY_KEYS
        ):
            raise ValueError(
                "A native GLM registered replay or matching probe diverged"
            )
    grows = {
        item["id"]: {arm: raw["probe", item["id"], arm, None] for arm in ARMS}
        for item in items
    }
    gr = {
        "freeze_sha256": digest,
        "counts": state["counts"],
        "ledger_sha256": sha(ledger),
        "native_replay_gates_exact": 4,
        "max_new_tokens": runtime["max_new_tokens"],
    }
    return {"qwen3": qrows, "glm_4_1v": grows}, {"qwen3": qr, "glm_4_1v": gr}


def classify(row, group, mode):
    if row["truncated"]:
        return "cap"
    if row.get("answer_absent", False) or not row["answer"].strip():
        return "empty"
    parser = qwen.ORIGINAL.score.numeric
    source = row["answer"]
    if mode == "legacy_dollar_prefix" or (
        mode == "published_unit_format" and group["monetary_family_by_author_alias"]
    ):
        source = numeric_currency_sensitivity(source)
    parse_question = ""
    if mode == "published_unit_format":
        expected, rival = (parser(group[key], "") for key in ("expected", "rival"))
        if (
            expected[1] in ("%", "percent")
            and rival[1] in ("%", "percent")
            and ("percent" in group["question"].lower() or "%" in group["question"])
        ):
            parse_question = group["question"]
    target, rival = (
        parser(group[key], parse_question) for key in ("expected", "rival")
    )
    answer = parser(source, parse_question)
    return (
        "unparsed"
        if answer is None
        else "own"
        if answer == target
        else "other_slot"
        if answer == rival
        else "other_numeric"
    )


def adjudicate(rows, mode):
    counts, coverage = Counter(), {model: {} for model in MODELS}
    comparable = []
    for model in MODELS:
        for arm in ARMS:
            coverage[model][arm] = dict(
                Counter(row["models"][model][arm]["class"][mode] for row in rows)
            )
    for row in rows:
        controls = [
            row["models"][model][arm]["class"][mode]
            for model, arm in product(MODELS, (LOW, SHAM))
        ]
        true = {model: row["models"][model][REAL]["class"][mode] for model in MODELS}
        if any(label not in UNKNOWN and label != "own" for label in controls):
            result = "control_wrong"
        elif any(label in UNKNOWN for label in controls):
            result = "unresolved_controls"
        elif any(label in UNKNOWN for label in true.values()):
            result = "joint_controls_correct_unresolved_true"
        else:
            hits = tuple(true[model] == "other_slot" for model in MODELS)
            result = {
                (True, True): "both_rival",
                (True, False): "qwen_only_rival",
                (False, True): "glm_only_rival",
                (False, False): "neither_rival",
            }[hits]
            comparable.append((row, result))
        counts[result] += 1
    repeats = defaultdict(dict)
    for row, result in comparable:
        repeats[row["parent"], row["target_original_id"]][row["order"]] = result
    two_orders = {
        key: values for key, values in repeats.items() if set(values) == set(ORDERS)
    }
    return {
        "registered_groups": len(rows),
        "registered_parents": len({row["parent"] for row in rows}),
        "joint_control_correct": len(comparable)
        + counts["joint_controls_correct_unresolved_true"],
        "joint_control_correct_and_both_true_resolved": len(comparable),
        "joint_outcome_counts": dict(counts),
        "matched_parent_count_with_both_true_resolved": len(
            {r["parent"] for r, _ in comparable}
        ),
        "both_orders_comparable_fields": len(two_orders),
        "both_architecture_rival_in_both_orders": [
            {"parent": parent, "target_original_id": uid}
            for (parent, uid), values in two_orders.items()
            if set(values.values()) == {"both_rival"}
        ],
        "architecture_coverage_by_arm_full_matched_roster": coverage,
    }


def score(out):
    checksum = verify_freeze(out)
    plan = read(out / "plan.json")
    if (
        sha(Path(__file__)) != sha(out / Path(__file__).name)
        or plan["policy"] != POLICY
        or plan["groups"] != register()
    ):
        raise ValueError("The frozen input matching protocol changed")
    states = terminal_ready()
    if set(states.values()) != {"complete"}:
        print(f"No GLM ledger opened; terminal receipts required: {states}", flush=True)
        return
    destination = out / "terminal_analysis.json"
    if destination.exists():
        raise FileExistsError(destination)
    outputs, receipts = terminal()
    groups = []
    for group in plan["groups"]:
        answers = {}
        for model in MODELS:
            response = outputs[model][group["request_ids"][model]]
            answers[model] = {
                arm: {
                    "answer": row["answer"],
                    "generated_tokens": row["generated_tokens"],
                    "truncated": row["truncated"],
                    "class": {mode: classify(row, group, mode) for mode in MODES},
                }
                for arm, row in response.items()
            }
        groups.append({**group, "models": answers})
    summary = {}
    for level in LEVELS:
        rows = [row for row in groups if row["dose_eighths"] == level]
        summary[str(level)] = {
            mode: {
                "all": adjudicate(rows, mode),
                "by_order": {
                    order: adjudicate([r for r in rows if r["order"] == order], mode)
                    for order in ORDERS
                },
            }
            for mode in MODES
        }
    save(
        destination,
        {
            "plan_freeze_sha256": checksum,
            "terminal_audits": receipts,
            "summary": summary,
            "rows": groups,
        },
    )
    dependencies = [destination, out / "freeze.json"]
    for run in (qwen.RUN, glm.RUN):
        dependencies.extend(
            run / name
            for name in (
                "requests.jsonl",
                "analysis/report.json",
                "status.json",
                "runtime.json",
            )
        )
    save(out / "terminal_freeze.json", {"files": [pin(path) for path in dependencies]})
    print(
        "Terminal jointly paired GLM and Qwen3 analysis", sha(destination), flush=True
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "score"))
    args = cli.parse_args()
    (freeze if args.action == "freeze" else score)(OUT)


if __name__ == "__main__":
    main()
