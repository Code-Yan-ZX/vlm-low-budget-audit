"""Pre-freeze and audit the common-page Qwen3 and GLM single-slot readout comparison."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_glm_run as glm
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as qwen
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = glm.ROOT / "cpu_tatdqa_single_slot_cross_arch_prereg_20261203"
QWEN_SHA = "580102bcd17635c3685d2b5526922fbfc2ca4aa8edbfa2fff6cf5ba92f9ce777"
GLM_SHA = {"unedited": "7a1f8249d23fa41ff0ac9d4b43fd63e3c92a021b0bc9109fb4c30a1121f0127c",
           "edited": "3bb583f610ecbab90abf2ef2f310cfe4b0d53bb2e665993bba3366726f30cb57"}
ARMS, ROLES, ORDERS = glm.ARMS, glm.ROLES, glm.ORDERS
LOW, TRUE, SHAM = ARMS
MODELS = ("qwen3", "glm_4_1v")
MISSING = ("cap", "empty", "unparsed")
CLASSES = ("own", "other_slot", "other_numeric", *MISSING)
POLICY = {
    "unit": "Eleven common admitted pages, each with both selected numerals and opposite image orders. "
            "Forty 86K and four 80K groups. Count original pages independently and keep both selected directions on each page.",
    "architecture": "Source-page and crop coordinates, selected field, named image order and realized K align. Qwen3 and GLM use "
                    "different native pixels (16px versus 14px patches), separate same-patch residual controls, slightly different "
                    "single-position text, and their native generation policy and caps (128 versus 256). Quoted contrasts are "
                    "within-architecture descriptive replications on a common roster.",
    "primary": "When asking the unedited crop, measure exact restored-number answers versus both low and sham on the same "
               "physical input family. A hit requires true other_slot with low and sham not other_slot and all three parsed. "
               "Report hits, non-hits, cap/empty/unparsed-by-arm and indeterminate triplets on the full registered denominator.",
    "reverse_probe": "When asking the edited crop, score exact selected numeral versus both controls using the same strict "
                     "triplet rule. Also report joint true unedited rivalry and edited own readout, and joint strict hits.",
    "ordering": "Report each named crop order and each actual asked slot. A persistent directional effect requires two "
                "crop orders on a single selected numeral and source page. Never count two orders as independent pages.",
    "normalization": "Use the same entire-answer numeric parser for both model ledgers with no unit clues from the prompt. "
                     "Record cap before empty, empty before unparsed, then exact asked, exact other, or different parsed numeral.",
}


def registered():
    q_hash, _, q_items, q_cpu, _ = qwen.panel(qwen.RUN)
    if q_hash != QWEN_SHA:
        raise ValueError("The independently executed Qwen3 single-slot source changed")
    q_input = {row["id"]: row["arms"] for row in q_cpu["rows"]}
    q_cases = defaultdict(dict)
    for item in q_items:
        role = "edited" if item["asked_edited_slot"] else "unedited"
        q_cases[item["joint_probe_id"]][role] = item
    g_cards = {}
    for role in ROLES:
        g_hash, _, items, cpu = glm.panel(glm.OUT / role)
        if g_hash != GLM_SHA[role]:
            raise ValueError("The original natively rendered GLM role freeze changed")
        g_cards[role] = {row["source_group_id"]: (row, cpu["cases"][row["id"]]) for row in items}
    ids = set(g_cards[ROLES[0]])
    if len(q_cases) != 48 or len(ids) != 44 or ids != set(g_cards[ROLES[1]]) or not ids <= set(q_cases):
        raise ValueError("Exactly 44 common physically admitted visual groups and both roles are required")
    optics = read(glm.OUT / "optics.json")
    original = {item["id"]: item for item in read(glm.INTAKE / "manifest.json")["items"]}
    pages = {row["parent"]: row for row in optics["parents"]}
    if (verify_freeze(glm.INTAKE) != glm.INTAKE_SHA or optics["registered_parents"] != 12
            or optics["qualified_parents"] != 11 or optics["model_outcomes_read"] or optics["gpu_requests"]):
        raise ValueError("The original 12-page optical census changed")
    included, excluded = [[], []]
    for source_id, pair in q_cases.items():
        anchor = pair["unedited"]
        if source_id not in ids:
            if pages[anchor["parent"]]["eligible"]:
                raise ValueError("A missing group belongs to an admitted optical page")
            excluded.append({"source_group_id": source_id, "parent": anchor["parent"], "k": anchor["actual_visual_k"],
                             "optical_only_exclusion": True})
            continue
        roles = {}
        same_geometry = {}
        for name in ROLES:
            q_item = pair[name]
            g_item, g_cpu = g_cards[name][source_id]
            slot = q_item["asked_image_slot"] - 2
            expected = q_item["ordered_printed_values"]
            own, other = expected[slot], expected[1 - slot]
            if (g_item["asked_crop_slot"] != slot + 2 or g_item["printed_expected"] != own or g_item["other_printed"] != other
                    or g_item["parent"] != anchor["parent"] or g_item["image_order"] != anchor["image_order"]
                    or g_item["selected_original_id"] != anchor["selected_original_id"] or g_item["actual_visual_k"] != anchor["actual_visual_k"]
                    or not g_cpu["other_view_and_outside_guard_bf16_exact"]):
                raise ValueError("Matched roles must retain field identity, authentic numerals, order and K")
            source_page = pages[g_item["parent"]]
            if not source_page["eligible"]:
                raise ValueError("A GLM stock packet entered despite failing the registered optical gate")
            for field in q_item["ordered_original_ids"]:
                raw = original[field]
                proof = next(row for row in source_page["fields"] if row["value"] == raw["value"]["text"])
                if raw["layout"]["source_box"] != proof["source_box_xyxy"]:
                    raise ValueError("The GLM rerender did not preserve the original exact physical rectangle")
                same_geometry[field] = proof["source_box_xyxy"]
            for arm in ARMS:
                q_view = q_item["arms"][arm]["views"]
                g_view = g_item["arms"][arm]
                if (any(list(b["wh"]) != [v * 7 // 8 for v in a["wh"]] for a, b in zip(q_view, g_view, strict=True))
                        or q_input[q_item["id"]][arm]["image_grid_thw"] != g_cpu["arms"][arm]["grid_thw"]):
                    raise ValueError("The matched token grid did not preserve the independently native raster scaling")
            roles[name] = {"qwen3": q_item["id"], "glm_4_1v": g_item["id"], "asked_slot": slot + 2,
                           "expected": own, "competing": other}
        included.append({"source_group_id": source_id, "parent": anchor["parent"], "k": anchor["actual_visual_k"],
                         "order": anchor["image_order"], "selected_original_id": anchor["selected_original_id"],
                         "physical_crop_boxes": same_geometry, "roles": roles})
    if (len({row["parent"] for row in included}) != 11 or Counter(row["k"] for row in included) != {86: 40, 80: 4}
            or {row["parent"] for row in included} != {parent for parent, value in pages.items() if value["eligible"]}
            or len(excluded) != 4):
        raise ValueError("All 11 known qualified parents and both budget strata must remain in the planned comparison")
    return included, excluded


def freeze(out):
    groups, excluded = registered()
    out.mkdir(exist_ok=False)
    target = out / "plan.json"
    save(target, {"policy": POLICY, "groups": groups, "excluded_original_groups": excluded,
                  "qwen_freeze_sha256": QWEN_SHA, "glm_freeze_sha256": GLM_SHA,
                  "cap": {"qwen3": qwen.CAP, "glm_4_1v": glm.CAP}, "outcomes_read_for_freeze": False})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    paths = [target, snap, glm.OUT / "optics.json"]
    for directory in (qwen.RUN, *(glm.OUT / role for role in ROLES)):
        paths.extend(directory / key for key in ("manifest.json", "processor.json", "stage.json", "freeze.json"))
    save(out / "freeze.json", {"files": [pin(path) for path in paths]})
    print("Frozen cross-architecture page/position analysis", verify_freeze(out), flush=True)


def classify(reply, role):
    if reply["truncated"]:
        return "cap"
    if reply.get("answer_absent", False) or not reply["answer"].strip():
        return "empty"
    parse = qwen.original.score.numeric
    number = parse(reply["answer"], "")
    own, rival = (parse(role[key], "") for key in ("expected", "competing"))
    if own is None or rival is None or own == rival:
        raise ValueError("Expected exact distinct registered printed numerals")
    if number is None:
        return "unparsed"
    return "own" if number == own else "other_slot" if number == rival else "other_numeric"


def adjudicate(answers, desired):
    def contrast(controls):
        armed = [answers[arm]["class"] for arm in (TRUE, *controls)]
        if any(c in MISSING for c in armed):
            return "indeterminate"
        if armed[0] == desired and all(value != desired for value in armed[1:]):
            return "appears"
        if armed[0] != desired and all(value == desired for value in armed[1:]):
            return "disappears"
        return "other_complete_pattern"

    return {"real_vs_low": contrast((LOW,)), "real_vs_sham": contrast((SHAM,)),
            "real_vs_both": contrast((LOW, SHAM)), "desired": desired}


def terminal_qwen():
    status = qwen.original.auditor.audit
    with patch.object(qwen.WORKER.qwen3, "CAP", qwen.CAP):
        _, rows, _, _, proof = status(qwen.RUN, panel_loader=qwen.panel, require_untruncated=False, layout_reference_arm=LOW)
    report = read(qwen.RUN / "analysis/report.json")
    if proof != report["independent_audit"] or report["exact_live_matches_by_prompt_and_arm"] != 288:
        raise ValueError("Qwen stock input or learned visual-stream audit was not complete")
    return rows, proof


def terminal_glm(role):
    run = glm.OUT / role
    digest, stage, items, cpu = glm.panel(run)
    status, runtime = (read(run / name) for name in ("status.json", "runtime.json"))
    ledger = run / "requests.jsonl"
    raw = load_rows(ledger)
    report = read(run / "analysis/report.json")
    if (status["stage"] != "complete" or status["freeze_sha256"] != digest or status["counts"] != stage["counts"]
            or list(raw) != list(glm.schedule(stage, items)) or runtime["max_new_tokens"] != glm.CAP
            or runtime["native_decode"] != stage["decode"] or runtime["training"]
            or report["ledger_sha256"] != sha(ledger)):
        raise ValueError("GLM comparison requires a complete exact-role schedule")
    for (_, uid, arm, _), row in raw.items():
        registered = cpu["cases"][uid]
        pack = registered["arms"][arm]
        if (row["vision_calls"] != 1 or row["seed"] != registered["seed"] or row["grids"] != pack["grid_thw"]
                or row["visual_k"] != pack["visual_k"] or row["rgb_sha256"] != pack["rgb_sha256"]
                or not all(row["runtime_integrity"].values()) or not 0 < row["generated_tokens"] == len(row["generated_token_ids"]) <= glm.CAP
                or row["truncated"] and row["generated_tokens"] != glm.CAP
                or any(row["actual_layout"][key] != pack[key] for key in (*glm.stock.LAYOUT_FIELDS, "roi_bf16_sha256"))):
            raise ValueError("Live GLM visual route, generation or seed differs from the CPU receipt")
    for uid, arm in stage["gates"]:
        anchor = raw["probe", uid, arm, None]
        if any(raw["gate", uid, arm, repeat][key] != anchor[key] for repeat in range(2) for key in glm.glm.REPLAY_KEYS):
            raise ValueError("GLM registered gate diverged from the paired main probe")
    return {row["id"]: {arm: raw["probe", row["id"], arm, None] for arm in ARMS} for row in items}, {
        "freeze_sha256": digest, "counts": stage["counts"], "ledger_sha256": sha(ledger), "gates_exact": True}


def collect(group, qwen_rows, glm_roles):
    entry = {}
    for model in MODELS:
        answers = {}
        for role, source in group["roles"].items():
            requests = qwen_rows if model == "qwen3" else glm_roles[role]
            raw = requests[source[model]]
            answers[role] = {arm: {"class": classify(row, source), "answer": row["answer"], "cap_reached": row["cap_reached"]
                                  if "cap_reached" in row else row["generated_tokens"] == qwen.CAP,
                                  "count_new_tokens": row["generated_tokens"]} for arm, row in raw.items()}
        if model == "qwen3":
            a, b = [qwen_rows[group["roles"][role][model]] for role in ROLES]
            keys = (*qwen.original.VISUAL, *qwen.original.STREAMS)
            if any(a[arm][key] != b[arm][key] for arm in ARMS for key in keys):
                raise ValueError("Qwen3 independent role probes did not consume identical learned visual streams")
        else:
            a, b = [glm_roles[role][group["roles"][role][model]] for role in ROLES]
            if any(a[arm][key] != b[arm][key] for arm in ARMS for key in ("grids", "visual_k", "rgb_sha256")) or any(
                    a[arm]["actual_layout"][key] != b[arm]["actual_layout"][key] for arm in ARMS
                    for key in ("context_bf16_sha256", "roi_bf16_sha256")):
                raise ValueError("GLM independent slot probes did not receive identical actual visual inputs")
        tests = {role: adjudicate(answers[role], "other_slot" if role == "unedited" else "own") for role in ROLES}
        entry[model] = {"answers": answers, "triplets": tests, "joint_desired_under_true": all(
            answers[role][TRUE]["class"] == tests[role]["desired"] for role in ROLES),
            "both_strict_triplets_appear": all(tests[role]["real_vs_both"] == "appears" for role in ROLES)}
    return {**group, "models": entry}


def summary(groups):
    per_model = {}
    for model in MODELS:
        result = {}
        for role in ROLES:
            values = [row["models"][model] for row in groups]
            result[role] = {"classes_by_arm": {arm: dict(Counter(row["answers"][role][arm]["class"] for row in values)) for arm in ARMS},
                            "triplets": {contrast: dict(Counter(row["triplets"][role][contrast] for row in values))
                                         for contrast in ("real_vs_low", "real_vs_sham", "real_vs_both")},
                            "cap_reached_by_arm_including_final_eos": {arm: sum(row["answers"][role][arm]["cap_reached"] for row in values)
                                                                       for arm in ARMS}}
        result["joint_desired_under_true"] = sum(row["models"][model]["joint_desired_under_true"] for row in groups)
        result["both_strict_triplets_appear"] = sum(row["models"][model]["both_strict_triplets_appear"] for row in groups)
        per_model[model] = result
    paired = {role: dict(Counter("/".join(row["models"][model]["triplets"][role]["real_vs_both"] for model in MODELS)
                                 for row in groups)) for role in ROLES}
    return {"registered_groups": len(groups), "independent_parents": len({row["parent"] for row in groups}),
            "by_model": per_model, "matched_triplets_qwen3_then_glm": paired}


def pages(groups):
    by_page = defaultdict(list)
    for row in groups:
        by_page[row["parent"]].append(row)
    results = []
    for parent, rows in by_page.items():
        directions = defaultdict(list)
        for row in rows:
            directions[row["selected_original_id"]].append(row)
        if len(directions) != 2 or any({x["order"] for x in values} != set(ORDERS) for values in directions.values()):
            raise ValueError("Every original page must retain both opposite crop orders for each selected direction")
        results.append({"parent": parent, "summary": summary(rows),
                        "selected_digit_directions": [{"selected_original_id": digit, "by_order": {r["order"]: r["source_group_id"] for r in v},
                            "hit_in_both_orders": {m: {role: all(r["models"][m]["triplets"][role]["real_vs_both"] == "appears" for r in v)
                                                       for role in ROLES} for m in MODELS}} for digit, v in directions.items()]})
    return results


def run_analysis(root):
    digest = verify_freeze(root)
    expected, rejected = registered()
    frozen = read(root / "plan.json")
    if (frozen["groups"] != expected or frozen["excluded_original_groups"] != rejected or frozen["policy"] != POLICY):
        raise ValueError("Analysis preregistration or common roster changed")
    states = {}
    for key, folder in [("qwen", qwen.RUN), *((role, glm.OUT / role) for role in ROLES)]:
        p = folder / "status.json"
        states[key] = read(p)["stage"] if p.exists() else "not_started"
        if states[key] == "complete" and not (folder / "analysis/report.json").exists():
            states[key] = "technical_report_pending"
    if set(states.values()) != {"complete"}:
        print(f"No outcomes opened; the paired run requires all terminal receipts: {states}", flush=True)
        return
    qrows, qproof = terminal_qwen()
    role_rows, gproof = {}, {}
    for role in ROLES:
        role_rows[role], gproof[role] = terminal_glm(role)
    observed = [collect(row, qrows, role_rows) for row in expected]
    full = pages(observed)
    results = {"plan_freeze_sha256": digest, "policy": POLICY, "verified_ledgers": {"qwen3": qproof, "glm_4_1v": gproof},
               "all": summary(observed), "by_visual_budget": {str(k): summary([r for r in observed if r["k"] == k]) for k in (86, 80)},
               "by_crop_order": {order: summary([r for r in observed if r["order"] == order]) for order in ORDERS},
               "by_actual_unedited_asked_slot": {str(slot): summary([r for r in observed if r["roles"]["unedited"]["asked_slot"] == slot])
                                                 for slot in (2, 3)},
               "per_page": full, "independent_pages_with_a_both_order_hit": {
                   model: {role: sum(any(x["hit_in_both_orders"][model][role] for x in p["selected_digit_directions"]) for p in full)
                           for role in ROLES} for model in MODELS}, "groups": observed}
    target = root / "terminal_analysis.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, results)
    print("Completed exact cross-architecture paired analysis", sha(target), flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--freeze-only", action="store_true")
    how.add_argument("--analyze-terminal", action="store_true")
    args = p.parse_args()
    (freeze if args.freeze_only else run_analysis)(args.out.resolve())
