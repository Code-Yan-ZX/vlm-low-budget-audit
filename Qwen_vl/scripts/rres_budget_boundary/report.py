"""Audit and score first-character and whole-word reads from marked HierText photos."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


VIEWS = ("target_blue", "target_orange")
COLORS = ("blue", "orange")
FIELDS = ("target", "distractor")
TASKS = ("char", "word")
VISUAL_K = 247
GRIDS = ([1, 26, 38], [1, 38, 26])
AREA, CAP = 193648, 128
ARMS = tuple(f"{view}_{color}_{task}" for view in VIEWS for color in COLORS for task in TASKS)
PALETTE = {"blue": [0, 110, 255], "orange": [242, 83, 0]}
ANNOTATION_SHA256 = "ce7085d8bf24c2f13df852715c34494e6748cafcabb4bfc7a6e2bb320f58d23a"
PATTERNS = {"char": re.compile(r"[A-Za-z0-9]"), "word": re.compile(r"[A-Za-z0-9]{2,12}")}
ERRORS = ("correct_initial", "other_initial_compatible", "wrong_initial", "invalid_format")
GATE_ARMS = ("native_raw", "native_materialized")
VISUAL_FIELDS = ("pixel_sha256", "image_wh", "packed_pixels_sha256", "pixel_values_shape", "grid_thw", "visual_k",
                 "vision_calls", "image_slots", "visual_slot_positions_sha256", "vision_position_ids_sha256",
                 "final_merger_sha256", "consumed_features_sha256")
LAYOUT_FIELDS = ("prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "prompt_tokens", "text_prompt_tokens",
                 "visual_slot_positions_sha256", "prefill_position_ids_sha256", "vision_position_ids_sha256",
                 "prefill_cache_position_sha256", "rope_deltas_sha256", "prefill_cache_length_before", "prefill_cache_length")
FULL_REPLAY = (*VISUAL_FIELDS, *LAYOUT_FIELDS, "answer", "token_ids", "generated_tokens", "truncated",
               "first_logits_sha256", "step_logits_sha256", "first_decode_position_ids_sha256", "final_cache_length")


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def arm_field(view, color):
    return "target" if view == f"target_{color}" else "distractor"


def score_answer(answer, task, target, other):
    text = answer.strip()
    valid = PATTERNS[task].fullmatch(text) is not None
    expected_initial, other_initial = target[0].casefold(), other[0].casefold()
    parsed = text if valid else None
    initial = parsed[0].casefold() if parsed else None
    if initial is None:
        category = "invalid_format"
    elif initial == expected_initial:
        category = "correct_initial"
    elif initial == other_initial:
        category = "other_initial_compatible"
    else:
        category = "wrong_initial"
    leading = PATTERNS["char"].match(text)
    return {"valid_format": valid, "parsed": parsed, "initial": initial, "initial_category": category,
            "initial_correct": category == "correct_initial",
            "case_sensitive_initial_correct": bool(parsed and parsed[0] == target[0]),
            "permissive_initial_correct": bool(leading and leading[0].casefold() == expected_initial),
            "exact_target_word": bool(task == "word" and parsed and parsed.casefold() == target.casefold()),
            "exact_other_word": bool(task == "word" and parsed and parsed.casefold() == other.casefold()),
            "case_sensitive_exact_target_word": bool(task == "word" and parsed == target)}


def canonical_query(view, color, task):
    return {"arm": f"{view}_{color}_{task}", "view": view, "color": color, "task": task,
            "prompt": f"Read the word directly above the {color} line. Return only "
                      + ("its first character." if task == "char" else "the word.")}


def validate_manifest(manifest):
    data = read(manifest)
    items = data["items"]
    by_id = {item["id"]: item for item in items}
    layouts = {view: {color: arm_field(view, color) for color in COLORS} for view in VIEWS}
    if (data["schema"] != 1 or data["dataset"] != "HierText" or data["split"] != "validation"
            or data["colors_rgb"] != PALETTE or data["layouts"] != layouts
            or data["preparation"]["annotation_sha256"] != ANNOTATION_SHA256 or data["preparation"]["parents"] != len(items)
            or not items or len(by_id) != len(items) or len({item["parent"] for item in items}) != len(items)):
        raise ValueError("Expected one complete marked instance for each independent parent")
    for uid, item in by_id.items():
        words = [item["fields"][field]["text"] for field in FIELDS]
        if (not re.fullmatch(r"[A-Za-z0-9]{3,12}", words[0]) or not PATTERNS["word"].fullmatch(words[1])
                or words[0][0].casefold() == words[1][0].casefold()):
            raise ValueError(f"The target and other word must have distinct identifiable initials: {uid}")
        queries = {row["arm"]: row for row in item["queries"]}
        expected = [canonical_query(view, color, task) for view in VIEWS for color in COLORS for task in TASKS]
        if (len(queries) != len(item["queries"]) or len(queries) != len(expected)
                or any(any(queries.get(q["arm"], {}).get(key) != value for key, value in q.items()) for q in expected)):
            raise ValueError(f"Predeclared eight prompt cells differ for {uid}")
        for view in ("native", *VIEWS):
            image = item["views"][view]
            if (image["grid"] not in GRIDS or image["grid"] != item["views"]["native"]["grid"]
                    or image["wh"] != [14 * image["grid"][2], 14 * image["grid"][1]] or image["actual_pixels"] != AREA):
                raise ValueError(f"Actual raster geometry is outside the 247-token study: {uid}/{view}")
    return data, by_id


def file_at(manifest, record):
    file = (manifest.parent / record["path"]).resolve(strict=True)
    if not file.is_relative_to(manifest.parent) or sha(file) != record["sha256"]:
        raise ValueError(f"Frozen raster or audit file changed: {file}")
    return file


def raster_at(manifest, record):
    with Image.open(file_at(manifest, record)) as raster:
        if raster.mode != "RGB" or list(raster.size) != record["wh"]:
            raise ValueError(f"Bad RGB raster geometry for {record['path']}")
        pixels = np.asarray(raster).copy()
    if sha256(pixels.tobytes()).hexdigest() != record["rgb_sha256"]:
        raise ValueError(f"Bad frozen RGB identity for {record['path']}")
    return pixels


def load_annotations(manifest, roster):
    frozen = read(manifest.parent / "freeze.json")["files"]
    paths = {Path(row["path"]) for row in frozen if row["sha256"] == ANNOTATION_SHA256}
    if len(paths) != 1 or sha(next(iter(paths))) != ANNOTATION_SHA256:
        raise ValueError("Expected the pinned official HierText annotation in the marker freeze")
    wanted = {item["parent"] for item in roster.values()}
    with gzip.open(next(iter(paths)), "rt", encoding="utf-8") as handle:
        pages = {page["image_id"]: page for page in json.load(handle)["annotations"] if page["image_id"] in wanted}
    if pages.keys() != wanted:
        raise ValueError("The pin does not cover each marked parent")
    return pages


def protected_words(page, item):
    source_w, source_h = page["image_width"], page["image_height"]
    w_native, h_native = item["views"]["native"]["wh"]
    words = {}
    for p, paragraph in enumerate(page["paragraphs"]):
        for line, row in enumerate(paragraph["lines"]):
            for w, word in enumerate(row["words"]):
                vertices = word["vertices"]
                if not vertices or any(not math.isfinite(v) for point in vertices for v in point):
                    continue
                xs, ys = zip(*vertices)
                box = [max(0., min(xs) * w_native / source_w), max(0., min(ys) * h_native / source_h),
                       min(w_native, max(xs) * w_native / source_w), min(h_native, max(ys) * h_native / source_h)]
                if box[0] < box[2] and box[1] < box[3]:
                    words[p, line, w] = (word["text"], box)
    for field in item["fields"].values():
        text, box = words[tuple(field["indices_zero_based"])]
        if (text != field["text"] or any(not math.isclose(actual, expected, abs_tol=1e-8)
                                         for actual, expected in zip(field["bbox_native_xyxy"], box))):
            raise ValueError(f"Selected label differs from the official annotation: {item['id']}")
    return words


def check_rasters(manifest, item, page):
    views = {view: raster_at(manifest, item["views"][view]) for view in ("native", *VIEWS)}
    width, height = item["views"]["native"]["wh"]
    changes = {view: np.any(views[view] != views["native"], axis=-1) for view in VIEWS}
    marker = item["marker"]
    if marker["kind"] != "underline":
        raise ValueError(f"Expected the frozen solid underline cue for {item['id']}")
    masks = {}
    cleared = np.zeros((height, width), dtype=bool)
    for side in FIELDS:
        box = marker[side]
        x0, y0, x1, y1 = box["outer_xyxy"]
        t, c = (box[key] for key in ("thickness", "clearance"))
        if (not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) or t not in (1, 2) or c not in (0, 1)
                or y1 - y0 != t or x1 - x0 < 3):
            raise ValueError(f"Invalid underline geometry for {item['id']}/{side}")
        left, _, right, bottom = item["fields"][side]["bbox_native_xyxy"]
        l, r, bottom = math.floor(left), math.ceil(right), math.ceil(bottom)
        trim = (r - l) // 4
        possible_spans = {(l, r), (l + trim, r - trim), (l, r - 2 * trim), (l + 2 * trim, r)}
        if y0 != bottom + c or (x0, x1) not in possible_spans:
            raise ValueError(f"Color underline does not lie under its annotated word for {item['id']}/{side}")
        mask = np.zeros((height, width), dtype=bool)
        mask[y0:y1, x0:x1] = True
        cleared[bottom:y1, x0:x1] = True
        if int(mask.sum()) != box["pixels"]:
            raise ValueError(f"Wrong changed-pixel envelope for {item['id']}/{side}")
        masks[side] = mask
    union = masks["target"] | masks["distractor"]
    swap_difference = np.any(views[VIEWS[0]] != views[VIEWS[1]], axis=-1)
    if (np.any(masks["target"] & masks["distractor"]) or not np.array_equal(swap_difference, union)
            or sha256(union.tobytes()).hexdigest() != marker["mask_sha256"] or union.sum() != marker["changed_between_layouts"]
            or not all(marker[key] for key in ("all_text_boxes_unchanged", "outside_masks_unchanged", "layout_masks_equal"))):
        raise ValueError(f"Swapped marker support differs from the frozen geometry for {item['id']}")
    for view in VIEWS:
        if np.any(changes[view] & ~union) or any(not np.all(views[view][masks[arm_field(view, color)]] == PALETTE[color])
                                               for color in COLORS):
            raise ValueError(f"Observed RGB does not contain the intended color-only marker swap for {item['id']}/{view}")
    words = protected_words(page, item)
    if len(words) != marker["all_official_words_checked"]:
        raise ValueError(f"Official word-protection count differs for {item['id']}")
    for _, (x0, y0, x1, y1) in words.values():
        if np.any(cleared[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)]):
            raise ValueError(f"Marker or its localization gap touches an official word for {item['id']}")
    return {"changed_rgb_pixels": {view: int(diff.sum()) for view, diff in changes.items()},
            "changed_support_same": bool(np.array_equal(*changes.values())),
            "changed_support_union": int(union.sum()), "word_bbox_pixels_equal": True, "protected_word_boxes": len(words)}


def jsonl_by_kind(path):
    records = {kind: {} for kind in ("qa", "gate")}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            group = records[row["kind"]]
            key = row["id"], row["arm"]
            if key in group:
                raise ValueError(f"Duplicate ledger key {key}")
            group[key] = row
    return records


def check_live(row, item, view, source, query, cpu):
    expected = {"status": "complete", "parent": item["parent"], "image_wh": view["wh"], "grid_thw": [view["grid"]],
                "visual_k": VISUAL_K, "image_slots": 1, "vision_calls": 1, "source_sha256": source["sha256"],
                "pixel_sha256": view["rgb_sha256"], "prefill_cache_length_before": 0, "prompt_sha256": digest(query["prompt"]),
                **{key: query[key] for key in ("arm", "view", "color", "task")}}
    mismatches = [key for key, value in expected.items() if row[key] != value]
    if mismatches or row["pixel_values_shape"][0] != 4 * VISUAL_K or any(row[key] != value for key, value in cpu.items()):
        raise ValueError(f"Invalid actual ingress for {item['id']}/{row['arm']}: {mismatches}")
    num = len(row["token_ids"])
    if (not isinstance(row["answer"], str) or not 0 < num == row["generated_tokens"] <= CAP
            or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
            or not row["interface_checks"] or not all(row["interface_checks"].values())
            or row["prompt_tokens"] != row["text_prompt_tokens"] + VISUAL_K
            or row["prefill_cache_length"] != row["prompt_tokens"]
            or row["final_cache_length"] != row["prefill_cache_length"] + num - 1
            or len(row["step_logits_sha256"]) != num or row["first_logits_sha256"] != row["step_logits_sha256"][0]
            or row["final_merger_sha256"] != row["consumed_features_sha256"]
            or (row["first_decode_position_ids_sha256"] is None) != (num == 1)):
        raise ValueError(f"Incomplete native layout, generation or feature witnesses for {item['id']}/{row['arm']}")


def check_qa_controls(rows, uid):
    for view in VIEWS:
        local = [rows[f"{view}_{color}_{task}"] for color in COLORS for task in TASKS]
        if (any(any(row[key] != local[0][key] for key in VISUAL_FIELDS) for row in local[1:])
                or len({row["input_ids_sha256"] for row in local}) != len(local)
                or any(rows[f"{view}_blue_{task}"]["prompt_tokens"] != rows[f"{view}_orange_{task}"]["prompt_tokens"]
                       for task in TASKS)):
            raise ValueError(f"Visual input or matched prompt length changed in {uid}/{view}")
    for color in COLORS:
        for task in TASKS:
            a, b = (rows[f"{view}_{color}_{task}"] for view in VIEWS)
            if any(a[key] != b[key] for key in (*LAYOUT_FIELDS, "grid_thw", "visual_k", "image_slots")):
                raise ValueError(f"Swapping marker assignment altered prompt or language layout for {uid}/{color}/{task}")


def audit_run(run, state, manifest, roster):
    n = len(roster)
    totals = {"gate": 2 * len(GATE_ARMS), "qa": n * len(ARMS)}
    fixtures = list(roster)[:2]
    preflight = run / "worker_preflight.json"
    cpu = read(preflight)
    bindings = {"manifest_sha256": sha(manifest), "parents": n, "gates": fixtures, "arms": list(ARMS), "gate_arms": list(GATE_ARMS),
                "expected_counts": totals, "actual_visual_k": VISUAL_K, "actual_pixels": AREA, "max_new_tokens": CAP}
    for where, receipt in (("CPU preflight", cpu), ("GPU terminal", state)):
        if any(receipt[key] != value for key, value in bindings.items()):
            raise ValueError(f"{where} does not bind the expected marker layout, tasks, and visual budget")
    if (state["counts"] != totals or state["completed_parents"] != n or state["worker_preflight_sha256"] != sha(preflight)
            or cpu["inputs"].keys() != roster.keys()):
        raise ValueError("Expected the full frozen panel and actual CPU ingress binding")
    gates = read(run / "gpu_gates.json")
    if (gates["passed"] is not True or gates["expected_count"] != totals["gate"] or set(gates["comparisons"]) != set(fixtures)
            or not all(fixture["native_stock_replay"] and all(fixture["native_stock_replay"].values())
                       for fixture in gates["comparisons"].values())):
        raise ValueError("Expected both live raw versus materialized native full-output replays")
    rows = jsonl_by_kind(run / "requests.jsonl")
    if (rows["qa"].keys() != {(uid, arm) for uid in roster for arm in ARMS}
            or rows["gate"].keys() != {(uid, arm) for uid in fixtures for arm in GATE_ARMS}):
        raise ValueError("Raw ledger does not match the complete expected cohort")
    annotations = load_annotations(manifest, roster)
    masks = {}
    for uid, item in roster.items():
        masks[uid] = check_rasters(manifest, item, annotations[item["parent"]])
        qa = {arm: rows["qa"][uid, arm] for arm in ARMS}
        for query in item["queries"]:
            arm = query["arm"]
            view = item["views"][query["view"]]
            check_live(qa[arm], item, view, view, query, cpu["inputs"][uid][arm])
        check_qa_controls(qa, uid)
        if uid in fixtures:
            observed = [rows["gate"][uid, arm] for arm in GATE_ARMS]
            view = item["views"]["native"]
            for row, arm, source in zip(observed, GATE_ARMS, (item["raw"], view)):
                query = {**canonical_query("native", "blue", "char"), "arm": arm}
                check_live(row, item, view, source, query, cpu["inputs"][uid][arm])
            if any(observed[0][key] != observed[1][key] for key in FULL_REPLAY):
                raise ValueError(f"Complete raw versus materialized stock replay differs for {uid}")
    return rows["qa"], {**bindings, "counts": totals, "requests_sha256": sha(run / "requests.jsonl"), "mask_receipts": masks,
                        "all_official_word_boxes_protected": sum(row["protected_word_boxes"] for row in masks.values()),
                        "complete_native_replays": len(fixtures)}


def score_parent(item, qa):
    cells = []
    for query in item["queries"]:
        field = arm_field(query["view"], query["color"])
        other = "distractor" if field == "target" else "target"
        row = qa[item["id"], query["arm"]]
        cells.append({**query, "field": field, "other_field": other, "answer": row["answer"],
                      "truncated": row["truncated"], "token_ids": row["token_ids"],
                      **score_answer(row["answer"], query["task"], item["fields"][field]["text"], item["fields"][other]["text"])})
    return {"id": item["id"], "parent": item["parent"], "words": {field: item["fields"][field]["text"] for field in FIELDS},
            "cells": cells}


def rates(cells):
    n = len(cells)
    counts = Counter(row["initial_category"] for row in cells)
    out = {"n": n, "initial_counts": {name: counts[name] for name in ERRORS},
           "initial_rates": {name: counts[name] / n if n else None for name in ERRORS}}
    for name in ("valid_format", "initial_correct", "exact_target_word", "exact_other_word", "case_sensitive_exact_target_word",
                 "case_sensitive_initial_correct", "permissive_initial_correct", "truncated"):
        out[name] = sum(row[name] for row in cells)
    out["empty"] = sum(not row["answer"].strip() for row in cells)
    out["initial_from_other_exact_word"] = sum(row["initial_category"] == "other_initial_compatible" and row["exact_other_word"]
                                              for row in cells)
    return out


def matched(rows, selector=None):
    for row in rows:
        by_unit = {}
        for cell in row["cells"]:
            if selector is not None and not selector(cell):
                continue
            by_unit.setdefault((cell["field"], cell["color"]), {})[cell["task"]] = cell
        if not by_unit or any(set(tasks) != set(TASKS) for tasks in by_unit.values()):
            raise ValueError(f"Missing a matched direct/derived task for {row['id']}")
        yield [(unit["char"], unit["word"]) for unit in by_unit.values()]


def task_comparison(rows, measure="initial_correct", selector=None):
    units = list(matched(rows, selector))
    left = [sum(char[measure] for char, _ in parent) / len(parent) for parent in units]
    right = [sum(word[measure] for _, word in parent) / len(parent) for parent in units]
    repairs = sum(char[measure] and not word[measure] for parent in units for char, word in parent)
    harms = sum(word[measure] and not char[measure] for parent in units for char, word in parent)
    result = {**paired(left, right), "parent_count": len(rows), "paired_fields": sum(map(len, units)),
              "direct_correct_derived_wrong": repairs, "derived_correct_direct_wrong": harms, "strict_net": repairs - harms}
    if measure == "initial_correct":
        result.update(direct_correct_derived_invalid=sum(char[measure] and not word["valid_format"]
                          for parent in units for char, word in parent),
                      derived_correct_direct_invalid=sum(word[measure] and not char["valid_format"]
                          for parent in units for char, word in parent))
    return result


def swap_side_comparison(rows, task):
    values = {color: [] for color in COLORS}
    other_initial = {color: [] for color in COLORS}
    switches = Counter()
    for row in rows:
        cells = {(c["field"], c["color"]): c for c in row["cells"] if c["task"] == task}
        for color in COLORS:
            values[color].append(sum(cells[field, color]["initial_correct"] for field in FIELDS) / len(FIELDS))
            other_initial[color].append(sum(cells[field, color]["initial_category"] == "other_initial_compatible"
                                            for field in FIELDS) / len(FIELDS))
        for field in FIELDS:
            sides = [cells[field, color]["initial_correct"] for color in COLORS]
            switches["both" if all(sides) else "blue_only" if sides[0] else "orange_only" if sides[1] else "neither"] += 1
    return {"blue_minus_orange_initial_accuracy": paired(values["blue"], values["orange"]),
            "blue_minus_orange_other_compatible_rate": paired(other_initial["blue"], other_initial["orange"]),
            "physical_field_accuracy_switches": {name: switches[name] for name in ("both", "blue_only", "orange_only", "neither")}}


def summarize(rows):
    all_cells = [cell for row in rows for cell in row["cells"]]
    return {"parents": len(rows), "task_rates": {task: rates([c for c in all_cells if c["task"] == task]) for task in TASKS},
            "direct_minus_derived": task_comparison(rows),
            "case_sensitive_direct_minus_derived": task_comparison(rows, "case_sensitive_initial_correct"),
            "permissive_leading_char_direct_minus_derived": task_comparison(rows, "permissive_initial_correct"),
            "by_field": {field: task_comparison(rows, selector=lambda c: c["field"] == field) for field in FIELDS},
            "by_color": {color: task_comparison(rows, selector=lambda c: c["color"] == color) for color in COLORS},
            "counterbalanced_cells": {f"{field}_{color}_{task}": rates([cell for cell in all_cells
                    if (cell["field"], cell["color"], cell["task"]) == (field, color, task)])
                for field in FIELDS for color in COLORS for task in TASKS},
            "same_physical_field_blue_vs_orange": {task: swap_side_comparison(rows, task) for task in TASKS}}


def analyze(run, manifest):
    state = read(run / "status.json")
    if state["stage"] != "complete":
        return {"outcome": "hold_execution_incomplete", "terminal": state}
    try:
        _, roster = validate_manifest(manifest)
        qa, audit = audit_run(run, state, manifest, roster)
    except (KeyError, ValueError, OSError) as exc:
        return {"outcome": "hold_interface_audit_failed", "reason": str(exc), "terminal": state}
    scored = [score_parent(item, qa) for item in roster.values()]
    return {"outcome": "paired_results_verified", "audit": audit, "scores": summarize(scored),
            "definition": {"normalization": "Strip outer whitespace, require ASCII-alphanumeric response of length 1 for char and 2–12 "
                            "for word, compare case-insensitively. A valid word's first character is taken literally.",
                            "error_label": "Other-field-compatible means the returned initial matches the other field. A string match alone "
                            "does not identify the model's error mechanism.",
                            "paired_unit": "Four field/color cells per parent, paired on task; average within parent then resample parents."},
            "rows": scored}


def render(result):
    lines = ["# 固定低预算下的首字符与整词读出", "", f"状态 `{result['outcome']}`。"]
    if "scores" not in result:
        if "reason" in result:
            lines.append(result["reason"])
        return "\n".join(lines) + "\n"
    scores = result["scores"]
    comparison = scores["direct_minus_derived"]
    lo, hi = comparison["ci95_pp"]
    lines.extend(["", f"共 {scores['parents']} 张独立 HierText 验证图。每图保留同一对词框，交换标记颜色，逐字段比较直接答首字符和从整词应答取首字符。",
                  f"直接首字符相对整词派生首字符为 {comparison['delta_pp']:+.2f} pp，95% 父图配对区间 [{lo:+.2f}, {hi:+.2f}]。",
                  f"配对修复／损害为 {comparison['direct_correct_derived_wrong']}／{comparison['derived_correct_direct_wrong']}。",
                  "", "| 应答 | 分母 | 首字符正确 | 与另一字段首字符一致 | 其他字符 | 格式无效 | 整词正确 | 与另一字段整词一致 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for task, label in (("char", "直接首字符"), ("word", "整词及派生首字符")):
        rates_ = scores["task_rates"][task]
        nums = [rates_["n"], *(rates_["initial_counts"][key] for key in ERRORS),
                rates_["exact_target_word"] if task == "word" else "—", rates_["exact_other_word"] if task == "word" else "—"]
        lines.append(f"| {label} | " + " | ".join(map(str, nums)) + " |")
    lines.extend(["", "与另一字段一致表示答复内容匹配。由答复字符串推断定位过程仍有歧义。",
                  "原生重放、实际 247 视觉 token、每请求一次视觉编码、逐题标记支持和人工标注文字像素已核对。",
                  "", "[结构化结果及颜色反转对照](report.json) · [逐请求账本](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.manifest.resolve())
    out = run / "analysis"
    save(out / "report.json", result)
    (out / "report.md").write_text(render(result), encoding="utf-8")
    print(result["outcome"], flush=True)
    return int("scores" not in result)


if __name__ == "__main__":
    raise SystemExit(main())
