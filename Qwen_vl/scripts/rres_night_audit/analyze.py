"""Join sealed image observations to the two stock predictions and quantify error mass."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import unicodedata


VALID_VISIBILITY = {"readable", "partial", "unresolved"}
VALID_KINDS = {"field", "other", "ambiguous"}
ACTIONS = {"rres", "uniform"}
DISPLAY = {
    "apparent_legibility_limit": "较低分档的目标字迹未辨认",
    "competing_field": "较低分回答命中可见干扰字段",
    "literal_transcription_error": "同一可辨字段的字符或数值误读",
    "readable_field_wrong_answer": "两档目标可辨认，较低分回答错误",
    "format_or_alias": "格式或文字写法",
    "annotation_or_referent_mismatch": "得分变化来自注释或字段指向冲突",
    "other": "非直接字段转写",
    "ambiguous": "目标本身歧义",
    "unresolved": "现有观察不足以判定",
    "score_unchanged": "对照分数不变",
    "review_pending": "待复核",
}


def normalized(text):
    decomposed = unicodedata.normalize("NFKD", str(text)).casefold()
    return "".join(re.findall(r"[a-z0-9%]|(?<=\d)[.,](?=\d)", decomposed))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_observations(paths, ids):
    result = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            identity = row["case_id"]
            if identity not in ids or identity in result:
                raise ValueError(f"Unknown or repeated blind observation {identity}")
            if row["kind"] not in VALID_KINDS or not row["target"]:
                raise ValueError(f"Missing original target observation {identity}")
            for name in ("A", "B"):
                view = row[name]
                if (view["visibility"] not in VALID_VISIBILITY
                        or (view["visibility"] == "readable" and not view["text"])):
                    raise ValueError(f"Inconsistent blind visibility {identity}/{name}")
            result[identity] = row
    return result


def classify(observation, record):
    if observation["kind"] != "field":
        return observation["kind"]
    if abs(record["scores"]["uniform"] - record["scores"]["rres"]) < 1e-8:
        return "score_unchanged"
    view_map = record["view_map"]
    if set(view_map.values()) != ACTIONS:
        raise ValueError("Expected masked A/B → stock action mapping")
    best, worse = sorted(ACTIONS, key=record["scores"].__getitem__, reverse=True)
    by_action = {action: observation[view] for view, action in view_map.items()}
    gold = {normalized(value) for value in record["answers"]} - {""}
    better, lower = by_action[best], by_action[worse]
    target = normalized(better["text"])
    if better["visibility"] != "readable" or target not in gold:
        return "unresolved"
    bad_answer = normalized(record["predictions"][worse])
    good_answer = normalized(record["predictions"][best])
    if bad_answer and bad_answer == good_answer:
        return "format_or_alias"
    if lower["visibility"] != "readable":
        return "apparent_legibility_limit"
    if normalized(lower["text"]) != target:
        return "unresolved"
    alternatives = {normalized(x) for x in observation.get("distractors", ())} - {""}
    if bad_answer in alternatives - {target}:
        return "competing_field"
    if bad_answer != target:
        return "readable_field_wrong_answer"
    return "format_or_alias"


def analyze(run, observation_paths, output, adjudications=None):
    masked = read_json(run / "blind/manifest.json")
    join = read_json(run / "private/join.json")
    ids = {row["case_id"] for row in masked["cases"]}
    if set(join) != ids:
        raise ValueError("Masked and private case identities differ")
    selected = {i for i, row in join.items() if abs(row["scores"]["uniform"] - row["scores"]["rres"]) >= 1e-8}
    if len(selected) != 66:
        raise ValueError("Expected all score-changing observations from the two main panels")
    observations = read_observations(observation_paths, ids)
    overrides = read_json(adjudications) if adjudications else {}
    if any(identity not in selected or identity not in observations or value["category"] not in DISPLAY
           or not value["evidence"] for identity, value in overrides.items()):
        raise ValueError("Invalid post-reveal adjudication")
    aggregates = defaultdict(lambda: {"count": 0, "up": 0, "down": 0, "gain_mass": 0.0,
                                      "harm_mass": 0.0, "gain_mass_without_flagged_exposure": 0.0})
    rows = []
    for identity, row in join.items():
        delta = row["scores"]["uniform"] - row["scores"]["rres"]
        observation = observations.get(identity)
        initial = classify(observation, row) if observation else "review_pending"
        adjudication = overrides.get(identity)
        category = adjudication["category"] if adjudication else initial
        stats = aggregates[category]
        stats["count"] += 1
        stats["up"] += int(delta > 1e-8)
        stats["down"] += int(delta < -1e-8)
        stats["gain_mass"] += max(0.0, delta)
        stats["harm_mass"] += max(0.0, -delta)
        if observation and not observation.get("prior_exposure", False):
            stats["gain_mass_without_flagged_exposure"] += max(0.0, delta)
        rows.append({"case_id": identity, "item_id": row["item_id"], "delta": delta,
                     "category": category, "automatic_category": initial, "observation": observation,
                     "adjudication": adjudication})
    for value in aggregates.values():
        value["potential_gain_pp_among_observed_flips"] = value["gain_mass"] / 640 * 100
        value["observed_harm_pp"] = value["harm_mass"] / 640 * 100
        value["gain_pp_without_flagged_exposure"] = value["gain_mass_without_flagged_exposure"] / 640 * 100
    report = {"denominator": 640, "changed": len(selected), "unchanged_controls": len(ids - selected),
              "reviewed": len(observations), "reviewed_changed": len(selected & observations.keys()),
              "review_with_flagged_prior_exposure": sum(bool(o.get("prior_exposure")) for o in observations.values()),
              "visibility_counts": dict(Counter(
                  row[name]["visibility"] for row in observations.values() for name in ("A", "B"))),
              "groups": dict(aggregates), "cases": rows}
    output.mkdir(exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    lines = [
        "# 两档 R-res 的图像盲核",
        "",
        f"两批主面板共 640 题。已审 {len(observations)} 道，其中 {len(selected & observations.keys())}/66 道分数变化题。",
        "档位标记、目标答案和模型回答在观察时隐藏。A／B 并排，实际像素尺寸可见。",
        "部分用于阅读的览图经 JPEG 显示转换，冻结原始 RGB 另存。两位 AI 各审核不同题。",
        f"有 {report['review_with_flagged_prior_exposure']} 题标记早先文本或图像接触。揭晓后依据固定盲读和十票归类。",
        "",
        "|观察|题数|升清提分|升清降分|正向分数折合 pp|反向分数折合 pp|排除标记曝光的正向 pp|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, label in DISPLAY.items():
        if category not in aggregates:
            continue
        value = aggregates[category]
        lines.append(f"|{label}|{value['count']}|{value['up']}|{value['down']}|"
                     f"{value['potential_gain_pp_among_observed_flips']:.3f}|{value['observed_harm_pp']:.3f}|"
                     f"{value['gain_pp_without_flagged_exposure']:.3f}|")
    lines.extend([
        "",
        "原图目标与两档图像转写是 AI 观察。图像中文字可能尚可辨认但观察者未确认。",
        "分数使用官方已存逐题分数，均按 640 道题折算。正向分数是已观察到的修复空间。",
        "逐题盲读、映射后的类别和未决项见 report.json。",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: value for k, value in report.items() if k != "cases"}, ensure_ascii=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adjudications", type=Path)
    args = parser.parse_args()
    analyze(args.run, args.observations, args.output, args.adjudications)
