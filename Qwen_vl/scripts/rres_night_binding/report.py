"""Separate source pixels, transcription, and question-to-field binding."""

from collections import Counter
from contextlib import closing
import json
import re
import sqlite3
import unicodedata

from scripts.rres_repair.common import read, save
from .study import roster


def normalized(value):
    text = unicodedata.normalize("NFKC", value).casefold().strip()
    text = text.replace("’", "'").strip('". ')
    return re.sub(r"\s+", " ", text)


def compare_references(results, items):
    for item in items:
        identity = item["id"]
        keys = ((identity, "high", "target"), (identity, "low_up", "target"))
        if not all(key in results for key in keys):
            continue
        a, b = (results[key]["native"] for key in keys)
        for field in ("image_grid_thw", "input_ids_sha256", "actual_keep_tokens", "rendered_prompt"):
            if a[field] != b[field]:
                raise ValueError(f"Matched transcription views differ on {field}: {identity}")


def analyze(run):
    panel = read(run / "panel.json")
    items = panel["items"]
    private = read(run / "targets_private.json")
    pixel = read(run / "cpu_gates.json")
    gates = read(run / "gpu_gates.json")
    if len(gates) != 2 or any(not all(value.values()) for value in gates.values()):
        raise ValueError("Missing native identity gates")
    wanted = {(identity, view, q) for kind, identity, view, q, cap in roster(items) if kind == "qa"}
    uri = (run / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Request ledger failed integrity check")
        counts = dict(conn.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        results = {}
        for identity, arm, value in conn.execute("SELECT id,arm,payload_json FROM records WHERE kind='qa'"):
            view, question = arm.split(":")
            payload = json.loads(value)
            if (payload["view"], payload["question"]) != (view, question):
                raise ValueError("Native request identity mismatch")
            results[identity, view, question] = payload
    if results.keys() != wanted or counts != panel["expected"]:
        raise ValueError("Request roster mismatch")
    compare_references(results, items)
    source_panel = {row["id"]: row for row in items}
    evaluations = {}
    totals = Counter()
    for (identity, view, question), value in results.items():
        row = source_panel[identity]
        accepted = private[identity][question]
        answer = value["native"]["text"]
        state = {"prediction": answer, "target": accepted,
                 "exact": normalized(answer) in set(map(normalized, accepted)),
                 "visual_tokens": value["native"]["actual_keep_tokens"],
                 "truncated": value["native"]["truncated"]}
        evaluations.setdefault(identity, {})[f"{view}/{question}"] = state
        totals["truncated"] += state["truncated"]
        totals["empty"] += not bool(answer.strip())
        totals["resource_competed"] += value["resource"]["resource_competed"]
        totals["qa"] += 1
        totals[f'{row["role"]}/{view}/{question}'] += state["exact"]

    families = {}
    group = Counter()
    for parent, delta in pixel["controlled_edits"].items():
        base, target, rival = (evaluations[f"{parent}_{edition}"]
                               for edition in ("base", "target_edit", "distractor_edit"))
        rows = (base, target, rival)

        def both(view, question):
            return all(row[f"{view}/{question}"]["exact"] for row in (base, target))

        target_low = both("low", "target")
        target_high = both("high", "target")
        target_up = both("low_up", "target")
        natural_causal = all(row["low/natural"]["exact"] for row in rows)
        target_direct = all(row["low/target"]["exact"] for row in rows)
        rival_direct = all(row["low/distractor"]["exact"] for row in rows)
        base_answer = normalized(base["low/natural"]["prediction"])
        wrong_follows_rival = (not natural_causal and target_direct and
                              all(normalized(row["low/natural"]["prediction"]) == row["low/distractor"]["target"][0]
                                  for row in (base, rival)))
        flags = dict(low_target_pair=target_low, high_target_pair=target_high,
                     lowup_target_pair=target_up, natural_follows_target_and_resists_rival=natural_causal,
                     direct_target_all=target_direct, direct_distractor_all=rival_direct,
                     natural_answer_changes_under_rival_edit=base_answer != normalized(rival["low/natural"]["prediction"]),
                     readout_recovery_same_low_pixels=target_up and not target_low,
                     source_pixel_advantage=target_high and not target_up,
                     added_source_pixel_disadvantage=target_up and not target_high,
                     strict_wrong_binding=wrong_follows_rival,
                     weaker_binding_candidate=target_direct and not natural_causal,
                     exact_stock_low_collision=delta["edits"]["target_edit"]["low_frozen"]["rgb_equal"])
        families[parent] = {"flags": flags, "pixels": delta}
        for key, value in flags.items():
            group[key] += value
    exposed = {row["id"]: evaluations[row["id"]] for row in items if row["role"] == "exposed"}
    negative = {row["id"]: evaluations[row["id"]] for row in items if row["role"] == "negative"}
    result = dict(counts=counts, totals=dict(sorted(totals.items())), family_counts=dict(sorted(group.items())),
                  families=families, exposed=exposed, constructed_missingness_controls=negative,
                  evaluations=evaluations, cpu_population_context=read(run / "exposed_context.json")["population"])
    out = run / "analysis"
    out.mkdir()
    save(out / "report.json", result)
    condition_labels = {
        "low_target_pair": "同一 stock R-res 下定址转写两个目标版本均准确",
        "high_target_pair": "原图大网格定址转写两个版本均准确",
        "lowup_target_pair": "stock 低清放大到同一网格后两个版本均准确",
        "natural_follows_target_and_resists_rival": "原问题跟随目标改动且抵抗干扰改动",
        "direct_target_all": "低清目标定址转写三个版本都准确",
        "direct_distractor_all": "低清干扰定址转写三个版本都准确",
        "natural_answer_changes_under_rival_edit": "仅改变干扰时原问题发生任何回答变化",
        "readout_recovery_same_low_pixels": "低清放大双版正确，原生低清未双版正确",
        "source_pixel_advantage": "原图高网格双版正确，同网格低清放大未双版正确",
        "added_source_pixel_disadvantage": "同网格低清放大双版正确，原图高网格未双版正确",
        "strict_wrong_binding": "定址能读目标，原问题随干扰两个值给出错误答案",
        "weaker_binding_candidate": "定址目标全对，原问题至少一次失败",
        "exact_stock_low_collision": "目标改字后自然 stock 低清 RGB 逐位相同",
    }
    lines = [
        "# R-res 字段反事实鉴别", "",
        f'{counts["qa"]} 次自然问答和 {counts["gate"]} 次真实门禁。'
        f'自然问答有 {totals["truncated"]} 条截断、{totals["empty"]} 条空答、'
        f'{totals["resource_competed"]} 次采样观察到计算竞争。', "",
        "|12 个人工渲染父图的配对指标|父图数|", "|---|---:|",
    ]
    for key, label in condition_labels.items():
        lines.append(f"|{label}|{group[key]}|")
    lines += ["", "高网格两臂共享输入 ID、视觉格与 K。低清放大不会读入原图额外像素，"
              "其相对原生低清的差别还包含 encoder 和 LLM 网格。原图胜放大提示源信号更有利，"
              "只有自然逐位碰撞才证明这两版无法仅靠低清像素区分。", "",
              "另有三个人工擦除目标文字的对照，两个目标版本在输入端严格相同。"
              "它们是构造的缺失参照。逐例输出见 JSON。", "",
              "## 已暴露真实图", "",
              "|题号|原问题|低清定址|原图高网格定址|同低清放大定址|", "|---|---|---|---|---|"]
    for identity, cases in exposed.items():
        responses = [json.dumps(cases[key]["prediction"], ensure_ascii=False).replace("|", "¦")
                     for key in ("low/natural", "low/target", "high/target", "low_up/target")]
        lines.append(f"|{identity}|{'|'.join(responses)}|")
    lines += ["", "这四道真实题事先已暴露，定址问为诊断新提示。320 题历史漏斗独立保存在"
              " exposed_context.json，不与本次 12 个人工父图合并或估总体提升。本轮没有部署策略、训练或正式延迟比较。", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
