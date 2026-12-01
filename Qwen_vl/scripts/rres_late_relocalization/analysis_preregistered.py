"""Add the registered inference tests to the frozen row and quality audit."""

from argparse import ArgumentParser
from math import comb
from pathlib import Path

from scripts.rres_repair.common import save, sha
from . import analysis as base


def exact_paired_test(rows, ids, candidate, reference):
    outcomes = [
        (rows[uid]["literal_exact"][candidate], rows[uid]["literal_exact"][reference])
        for uid in ids
    ]
    wins = outcomes.count((True, False))
    losses = outcomes.count((False, True))
    discordant = wins + losses
    tail = sum(comb(discordant, i) for i in range(min(wins, losses) + 1))
    return {
        "n": len(ids), "both_correct": outcomes.count((True, True)),
        "both_wrong": outcomes.count((False, False)),
        "target_only": wins, "reference_only": losses,
        "p_two_sided_exact": min(1., 2 * tail / (2 ** discordant)),
    }


def early_late_difference(rows, ids, metric):
    effects = {}
    for uid in ids:
        value = rows[uid][metric]
        effects[uid] = {
            "late": float(value[base.LATE_TARGET]) - float(value[base.LATE_ZERO]),
            "early": float(value[base.EARLY_TARGET]) - float(value[base.EARLY_ZERO]),
        }
    parents = {uid: rows[uid]["parent"] for uid in ids}
    return base.paired(ids, effects, "late", "early", parents)


def add_registered_tests(result):
    rows = result["cases"]
    quality = result["quality"]
    tests = {}
    for group, summary in quality["groups"].items():
        ids = summary["ids"]
        tests[group] = {
            "late_target_vs_region_control": exact_paired_test(rows, ids, base.LATE_TARGET, base.LATE_CONTROL),
            "late_target_vs_late_zero": exact_paired_test(rows, ids, base.LATE_TARGET, base.LATE_ZERO),
            "early_target_vs_early_zero": exact_paired_test(rows, ids, base.EARLY_TARGET, base.EARLY_ZERO),
            "late_vs_early_net_change_literal": early_late_difference(rows, ids, "literal_exact"),
            "late_vs_early_net_change_official": early_late_difference(rows, ids, "official_score"),
        }
    error_ids = quality["groups"]["visible_error"]["ids"]
    matches_foil = [
        uid for uid in error_ids if rows[uid]["control_text"] and
        base.exact(rows[uid]["baseline_answer"]) == base.exact(rows[uid]["control_text"])
    ]
    result["preregistered_tests"] = tests
    result["historical_error_groups"] = {
        "stock_transcribed_visible_control_field": matches_foil,
        "other_visible_text_errors": [uid for uid in error_ids if uid not in matches_foil],
    }
    result["audit"]["preregistered_analysis_sha256"] = sha(Path(__file__))
    return result


def format_interaction(row):
    if row is None:
        return "—"
    lower, upper = row["ci_pp"]
    return f"{row['delta_pp']:+.2f} ［{lower:+.2f}, {upper:+.2f}］"


def render_registered(result):
    lines = [
        "## 注册配对检验和早晚净差",
        "",
        "字面转写的双侧精确配对检验以目标独对与对照独对为输入。"
        "早晚净差从后段目标相对后段零偏置的差值中减去早段对应差值，区间按父图重采样。",
        "",
        "| 分组 | 后段目标独对／对照框独对 | 后段目标与对照框 p | 后段目标与零偏置 p | 早段目标与零偏置 p | 早晚字面净差 pp | 早晚官方分数净差 pp |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, info in result["preregistered_tests"].items():
        control = info["late_target_vs_region_control"]
        late = info["late_target_vs_late_zero"]
        early = info["early_target_vs_early_zero"]
        literal = format_interaction(info["late_vs_early_net_change_literal"])
        official = format_interaction(info["late_vs_early_net_change_official"])
        lines.append(f"| {group} | {control['target_only']}／{control['reference_only']} | "
                     f"{control['p_two_sided_exact']:.4g} | {late['p_two_sided_exact']:.4g} | "
                     f"{early['p_two_sided_exact']:.4g} | {literal} | {official} |")
    lines += [
        "",
        "## 可见错误逐题核对",
        "",
        "严格错绑组要求历史原生答案与目检确认的可见对照字段字面相符。",
        "",
        "| 分组 | 题号 | 历史原答 | 目标字面 | 可见对照字面 | "
        + " | ".join(base.ARMS) + " |",
        "| --- | --- | --- | --- | --- |" + " --- |" * len(base.ARMS),
    ]
    groups = {
        "stock_transcribed_visible_control_field": "严格错绑",
        "other_visible_text_errors": "其余可见读字错误",
    }
    for key, ids in result["historical_error_groups"].items():
        for uid in ids:
            row = result["cases"][uid]
            values = [groups[key], uid, row["baseline_answer"], row["gold_text"], row["control_text"] or "—"]
            values.extend(row["predictions"][arm] for arm in base.ARMS)
            lines.append("| " + " | ".join(map(base.cell, values)) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output_dir or run / "analysis_v2"
    report = add_registered_tests(base.analyze(run))
    save(output / "report.json", report)
    (output / "report.md").write_text(base.render(report) + "\n" + render_registered(report), encoding="utf-8")
    print(output / "report.md")
