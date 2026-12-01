"""Summarize the overnight evidence after the independently supervised GPU run."""

from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time


ARM_LABELS = {"uniform106": "固定 +6%", "uniform112": "固定 +12%"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def persist(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def report(audit_run, binding_run, uniform_run, path):
    cpu = read(audit_run / "analysis/report.json")
    binding = read(binding_run / "analysis/report.json")
    proc = read(uniform_run / "status.json")
    line = cpu["groups"]["literal_transcription_error"]
    clear = binding["family_counts"]
    md = [
        "# R-res 过夜实验汇总", "",
        f'图像盲核覆盖 {cpu["reviewed_changed"]} 道变分和 {cpu["unchanged_controls"]} 道同分对照。'
        f'两档均可辨的字符或数字误读正向空间为 '
        f'{line["potential_gain_pp_among_observed_flips"]:.3f}pp，'
        f'去除标记曝光的案例后为 {line["gain_pp_without_flagged_exposure"]:.3f}pp。', "",
        f'12 组受控反事实中，同一低清放大恢复 {clear["readout_recovery_same_low_pixels"]} 组，'
        f'同高网格原图比同网格低清放大多恢复 {clear["source_pixel_advantage"]} 组，'
        f'严格错绑 {clear["strict_wrong_binding"]} 组。'
        f'原生低清定址已在 {clear["low_target_pair"]}/12 组双版正确，受控面板接近饱和。', "",
        "目前证据支持按个案区分读出和源像素。"
        "已复核的单一错误类型、难度和可行性证据尚不足以达到计划中的新方法验证门槛。", "",
    ]
    if proc["stage"] != "complete":
        md += [f'完整公开评测当前阶段为 {proc["stage"]}。', ""]
        if proc["stage"] == "failed":
            md += [str(proc.get("error") or proc.get("supervisor_error") or "详见 worker 日志。"), ""]
    else:
        data = read(uniform_run / "analysis/report.json")
        panel = read(uniform_run / "panel.json")
        uri = (uniform_run / "requests.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            counts = dict(conn.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
            if counts != panel["expected"] or conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError(f"Fixed-resolution run ledger integrity failed: {counts}")
        md += [
            f'全量评测退出码为 {proc["exit_code"]}，{counts["qa"]:,} 条自然问答和 {counts["timing"]:,} 条正式计时齐全。', "",
            "|固定方案|TextVQA 相对 R-res pp|TextVQA 固定16时延变化|ChartQA 相对 R-res pp|人写颜色题变化 pp|预定参考门槛|",
            "|---|---:|---:|---:|---:|---|",
        ]
        for arm, result in data["reference_qualification"].items():
            text = data["quality"]["TextVQA_VAL"]["contrasts"][arm + " − rres20"]["delta_pp"]
            chart = data["quality"]["ChartQA_TEST"]["contrasts"][arm + " − rres20"]["delta_pp"]
            latency = data["timing"]["TextVQA_VAL"][arm]["over_rres_pct"]
            fields = ("text_gain_at_least_two_pp", "text_latency_within_five_pct",
                      "chart_within_one_pp_of_rres", "chart_remains_above_historical_hawk")
            passed = "通过" if all(result[key] for key in fields) else "未通过"
            md.append(f'|{ARM_LABELS.get(arm, arm)}|{text:+.3f}|{latency:+.2f}%|{chart:+.3f}|'
                      f'{result["chart_human_color_delta_pp"]:+.3f}|{passed}|')
        md += ["", "固定分辨率对照用于选择比较工作点。逐域配对区间与原生网格见全量报告。", ""]
    md += [
        f"[图像盲核]({audit_run / 'analysis/report.md'}) · "
        f"[字段反事实]({binding_run / 'analysis/report.md'}) · "
        f"[全量运行状态]({uniform_run / 'status.json'})",
        "",
    ]
    if proc["stage"] == "complete":
        md += [f"[全量报告]({uniform_run / 'analysis/report.md'})", ""]
    persist(path, "\n".join(md))
    return proc["stage"]


def main():
    parser = ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--uniform", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    inputs = tuple(p.resolve() for p in (args.audit, args.binding, args.uniform, args.output))
    deadline = time.monotonic() + 6 * 3600
    while True:
        state = report(*inputs)
        persist(args.output.parent / "closeout_status.json",
                json.dumps({"run_stage": state, "observed_utc": datetime.now(timezone.utc).isoformat()}))
        if not args.watch or state in ("complete", "failed"):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("Uniform run exceeded the overnight summary wait budget")
        time.sleep(60)


if __name__ == "__main__":
    main()
