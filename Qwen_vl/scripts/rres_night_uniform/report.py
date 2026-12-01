"""Report full official score changes and fresh paired request timing."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha

from .common import ARMS, COUNTS, HISTORICAL_ARMS, NATURAL_CAP, NEW, TIMING_CAP, TIMING_REPEATS


SCORE_ARMS = HISTORICAL_ARMS + NEW
COLORS = re.compile(r"\b(?:red|blue|green|orange|yellow|purple|black|grey|gray|pink|colou?r)\b", re.I)
COMPARISONS = [(arm, ref) for arm in NEW for ref in HISTORICAL_ARMS] + [(NEW[1], NEW[0])]
EPS = 1e-9
DRAWS = 5000


def bootstrap(values, parents, rng):
    """Question-weighted differences after resampling whole source parents."""
    array = np.asarray(values)
    _, inverse = np.unique(parents, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.zeros((len(sizes), array.shape[1]))
    np.add.at(sums, inverse, array)
    outputs = []
    for start in range(0, DRAWS, 128):
        size = min(128, DRAWS-start)
        ids = rng.integers(len(sizes), size=(size,len(sizes)))
        outputs.append(sums[ids].sum(axis=1)/sizes[ids].sum(axis=1)[:,None])
    return np.concatenate(outputs, axis=0)


def score_group(rows, rng):
    parents = [row["parent"] for row in rows]
    scores = {a:np.array([row["scores"][a] for row in rows]) for a in SCORE_ARMS}
    deltas = np.column_stack([scores[a]-scores[b] for a,b in COMPARISONS])
    intervals = 100*np.quantile(bootstrap(deltas, parents, rng), [.025,.975], axis=0)
    comparisons = {}
    for col,(arm,ref) in enumerate(COMPARISONS):
        d = deltas[:,col]
        comparisons[f"{arm} − {ref}"] = {
            "delta_pp":float(100*d.mean()), "ci_pp":intervals[:,col].tolist(),
            "gain":int((d>EPS).sum()), "harm":int((d<-EPS).sum()),
            "gain_mass_pp":float(100*np.maximum(0.,d).mean()),
            "harm_mass_pp":float(100*np.maximum(0.,-d).mean()),
            "zero_to_positive":int(((scores[ref]==0)&(scores[arm]>0)).sum()),
            "perfect_to_lower":int(((scores[ref]==1)&(scores[arm]<1)).sum()),
        }
    quality = {"questions":len(rows), "parents":len(set(parents)),
               "scores_pct":{a:float(100*s.mean()) for a,s in scores.items()}, "contrasts":comparisons}
    quality["visual_tokens"] = {
        a:{"min":min(tokens), "median":float(np.median(tokens)), "max":max(tokens), "mean":float(np.mean(tokens))}
        for a in SCORE_ARMS if (tokens := [r["visual_tokens"][a] for r in rows])
    }
    quality["same_grid_to_rres"] = {
        a:{"same_grid":int(sum(r["grids"][a]==r["grids"]["rres20"] for r in rows)),
           "higher_tokens":int(sum(r["visual_tokens"][a]>r["visual_tokens"]["rres20"] for r in rows)),
           "lower_tokens":int(sum(r["visual_tokens"][a]<r["visual_tokens"]["rres20"] for r in rows)),
           "same_grid_output_disagrees":int(sum(
               r["grids"][a]==r["grids"]["rres20"] and r["output_ids"][a]!=r["output_ids"]["rres20"] for r in rows))}
        for a in NEW
    }
    return quality


def timing_group(ids, items, rows, rng):
    values, all_ms = {}, []
    for arm in ARMS:
        samples = [[rows[uid,arm,repeat] for repeat in range(TIMING_REPEATS)] for uid in ids]
        flat = [r for group in samples for r in group]
        ms = np.array([[r["elapsed_ms"] for r in group] for group in samples])
        all_ms.append(ms.mean(axis=1))
        values[arm] = {
            "requests":len(flat), "mean_ms":float(ms.mean()), "median_ms":float(np.median(ms)),
            "p95_ms":float(np.quantile(ms,.95)),
            "mean_first_logits_ms":1000*float(np.mean([r["first_logits_seconds"] for r in flat])),
            "mean_first_token_ms":1000*float(np.mean([r["first_token_seconds"] for r in flat])),
            "peak_allocated_bytes":max(r["peak_allocated_bytes"] for r in flat),
            "mean_visual_tokens":float(np.mean([r["actual_keep_tokens"] for r in flat])),
        }
    parents = [items[uid]["parent"] for uid in ids]
    boots = bootstrap(np.column_stack(all_ms), parents, rng)
    for idx,arm in enumerate(ARMS):
        estimates = 100*(boots[:,idx]/boots[:,0]-1.)
        values[arm]["over_rres_pct"] = 100*(values[arm]["mean_ms"]/values[ARMS[0]]["mean_ms"]-1.)
        values[arm]["over_rres_ci_pct"] = np.quantile(estimates,[.025,.975]).tolist()
    return values


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    panel = read(run/"panel.json")
    items = {x["id"]:x for x in read(panel["items_manifest"])["items"]}
    targets = read(panel["targets"])["targets"]
    history = read(run/"data/history.json")
    geometry = read(run/"data/geometry.json")
    scores = defaultdict(dict)
    timings = {}
    metrics = official_metrics()
    uri = (run/"requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        if counts != panel["expected"] or db.execute("PRAGMA quick_check").fetchone()!=("ok",):
            raise ValueError(f"Completed request ledger differs from the contract: {counts}")
        for kind,uid,dataset,parent,arm,repeat,cap,payload in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records WHERE kind IN ('qa','timing')"):
            row = json.loads(payload)
            plan = geometry[uid][arm]
            if (items[uid]["dataset"]!=dataset or items[uid]["parent"]!=parent or
                    row["image_grid_thw"]!=[plan["grid"]] or row["actual_keep_tokens"]!=plan["tokens"] or
                    row["status"]!="complete" or not all(row["runtime_integrity"].values())):
                raise ValueError(f"Malformed completed raw result: {kind}/{uid}/{arm}")
            if kind=="qa":
                if cap!=NATURAL_CAP or repeat!=0 or arm not in NEW or arm in scores[uid] or row["force_length"]:
                    raise ValueError(f"Wrong main generation: {uid}/{arm}")
                scores[uid][arm] = (metrics.score(dataset,row["text"],targets[uid])["raw_score"],row)
            else:
                key = (uid,arm,repeat)
                if (key in timings or cap!=TIMING_CAP or not row["force_length"] or
                        row["generated_tokens"]!=TIMING_CAP or row["resource"]["resource_competed"] or
                        row["elapsed_ms"]<=0 or not row["first_logits_seconds"] or not row["first_token_seconds"]):
                    raise ValueError(f"Wrong completed fixed16 request: {key}")
                timings[key] = row
    if set(scores)!=set(items) or any(set(v)!=set(NEW) for v in scores.values()):
        raise ValueError("Missing natural arm output")
    if set(timings)!={(uid,arm,repeat) for uid in panel["timing"] for arm in ARMS for repeat in range(TIMING_REPEATS)}:
        raise ValueError("Missing fixed16 arm output")

    groups, details = defaultdict(list), []
    for uid,item in items.items():
        dataset,p = item["dataset"],item["parent"]
        baseline,new = history[uid],scores[uid]
        row = {"id":uid,"dataset":dataset,"parent":p,
               "scores":{**{a:r["score"] for a,r in baseline.items()}, **{a:s for a,(s,r) in new.items()}},
               "predictions":{**{a:r["text"] for a,r in baseline.items()}, **{a:r["text"] for a,(s,r) in new.items()}},
               "output_ids":{**{a:r["output_token_ids"] for a,r in baseline.items()},
                             **{a:r["output_token_ids"] for a,(s,r) in new.items()}},
               "visual_tokens":{**{a:r["actual_keep_tokens"] for a,r in baseline.items()},
                                **{a:r["actual_keep_tokens"] for a,(s,r) in new.items()}},
               "grids":{**{a:r["image_grid_thw"] for a,r in baseline.items()},
                        **{a:r["image_grid_thw"] for a,(s,r) in new.items()}},
               "truncated":{**{a:r["truncated"] for a,r in baseline.items()}, **{a:r["truncated"] for a,(s,r) in new.items()}}}
        if dataset=="ChartQA_TEST":
            sub = targets[uid].get("split") or targets[uid]["source_annotation_fields"]["split"]
            color = sub=="test_human" and bool(COLORS.search(item["question"]))
            groups[sub].append(row)
            if sub=="test_human":
                groups["test_human_color" if color else "test_human_other"].append(row)
            row.update(chart_split=sub,chart_human_color=color)
        groups[dataset].append(row)
        details.append(row)
    if {key:len(groups[key]) for key in COUNTS}!=COUNTS or len(groups["test_human_color"])!=232:
        raise ValueError("The score population or the historical Chart color-word slice changed")

    rng = np.random.default_rng(20261120)
    quality = {k:score_group(v,rng) for k,v in groups.items()}
    cost = {domain:timing_group([uid for uid in panel["timing"] if items[uid]["dataset"]==domain],items,timings,rng)
            for domain in COUNTS}
    qualification = {}
    for arm in NEW:
        q = quality["TextVQA_VAL"]["contrasts"][arm+" − rres20"]
        c = quality["ChartQA_TEST"]["contrasts"][arm+" − rres20"]
        color = quality["test_human_color"]["contrasts"][arm+" − rres20"]
        qualification[arm] = {
            "text_gain_at_least_two_pp":q["delta_pp"]>=2,
            "text_gain_ci_lower_gt_zero":q["ci_pp"][0]>0,
            "text_latency_within_five_pct":cost["TextVQA_VAL"][arm]["over_rres_pct"]<=5.,
            "chart_latency_within_five_pct":cost["ChartQA_TEST"][arm]["over_rres_pct"]<=5.,
            "chart_within_one_pp_of_rres":c["delta_pp"]>=-1.,
            "chart_human_color_delta_pp":color["delta_pp"],
            "chart_remains_above_historical_hawk":quality["ChartQA_TEST"]["contrasts"][arm+" − hawk20"]["delta_pp"]>0,
        }
    report = {"counts":counts,"attempts":attempts,"freeze_sha256":sha(run/"freeze.json"),
              "quality":quality,"timing":cost,"reference_qualification":qualification,
              "truncated":dict(Counter(a for row in details for a,flag in row["truncated"].items() if flag)),
              "blank":dict(Counter(a for row in details for a,text in row["predictions"].items() if not text.strip()))}
    out = run/output
    out.mkdir(exist_ok=False)
    save(out/"report.json",report)
    with (out/"scores.jsonl").open("x",encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    (out/"report.md").write_text(render(report),encoding="utf-8")
    return report


def render(report):
    names = {"RealWorldQA":"RealWorldQA","TextVQA_VAL":"TextVQA","ChartQA_TEST":"ChartQA",
             "test_human":"ChartQA 人写题","test_augmented":"ChartQA 自动题",
             "test_human_color":"ChartQA 人写颜色题","test_human_other":"ChartQA 人写其余题"}
    lines = [
        "# R-res 固定整图分辨率全量确认", "",
        "两档升清在相同 A40、Qwen2.5-VL-7B 和原生模板下重新生成。"
        "R-res 和 HAWK 使用同题历史原始回答并重新核分。只有固定长度计时中的 R-res 和两档升清重新测了成本。", "",
        "|范围|题数|R-res|HAWK|Uniform106|Uniform112|", "|---|---:|---:|---:|---:|---:|",
    ]
    groups = ("TextVQA_VAL","ChartQA_TEST","RealWorldQA","test_human","test_augmented","test_human_color","test_human_other")
    for group in groups:
        row = report["quality"][group]
        values = " | ".join(f'{row["scores_pct"][a]:.2f}%' for a in SCORE_ARMS)
        lines.append(f'||{names[group]}|{row["questions"]}|{values}|'.replace("||","|",1))
    for group in groups[:3]:
        quality = report["quality"][group]
        lines.extend(["",f'## {names[group]}',"",
                      "|配对比较|净差 pp|父图配对 95% 区间|提分|降分|",
                      "|---|---:|---:|---:|---:|"])
        for label,result in quality["contrasts"].items():
            lo,hi=result["ci_pp"]
            lines.append(f'|{label}|{result["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{result["gain"]}|{result["harm"]}|')
        lines.extend(["","|计时档位|平均 ms|中位 ms|P95 ms|首 logits 均值 ms|相对 R-res|全量视觉 K 均值|",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arm,v in report["timing"][group].items():
            k=quality["visual_tokens"][arm]["mean"]
            lines.append(f'|{arm}|{v["mean_ms"]:.2f}|{v["median_ms"]:.2f}|{v["p95_ms"]:.2f}|'
                         f'{v["mean_first_logits_ms"]:.2f}|{v["over_rres_pct"]:+.2f}%|{k:.2f}|')
    lines.extend(["","## 固定工作点的判断",""])
    for arm, result in report["reference_qualification"].items():
        lines.append(f'- {arm} 的 TextVQA 净增至少 2pp {"通过" if result["text_gain_at_least_two_pp"] else "未通过"}，'
                     f'TextVQA 平均时延增加不超过 5% {"通过" if result["text_latency_within_five_pct"] else "未通过"}，'
                     f'ChartQA 相对 R-res 降幅不超过 1pp {"通过" if result["chart_within_one_pp_of_rres"] else "未通过"}，'
                     f'人写颜色题变化 {result["chart_human_color_delta_pp"]:+.2f}pp。')
    lines.extend(["",
                  "两档为事先冻结的请求面积倍率，实际 K 由视觉网格取整。"
                  "压缩与升清的效果仍应在真实成本相同的范围比较。"
                  "同旧报告的 Chart 颜色词规则和原生评分口径一并保留。"
                  "各组的实际 K、同网格身份、资源审查和配对区间见 JSON。",""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--output",default="analysis")
    args=parser.parse_args()
    if Path(args.output).name!=args.output:
        parser.error("--output must be a directory name")
    analyze(args.run,args.output)
