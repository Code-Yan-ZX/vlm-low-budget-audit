"""Replay a fixed source-acquisition quota using only confidence from the low crop."""

from math import floor
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze


OUTPUT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
CONFIGS = (
    ("TextVQA", "cpu_textvqa_receiver_ocr_transfer_20261202", "rows",
     "operational_confirm_20261202", "consensus", "context_lowcrop", "context_sourcecrop"),
    ("ST-VQA", "cpu_stvqa_receiver_ocr_witness_20261202", "rows",
     "stvqa_receiver_confirm_20261202", "anls", "low_112", "src_112"),
    ("EST-VQA nontriggers", "cpu_estvqa_receiver_ocr_pregate_20261202", "requests",
     "estvqa_receiver_qa_20261202", "text_correctness", "context_lowcrop", "context_sourcecrop"),
)
QUOTA = 0.25


def confidence(row):
    return -1.0 if row["low_mean_ctc"] is None else row["low_mean_ctc"]


def allocation(rows, selected):
    gains = [row["source_minus_low"] for row in rows if row["id"] in selected]
    return {"acquisitions": len(gains), "gain_pp_over_all_low": 100 * sum(gains) / len(rows),
            "positive": sum(v > 0 for v in gains), "negative": sum(v < 0 for v in gains)}


def replay(forecast_file, forecast_key, quality_file, metric, low_arm, source_arm):
    forecasts = read(forecast_file)[forecast_key]
    quality = read(quality_file)["quality"]["rows"]
    indexed = {row["id"]: row for row in forecasts}
    if len(indexed) != len(forecasts) or set(indexed) != {row["id"] for row in quality}:
        raise ValueError("OCR and QA question rosters differ")
    rows = []
    for row in quality:
        ocr = indexed[row["id"]]
        if row["parent"] != ocr["parent"] or row["visual_k"][low_arm] != row["visual_k"][source_arm]:
            raise ValueError(f"Incomparable arms for {row['id']}")
        rows.append({"id": row["id"], "parent": row["parent"],
                     "height": row.get("glyph_height_native"),
                     "low_mean_ctc": ocr["views"]["low_112"]["mean_ctc_confidence"],
                     "source_minus_low": row[metric][source_arm] - row[metric][low_arm]})
    if len(rows) != len({row["parent"] for row in rows}):
        raise ValueError("Expected one question per parent")
    quota = floor(len(rows) * QUOTA)
    by_confidence = sorted(rows, key=lambda row: (confidence(row), row["id"]))[:quota]
    selections = {"low_confidence": {row["id"] for row in by_confidence}}
    if all(row["height"] is not None for row in rows):
        by_height = sorted(rows, key=lambda row: (row["height"], row["id"]))[:quota]
        selections["small_native_word"] = {row["id"] for row in by_height}
    full = allocation(rows, {row["id"] for row in rows})
    return {"metric": metric, "n": len(rows), "quota": quota, "all_source": full,
            "random_quota_expected_gain_pp_over_all_low": full["gain_pp_over_all_low"] * quota / len(rows),
            "allocations": {key: allocation(rows, ids) for key, ids in selections.items()},
            "rows": [dict(row, **{key: row["id"] in ids for key, ids in selections.items()}) for row in rows]}


def main():
    target = OUTPUT / "cpu_low_crop_confidence_replay_20261202"
    target.mkdir(exist_ok=False)
    snapshot = target / Path(__file__).name
    copy2(__file__, snapshot)
    sources = [snapshot]
    results = {}
    for name, forecast, key, run, metric, low, src in CONFIGS:
        paths = (OUTPUT / forecast / "predictions.json", OUTPUT / run / "analysis/report.json")
        results[name] = replay(paths[0], key, paths[1], metric, low, src)
        sources.extend(paths)
    report = target / "report.json"
    save(report, {"scope": "Retrospective replay of exposed paired QA at annotated boxes; no new OCR or model requests",
                  "quota_fraction": QUOTA, "selection": "Ascending low-only PP-OCRv4 mean CTC; missing first; ID breaks ties",
                  "comparison": "Expected uniform random at the same quota and native glyph height if retained",
                  "datasets": results})
    save(target / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in sources + [report]]})
    print(verify_freeze(target), report)


if __name__ == "__main__":
    main()
