"""Audit candidate coverage on the earlier 256 known-box parents using CPU."""

import json
import sys
from time import perf_counter
from types import SimpleNamespace

from scripts.rres_auto_roi.analyze import overlap, snapped_roi
from scripts.rres_evidence_full.panel import AUTO, HOME, RUN, UPSTREAM, rows
from scripts.rres_repair.common import read, save


def execute():
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from PIL import Image
    from qwen_vl_utils.vision_process import to_rgb
    from .grounding import build

    torch.set_num_threads(4)
    panel = {item["id"]: item for item in read(AUTO / "manifest.json")["items"] if item["role"] == "fresh"}
    results = [row for row in rows(AUTO / "analysis/scores.jsonl") if row["role"] == "fresh"]
    assert {row["id"] for row in results} == set(panel)
    output = RUN / "localization_cpu"
    output.mkdir()
    locator = build(SimpleNamespace(torch=torch, device="cpu"), HOME / "assets", "original")
    data = []
    with (output / "rows.jsonl").open("x", encoding="utf-8", buffering=1) as writer:
        for row in results:
            item = panel[row["id"]]
            grid = item["A_grid"]
            with Image.open(item["image_path"]) as image:
                src = to_rgb(image)
            size = 14 * grid[2], 14 * grid[1]
            started = perf_counter()
            _, evidence = locator(src, row["question"], src.resize(size, Image.Resampling.BICUBIC))
            roi = evidence.get("transformed_box")
            covered = overlap(roi, item["known_roi"])["target_fraction"]
            prior_cov = max((overlap(snapped_roi(c["roi"], size), item["known_roi"])["target_fraction"]
                             for c in row["locator"]["candidates"]), default=0.)
            record = {"id": row["id"], "question": row["question"], "evidence": evidence,
                      "target_fraction": covered, "old_top5_target_fraction": prior_cov,
                      "known_box_repairs": row["literal"]["known_box"] and not row["literal"]["native"],
                      "known_box": item["known_roi"], "elapsed_ms": 1000 * (perf_counter() - started)}
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            data.append(record)
    summary = {}
    for name, group in (("all", data), ("old_known_box_repairs", [row for row in data if row["known_box_repairs"]])):
        summary[name] = {"questions": len(group), "candidate_hit_ge50": sum(r["target_fraction"] >= .5 for r in group),
                         "old_top5_hit_ge50": sum(r["old_top5_target_fraction"] >= .5 for r in group),
                         "activated": sum(r["evidence"]["reason"] == "local_object" for r in group)}
    save(output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    execute()
