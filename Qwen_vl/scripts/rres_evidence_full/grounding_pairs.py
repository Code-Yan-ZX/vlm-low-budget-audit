"""Optional CPU-only question-swap audit restricted to previously exposed field parents."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.rres_auto_roi.analyze import overlap
from scripts.rres_repair.common import read, save, sha
from .grounding import build
from .grounding_diagnostic import DATA, digest
from .panel import AUTO, HOME, RUN, UPSTREAM

OUT = RUN / "same_parent_question_swap"


def roster():
    from scripts.rres_auto_roi.data import OCR, question_candidate
    from scripts.rres_field_distill.data import TEXT, text_candidates

    manifest = read(AUTO / "manifest.json")
    old = [r for r in manifest["items"] if r["role"] == "fresh"]
    if len(old) != 256 or len({r["parent"] for r in old}) != 256:
        raise ValueError("Changed previously exposed roster")
    shards = sorted(TEXT.glob("train-*.parquet"))
    if len(shards) != 20 or any(sha(path) != manifest["dependencies"][str(path)]
                                for path in [OCR, *shards]):
        raise ValueError("Pinned TextVQA/TextOCR source changed")
    groups = text_candidates(shards)
    ocr = read(OCR)
    selected, annotations = {}, {}
    rejected = Counter()
    for item in old:
        im_id = item["source_image_id"]
        fields = {}
        image = ocr["imgs"][im_id]
        dims = [image["width"], image["height"]]
        words = [ocr["anns"][k] for k in ocr["imgToAnns"][im_id]]
        for raw in groups[im_id]:
            if dims != [raw["image_width"], raw["image_height"]]:
                continue
            field = question_candidate(raw, words, dims, rejected)
            if field is not None:
                fields["TextVQA_TRAIN_" + str(raw["question_id"])] = (raw["question"], field)
        first = fields[item["id"]]
        if first[0] != item["question"] or first[1]["known_roi"] != item["known_roi"]:
            raise ValueError("Known question or annotated field differs from the prior panel")
        candidates = [uid for uid, (_, field) in fields.items() if uid != item["id"]
                      and field["matched_answer"] != first[1]["matched_answer"]
                      and overlap(field["known_roi"], first[1]["known_roi"])["iou"] == 0]
        if not candidates:
            continue
        # Tie-breaking uses only the immutable question ID, before any locator is evaluated.
        second = min(candidates, key=lambda uid: hashlib.sha256(("question-swap/20261126/" + uid).encode()).digest())
        parent = item["parent"]
        selected[parent] = {k: item[k] for k in ("image_path", "image_sha256", "A_grid", "A_tokens")}
        selected[parent]["questions"] = [{"id": uid, "text": fields[uid][0]} for uid in (item["id"], second)]
        annotations[parent] = {uid: fields[uid][1]["known_roi"] for uid in (item["id"], second)}
    OUT.mkdir(exist_ok=True)
    if any((OUT / name).exists() for name in ("questions.json", "targets_private.json", "roster.json")):
        raise FileExistsError("Preserve existing paired question roster")
    save(OUT / "questions.json", selected)
    save(OUT / "targets_private.json", annotations)
    save(OUT / "roster.json", {"exposed_parent_pool": 256, "eligible_pairs": len(selected),
         "requirements": "Two actual official TextVQA training questions, distinct literal answers, unique disjoint TextOCR boxes, same source image.",
         "source_manifest_sha256": sha(AUTO / "manifest.json"), "code_sha256": sha(Path(__file__)),
         "questions_sha256": sha(OUT / "questions.json"), "targets_sha256": sha(OUT / "targets_private.json"),
         "primary_comparison": "Within each parent, mean assigned coverage of both targets minus mean swapped coverage."})


def compare(questions, labels, predicted):
    rows = []
    for parent, inputs in questions.items():
        uids = [q["id"] for q in inputs["questions"]]
        matrix = [[overlap(predicted[q].get("transformed_box"), labels[parent][t])["target_fraction"]
                   for t in uids] for q in uids]
        own = (matrix[0][0] + matrix[1][1]) / 2
        swap = (matrix[0][1] + matrix[1][0]) / 2
        rows.append({"parent": parent, "questions": inputs["questions"], "coverage_query_by_target": matrix,
                     "own": own, "swapped": swap, "difference": own - swap,
                     "own_both_half_covered": min(matrix[0][0], matrix[1][1]) >= .5,
                     "swapped_both_half_covered": min(matrix[0][1], matrix[1][0]) >= .5,
                     "same_final_box": predicted[uids[0]].get("transformed_box") == predicted[uids[1]].get("transformed_box")})
    report = {"eligible_pairs": len(rows), "scope": "Localization on previously inspected parents with two disjoint word-field targets. No answer generation."}
    if rows:
        values = np.asarray([r["difference"] for r in rows])
        draw = np.random.default_rng(20261126).integers(len(rows), size=(10000, len(rows)))
        better, worse = int((values > 1e-9).sum()), int((values < -1e-9).sum())
        n = better + worse
        sign_p = min(1., 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)
        report.update(mean_own=float(np.mean([r["own"] for r in rows])),
                      mean_swapped=float(np.mean([r["swapped"] for r in rows])),
                      mean_paired_diff=float(values.mean()),
                      bootstrap95_mean_paired_diff=np.quantile(values[draw].mean(1), [.025, .975]).tolist(),
                      same_final_box=sum(r["same_final_box"] for r in rows),
                      own_both_half=sum(r["own_both_half_covered"] for r in rows),
                      swapped_both_half=sum(r["swapped_both_half_covered"] for r in rows),
                      positive=better, negative=worse, ties=len(values)-n, exact_two_sided_sign_p=sign_p)
    return rows, report


def locate():
    spec = read(OUT / "roster.json")
    for name, key in (("questions", "questions_sha256"), ("targets_private", "targets_sha256")):
        if sha(OUT / (name + ".json")) != spec[key] or sha(Path(__file__)) != spec["code_sha256"]:
            raise ValueError("Paired roster or code changed after preparation")
    if (OUT / "results.json").exists():
        raise FileExistsError("Preserve completed localization")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils.vision_process import to_rgb

    torch.set_num_threads(4)
    run = build(SimpleNamespace(torch=torch, device="cpu"), HOME / "assets", "original")
    prior = read(DATA / "requests.json")
    questions = read(OUT / "questions.json")
    predicted = {}
    for parent, inputs in questions.items():
        first, second = inputs["questions"]
        existing = prior[first["id"]]
        path = Path(inputs["image_path"])
        if existing["parent"] != parent or existing["question"] != first["text"] or sha(path) != inputs["image_sha256"]:
            raise ValueError("Previously measured first question was not from the same source")
        with Image.open(path) as image:
            source = to_rgb(image)
        _, h, w = inputs["A_grid"]
        native = source.resize((w*14, h*14), Image.Resampling.BICUBIC)
        if digest(native) != existing["native_rgb_sha256"]:
            raise ValueError("Same-parent questions did not receive the same native pixels")
        predicted[first["id"]] = existing["evidence"]
        _, predicted[second["id"]] = run(source, second["text"], native)
    save(OUT / "selector_receipts.json", predicted)
    rows, report = compare(questions, read(OUT / "targets_private.json"), predicted)
    save(OUT / "scores.json", rows)
    save(OUT / "results.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("roster", "locate"))
    {"roster": roster, "locate": locate}[cli.parse_args().action]()
