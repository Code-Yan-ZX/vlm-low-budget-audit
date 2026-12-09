"""Check native connected label/value geometry on the frozen reviewed DUDE pages."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil, floor
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import dude_numeric_only_adapter as admission
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = admission.ROOT
STOCK = ROOT / "dude_selective_digit_context_qwen3_20261203"
STOCK_SHA = "7663201d60daa31bad4e4c0df319a06d25148f78faabbbb2c4ca43580383eeae"
OUT = ROOT / "cpu_dude_native_connected_fields_20261203"
K = 14
# Bind the complete visible role phrases identified in the original independent review.
ROLE_WORDS = {
    "TQ-C638E8923528": ((28, 29),),
    "TQ-796CD43A185F": ((162, 163, 164),),
    "TQ-484478363C65": ((102, 103, 104, 105),),
    "TQ-8F04F3665497": ((60,),),
    "TQ-E97795978101": ((166, 167),),
    "TQ-0963CE4D0767": ((17, 18, 19),),
}
# The two actual nonnumeric column qualifiers on the capital/cash page are audited as a
# registered secondary geometry. Keep numerical year headers and common headers untouched.
COLUMN_WORDS = {"TQ-C638E8923528": ((3,), (13, 14)), "TQ-796CD43A185F": ((27,),)}


def integral(bbox):
    a, b, c, d = connected.geometry.xyxy(bbox)
    return [floor(a), floor(b), ceil(c), ceil(d)]


def role_field(item, groups, words, scope):
    lines = []
    for group in groups[item["blind_id"]]:
        identifiers = [f"pdf-{offset}" for offset in group]
        selected = [words[uid] for uid in identifiers]
        if any(any(c.isdigit() for c in word["text"]) for word in selected):
            raise ValueError("A selected printed role contains protected numeric information")
        expected = " ".join(word["text"] for word in selected)
        rectangle = connected.geometry.union([integral(word["bbox"]) for word in selected])
        lines.append({"text": expected, "source_xyxy": rectangle, "printed_pdf_word_ids": identifiers})
    return {"id": item["id"], "value_annotation_id": item["value"]["id"], "lexical_lines": lines,
            "question": item["question"], "alignment": scope}


def attempt(page, item, field, numbers, raw, context, renderer, reader):
    connected_box = connected.geometry.union([numbers[field["value_annotation_id"]]["source_xyxy"],
                                              *[line["source_xyxy"] for line in field["lexical_lines"]]])
    trials, best = [], None
    for padding in connected.PADDING:
        source_box = connected.band.protected_rect(connected_box, (0, 0, *raw.size), padding)
        proof, rasters = connected.measure_candidate(page, field, numbers, raw, context, source_box, K, renderer, reader)
        trials.append({**proof, "padding_ltrb": padding})
        if proof["eligible"] and (best is None or not proof["other_printed_digits"]):
            best = proof, rasters
    return {"original_id": field["id"], "blind_id": item["blind_id"], "question": item["question"],
            "label_review_scope": field["alignment"], "source_lines": field["lexical_lines"],
            "printed_number": numbers[field["value_annotation_id"]]["text"],
            "original_answer_aliases": item["answers"], "attempts": trials}, best


def run(out):
    source, review = admission.INTAKE, admission.BLIND
    if (verify_freeze(source), verify_freeze(review), verify_freeze(STOCK)) != (
            admission.INTAKE_SHA, admission.BLIND_SHA, STOCK_SHA):
        raise ValueError("Expected only the frozen, independently reviewed DUDE source and stock input pack")
    printed = read(source / "manifest.json")
    by_id = {row["blind_id"]: row for row in printed["items"]}
    blind = read(review / "merged_review.json")
    if set(by_id) != set(ROLE_WORDS) or set(blind["accepted_pairs"]) != {row["blind_parent_id"] for row in printed["pairs"]}:
        raise ValueError("Role-word IDs do not cover the exact independently reviewed cohort")
    contexts = {}
    for row in read(STOCK / "manifest.json")["items"]:
        context = row["arms"]["anchor_low"]["views"][0]
        if context != contexts.setdefault(row["parent"], context):
            raise ValueError("Frozen page context differs across the original questions")
    if len(contexts) != 3:
        raise ValueError("Expected exactly three independent DUDE parents")
    renderer = connected.frozen_renderer()
    model, model_sources = connected.ocr.model_files()
    reader = connected.ocr.recognizer(model)
    rows, packages, counts = [], [], Counter()
    out.mkdir(exist_ok=False)
    pngs = out / "images"
    pngs.mkdir()
    paths = {source / "manifest.json", source / "freeze.json", review / "merged_review.json", review / "freeze.json",
             STOCK / "manifest.json", STOCK / "freeze.json", connected.RENDERER, Path(connected.__file__),
             Path(connected.band.__file__), Path(connected.geometry.__file__), *model_sources}
    for pair in printed["pairs"]:
        members = [by_id[uid] for uid in pair["blind_ids"]]
        first, second = members
        if first["parent"] != second["parent"] or first["raw"] != second["raw"] or first["official_ocr_words"] != second["official_ocr_words"]:
            raise ValueError("Same-page identity or the raw printed word inventory differs")
        context_spec = contexts[first["parent"]]
        raw, context = read_rgb(first["raw"]), read_rgb(context_spec)
        fit = renderer.fitted_size(*raw.size, context.size)
        plain, offset = renderer.canvas(raw, context.size, fit)
        if plain.tobytes() != context.tobytes() or (context.width // 32) * (context.height // 32) != 70:
            raise ValueError("Exact original 70-token whole-page replay failed")
        paths.update((Path(first["raw"]["path"]), Path(context_spec["path"])))
        page = {"context_fitted_wh": fit, "context_origin_xy": offset}
        words = {row["id"]: row for row in first["official_ocr_words"]}
        numbers = {uid: {"word_id": uid, "text": word["text"], "source_xyxy": integral(word["bbox"])}
                   for uid, word in words.items() if any(c.isdigit() for c in word["text"])}
        roles = [(ROLE_WORDS, "same_answer_row")]
        if all(row["blind_id"] in COLUMN_WORDS for row in members):
            roles.append((COLUMN_WORDS, "same_answer_column_nonnumeric_qualifier"))
        groups = []
        for selectors, scope in roles:
            found = [attempt(page, item, role_field(item, selectors, words, scope), numbers, raw, context,
                             renderer, reader) for item in members]
            proofs = [audit for audit, _ in found]
            passed = [case for _, case in found]
            optics = all(case is not None for case in passed)
            strict = optics and all(not proof["other_printed_digits"] for proof, _ in passed)
            group = {"scope": scope, "both_fields_optical": optics, "both_fields_strict": strict, "fields": proofs}
            groups.append(group)
            counts.update({f"{scope}_pages": 1, f"{scope}_optical_fields": sum(case is not None for case in passed),
                           f"{scope}_optical_pages": optics, f"{scope}_strict_pages": strict})
            for field in proofs:
                if all(attempt["other_printed_digits"] for attempt in field["attempts"]):
                    counts[f"{scope}_fields_always_include_extra_printed_numbers"] += 1
            if not optics:
                continue
            specs = []
            for index, (proof, rasters) in enumerate(passed):
                name = f"{first['blind_parent_id']}_{scope}_{index}"
                variants = {arm: connected.native.view_spec(image, f"connected_field_{index}", pngs / f"{name}_{arm}.png", 16)
                            for arm, image in rasters.items()}
                specs.append({"original_id": members[index]["id"], "arms": variants,
                              "label_support_xyxy": proof["label_support_xyxy"], "numeric_keep_xyxy": proof["digit_support_xyxy"]})
                paths.update(Path(spec["path"]) for spec in variants.values())
            packages.append({"parent": first["parent"], "scope": scope, "context": context_spec,
                             "fields": specs, "no_extra_printed_numbers": strict})
        rows.append({"parent": first["parent"], "blind_parent": first["blind_parent_id"],
                     "original_context": context_spec, "source_raw": first["raw"], "groups": groups})
    result, manifest = out / "report.json", out / "views.json"
    save(result, {"scope": "All three independently reviewed DUDE TRAIN source pages. No pending QA outcomes read.",
                  "input_freeze_sha256": STOCK_SHA, "source_freeze_sha256": admission.INTAKE_SHA,
                  "original_independent_review_sha256": admission.BLIND_SHA, "same_original_context_exact": True,
                  "local_visual_k": [K, K], "total_visual_k": 98, "counts": counts, "pages": rows,
                  "ocr_rules": "Stock TAT connected optical gates, 16px guard and exact signed dose. All printed tokens with a digit are guarded.",
                  "primary": "Distinct original row-label phrases. Column-header geometry only evaluated on the registered nonnumeric-header pair.",
                  "training": False, "vlm_requests": 0})
    save(manifest, {"items": packages, "source_blind_parents": len(rows), "qualified_parents": len({p["parent"] for p in packages}),
                    "strict_parents": len({p["parent"] for p in packages if p["no_extra_printed_numbers"]}),
                    "local_visual_k": [K, K], "prior_context_visual_k": 70, "expected_total_visual_k": 98, "vlm_requests": 0})
    paths.update((result, manifest, Path(copy2(__file__, out / Path(__file__).name))))
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("DUDE connected geometry", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    run(cli.parse_args().out.resolve())
