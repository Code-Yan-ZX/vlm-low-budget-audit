"""Read the three frozen nested ROI rasters with the pinned PP-OCRv4 CPU reader."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.rres_natural_readout.pixel_probe import RECOGNIZER_SHA, RECOGNIZER_URL, load_recognizer, transcribe
from scripts.rres_natural_roi.probe import content_image, normalized
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze


ARMS = {"native16": "low16", "native64": "low64", "pixel64": "low64"}
CONTRASTS = (("pixel64", "native64"), ("pixel64", "native16"), ("native64", "native16"))


def read_arm(manifest, item, arm, gray, recognizer, input_name, alphabet):
    alias = ARMS[arm]
    view = item["views"][arm]
    image = content_image(manifest, {**item, "views": {alias: view}}, alias, gray)
    text = transcribe(recognizer, input_name, alphabet, image)
    return {"transcript": text, "exact": normalized(text) == normalized(item["word"]),
            "case_sensitive": text.strip() == item["word"].strip(), "raster_rgb_sha256": view["rgb_sha256"]}


def summarize(rows):
    correct = {arm: np.array([row["views"][arm]["exact"] for row in rows], dtype=float) for arm in ARMS}
    contrasts = {}
    for a, b in CONTRASTS:
        delta = correct[a] - correct[b]
        fix, harm = int(np.sum(delta > 0)), int(np.sum(delta < 0))
        contrasts[f"{a}_minus_{b}"] = {**paired(correct[a], correct[b]), "repairs": fix, "harms": harm, "net": fix - harm}
    return {"parents": len(rows), "exact": {arm: int(x.sum()) for arm, x in correct.items()}, "contrasts": contrasts}


def run(manifest, output, previous):
    if output.exists():
        raise FileExistsError(f"Preserving the existing CPU receipt: {output}")
    data, reference = read(manifest), read(previous)
    items = data["items"]
    old = {row["id"]: row for row in reference["rows"]}
    if (data["kind"] != "nested_low_source_roi" or len(items) != 64 or len({row["parent"] for row in items}) != 64
            or reference["manifest_sha256"] != data["source_manifest_sha256"] or reference["reader_sha256"] != RECOGNIZER_SHA
            or old.keys() != {row["id"] for row in items}):
        raise ValueError("Expected the same complete 64-parent roster and pinned historical reader")
    freeze = verify_freeze(manifest.parent)
    gray = np.asarray(data["geometry"]["letterbox_rgb"])
    reader = load_recognizer()
    name = reader.get_inputs()[0].name
    alphabet = [""] + reader.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    rows, disagreements = [], []
    for item in items:
        uid = item["id"]
        old_item = old[uid]
        if old_item["word"] != item["word"] or old_item["parent"] != item["parent"]:
            raise ValueError(f"Prior labels or parent disagree for {uid}")
        views = {arm: read_arm(manifest, item, arm, gray, reader, name, alphabet) for arm in ARMS}
        for arm in ("native16", "native64"):
            historical = old_item["views"][ARMS[arm]]
            if historical["raster_rgb_sha256"] != views[arm]["raster_rgb_sha256"]:
                raise ValueError(f"Archived native bytes differ for {uid}/{arm}")
            if historical["transcript"] != views[arm]["transcript"]:
                disagreements.append({"id": uid, "view": arm, "previous": historical["transcript"],
                                      "current": views[arm]["transcript"]})
        rows.append({"id": uid, "parent": item["parent"], "expected_word": item["word"], "stratum": item["stratum"],
                     "native_height": item["native_height"], "views": views})
    groups = sorted({row["stratum"] for row in rows})
    result = {"scope": "Descriptive known-ROI reader comparison on 64 previously QA-exposed HierText parents.",
              "manifest_sha256": sha(manifest), "preparation_freeze_sha256": freeze, "previous_reader_receipt_sha256": sha(previous),
              "script_sha256": sha(__file__), "reader_sha256": RECOGNIZER_SHA, "reader_url": RECOGNIZER_URL,
              "visible_input": "Padded rectangle stripped exactly using its frozen letterbox coordinates; no labels or prompts passed.",
              "native_replay": {"matching_transcripts": 2 * len(rows) - len(disagreements), "mismatches": disagreements},
              "overall": summarize(rows), "by_stratum": {group: summarize([row for row in rows if row["stratum"] == group])
                                                             for group in groups}, "rows": rows}
    save(output, result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("manifest", "output", "previous"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest.resolve(strict=True), args.output.resolve(), args.previous.resolve(strict=True))
    print(result["overall"], result["native_replay"], flush=True)


if __name__ == "__main__":
    main()
