"""Bind the answer-blind TRAIN joint-ROI roster to the factorial runner schema."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys

from PIL import Image

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


OUTPUT = supply.ROOT / "cpu_infovqa_field_train_joint_compatible_20261202"
BLIND = supply.ROOT / "cpu_infovqa_field_boundary_train_adjudication_20261202"


def prepare(intake, blind, out):
    intake_pin, review_pin = verify_freeze(intake), verify_freeze(blind)
    decision = read(blind / "merged_review.json")
    if decision["intake_freeze_sha256"] != intake_pin or decision["vlm_requests"] != 0:
        raise ValueError("Blind decisions are not bound to the original TRAIN stimuli")
    parents = read(intake / "private_index.json")["parents"]
    wanted = defaultdict(set)
    for parent in parents:
        for pair in parent["candidate_pairs"]:
            for item in pair["questions"]:
                wanted[item["source_parquet"]].add(item["source_row"])
    source = {path: supply.intake.parquet_rows(path, positions) for path, positions in wanted.items()}
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = supply.dataset.stock.TOOLS.frozen_renderer()
    pairs, rows, sources = [], {}, set()
    for parent in parents:
        path = Path(parent["raw"])
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != parent["source_encoded_sha256"]:
            raise ValueError(f"Frozen original image changed at {path}")
        sources.add(path)
        with Image.open(BytesIO(payload)) as image:
            rgb = image.convert("RGB")
            orientation = image.getexif().get(274, 1)
        raw = {"path": str(path), "sha256": sha(path), "wh": list(rgb.size), "rgb_sha256": rgb_sha(rgb),
               "dhash64": parent["identity"]["dhash64"], "exif_orientation": orientation}
        for pair in parent["candidate_pairs"]:
            ids, blind_ids = [], []
            for item in pair["questions"]:
                row = source[item["source_parquet"]][item["source_row"]]
                if ((row["questionId"], row["question"], row["answers"], row["image"]["bytes"], row["data_split"])
                        != (item["question_id"], item["question"], item["answers"], payload, "train")):
                    raise ValueError(f"Original printed-field source changed at {item['id']}")
                frame, words = supply.dataset.word_annotations(payload, row["ocr"])
                official = {word["id"]: word for word in words}
                if any(official.get(item[role]["id"]) != item[role] for role in ("value", "label")):
                    raise ValueError(f"Original OCR geometry changed at {item['id']}")
                geometry = supply.dataset.geometry(frame, item["value"]["bbox"], smart_resize, renderer)
                layout = supply.base.native_closures(item["value"], item["label"], frame)
                if geometry is None or layout is None:
                    raise ValueError(f"Per-field geometry no longer feasible at {item['id']}")
                rows[item["blind_id"]] = {**item, "parent": parent["parent"], "source_image_id": parent["source_image_id"],
                                          "source_wh": parent["source_wh"], "source_encoded_sha256": raw["sha256"],
                                          "raw": raw, "original_answer_aliases": item["answers"], "layout": layout,
                                          "geometry": geometry, "official_ocr_words": words, "review_batch": "batch_01",
                                          "blind_parent_id": pair["blind_parent_id"], "source_identity": parent["identity"],
                                          "source_model_exposure": "clear_in_checked_project_catalogs"}
                ids.append(item["id"])
                blind_ids.append(item["blind_id"])
            pairs.append({"blind_pair_id": pair["blind_pair_id"], "blind_parent_id": pair["blind_parent_id"],
                          "blind_ids": blind_ids, "source_image_id": parent["source_image_id"],
                          "original_question_pair": ids, "shared_roi_if_available": pair["union_layout"]})
    if set(rows) != {item["blind_id"] for item in decision["decisions"]}:
        raise ValueError("Adapters must retain the whole reviewed question roster")
    output = out / "manifest.json"
    out.mkdir(exist_ok=False)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(output, {"items": list(rows.values()), "pairs": pairs, "vlm_requests": 0, "training": False,
                  "source_model_exposure": "clear_in_checked_project_catalogs", "independent_confirmation": True,
                  "source_intake_freeze_sha256": intake_pin, "source_review_freeze_sha256": review_pin,
                  "source_split": "TRAIN", "model_outcomes_used": False})
    files = {snapshot, output, intake / "freeze.json", blind / "freeze.json", intake / "private_index.json",
             blind / "merged_review.json", Path(supply.__file__), Path(supply.dataset.__file__), *sources, *map(Path, wanted)}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(files)]})
    print(f"Joint ROI adapter froze {len(pairs)} parents, {len(rows)} original questions, {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, default=supply.OUTPUT)
    parser.add_argument("--blind", type=Path, default=BLIND)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.intake.resolve(strict=True), args.blind.resolve(strict=True), args.out.resolve())
