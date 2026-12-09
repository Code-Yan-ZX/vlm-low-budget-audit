"""Run the frozen four-arm EST-VQA check on all 16 OCR-untriggered parents."""

from collections import Counter
from math import isclose

from scripts.rres_roi_readout import operational_worker
from scripts.rres_roi_readout.estvqa_receiver_qa_prepare import (
    BANDS, COUNTS, NATIVE_REQUEST, ORIGINAL, PROMPT_SUFFIX, SOURCE_KIND, STUDY, UNIFORM_REQUEST, panel_ids,
)


ARMS = operational_worker.ARMS
SECONDS = 1200


def validate_estvqa_roster(data, panel, items):
    rows = list(items.values())
    if (data["study_kind"] != STUDY or data["source_kind"] != SOURCE_KIND
            or data["outcome_exposure"] != "previously_unanswered_in_project"
            or data["original"] != ORIGINAL or data["review_receipt_sha256"] != ORIGINAL["review_receipt"]
            or data["target_by_band"] != BANDS or data["requested_native_k"] != NATIVE_REQUEST
            or data["training"] is not False or data["oracle_crop_box_given"] is not True
            or data["uniform_baseline_unconditional"] is not True
            or data["flagged"] != 0 or data["unflagged"] != len(items)
            or Counter(item["height_band"] for item in rows) != BANDS
            or panel["independent"] is not True or panel["counts"] != COUNTS
            or panel["target_by_band"] != BANDS or panel["timing_repeats"] != operational_worker.REPEATS
            or panel["whole_plus18_policy"] != "unconditional"):
        raise ValueError("Expected the entire frozen and blindly accepted OCR-untriggered EST-VQA cohort")
    gates, timing = panel_ids(rows)
    if (panel["gate_ids"] != gates or panel["timing_ids"] != timing
            or panel["native_budget_counts"] != dict(Counter(str(item["arms"]["native"]["actual_visual_k"])
                                                             for item in rows))):
        raise ValueError("Frozen EST-VQA gate or timing rank order changed")
    for item in rows:
        uid, question = item["id"], item["question"]
        if (uid != f"ESTVQA_TEST_{item['question_id']}"
                or item["parent"] != "ESTVQA:test:" + item["source_image_id"]
                or item["prompt"] != question + PROMPT_SUFFIX
                or item["answers"] != [item["gold"]] or not item["gold"].strip()
                or item["source_box_review"]["blind_id"] != item["blind_id"]
                or item["source_box_review"]["decision"] != "accept"
                or item["ocr_disagreement_group"] is not False
                or item["uniform_baseline_unconditional"] is not True):
            raise ValueError(f"Official source, blind review or baseline policy differs at {uid}")

        native, uniform, low, source = (item["arms"][arm] for arm in ARMS)
        native_view, uniform_view = native["views"][0], uniform["views"][0]
        native_k, uniform_k, low_k, source_k = (
            arm["actual_visual_k"] for arm in (native, uniform, low, source)
        )
        glyph_height = item["ocr_bbox_xywh"][3] * native_view["wh"][1] / item["raw"]["wh"][1]
        lo, hi = (6, 9) if item["height_band"] == "6–9" else (9, 12)
        if (not lo <= glyph_height < hi or not isclose(glyph_height, item["glyph_height_native"], abs_tol=1e-10)
                or native_view["requested_pixels"] != NATIVE_REQUEST * 784
                or uniform_view["requested_pixels"] != UNIFORM_REQUEST * 784 or uniform_k <= native_k
                or not 0 <= native_k - low_k <= 3 or low_k != source_k
                or low["grid_thw"] != source["grid_thw"] or low["grid_thw"][1] != [1, 8, 8]
                or low["views"][0] != source["views"][0]):
            raise ValueError(f"Whole-image budget or matched 16-token receiving layout differs at {uid}")


if __name__ == "__main__":
    operational_worker.main(roster_check=validate_estvqa_roster, default_seconds=SECONDS,
                            description=__doc__, uniform_baseline=True)
