"""Run the independent same-budget ST-VQA and COCO-Text transfer."""

from collections import Counter
from math import ceil, isclose, isfinite
import re

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_roi_readout import operational_worker
from scripts.rres_roi_readout.operational_confirm_worker import BANDS, normalized_vote


BAND_COUNTS = dict(zip(BANDS, (12, 12, 12, 12, 16), strict=True))
PARENTS = sum(BAND_COUNTS.values())
TIMING_PARENTS = 12
SECONDS = 1200
COUNTS = {"gate": 8, "qa": 256, "timing": 96}
SOURCE_KIND = "independent_STVQA_COCO_Text_TRAIN"
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
ITEM_ID = re.compile(r"STVQA_COCO_TRAIN_(\d{12})(?:_\d+)?\Z")


def has_reference_aliases(item):
    aliases = item["answers"]
    return 1 <= len(aliases) <= 2 and all(isinstance(text, str) and normalized_vote(text) for text in aliases)


def validate_stvqa_roster(data, panel, items):
    if (data.get("source_kind") != SOURCE_KIND or data.get("outcome_exposure") != "previously_unanswered_in_project"
            or not re.fullmatch(r"[0-9a-f]{64}", data.get("review_receipt_sha256", ""))
            or data.get("uniform_baseline_unconditional") is not True
            or panel.get("independent") is not True or panel.get("counts") != COUNTS
            or panel.get("timing_repeats") != 2 or len(data["items"]) != len(items) or len(items) != PARENTS
            or Counter(item["height_band"] for item in items.values()) != BAND_COUNTS):
        raise ValueError("The independent ST-VQA source, reviews or frozen request roster changed")

    gate_groups = Counter(items[uid]["glyph_height_native"] < 12 for uid in panel["gate_ids"])
    timing_groups = Counter(items[uid]["glyph_height_native"] < 12 for uid in panel["timing_ids"])
    if gate_groups != {True: 1, False: 1} or timing_groups != {True: 6, False: 6}:
        raise ValueError("Gate and timing rosters must cover both preregistered pooled height groups")

    for uid, item in items.items():
        match = ITEM_ID.fullmatch(uid)
        if match is None:
            raise ValueError(f"Unexpected ST-VQA source ID at {uid}")
        coco_id = int(match[1])
        filename = f"COCO_train2014_{match[1]}.jpg"
        question = item["question"]
        if (item["parent"] != f"COCO:train2014:{coco_id}" or item["coco_id"] != coco_id
                or item["source_image_id"] != filename or item["source_image_integer_id"] != str(coco_id)
                or item["source_file_name"] != filename or not item["stvqa_original_path"].endswith("/" + filename)
                or not question.strip() or item["prompt"] != question + PROMPT_SUFFIX
                or item["topic_upsampled"] is not True or item["uniform_baseline_unconditional"] is not True
                or item["previous_question_rule_triggers"] is not bool(question_hints(question)["text_readout"])
                or item["source_box_review"].get("decision") != "accept"):
            raise ValueError(f"The source photo, prompt, blind review or +18 percent baseline changed at {uid}")

        gold, aliases = item["gold"], item["answers"]
        if (not has_reference_aliases(item) or aliases != item["original_answer_aliases"]
                or not isinstance(gold, str) or normalized_vote(gold) not in map(normalized_vote, aliases)):
            raise ValueError(f"Published reference answers or matched word changed at {uid}")

        native, uniform, low, source = (item["arms"][arm] for arm in operational_worker.ARMS)
        native_pixels = native["views"][0]["requested_pixels"]
        hmin, hmax = BANDS[item["height_band"]]
        height = item["glyph_height_native"]
        x, y, w, h = item["ocr_bbox_xywh"]
        source_w, source_h = item["raw"]["wh"]
        if (not all(isfinite(value) for value in (x, y, w, h, height))
                or not (0 <= x < x + w <= source_w and 0 <= y < y + h <= source_h)
                or not hmin <= height < hmax
                or not isclose(height, h * native["views"][0]["wh"][1] / source_h, abs_tol=1e-8)
                or not 220 <= native["actual_visual_k"] <= 300 or native_pixels % 784 != 0
                or uniform["views"][0]["requested_pixels"] != 784 * ceil(1.18 * (native_pixels // 784))
                or uniform["actual_visual_k"] <= native["actual_visual_k"]
                or not 0 <= native["actual_visual_k"] - low["actual_visual_k"] <= 3
                or low["actual_visual_k"] != source["actual_visual_k"]
                or len(low["grid_thw"]) != 2 or low["grid_thw"] != source["grid_thw"]
                or low["grid_thw"][1] != [1, 8, 8]):
            raise ValueError(f"The COCO-Text word box or matched 16-token receiver changed at {uid}")


def main():
    operational_worker.main(roster_check=validate_stvqa_roster, default_seconds=SECONDS, description=__doc__,
                            uniform_baseline=True)


if __name__ == "__main__":
    main()
