"""Run the independent fixed-budget VizWiz TRAIN transfer."""

from math import ceil, isclose, isfinite
import re

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_roi_readout import operational_worker
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote


PARENTS = 64
TIMING_PARENTS = 12
SECONDS = 1200
COUNTS = {"gate": 8, "qa": 256, "timing": 96}
SOURCE_KIND = "independent_VizWiz_VQA_Grounding_TRAIN"
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
IMAGE_ID = re.compile(r"VizWiz_train_(\d{8})\.jpg\Z")


def validate_vizwiz_roster(data, panel, items):
    if (data.get("source_kind") != SOURCE_KIND
            or data.get("outcome_exposure") != "previously_unanswered_in_project"
            or not re.fullmatch(r"[0-9a-f]{64}", data.get("review_receipt_sha256", ""))
            or panel.get("independent") is not True or panel.get("counts") != COUNTS
            or panel.get("timing_repeats") != 2 or len(panel["timing_ids"]) != TIMING_PARENTS
            or len(data["items"]) != len(items) or len(items) != PARENTS):
        raise ValueError("The independent VizWiz source, reviews or frozen request roster changed")
    ranks = [item["selection_rank"] for item in items.values()]
    if ranks != sorted(set(ranks)) or not all(type(rank) is int and 1 <= rank <= 89 for rank in ranks):
        raise ValueError("VizWiz records must retain unique increasing ranks from the frozen 89 candidates")
    for item in items.values():
        uid = item["id"]
        image = IMAGE_ID.fullmatch(item["source_image_id"])
        question = item["question"]
        if (image is None or uid != f"VizWiz_TRAIN_{image[1]}" or item["parent"] != f"VizWiz:image:{image[1]}"
                or item["source_split"] != "train" or not question.strip() or item["prompt"] != question + PROMPT_SUFFIX
                or item["topic_upsampled"] is not True
                or item["previous_question_rule_triggers"] is not bool(question_hints(question)["text_readout"])
                or item["source_box_review"].get("decision") != "accept"):
            raise ValueError(f"Unexpected publisher image, prompt, review or baseline routing at {uid}")
        answers, gold, votes = item["answers"], item["gold"], item["matched_votes"]
        if (len(answers) != 10 or not all(isinstance(answer, str) for answer in answers)
                or not isinstance(gold, str) or not normalized_vote(gold) or type(votes) is not int or not 6 <= votes <= 10
                or sum(normalized_vote(answer) == normalized_vote(gold) for answer in answers) != votes):
            raise ValueError(f"Ten original VizWiz answers do not match the documented plurality at {uid}")
        native, uniform, low, source = (item["arms"][arm] for arm in operational_worker.ARMS)
        native_pixels = native["views"][0]["requested_pixels"]
        lo, top, hi, bottom = item["bbox_normalized_xyxy"]
        height = item["native_grounding_height_px"]
        if (not all(isfinite(value) for value in (lo, top, hi, bottom, height))
                or not (0 <= lo < hi <= 1 and 0 <= top < bottom <= 1)
                or not isclose(height, (bottom - top) * native["views"][0]["wh"][1], abs_tol=1e-8)
                or not 0 < item["padded_crop_area_fraction"] < .06
                or native_pixels % 784 != 0
                or uniform["views"][0]["requested_pixels"] != 784 * ceil(1.18 * (native_pixels // 784))
                or uniform["actual_visual_k"] <= native["actual_visual_k"]
                or not 0 <= native["actual_visual_k"] - low["actual_visual_k"] <= 3
                or low["actual_visual_k"] != source["actual_visual_k"]
                or len(low["grid_thw"]) != 2 or low["grid_thw"] != source["grid_thw"]
                or low["grid_thw"][1] != [1, 8, 8]):
            raise ValueError(f"Unexpected human-grounding, uniform-area or matched 16-token crop geometry at {uid}")


def main():
    operational_worker.main(roster_check=validate_vizwiz_roster, default_seconds=SECONDS, description=__doc__,
                            uniform_baseline=True)


if __name__ == "__main__":
    main()
