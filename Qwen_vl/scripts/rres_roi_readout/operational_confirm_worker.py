"""Run the held-out, fixed-budget TextVQA matched-crop confirmation."""

from collections import Counter
from math import isfinite
import unicodedata

from scripts.rres_roi_readout import operational_worker


BANDS = {"h00_06": (0, 6), "h06_09": (6, 9), "h09_12": (9, 12),
         "h12_24": (12, 24), "h24_64": (24, 64)}
GROUP_COUNTS = {"small": 36, "middle": 60, "guard": 64}
TIMING_COUNTS = dict.fromkeys(GROUP_COUNTS, 8)
PARENTS = sum(GROUP_COUNTS.values())
TIMING_PARENTS = sum(TIMING_COUNTS.values())
COUNTS = {"gate": 8, "qa": PARENTS * 4, "timing": TIMING_PARENTS * 2 * 4}
SECONDS = 1800


def height_group(height):
    if height < 12:
        return "small"
    if height < 24:
        return "middle"
    return "guard"


def normalized_vote(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def validate_confirm_roster(data, panel, items):
    if (data.get("cohort") != "independent_TextVQA_TRAIN"
            or data.get("outcome_exposure") != "previously_unanswered_in_project"
            or panel.get("independent") is not True
            or panel.get("counts") != COUNTS or panel.get("timing_repeats") != 2
            or len(data["items"]) != len(items) or len(items) != PARENTS):
        raise ValueError("The independent cohort or request targets changed")
    groups, fine_bands = Counter(), Counter()
    for item in items.values():
        uid, height, band = item["id"], item["glyph_height_native"], item["height_band"]
        if band not in BANDS or not isfinite(height) or not BANDS[band][0] <= height < BANDS[band][1]:
            raise ValueError(f"Invalid native glyph-height band at {uid}")
        groups[height_group(height)] += 1
        fine_bands[band] += 1
        votes = item["matched_votes"]
        answers = item["answers"]
        if (type(votes) is not int or not 6 <= votes <= 10 or len(answers) != 10
                or not isinstance(item["gold"], str) or not all(isinstance(answer, str) for answer in answers)):
            raise ValueError(f"Invalid answer votes or literal target at {uid}")
        gold = normalized_vote(item["gold"])
        if not gold or sum(normalized_vote(answer) == gold for answer in answers) != votes:
            raise ValueError(f"Ten original votes do not match the documented plurality at {uid}")
        if item["topic_upsampled"] is not True or item["source_box_review"].get("decision") != "accept":
            raise ValueError(f"Expected an accepted source box and question-only upsampling at {uid}")
        native, uniform, low, source = (item["arms"][arm] for arm in operational_worker.ARMS)
        if (not uniform["actual_visual_k"] > native["actual_visual_k"]
                or not 0 <= native["actual_visual_k"] - low["actual_visual_k"] <= 3
                or low["actual_visual_k"] != source["actual_visual_k"]
                or len(low["grid_thw"]) != 2 or low["grid_thw"] != source["grid_thw"]
                or low["grid_thw"][1] != [1, 8, 8]):
            raise ValueError(f"Expected matching dual layouts within three slots of native at {uid}")
    declared_bands = panel.get("height_bands") or {}
    if (groups != GROUP_COUNTS or set(declared_bands) - BANDS.keys()
            or any(declared_bands.get(band, 0) != fine_bands[band] for band in BANDS)):
        raise ValueError("The fine and pooled height-band counts must match the frozen panel")
    timing_ids = panel["timing_ids"]
    if (len(timing_ids) != TIMING_PARENTS or len(set(timing_ids)) != TIMING_PARENTS
            or not set(timing_ids) <= items.keys()
            or Counter(height_group(items[uid]["glyph_height_native"]) for uid in timing_ids) != TIMING_COUNTS):
        raise ValueError("Fixed timing needs eight distinct parents in each pooled height group")


def main():
    operational_worker.main(roster_check=validate_confirm_roster, default_seconds=SECONDS, description=__doc__)


if __name__ == "__main__":
    main()
