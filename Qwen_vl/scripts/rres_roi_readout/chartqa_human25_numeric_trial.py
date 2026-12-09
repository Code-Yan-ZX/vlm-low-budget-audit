"""Freeze original human ChartQA pairs and measure their fixed-input digit controls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from shutil import copy2

import pyarrow.parquet as pq

from scripts.rres_keep_where.data import NearIndex
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as author
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = author.supply.ROOT
ROSTER = ROOT / "cpu_chartqa_human25_numeric_trial_roster_20261203"
OUT = ROOT / "cpu_chartqa_human25_numeric_trial_optics_20261203"
OLD_SHA = "96297acf577c00418cec0a14df08c62996c50199748b836495be733c19d18b3e"
SEED = "chartqa-original-human-two-printed-numbers-25-20261203-v1"
AS_NUMBER = re.compile(r"[+\-−]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?%?")
TOPIC = re.compile(r"\b(?:financial|finance|stock prices?|budgets?|annual report|dividend|earnings|revenue|profitable|profits?|gross margin|income|sales|funding|market cap|USD|dollars?|costs?|expenses?|price|investment|wages?|salary|spending|expenditure|gdp|in [-+]?\d+ dollars)\b|[$€£]", re.I)
LOOKUP = re.compile(r"^\s*(?:what (?:is|was|are|were)|what['’]s)\b", re.I)
FIELD = re.compile(r"\b(?:values?|rates?|percentage|percents?|population|numbers?|proportion|share|scores?|amount|time|ratios?|levels?|index|counts?|length|weight|height|width|output|distance|volume|temperature|frequency|duration)\b", re.I)
DERIVED = re.compile(r"\b(?:sum|average|mean|median|mode|difference|total|combined|add|subtract|times|multiplied|more|less|(?:high|low)est|(?:large|small)st|largest|smallest|minimum|maximum|peak|greatest|tallest|shortest|longest|least|most|increase|decrease|change|growth|greater|between|closest|which|compare|compared|if|respectively|estimate|roughly|approximately|rank|differ|divided|product|range)\b", re.I)
CONTEXT_GRIDS = [(j, 72 // j) for j in (1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72)]


def stable(*parts):
    return sha256("/".join((SEED, *(str(part) for part in parts))).encode()).hexdigest()


def field_value(row):
    question, answer = row["question"], row["authored_answer"].strip()
    if not AS_NUMBER.fullmatch(answer) or not LOOKUP.search(question) or not FIELD.search(question) or DERIVED.search(question):
        return None
    number = Decimal(answer.rstrip("%").replace(",", "").replace("−", "-"))
    if re.search(r"\b(year|date|age)\b", question, re.I) and not answer.endswith("%") and 1800 <= number <= 2099:
        return None
    return question.strip().casefold(), number, answer.endswith("%")


def compatible(fields):
    return [(a, b) for (a, x), (b, y) in combinations(fields, 2) if x[0] != y[0] and x[1] != y[1] and x[2] == y[2]]


def register(out):
    if verify_freeze(author.OUTPUT) != OLD_SHA:
        raise ValueError("Historical ChartQA frozen source changed")
    historical = read(author.OUTPUT / "report.json")
    previous, names = author.chart_exposures(NearIndex())
    screened = {row["parent"].rsplit(":", 1)[-1] for row in historical["physical_identity_checks"]}
    questions = defaultdict(list)
    source_rows = pq.ParquetFile(author.SOURCE).read(columns=["imgname", "query", "label", "type"]).to_pylist()
    for idx, line in enumerate(source_rows):
        if line["type"] != "human":
            continue
        row = {"source_row": idx, "question": line["query"], "authored_answer": str(line["label"])}
        if value := field_value(row):
            questions[line["imgname"]].append((row, value))
    counts = Counter(source_rows=len(source_rows), human_rows=sum(row["type"] == "human" for row in source_rows))
    selected, exclusions = [], []
    for name, fields in questions.items():
        if compatible(fields):
            counts["distinct_same_format_direct_worded_pairs_including_finance"] += 1
        pairs = compatible([(row, value) for row, value in fields if not TOPIC.search(row["question"])])
        if not pairs:
            continue
        counts["nonfinancial_wording_parent_candidates"] += 1
        stem = Path(name).stem
        reason = "known_project_image_name" if stem in previous else "prior_144_train_optical_pilot_name" if stem in screened else None
        if reason:
            counts[reason] += 1
            exclusions.append({"image_name": name, "reason": reason})
            continue
        if len(pairs) != 1:
            raise ValueError("Expected one already registered original pair per prospective source chart")
        form = "two_col" if name.startswith("two_col") else "multi_col" if name.startswith("multi_col") else "other"
        parent = "ChartQA_TRAIN:image:" + stem
        selected.append({"parent": parent, "image_name": name, "filename_stratum": form,
                         "seed_rank": stable(name), "fields": pairs[0]})
    selected.sort(key=lambda x: x["seed_rank"])
    if len(selected) != 25 or len({r["parent"] for r in selected}) != 25:
        raise ValueError("The preregistered original chart denominator must be the exact 25 untested chart names")
    out.mkdir(exist_ok=False)
    payload = {"counts": counts, "seed": SEED, "selected": selected, "excluded_names": exclusions,
               "author_release_revision": historical["data_revision"], "shard": str(author.SOURCE),
               "source_split": "TRAIN original author human questions only",
               "nonfinancial_scope": "Question-topic lexical screen, followed by independent visible chart-topic and original-role confirmation.",
               "preoutcome_scope": "One fixed original pair per untouched image name; keep all 25 in the denominator. No VLM answer or output consulted.",
               "optics": {"budget": [72, 14, 14], "whole_grid": "exact 72 merged visual tokens; fixed frame-aspect fit from the preregistered grid choices",
                          "context_canvas_grids_wh": CONTEXT_GRIDS, "pixel_patch_px": 16,
                          "raw": "Confident exact numeral OCR for both original answers; exclude detected repetitions of either numeral everywhere on the source, including weak exact-numeric matches. Whole-chart blind repeat and direct grounding are required.",
                          "geometry": "Two disjoint 14-token numeric-only original crops. Select the smallest total source receiver area under frozen clean guard and native lattice checks, before manipulating pixels.",
                          "sham": "Fixed source footprint and unchanged context; exact signed RGB per-patch dose and changed pixel count, at least 75% energy relocated; true OCR exact confident, high-frequency sham text incorrect. The same three-view array serves both original questions in both local orders.",
                          "low_stratum": "Separate strict optically inaccessible selected digits (incorrect whole and local) from pre-existing readability.",
                          "minimum_blind_accepted_parents_for_extension": 4}, "vlm_requests": 0}
    result = out / "protocol_and_roster.json"
    save(result, payload)
    deps = {result, author.OUTPUT / "freeze.json", author.OUTPUT / "report.json", author.SOURCE, *names,
            Path(copy2(__file__, out / Path(__file__).name))}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(deps)]})
    print("ChartQA original human metadata pilot", dict(counts), len(selected), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-roster", action="store_true", required=True)
    args = parser.parse_args()
    register(ROSTER)
