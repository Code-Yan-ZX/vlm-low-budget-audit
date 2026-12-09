"""Freeze ChartQAPro direct author-question pairs before decoding any chart."""

import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.docvqa_legacy_val_field_supply import candidate
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = (
    Path(__file__).resolve().parents[2]
    / "outputs/rres_roi_readout/cpu_chartqapro_original_pair_supply_20261203"
)
SOURCE = OUT / "author_release.parquet"
CONTRACT = OUT / "acquisition_contract.json"
METADATA = ("Question", "Answer", "Question Type", "Year", "Paragraph")
DERIVED = re.compile(
    r"\b(?:estimate|predict|trend|roughly|approximately|relative to|increase|decrease|change|"
    r"combined|higher than|lower than|compared to|more than|fewer than|sum|average|median|"
    r"product|ratio between|difference|subtract|respectively|add together|how many more|"
    r"how many fewer|rank|next year)\b",
    re.IGNORECASE,
)
DEPENDENT = re.compile(
    r"\b(?:what about|how about|and what|and how|the aforementioned|same one|same category|"
    r"previous question|your last answer|them both|in that case|what is it|how many of those)\b",
    re.IGNORECASE,
)


def fields(parquet):
    retained = defaultdict(list)
    counts = Counter()
    for index, row in enumerate(parquet.read(columns=list(METADATA)).to_pylist()):
        mode = row["Question Type"]
        counts[f"publisher_rows/{mode}"] += 1
        if mode not in ("Factoid", "Conversational") or row["Paragraph"].strip():
            continue
        if len({len(row[key]) for key in ("Question", "Answer", "Year")}) != 1:
            counts[f"publisher_rows_with_misaligned_turn_metadata/{mode}"] += 1
            continue
        turns = list(zip(row["Question"], row["Answer"], row["Year"], strict=True))
        if mode == "Factoid" and len(turns) != 1:
            raise ValueError("Expected one author turn in each Factoid row")
        for turn, (question, answer, year) in enumerate(turns):
            if (
                year.casefold() != "no"
                or DERIVED.search(question)
                or DEPENDENT.search(question)
            ):
                continue
            value = candidate({"question": question, "answers": [answer]})
            if value is None:
                continue
            count, currency, unit = value
            counts[f"direct_numeric_turns/{mode}"] += 1
            retained[index].append(
                {
                    "publisher_row": index,
                    "turn": turn,
                    "mode": mode,
                    "question": question,
                    "answer": answer,
                    "value": str(count.normalize()),
                    "currency": currency,
                    "unit": unit,
                }
            )
    return retained, counts


def charts(parquet, retained):
    by_chart = defaultdict(list)
    offset = 0
    for group_idx in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(group_idx).num_rows
        selected = sorted(i for i in retained if offset <= i < offset + count)
        if selected:
            encoded = parquet.read_row_group(group_idx, columns=["image"]).column(0)
            for idx in selected:
                raster = encoded[idx - offset].as_py()
                if not isinstance(raster, bytes) or not raster:
                    raise ValueError(
                        "Missing original encoded image in a retained author row"
                    )
                by_chart[sha256(raster).hexdigest()].extend(retained[idx])
        offset += count
    return by_chart


def main():
    contract = read(CONTRACT)
    digest = sha(CONTRACT)
    if digest != (OUT / "acquisition_contract.sha256").read_text().strip():
        raise ValueError("Candidate policy changed after acquisition")
    if SOURCE.stat().st_size != contract["bytes"] or sha(SOURCE) != contract["sha256"]:
        raise ValueError("Expected frozen author ChartQAPro parquet")
    parquet = pq.ParquetFile(SOURCE)
    if parquet.metadata.num_rows != contract["expected_rows"]:
        raise ValueError("Unexpected number of ChartQAPro author rows")
    retained, counts = fields(parquet)
    by_chart = charts(parquet, retained)
    counts["encoded_charts_with_any_direct_numeric_turn"] = len(by_chart)

    def rank(*parts):
        return sha256(
            "/".join((contract["selection_seed"], *map(str, parts))).encode()
        ).hexdigest()

    candidates = []
    for raster_hash, records in by_chart.items():
        eligible = [
            (
                first["mode"] != "Factoid" or second["mode"] != "Factoid",
                rank(
                    raster_hash,
                    first["publisher_row"],
                    first["turn"],
                    second["publisher_row"],
                    second["turn"],
                ),
                first,
                second,
            )
            for first, second in combinations(records, 2)
            if first["value"] != second["value"]
            and (first["currency"], first["unit"])
            == (second["currency"], second["unit"])
            and first["question"].strip().casefold()
            != second["question"].strip().casefold()
        ]
        if not eligible:
            continue
        sensitivity, _, first, second = min(eligible, key=lambda pair: pair[:2])
        category = (
            "standalone_author_factoids"
            if not sensitivity
            else "standalone_worded_conversational_sensitivity"
        )
        counts[f"encoded_pair_parents/{category}"] += 1
        candidates.append(
            {
                "parent": f"ChartQAPro:TEST:{raster_hash}",
                "encoded_raster_sha256": raster_hash,
                "rank": rank(raster_hash),
                "scope": category,
                "questions": [first, second],
            }
        )
    selected = sorted(
        candidates, key=lambda row: ("sensitivity" in row["scope"], row["rank"])
    )[:24]
    output = OUT / "report.json"
    if output.exists():
        raise FileExistsError(output)
    save(
        output,
        {
            "counts": dict(counts),
            "acquisition_contract_sha256": digest,
            "metadata_candidate_parents": len(candidates),
            "selected_parents": len(selected),
            "roster": selected,
            "project_exposure_status": "Pending exact/near RGB comparison against inherited project inventories.",
            "source_grounding_status": "Pending blind standalone direct wording, author-referent, and exact printed-word review. Any two turns that require conversation history are excluded.",
            "pixel_decodes": 0,
            "gpu_requests": 0,
            "model_output_reads": 0,
        },
    )
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    save(
        OUT / "freeze.json",
        {"files": [pin(path) for path in (script, output, CONTRACT, SOURCE)]},
    )
    print(dict(counts), len(selected), verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
