"""Screen a real author question and a native competing value on its own chart."""

from argparse import ArgumentParser
import base64
import hashlib
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from shutil import copy2
import sys

from PIL import Image, ImageDraw
import pyarrow.parquet as pq

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import chartqa_human25_numeric_optics as chart
from scripts.rres_roi_readout import chartqapro_original_pair_supply as study
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as digits
from scripts.rres_roi_readout.docvqa_legacy_val_field_supply import value
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin
from scripts.rres_roi_readout.textocr_numeric_slots_intake import context


OUT = study.OUT.with_name("cpu_chartqapro_oneway_original_optics_20261203")
OLD_CHART_TEST = Path("/media/disk2/YZX/LMUData/ChartQA_TEST.tsv")
SALT = "chartqapro-one-original-target-native-competitor-20261203-v1"
LIMIT = 24
RIVALS = 3


def rank(*inputs):
    return sha256("/".join((SALT, *map(str, inputs))).encode()).hexdigest()


def register():
    reference = verify_freeze(study.OUT)
    source = pq.ParquetFile(study.SOURCE)
    fields, _ = study.fields(source)
    primary = {
        index: entries
        for index, entries in fields.items()
        if entries[0]["mode"] == "Factoid"
    }
    parents = study.charts(source, primary)
    pair_roster = read(study.OUT / "report.json")["roster"]
    reserved = {row["encoded_raster_sha256"] for row in pair_roster}
    roster = [
        {
            "id": digest,
            "field": min(rows, key=lambda row: rank(digest, row["publisher_row"])),
            "rank": rank(digest),
        }
        for digest, rows in parents.items()
        if digest not in reserved
    ]
    roster = sorted(roster, key=lambda row: row["rank"])[:LIMIT]
    OUT.mkdir(exist_ok=False)
    path = OUT / "protocol_and_roster.json"
    save(
        path,
        {
            "study": "External original Factoid and independently matched same-chart competing print",
            "source_freeze": reference,
            "scope": "The author wrote the target question. The alternative must be a real printed number of the same measure with an adjacent category/time/series referent. It need not have its own author question. This panel only tests correctness lost on the original target.",
            "limits": {"parents": LIMIT, "rivals_per_parent": RIVALS},
            "budget": [70, 8, 8],
            "geometry": "Unmodified full chart fitted to 70 native Qwen3 tokens. Two disjoint clean 8-token local windows. Require exact original numeric OCR, same numerical currency/unit and lexical shape, no repeated target or rival, and high-confidence matched real/sham separation with >=75% relocated energy.",
            "eligibility": "Reject estimates, computed values, generic axis ticks, answer strings with ambiguous field association, and dependency on surrounding questions or author paragraph. Verify final target and competitor visually with original question only and no answers from the model. The source geometry and candidate draw precede all raster viewing.",
            "target_endpoint": "Keep all registered geometries. In the paired subset where both low and same-dose scrambled competitor controls answer the author question correctly, count those that exactly output the registered competitor under true restoration. Separate two crop orders and independent chart parents.",
            "historical_guard": "Encoded and perceptual protection against the inherited physical catalog, ChartQA TRAIN manifests, full old ChartQA TEST image inventory, and conversational sensitivity draw.",
            "eligible_encoded_parents_before_cap": len(set(parents) - reserved),
            "items": roster,
            "model_requests": 0,
        },
    )
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    save(
        OUT / "freeze.json",
        {"files": [pin(p) for p in (path, script, study.OUT / "freeze.json")]},
    )
    print(len(roster), verify_freeze(OUT), flush=True)


def source_rasters(roster):
    locator = {item["field"]["publisher_row"]: item["id"] for item in roster}
    source = pq.ParquetFile(study.SOURCE)
    results = {}
    start = 0
    for group in range(source.num_row_groups):
        end = start + source.metadata.row_group(group).num_rows
        indices = [index for index in locator if start <= index < end]
        if indices:
            images = source.read_row_group(group, columns=["image"]).column(0)
            for index in indices:
                payload = images[index - start].as_py()
                if sha256(payload).hexdigest() != locator[index]:
                    raise ValueError("Frozen author source changed before image review")
                results[locator[index]] = payload
        start = end
    if len(results) != len(roster):
        raise ValueError("Some registered author rasters could not be joined")
    return results


def old_test_index():
    csv.field_size_limit(sys.maxsize)
    encoded, near = set(), NearIndex()
    with OLD_CHART_TEST.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["image"].isdigit():
                continue
            payload = base64.b64decode(row["image"], validate=True)
            digest = sha256(payload).hexdigest()
            if digest not in encoded:
                identity = visual_identity(payload)
                near.add(identity["dhash64"], identity["image_size"], row["index"])
                encoded.add(digest)
    return encoded, near


def optical_targets(authored, traces, image, reader):
    target = chart.raw_number({"authored_answer": authored}, traces, image, reader)
    if target["status"] != "exact_and_unique_in_probes":
        return target, []
    target_value = value(authored)
    target_style = {"value": {"text": authored}}
    peers = {}
    for span in traces:
        label = span["ocr"]["text"].strip()
        parsed = value(label)
        if (
            parsed is None
            or parsed[0] == target_value[0]
            or parsed[1:] != target_value[1:]
            or digits.format_rank(target_style, {"value": {"text": label}}) != (0, 0)
        ):
            continue
        peers.setdefault(parsed, label)
    peers = sorted(peers.values(), key=lambda label: rank(authored, label))
    assessed = [
        chart.raw_number({"authored_answer": label}, traces, image, reader)
        for label in peers
    ]
    return target, [
        peer for peer in assessed if peer["status"] == "exact_and_unique_in_probes"
    ]


def possible_layouts(image, words, target, rivals, renderer):
    lattice = {}
    for source in (target, *rivals):
        box = source["source_digit_xyxy"]
        target_id = rank("print", *box)
        as_word = {
            "id": target_id,
            "bbox": chart.assay.optical.previous.xywh(box),
            "text": source["printed"],
        }
        neighbors = [
            word
            for word in words
            if not intersection_area(box, digits.native.box_from_xywh(word["bbox"]))
        ]
        lattice[source["printed"]] = digits.numeric_layouts(
            {"value": as_word}, neighbors, image.size, renderer
        )
    for rival in rivals:
        for a, b in product(lattice[target["printed"]], lattice[rival["printed"]]):
            if not intersection_area(a["source_box"], b["source_box"]):
                yield rival, a, b
                break


def measure(output):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = chart.work.author.compat_file_digest
    digest = verify_freeze(OUT)
    protocol = read(OUT / "protocol_and_roster.json")
    if protocol["source_freeze"] != verify_freeze(study.OUT):
        raise ValueError("Standalone QA source census changed")
    output.mkdir(exist_ok=False)
    (output / "review").mkdir()
    roster = protocol["items"]
    payloads = source_rasters(roster)
    old_encoded, old_near = old_test_index()
    info, historical, history_files, _ = (
        chart.work.author.supply.intake.old_identities()
    )
    _, chart_manifests = chart.work.author.chart_exposures(historical)
    current = NearIndex()
    detector = chart.work.author.locator.Locator()
    rec_model, rec_sources = chart.OCR.model_files()
    reader = chart.OCR.recognizer(rec_model)
    renderer = digits.native.frozen_renderer()
    rows = []
    for item in roster:
        uid = item["id"]
        payload = payloads[uid]
        identity = visual_identity(payload)
        opaque = item["rank"][:12]
        key = {
            "parent": f"ChartQAPro:TEST:{uid}",
            "source_image_id": uid,
            "source_url": "",
        }
        known = chart.work.author.supply.intake.historical_match(
            key, identity, info, historical
        )
        old = old_near.match(identity["dhash64"], identity["image_size"])
        repeat = current.match(identity["dhash64"], identity["image_size"])
        row = {
            "id": opaque,
            "author_source": item,
            "identity": identity,
            "qualified_optical_rivals": [],
        }
        rows.append(row)
        if uid in old_encoded or known or old or repeat:
            row.update(stage="past_or_duplicate_image", evidence=[known, old, repeat])
            continue
        current.add(identity["dhash64"], identity["image_size"], uid)
        with Image.open(BytesIO(payload)) as raw:
            image = raw.convert("RGB")
        layout = context(image.size, renderer)
        if layout["image_fraction"] < 0.80:
            row.update(stage="whole_70_token_canvas_below_80_percent")
            continue
        words, full, strips = chart.screen_source.tiled_evidence(
            image, detector, reader
        )
        target, rivals = optical_targets(
            item["field"]["answer"], full + strips, image, reader
        )
        row["native_target"] = target
        if target["status"] != "exact_and_unique_in_probes":
            row.update(stage="original_target_not_exact_unique_print")
            continue
        fit = tuple(layout["fitted_wh"])
        whole, offset = renderer.canvas(image, layout["canvas_wh"], fit)
        tested = 0
        for rival, a, b in possible_layouts(image, words, target, rivals, renderer):
            tested += 1
            measured = [
                chart.measure_receiver(
                    image, whole, fit, offset, view, src, reader, renderer
                )
                for view, src in ((a, target), (b, rival))
            ]
            receipts = [receipt for _, receipt in measured]
            if all(
                proof["true_exact_confident"]
                and not proof["sham_exact"]
                and proof["moved_energy_fraction"] >= 0.75
                for proof in receipts
            ):
                raw_copy = image.copy()
                draw = ImageDraw.Draw(raw_copy)
                for colour, box in (
                    ("#e08032", target["source_digit_xyxy"]),
                    ("#357cdc", rival["source_digit_xyxy"]),
                ):
                    draw.rectangle(
                        box, outline=colour, width=max(2, image.width // 400)
                    )
                review = output / "review" / f"{opaque}_{tested}.png"
                raw_copy.save(review)
                row["qualified_optical_rivals"].append(
                    {
                        "review": str(review),
                        "native_rival": rival,
                        "numeric_optics": receipts,
                        "local_layouts": [a, b],
                        "whole_layout": layout,
                    }
                )
            if tested >= RIVALS:
                break
        row.update(
            rival_geometry_candidates_tested=tested,
            stage=(
                "ready_for_original_question_and_rival_blind_review"
                if row["qualified_optical_rivals"]
                else "no_native_rival_geometry_or_optical_gate"
            ),
        )
    report = output / "report.json"
    save(
        report,
        {
            "input_freeze": digest,
            "counts": dict(Counter(row["stage"] for row in rows)),
            "registered_parents": len(roster),
            "alpha_or_perceptual_dedup_build_chartqa_test_raw_count": len(old_encoded),
            "rows": rows,
            "model_requests": 0,
        },
    )
    runtime = Path(copy2(__file__, output / Path(__file__).name))
    files = [
        report,
        runtime,
        OUT / "freeze.json",
        OLD_CHART_TEST,
        *history_files,
        *chart_manifests,
        *rec_sources,
        *(output / "review").glob("*.png"),
    ]
    save(output / "freeze.json", {"files": [pin(p) for p in sorted(set(files))]})
    print(read(report)["counts"], verify_freeze(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "measure"))
    parser.add_argument("--optics-out", type=Path, default=OUT / "optics")
    options = parser.parse_args()
    register() if options.mode == "register" else measure(options.optics_out.resolve())
