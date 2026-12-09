"""Count actionable cross-resolution cache misses in author-ordered chart dialogues."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys

from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where import runner
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqapro_original_pair_supply as source


OUT = source.OUT.parent.parent / "rres_budget_replay/cpu_chartqapro_ordered_session_screen_20261203"
SOURCE_FREEZE = "7c24166b1de3daa84260b212d3f68d24943e478dd2cd7647a8c9295b6d355603"
NATIVE, HIGH = "rres20", "uniform118"


def replay(requested, geometry):
    """Simulate an empty cache per dialogue with room for both physical grids."""
    exact, reuse = set(), set()
    result = Counter()
    native, high = (tuple(geometry[arm]["grid"]) for arm in (NATIVE, HIGH))
    for action in requested:
        desired = tuple(geometry[action]["grid"])
        result["exact_fills"] += desired not in exact
        exact.add(desired)
        substitute = desired == native and native not in reuse and high in reuse
        served = high if substitute else desired
        result["reuse_fills"] += served not in reuse
        result["substitutions"] += substitute
        reuse.add(served)
        result["extra_language_visual_tokens"] += (
            geometry[HIGH]["tokens"] - geometry[NATIVE]["tokens"]
        ) * substitute
    return dict(result)


def screen(parquet, smart_resize):
    metadata = parquet.read(columns=["Question Type", "Question", "Paragraph"]).to_pylist()
    rows = []
    offset = 0
    for group in range(parquet.num_row_groups):
        count = parquet.metadata.row_group(group).num_rows
        indices = [index for index in range(offset, offset + count)
                   if metadata[index]["Question Type"] == "Conversational"]
        if indices:
            images = parquet.read_row_group(group, columns=["image"]).column(0)
            for index in indices:
                raw = images[index - offset].as_py()
                original = metadata[index]
                questions = original["Question"]
                if not raw or not isinstance(questions, list) or len(questions) < 2:
                    raise ValueError(f"Incomplete author dialogue at row {index}")
                with Image.open(BytesIO(raw)) as image:
                    dimensions = image.size
                geometry = runner.geometry(dimensions, smart_resize)
                requested = [HIGH if locator.question_hints(question)["text_readout"] else NATIVE
                             for question in questions]
                rows.append({"publisher_row": index, "encoded_sha256": sha256(raw).hexdigest(),
                             "source_wh": dimensions, "prefix_paragraph_present": bool((original["Paragraph"] or "").strip()),
                             "geometry": geometry, "requested_in_author_order": requested,
                             **replay(requested, geometry)})
        offset += count
    if len(metadata) != 1948 or not rows:
        raise ValueError("Unexpected author metadata")
    return rows


def summarize(rows):
    totals = Counter()
    lengths = Counter()
    for row in rows:
        requested = row["requested_in_author_order"]
        lengths[len(requested)] += 1
        totals["turns"] += len(requested)
        totals["mixed_routes"] += len(set(requested)) > 1
        totals["same_physical_grid"] += row["geometry"][NATIVE]["grid"] == row["geometry"][HIGH]["grid"]
        totals["eligible_dialogues"] += row["substitutions"] > 0
        for key in ("exact_fills", "reuse_fills", "substitutions", "extra_language_visual_tokens"):
            totals[key] += row[key]
    return {"dialogues": len(rows), "encoded_charts": len({row["encoded_sha256"] for row in rows}),
            "lengths": dict(sorted(lengths.items())), **totals}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    if verify_freeze(source.OUT) != SOURCE_FREEZE:
        raise ValueError("Expected the frozen author ChartQAPro release")
    contract = read(source.CONTRACT)
    if source.SOURCE.stat().st_size != contract["bytes"] or sha(source.SOURCE) != contract["sha256"]:
        raise ValueError("Author release does not match its acquisition receipt")
    runtime = UPSTREAM / ".runtime/python"
    sys.path.insert(0, str(runtime))
    from qwen_vl_utils import smart_resize, vision_process

    if not Path(vision_process.__file__).resolve().is_relative_to(runtime):
        raise ValueError("The Qwen geometry implementation must match TAT-DQA")
    rows = screen(pq.ParquetFile(source.SOURCE), smart_resize)
    out.mkdir(parents=True)
    report = out / "report.json"
    save(report, {
        "scope": ("ChartQAPro author-written conversation order with static chart imagery. Load just questions, "
                  "paragraph presence, and encoded image identity/dimensions. Logical fills exclude language history "
                  "and apply the unchanged per-question TAT-DQA rule to the current question text. Each dialogue "
                  "starts empty. No request timestamps, quality, execution latency or new independent exposure claim."),
        "training": False, "gpu_requests": 0, "author_answers_read": False, "input_freeze_sha256": SOURCE_FREEZE,
        "all_conversational": summarize(rows),
        "no_extra_paragraph": summarize([row for row in rows if not row["prefix_paragraph_present"]]),
        "rows": rows,
    })
    snapshot = out / "snapshot"
    snapshot.mkdir()
    paths = (report, source.OUT / "freeze.json", source.CONTRACT, source.SOURCE,
             *(Path(copy2(file, snapshot)) for file in (__file__, locator.__file__, runner.__file__, vision_process.__file__)))
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    main()
