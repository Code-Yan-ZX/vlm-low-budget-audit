"""Check unseen ST-VQA supply for a prospective fixed four-pixel split."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_intake as stock
from scripts.rres_roi_readout import source_lowfail_ocr_forecast as bp
from scripts.rres_roi_readout import stroke_ring_fresh as fresh


SALT = "source-sampling-four-pixel-20261202"
GROUPS = ("below_4", "from_4_through_10")
REVIEW_WINDOW, TARGET_ADMITTED = 40, 24
DESIGN = {
    "question": "In new ST-VQA parents, does complete source sampling improve more on naturally projected "
                "word boxes below 4px than on boxes 4–10px, while both strata have source/context y >=2?",
    "arms": "Original QA text, known box, fixed local receiver of 16 tokens and identical actual low whole "
            "context within each parent. Four local arms: same low crop, full source crop, source only "
            "inside and source only outside the 28px target-closure lattice. Whole image native and "
            "question-triggered +18% are strong secondary controls.",
    "primary": "Within-parent source-minus-low ANLS percentage points. Positive cross-domain directional "
               "replication requires a sufficiently populated below-4 group, a positive source effect "
               "there and a positive lower 95% parent interval for the difference versus 4–10.",
    "secondary": "Exact low-failure, rescue and harm rates, and inside vs outside pathways. Report actual "
                 "heights/scales, compare only on supported covariate ranges, and preserve invalid geometry.",
    "eligibility": "Only metadata and registered image identity/referent/physics checks determine enrollment. "
                   "Bounded review window per group, blind official word-to-question confirmation and exact "
                   "RGB/dHash check before any QA. No OCR score, VLM answer or measured effect used for ranking.",
    "min_parents_per_group_after_blind_and_physics": TARGET_ADMITTED,
    "planned_window_per_group": REVIEW_WINDOW,
    "alternative_when_supply_is_insufficient": "Within-new-parent density crossover keeping the viewed "
        "context, original question, ROI box, 112px local canvas and receiver tokens fixed. Sample the original "
        "ROI through independently defined low-density intermediates with 3.5px and 4.5px projected glyph "
        "height before upsampling, plus full source and a same-ROI off-target dose-matched control. "
        "A response difference at two heights supports sampling dependence across the bracket. A sharp "
        "transition would require pre-fixed flanking density controls and no data-driven threshold.",
}


def locks():
    exposed, pins, _, ledgers = stock.exposure()
    window = stock.WINDOW / "window.json"
    intake = stock.OUTPUT / "intake.json"
    verify_freeze(window.parent)
    exposed.update(item["parent"] for rows in read(window)["windows"].values() for item in rows)
    pins.update({*(Path(name) for name in ledgers), window, window.parent / "freeze.json"})
    if intake.exists():
        pins.add(intake)
    return exposed, pins


def clean(item, coco):
    layout = fresh.layout_for(item, coco)
    if layout is None:
        return None
    bounds = layout["content_bounds_xyxy"]
    closure = stock.clip_box(stock.lattice_closure(layout["expanded_target_xyxy"], 28), bounds)
    if tuple(closure) == tuple(bounds) or any(stock.intersection_area(closure, other["protected_roi_xyxy"])
                                            for other in layout["projected_neighbors"]):
        return None
    return {"layout": layout, "budget96_target_closure_xyxy": closure}


def screen(items, coco, exposed, renderer, smart_resize):
    candidates = {key: [] for key in GROUPS}
    screens = Counter()
    for row in items:
        w, h = row["source_wh"]
        pixels = stock.REQUEST_K * 784
        sh, sw = smart_resize(h, w, factor=28, min_pixels=pixels, max_pixels=pixels)
        if sh * sw // 784 not in range(80, 91):
            screens["outside_actual_80_to_90_token_range"] += 1
            continue
        measured = stock.budgeted(row, smart_resize, renderer)
        if measured is None:
            screens["no_equal_budget_local_layout_or_no_118_comparator"] += 1
            continue
        height, scale = measured["budget96_glyph_height_context"], measured["budget96_raw_to_context_scale_xy"][1]
        if height > 10 or scale < 2:
            screens["outside_height_or_scale"] += 1
            continue
        group = "below_4" if height < 4 else "from_4_through_10"
        screens[f"{group}/metadata"] += 1
        if row["parent"] in exposed:
            screens[f"{group}/recorded_exposure"] += 1
            continue
        layout = clean(row, coco)
        if layout is None:
            screens[f"{group}/failed_28px_closure"] += 1
            continue
        rank = sha256(f"{SALT}/{group}/{row['parent']}".encode()).hexdigest()
        identity = {key: row[key] for key in ("id", "parent", "source_wh", "source_file_name", "source_url",
                                             "ocr_annotation_id", "ocr_bbox_xywh", "height_band")}
        candidates[group].append({**identity, **measured, **layout, "rank_sha256": rank})
    return screens, {k: sorted(rows, key=lambda x: x["rank_sha256"]) for k, rows in candidates.items()}


def run(output):
    exposed, pins = locks()
    source_pin = verify_freeze(stock.SOURCE.parent)
    items = read(stock.SOURCE)["items"]
    annotations = fresh.actual.ANNOTATIONS
    if sha(annotations) != fresh.actual.ANNOTATION_SHA:
        raise ValueError("Pinned human word geometry differs from the archived record")
    with ZipFile(annotations) as content:
        coco = json.loads(content.read("cocotext.v2.json"))
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize
    renderer = stock.TOOLS.frozen_renderer()
    counts, eligible = screen(items, coco, exposed, renderer, smart_resize)
    windows = {band: rows[:REVIEW_WINDOW] for band, rows in eligible.items()}
    feasible = all(len(rows) == REVIEW_WINDOW for rows in windows.values())
    with TemporaryDirectory(dir=output.parent, prefix=".sampling-split-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        save(bundle / "window.json", {"scope": "Metadata-only independent ST-VQA feasibility after the outcome-informed "
                                               "InfographicVQA fixed four-pixel analysis. No source bytes opened.",
                                       "status": "metadata_review_windows_frozen" if feasible else "natural_split_inadequate_supply",
                                       "design": DESIGN, "rank_salt": SALT, "source_metadata_freeze_sha256": source_pin,
                                       "excluded_parents": sorted(exposed), "parents_scanned": len(items),
                                       "failure_census": dict(counts),
                                       "available": {key: len(rows) for key, rows in eligible.items()},
                                       "review_windows": windows if feasible else {},
                                       "ordered_eligible": eligible, "training": False, "vlm_requests": 0,
                                       "source_image_accesses": 0})
        copy2(__file__, bundle / Path(__file__).name)
        assets = [annotations, stock.SOURCE, stock.SOURCE.parent / "freeze.json", stock.TOOLS.RENDERER,
                  Path(smart_resize.__code__.co_filename).resolve(), Path(stock.__file__).resolve(),
                  Path(fresh.__file__).resolve(), Path(bp.__file__).resolve(), *pins]
        digest = bp.bound(bundle, output, assets)
    print({"parents_scanned": len(items), "counts": dict(counts), "available": {k: len(v) for k, v in eligible.items()},
           "natural_split_possible": feasible, "freeze_sha256": digest}, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserving existing evidence: {args.output}")
    run(args.output.resolve())
