"""Prepare parent-disjoint counterfactual training and original TextVQA panels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageFont

from scripts.rres_edit_transplant.data import RUN as TRANSPLANT
from scripts.rres_keep_where.data import native_geometry, source_values, val_and_train_rows, visual_identity
from scripts.rres_patch_alignment.data import (
    FONT, OCR, TEXT, TRAIN_PIN, candidate_rows, rendered_edits, save_view, scaled_box, text_candidates,
)
from scripts.rres_patch_alignment.exposure import KEEP_WHERE, RUN as PATCH, load_index
from scripts.rres_repair.common import ROOT, UPSTREAM, read, sha
from scripts.rres_repair.prepare import PROMPT_SUFFIX, save, write_new


RUN = ROOT / "Qwen_vl/outputs/rres_counterfactual_train/run_20261127"
SALT = "rres-counterfactual-train-20261127"
FIT_EDIT_TARGET = 192
FIT_EDIT_MINIMUM = 96
NATURAL_COUNTS = {"fit_natural": 256, "dev_natural": 64, "test_natural": 512}
TIMING = 32


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


class Exposures:
    """Use the previous audited inventory and the three subsequent rosters."""

    def __init__(self):
        self.parents, self.encoded, self.pixels, self.near = load_index(PATCH)
        self.witness = {}
        for root, expected in ((KEEP_WHERE, 1568), (PATCH, 192), (TRANSPLANT, 96)):
            path = root / "data/manifest.json"
            ids = set()
            previous = read(path)
            for item in previous["items"]:
                identity = item["source_image_id"]
                ids.add(identity)
                metadata = {
                    "image_sha256": item.get("source_image_sha256", item.get("image_sha256")),
                    "pixel_sha256": item.get("source_pixel_sha256", item.get("pixel_sha256")),
                    "qwen_rgb_pixel_sha256": item.get("qwen_rgb_pixel_sha256"),
                    "dhash64": item.get("source_dhash64", item.get("dhash64")),
                    "image_size": item["source_wh"],
                }
                self.add(identity, metadata, f"{path}#{item['id']}")
            if len(ids) != expected:
                raise ValueError(f"Incomplete historical parent roster: {path}")
            self.witness[str(path)] = {"sha256": sha(path), "parents": len(ids)}
        self.inherited = self.snapshot_counts()

    def snapshot_counts(self):
        return {"parents": len(self.parents), "encoded": len(self.encoded),
                "rgb": len(self.pixels), "dhash_aspect": len(self.near.records)}

    def reason(self, parent, metadata=None):
        if parent in self.parents:
            return "parent"
        if metadata:
            if metadata["image_sha256"] in self.encoded or {
                    metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]} & self.pixels:
                return "encoded_or_rgb"
            if self.near.match(metadata["dhash64"], metadata["image_size"]):
                return "dhash"
        return None

    def add(self, parent, metadata, label):
        self.parents.add(parent)
        self.encoded.add(metadata["image_sha256"])
        self.pixels.update(value for value in (metadata["pixel_sha256"], metadata["qwen_rgb_pixel_sha256"]) if value)
        self.near.add(metadata["dhash64"], metadata["image_size"], label)


def base_item(run, row, payload, info, role):
    data = run / "data"
    path = data / "source" / f"{info['image_sha256']}{info['suffix']}"
    write_new(path, payload)
    return {
        "id": f"TextVQA_TRAIN_{row['question_id']}", "dataset": "TextVQA_TRAIN",
        "parent": f"TextVQA:image:{row['image_id']}", "source_image_id": row["image_id"],
        "source_image_path": str(path), "source_image_sha256": info["image_sha256"],
        "source_pixel_sha256": info["pixel_sha256"], "source_dhash64": info["dhash64"],
        "original_wh": info["image_size"], "source_parquet": row["source_parquet"], "source_row": row["source_row"],
        "question": row["question"], "prompt": row["question"] + PROMPT_SUFFIX, "role": role,
    }


def valid_frame(row, info):
    return (info["image_size"] == [row["image_width"], row["image_height"]]
            and info["image_mode"] == "RGB" and min(info["image_size"]) >= 56)


def fit_edits(run, shards, exposures, resize):
    all_rows = text_candidates(shards)
    ocr = json.loads(OCR.read_bytes())
    supported = candidate_rows(all_rows, ocr)
    del all_rows, ocr
    candidates = [case for case in supported["edited_field"] if case["row"]["image_id"] not in exposures.parents]
    del supported
    candidates.sort(key=lambda case: rank("edit", f"{case['row']['image_id']}/{case['row']['question_id']}"))
    inventory = {"questions": len(candidates), "parents": len({case["row"]["image_id"] for case in candidates})}
    print(f"Eligible edit source roster before raster checks: {inventory}", flush=True)
    edited, targets, rejected = [], {}, Counter()
    font = ImageFont.truetype(str(FONT), 64)
    for begin in range(0, len(candidates), 256):
        block = candidates[begin:begin+256]
        data = {locator: image["image"]["bytes"] for locator, image in
                source_values([case["row"] for case in block], ["image"])}
        for case in block:
            row = case["row"]
            parent = row["image_id"]
            if exposures.reason(parent):
                rejected["parent"] += 1
                continue
            payload = data[row["source_parquet"], row["source_row"]]
            info = visual_identity(payload)
            if reason := exposures.reason(parent, info):
                rejected[reason] += 1
                continue
            if not valid_frame(row, info):
                rejected["invalid_source_frame"] += 1
                continue
            geom = native_geometry(resize, info["image_size"])["rres20"]
            wh = [geom["grid"][2]*14, geom["grid"][1]*14]
            field = scaled_box(case["source_box"], info["image_size"], wh)
            if field[0] < 4 or field[1] < 4 or field[2] > wh[0]-4 or field[3] > wh[1]-4:
                rejected["renderer_context_bounds"] += 1
                continue
            with Image.open(BytesIO(payload)) as source:
                thumb = np.asarray(source.resize(wh), dtype=np.uint8)
            result = next(rendered_edits(thumb, field, case, font), None)
            if result is None:
                rejected["renderer"] += 1
                continue
            frames, answers, edit, ink, _ = result
            y0, y1, x0, x1 = field[1], field[3], field[0], field[2]
            for frame in frames.values():
                change = np.any(frame != thumb, axis=2)
                if int(change.sum()) != int(change[y0:y1, x0:x1].sum()):
                    raise ValueError("The renderer changed pixels outside the source text box")
            answer_a, answer_b = answers["a"], answers["b"]
            diff = [(a, b) for a, b in zip(answer_a, answer_b, strict=True) if a != b]
            if len(diff) != 1 or not all(symbol.isascii() and symbol.isdigit() for symbol in diff[0]):
                raise ValueError("Edited answers must differ by exactly one Arabic digit")
            common = base_item(run, row, payload, info, "fit_edit")
            for variant, frame in frames.items():
                view = save_view(run / "data", frame)
                if view["grid"] != geom["grid"]:
                    raise ValueError("Fit edit lost its exact native visual grid")
                uid = f"{common['id']}__{variant}"
                edited.append(common | {
                    "id": uid, "variant": variant, "native_kind": "literal", "source_wh": wh,
                    "image_path": view["image_path"], "image_sha256": view["image_sha256"], "view": view,
                    "stock_native_rgb_sha256": sha256(thumb.tobytes()).hexdigest(), "native_geometry": geom,
                    "edit": edit | {"source_box_xyxy": case["source_box"], "ink_box_xyxy": ink,
                                    "annotation_id": case["annotation_id"]},
                })
                targets[uid] = {"training_answer": answers[variant], "answers": [answers[variant]],
                                "exact_answer": answers[variant], "source_consensus_votes": case["votes"]}
            exposures.add(parent, info, common["parent"])
            if len(edited) // 2 == FIT_EDIT_TARGET:
                break
        print(f"Edit raster checks {min(begin+256,len(candidates))}/{len(candidates)}: "
              f"{len(edited)//2} accepted; {dict(rejected)}", flush=True)
        if len(edited) // 2 == FIT_EDIT_TARGET:
            break
    if len(edited) // 2 < FIT_EDIT_MINIMUM:
        raise ValueError(f"Only {len(edited)//2} eligible edit parents after exhausting the roster")
    return edited, targets, inventory, dict(rejected)


def natural_panels(run, shards, exposures, resize):
    all_rows = val_and_train_rows(shards, "train")
    if len(all_rows) != 34602:
        raise ValueError("Missing official TRAIN question IDs")
    by_parent = defaultdict(list)
    for key, row in all_rows.items():
        by_parent[row["image_id"]].append(key)
    parents = sorted(by_parent.keys() - exposures.parents, key=lambda identity: rank("natural_parent", identity))
    rows = [all_rows[min(by_parent[parent], key=lambda q: rank("natural_question", f"{parent}/{q}"))] for parent in parents]
    roles = [role for role, count in NATURAL_COUNTS.items() for _ in range(count)]
    chosen = []
    items, rejected = [], Counter()
    for begin in range(0, len(rows), len(roles)+128):
        chunk = rows[begin:begin+len(roles)+128]
        images = {locator: img["image"]["bytes"] for locator, img in source_values(chunk, ["image"])}
        for row in chunk:
            source_id = row["image_id"]
            payload = images.pop((row["source_parquet"], row["source_row"]))
            info = visual_identity(payload)
            if reason := exposures.reason(source_id, info):
                rejected[reason] += 1
                continue
            if not valid_frame(row, info):
                rejected["invalid_source_frame"] += 1
                continue
            role = roles[len(items)]
            base = base_item(run, row, payload, info, role)
            items.append(base | {"variant": "base", "native_kind": "stock", "source_wh": info["image_size"],
                                 "image_path": base["source_image_path"], "image_sha256": info["image_sha256"],
                                 "geometry": native_geometry(resize, info["image_size"])})
            chosen.append(row)
            exposures.add(source_id, info, base["parent"])
            if len(items) == len(roles):
                break
        if len(items) == len(roles):
            break
    if len(items) != len(roles):
        raise ValueError(f"Too few independent original TextVQA parents: {len(items)}")
    selected = {(r["source_parquet"], r["source_row"]): item for r, item in zip(chosen, items, strict=True)}
    targets = defaultdict(dict)
    for locator, raw in source_values(chosen, ["answers"]):
        item = selected[locator]
        answers = raw["answers"]
        if len(answers) != 10 or any(not isinstance(value, str) for value in answers):
            raise ValueError(f"Missing ten official human annotations for {item['id']}")
        label = {"answers": answers}
        if item["role"] == "fit_natural":
            votes = Counter(" ".join(value.casefold().split()) for value in answers if value.strip())
            if not votes:
                raise ValueError(f"Empty natural training target {item['id']}")
            label["training_answer"] = min(votes, key=lambda value: (-votes[value], value))
        targets[item["role"]][item["id"]] = label
    if {role: len(rows) for role, rows in targets.items()} != NATURAL_COUNTS:
        raise ValueError("Natural annotation partition mismatch")
    return items, targets, dict(rejected), {"raw_parents": len(by_parent), "eligible_after_id_cuts": len(parents)}


def build(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    cv2.setNumThreads(1)
    shards = sorted(TEXT.glob("train-*.parquet"))
    pins = {row["path"]: row["sha256"] for row in read(TRAIN_PIN)["source_shards"]}
    if len(shards) != 20 or set(map(str, shards)) != pins.keys() or any(sha(path) != pins[str(path)] for path in shards):
        raise ValueError("Missing or changed pinned official TextVQA TRAIN shards")
    exposures = Exposures()
    fit, fit_targets, fit_inventory, fit_rejected = fit_edits(run, shards, exposures, smart_resize)
    natural, targets, natural_rejected, natural_inventory = natural_panels(run, shards, exposures, smart_resize)
    rows = fit + natural
    counts = dict(Counter(row["role"] for row in rows))
    families = len(fit)//2
    if counts != {"fit_edit": 2*families} | NATURAL_COUNTS:
        raise ValueError("Final role counts differ from the frozen goals")
    parents = defaultdict(set)
    for row in rows:
        parents[row["role"]].add(row["parent"])
    if len(set().union(*parents.values())) != families + sum(NATURAL_COUNTS.values()):
        raise ValueError("Parent roles share a source image")
    gate_parent = min(parents["fit_edit"], key=lambda parent: rank("gate_edit", parent))
    test = [row for row in natural if row["role"] == "test_natural"]
    stock_gates = sorted(test, key=lambda row: rank("gate_stock", row["parent"]))[:2]
    gates = [row["id"] for row in fit if row["parent"] == gate_parent] + [row["id"] for row in stock_gates]
    timing = sorted((row for row in test if row["id"] not in gates), key=lambda row: rank("timing", row["parent"]))[:TIMING]
    targets_by_split = {"fit": fit_targets | targets["fit_natural"], "dev": targets["dev_natural"],
                        "test": targets["test_natural"]}
    data = run / "data"
    for split, labels in targets_by_split.items():
        save(data / f"{split}_targets_private.json", {"targets": labels})
    source_dependencies = [PATCH / "data/exposure.json", OCR, FONT, TRAIN_PIN]
    save(data / "preparation_audit.json", {
        "selection_salt": SALT, "counts": counts, "edit_families": families,
        "fit_edit_target_and_minimum": [FIT_EDIT_TARGET, FIT_EDIT_MINIMUM], "fit_source_inventory": fit_inventory,
        "natural_source_inventory": natural_inventory, "fit_rejected": fit_rejected,
        "natural_rejected": natural_rejected, "history_registry_before_selection": exposures.inherited,
        "history_registry_after_selection": exposures.snapshot_counts(), "historical_rosters": exposures.witness,
        "source_files_sha256": {str(path): sha(path) for path in source_dependencies},
        "official_train_shards_sha256": pins,
        "notes": [
            "The source photos are official TRAIN images. An established exact parent/RGB/bytes and dHash registry includes official VAL, reserved confirmation, older project/fit manifests and explicit later keep-where, phase alignment and transplant parent identities.",
            "Fit edits use two deterministic versions differing in one digit and a shared rerendering of the target word; the rest of each image is the exact stock-native low thumbnail. Shape/sampling use the original stock resize. Renders are deliberately synthetic on an original photo, and only fit uses labels to find a field.",
            "The unchanged fit anchors, development and test rosters are assigned from independent salted parent/question ranks before the votes are read. The native and frozen question +18% controls read identical original bytes. Role labels are separate files and pretraining exposure remains unknown.",
            "Timing consists of 32 test parent images selected by a separate salt. Development is only for declared validation, not fit.",
        ],
    })
    save(data / "manifest.json", {"items": rows, "counts": counts, "edit_families": families,
                                  "gates": gates, "timing": [row["id"] for row in timing]})
    print(f"Prepared {counts}, {families} edit parent families and {len(timing)} timing parents", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    build(parser.parse_args().run_dir.resolve())
