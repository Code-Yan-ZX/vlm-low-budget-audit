"""Independent provenance, matched-training, and natural QA/timing audit."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import json
from hashlib import sha256
from itertools import combinations, product
import math
from pathlib import Path
import random
import sqlite3
import struct

import numpy as np
from PIL import Image

from scripts.rres_patch_alignment.audit import (
    IS_SHA, bounds, canvas, check, digest, encloses, equivalent, load_view,
    read, rgb_digest, verify_frozen_inputs,
)


TRAIN_ARMS = ("ordinary_ce", "counterfactual_margin")
ARMS = ("rres20", *TRAIN_ARMS, "question_uniform118")
ROLES = ("fit_edit", "fit_natural", "dev_natural", "test_natural")
ROLES_FOR_LABELS = ("fit", "dev", "test")
BASELINE = "question_uniform118"
COUNTER = "counterfactual_margin"
EVAL_ROLE = "test_natural"
FIXED_CAP = 16
NATURAL_CAP = 2048
ASPECT_TOLERANCE = math.log(1.03)
SALT = "rres-counterfactual-train-20261127"
INTERFACE = ("rgb_sha256", "input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime")
IDENTITY = (*INTERFACE, "output_token_ids", "text", "first_logits_sha256", "embeddings_sha256")


def rank(group, key):
    return sha256(f"{SALT}/{group}/{key}".encode()).digest()


def resize_box(width, height, minimum, maximum):
    """Recompute the pinned Qwen area rounding from original dimensions."""
    wh = (width, height)
    rounded = [max(1, round(n / 28)) for n in wh]
    area = math.prod(rounded) * 784
    if area > maximum:
        factor = math.sqrt(width * height / maximum)
        rounded = [math.floor(n / factor / 28) for n in wh]
    elif area < minimum:
        factor = math.sqrt(minimum / (width * height))
        rounded = [math.ceil(n * factor / 28) for n in wh]
    return tuple(rounded)


def expected_geometry(original_wh):
    x, y = resize_box(*original_wh, 1280*784, 16384*784)
    base = math.ceil(x*y*.2)
    out = {}
    for name, pixels in (("rres20", 784*base), ("uniform118", 784*math.ceil(base*1.18))):
        nx, ny = resize_box(*original_wh, pixels, pixels)
        out[name] = {"pixels": pixels, "grid": [1, 2*ny, 2*nx], "tokens": nx*ny}
    return out


def original_image(item):
    path = Path(item["source_image_path"])
    check(path.is_absolute() and digest(path) == item["source_image_sha256"], f"Raw source bytes changed: {path}")
    with Image.open(path) as image:
        check(image.mode == "RGB", f"Unsupported frozen source image mode: {path}")
        plain = image.convert("RGB")
    check(list(plain.size) == item["original_wh"], f"Original dimensions changed: {path}")
    prefix = struct.pack(">II", *plain.size)
    pixels = sha256(prefix + plain.tobytes()).hexdigest()
    check(item["source_pixel_sha256"] == pixels, f"Source RGB changed: {path}")
    luma = np.asarray(plain.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    dhash = int.from_bytes(np.packbits((luma[:, :-1] > luma[:, 1:]).flatten()).tobytes(), "big")
    check(f"{dhash:016x}" == item["source_dhash64"], f"Source dHash changed: {path}")
    return plain, pixels, (dhash, math.log(plain.width / plain.height))


def near(a, b):
    return abs(a[1] - b[1]) <= ASPECT_TOLERANCE and (a[0] ^ b[0]).bit_count() <= 3


def history_registry(run):
    outputs = run.parents[1]
    source = outputs / "rres_patch_alignment/run_20261127/data"
    exposed = read(source / "exposure.json")
    parents, byte_hashes, pixels = (set(exposed[key]) for key in ("parents", "encoded", "pixels"))
    perceptual = [(int(row["value"], 16), row["aspect_log"]) for row in exposed["near"]]
    counts = {}
    for folder in (outputs / "rres_keep_where/run_20261127/data", source,
                   outputs / "rres_edit_transplant/run_20261127/data"):
        rows = read(folder / "manifest.json")["items"]
        unique = {item["source_image_id"]: item for item in rows}
        counts[folder.parents[1].name] = len(unique)
        for uid, item in unique.items():
            parents.add(uid)
            byte_hashes.add(item.get("source_image_sha256", item.get("image_sha256")))
            pixels.update(x for x in (item.get("source_pixel_sha256", item.get("pixel_sha256")),
                                      item.get("qwen_rgb_pixel_sha256")) if x is not None)
            width, height = item["source_wh"]
            perceptual.append((int(item.get("source_dhash64", item.get("dhash64")), 16), math.log(width / height)))
    perceptual.sort(key=lambda key: key[1])
    return parents, byte_hashes, pixels, perceptual, counts


def source_annotation_check(items, targets, pins, verify_source_bytes):
    """Read only metadata columns from the registered official TRAIN rows."""
    import pyarrow.parquet as parquet

    by_shard = defaultdict(lambda: defaultdict(list))
    for uid, item in items.items():
        by_shard[item["source_parquet"]][item["source_row"]].append(uid)
    check(by_shard.keys() <= pins.keys(), "Official source row uses an unregistered shard")
    candidate_questions = defaultdict(list)
    for source in pins:
        positions = by_shard[source]
        if verify_source_bytes:
            check(digest(Path(source)) == pins[source], f"Pinned official source shard changed: {source}")
        reader = parquet.ParquetFile(source)
        rows = reader.read(columns=["image_id", "question_id", "question", "answers", "image_width", "image_height", "set_name"])
        for image_id, question_id in zip(rows["image_id"].to_pylist(), rows["question_id"].to_pylist(), strict=True):
            candidate_questions[image_id].append(question_id)
        selected = rows.take(list(positions)).to_pylist()
        for row, position in zip(selected, positions, strict=True):
            for uid in positions[position]:
                item, target = items[uid], targets[uid]
                check(row["set_name"] == "train" and row["image_id"] == item["source_image_id"]
                      and uid.split("__", 1)[0] == f"TextVQA_TRAIN_{row['question_id']}"
                      and row["question"] == item["question"] and [row["image_width"], row["image_height"]] == item["original_wh"]
                      and len(row["answers"]) == 10,
                      f"Official annotation identity differs for {uid}")
                if item["role"] != "fit_edit":
                    check(row["answers"] == target["answers"], f"A natural label differs from the ten original votes: {uid}")
                    if item["role"] == "fit_natural":
                        votes = Counter(" ".join(answer.casefold().split()) for answer in row["answers"] if answer.strip())
                        check(target["training_answer"] == min(votes, key=lambda value: (-votes[value], value)),
                              f"Fit anchor does not match the frozen consensus rule: {uid}")
                elif item["variant"] == "a":
                    original = target["training_answer"]
                    support = sum(" ".join(vote.casefold().split()) == original for vote in row["answers"])
                    check(support == target["source_consensus_votes"] >= 8,
                          f"Edited A label is not the original high-consensus annotation: {uid}")
        if verify_source_bytes:
            start = 0
            for group in range(reader.num_row_groups):
                stop = start + reader.metadata.row_group(group).num_rows
                present = sorted(position for position in positions if start <= position < stop)
                if present:
                    photos = reader.read_row_group(group, columns=["image"])["image"]
                    for position in present:
                        expected = sha256(photos[position-start].as_py()["bytes"]).hexdigest()
                        check(all(items[uid]["source_image_sha256"] == expected for uid in positions[position]),
                              f"Copied source photo differs from the official TRAIN row: {source}/{position}")
                start = stop
    for uid, item in items.items():
        if item["role"] == "fit_edit":
            continue
        parent = item["source_image_id"]
        winner = min(candidate_questions[parent], key=lambda qid: rank("natural_question", f"{parent}/{qid}"))
        check(uid == f"TextVQA_TRAIN_{winner}", f"Natural question does not match the frozen outcome-blind seed: {uid}")
    return len(by_shard)


def edited_pixels(pair, labels, original):
    a, b = pair
    targets = [labels[item["id"]] for item in pair]
    x, y = [target["training_answer"] for target in targets]
    check(all(target["answers"] == [target["exact_answer"]] == [target["training_answer"]] for target in targets)
          and targets[0]["source_consensus_votes"] == targets[1]["source_consensus_votes"],
          f"Edited fit labels do not match the frozen generated answers: {a['parent']}")
    diffs = [k for k, (old, new) in enumerate(zip(x, y, strict=True)) if old != new]
    check(len(diffs) == 1 and all(answer[diffs[0]] in "0123456789" for answer in (x, y)),
          f"Edited sibling labels do not change one digit {a['parent']}")
    index = diffs[0]
    edit = a["edit"]
    check(edit == b["edit"] and edit["edited_character_index"] == index,
          f"Declared digit or pixel mask differs across siblings: {a['parent']}")
    pixels = []
    for item in pair:
        view = item["view"]
        image = load_view(view)
        low_grid, count = canvas(view)
        native = expected_geometry(item["original_wh"])["rres20"]
        check(item["native_geometry"] == native and low_grid == [native["grid"]] and count == native["tokens"] and view["wh"] == item["source_wh"]
              and item["image_path"] == view["image_path"] and item["image_sha256"] == view["image_sha256"],
              f"Edited request cannot reproduce native geometry: {item['id']}")
        pixels.append(image)
    difference = np.any(pixels[0] != pixels[1], axis=2)
    extent = bounds(difference)
    field = edit["field_box_native_xyxy"]
    low_clip = (0, 0, pixels[0].shape[1], pixels[0].shape[0])
    x0, y0, x1, y1 = field
    digit_bounds = [round(x0 + k*(x1-x0)/len(x)) for k in (index, index+1)]
    check(encloses(low_clip, field) and encloses((digit_bounds[0], y0, digit_bounds[1], y1), extent)
          and extent == edit["changed_rgb_box_native_xyxy"] and difference.sum() == edit["changed_rgb_pixels"] >= 12,
          f"Real JPEG-derived A/B pixels differ outside the declared digit mask: {a['parent']}")
    stock = np.asarray(original.resize(a["view"]["wh"], Image.Resampling.BICUBIC))
    outer = np.ones(stock.shape[:2], dtype=bool)
    outer[y0:y1, x0:x1] = False
    check(rgb_digest(stock) == a["stock_native_rgb_sha256"] == b["stock_native_rgb_sha256"]
          and all(np.array_equal(image[outer], stock[outer]) for image in pixels),
          f"Untouched surroundings do not match actual native thumbnail for {a['parent']}")
    return int(difference.sum())


def build_data_audit(run, manifest, items, labels, verify_source_bytes=False):
    prep = read(run / "data/preparation_audit.json")
    check(prep["selection_salt"] == SALT, "Manifest selection salt changed")
    expected_counts = {"fit_edit": 2*manifest["edit_families"], "fit_natural": 256, "dev_natural": 64, "test_natural": 512}
    counts = dict(Counter(item["role"] for item in items.values()))
    check(96 <= manifest["edit_families"] <= 192 and set(counts) == set(ROLES)
          and counts == expected_counts == prep["counts"] == manifest["counts"], "Frozen dataset counts changed")
    declared = {"fit": {uid for uid, item in items.items() if item["role"].startswith("fit_")},
                "dev": {uid for uid, item in items.items() if item["role"] == "dev_natural"},
                "test": {uid for uid, item in items.items() if item["role"] == EVAL_ROLE}}
    check(all(declared[role] == set(labels[role]) for role in ROLES_FOR_LABELS), "The private label files mix data roles")
    targets = {uid: target for private in labels.values() for uid, target in private.items()}
    check(not any("training_answer" in target for role in ("dev", "test") for target in labels[role].values()),
          "Training labels leaked into development/evaluation artifacts")

    for path, expected in prep["source_files_sha256"].items():
        check(digest(Path(path)) == expected, f"Input provenance digest changed: {path}")
    pin_files = [Path(path) for path in prep["source_files_sha256"]
                 if Path(path).name == "preparation_audit.json"]
    check(len(pin_files) == 1 and prep["official_train_shards_sha256"]
          == {row["path"]: row["sha256"] for row in read(pin_files[0])["source_shards"]}
          and len(prep["official_train_shards_sha256"]) == 20,
          "Official TRAIN shards do not match the project's previously pinned inventory")
    parents, byte_history, pixel_history, perceptual, counts_by_run = history_registry(run)
    for path, witness in prep["historical_rosters"].items():
        reference = Path(path)
        check(counts_by_run[reference.parents[2].name] == witness["parents"] and digest(reference) == witness["sha256"],
              f"Historical manifest witness differs: {reference}")
    panel = defaultdict(list)
    for item in items.values():
        check(item["dataset"] == "TextVQA_TRAIN" and item["parent"] == f"TextVQA:image:{item['source_image_id']}"
              and item["prompt"] == item["question"] + "\nAnswer the question using a single word or phrase.",
              f"Unexpected authored prompt or source image identity: {item['id']}")
        panel[item["parent"]].append(item)
    check(len(panel) == len(items) - manifest["edit_families"], "Source parents reused beyond within-edit siblings")
    found_parents, found_bytes, found_pixels, near_keys = set(), set(), set(), []
    aspects = [key[1] for key in perceptual]
    changed = []
    edit_groups = {}
    for parent, members in panel.items():
        representative = members[0]
        source_id = representative["source_image_id"]
        source_sha = representative["source_image_sha256"]
        original, actual_pixels, key = original_image(representative)
        check(source_id not in parents and source_id not in found_parents
              and source_sha not in byte_history and source_sha not in found_bytes
              and actual_pixels not in pixel_history and actual_pixels not in found_pixels,
              f"Cross-role or historical identity overlap: {parent}")
        lo, hi = bisect_left(aspects, key[1]-ASPECT_TOLERANCE), bisect_right(aspects, key[1]+ASPECT_TOLERANCE)
        check(not any(near(key, older) for older in perceptual[lo:hi]), f"Historically exposed perceptual source: {parent}")
        found_parents.add(source_id)
        found_bytes.add(source_sha)
        found_pixels.add(actual_pixels)
        near_keys.append(key)
        if representative["role"] == "fit_edit":
            check(len(members) == 2 and {item["variant"] for item in members} == {"a", "b"}
                  and all(item["role"] == "fit_edit" and item["native_kind"] == "literal" for item in members)
                  and all(members[0][key] == members[1][key] for key in (
                      "source_image_id", "source_image_path", "source_image_sha256", "source_pixel_sha256",
                      "source_dhash64", "source_row", "source_parquet", "original_wh", "question", "prompt")),
                  f"Invalid A/B-only shared parent: {parent}")
            pair = sorted(members, key=lambda item: item["variant"])
            edit_groups[parent] = [item["id"] for item in pair]
            changed.append(edited_pixels(pair, targets, original))
        else:
            item, = members
            check(item["variant"] == "base" and item["native_kind"] == "stock"
                  and item["image_path"] == item["source_image_path"] and item["image_sha256"] == source_sha
                  and item["source_wh"] == item["original_wh"]
                  and item["geometry"] == expected_geometry(item["original_wh"]),
                  f"Natural item changed native RGB/strong baseline geometry: {item['id']}")
    check(not any(near(a, b) for a, b in combinations(near_keys, 2)), "Registered role parents have a near duplicate")
    naturals = [item for item in items.values() if item["role"] != "fit_edit"]
    check(naturals == sorted(naturals, key=lambda item: rank("natural_parent", item["source_image_id"])),
          "Natural parent roster lost outcome-independent hash order")
    check([item["role"] for item in naturals] == ["fit_natural"]*256 + ["dev_natural"]*64 + ["test_natural"]*512,
          "Natural roles changed their contiguous assignment in the frozen hash order")
    gate_parent = min(edit_groups, key=lambda parent: rank("gate_edit", parent))
    test = [item for item in naturals if item["role"] == EVAL_ROLE]
    stock_gates = sorted(test, key=lambda item: rank("gate_stock", item["parent"]))[:2]
    gates = [*edit_groups[gate_parent], *(item["id"] for item in stock_gates)]
    timing = sorted((item for item in test if item["id"] not in gates), key=lambda item: rank("timing", item["parent"]))[:32]
    check(manifest["gates"] == gates and manifest["timing"] == [item["id"] for item in timing],
          "Gates or independent timing parents differ from the frozen hash rules")
    verified_shards = source_annotation_check(items, targets, prep["official_train_shards_sha256"], verify_source_bytes)
    return {"roles": counts, "distinct_source_parents": len(found_parents), "edited_families": len(edit_groups),
            "verified_official_source_shards": verified_shards, "checked_historical_rosters": counts_by_run,
            "official_shard_and_photo_bytes_verified": verify_source_bytes,
            "cross_role_or_project_exact_overlap": 0, "cross_role_or_project_dhash_overlap": 0,
            "timing_parents": len(timing), "edited_changed_rgb_pixels": {"minimum": min(changed), "maximum": max(changed),
                                                                         "median": float(np.median(changed))}}


@lru_cache(maxsize=2048)
def stock_view(path, width, height):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    return sha256(image.tobytes()).hexdigest()


def request_view(item, action):
    if item["native_kind"] == "literal":
        view = item["view"]
        return [view["grid"]], view["visual_tokens"], view["wh"], view["rgb_sha256"], math.prod(view["wh"])
    geometry = item["geometry"][action]
    grid = geometry["grid"]
    wh = [grid[2]*14, grid[1]*14]
    return [grid], geometry["tokens"], wh, stock_view(item["image_path"], *wh), geometry["pixels"]


def compare_tokens(fit, groups, model_dir):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    eos = tokenizer.token_to_id("<|im_end|>")
    check(isinstance(eos, int), "Frozen Qwen end-of-turn token missing")
    tokens = {uid: tokenizer.encode(target["training_answer"], add_special_tokens=False).ids + [eos]
              for uid, target in fit.items()}
    contrasts = {}
    for group in groups.values():
        if len(group) == 2:
            a, b = group
            index = next(i for i, (left, right) in enumerate(zip(tokens[a], tokens[b])) if left != right)
            for uid, sibling in ((a, b), (b, a)):
                contrasts[uid] = {"index": index, "gold": tokens[uid][index], "foil": tokens[sibling][index],
                                  "shared_answer_prefix_ids": tokens[uid][:index]}
    return tokens, contrasts


def tensor_digest(weight, torch):
    return sha256(weight.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def projection_digest(weights, torch):
    pieces = [name + tensor_digest(weight, torch) for name, weight in sorted(weights.items())]
    return sha256("".join(pieces).encode()).hexdigest()


def frozen_model_dir(freeze):
    sources = [Path(row["path"]).parent for row in freeze["files"]
               if Path(row["path"]).name == "tokenizer.json" and "model_metadata" in row.get("roles", [])]
    check(len(sources) == 1, "Expected a unique frozen Qwen model/tokenizer root")
    return sources[0]


def audit_weights(folder, receipt, steps, schedule_hash, arm, cfg, base, torch):
    checkpoint = folder / "projection_bf16.pt"
    check(checkpoint == Path(receipt["checkpoint"]) and digest(checkpoint) == receipt["checkpoint_sha256"],
          f"Declared checkpoint bytes differ: {arm}")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    check(weights.keys() == base.keys() and all(weight.dtype == torch.bfloat16 and weight.shape == base[name].shape
                                            and bool(torch.isfinite(weight).all()) for name, weight in weights.items()),
          f"Checkpoint altered the set, shapes or datatype of the native merger tensors: {arm}")
    metadata = receipt["trained_module"]
    check(metadata["module"] == "model.visual.merger" and metadata["train_dtype"] == "float32"
          and metadata["train_autocast"] == metadata["deployment_dtype"] == "bfloat16"
          and metadata["parameters"] == sum(weight.numel() for weight in weights.values())
          and set(metadata["tensors"]) == {f"model.visual.merger.{name}" for name in weights},
          f"Wrong trained parameter contract: {arm}")
    final = projection_digest(weights, torch)
    check(final == receipt["final_projection_sha256"] != receipt["initial_projection_sha256"],
          f"Checkpoint projection digest was not updated as declared: {arm}")
    progress = torch.load(folder / "progress.pt", map_location="cpu", weights_only=True)
    check(progress["arm"] == arm and progress["step"] == steps and progress["schedule_sha256"] == schedule_hash
          and progress["projection"].keys() == weights.keys()
          and all(torch.equal(value.to(torch.bfloat16), weights[name]) for name, value in progress["projection"].items()),
          f"Final FP32 training state and deployed BF16 weights do not match: {arm}")
    group, = progress["optimizer"]["param_groups"]
    state = progress["optimizer"]["state"]
    check(len(group["params"]) == len(weights) == len(state) and set(group["params"]) == set(state)
          and group["lr"] == cfg["learning_rate"] and group["weight_decay"] == 0
          and all(float(update["step"]) == steps and {"exp_avg", "exp_avg_sq"} <= update.keys() for update in state.values()),
          f"AdamW state did not reach the same final optimizer step for every tensor: {arm}")
    return {"checkpoint_sha256": receipt["checkpoint_sha256"], "deployed_merge_parameters": metadata["parameters"],
            "checkpoint_projection_sha256": final, "optimizer_updates": steps}


def audit_training(run, items, fit, stage, freeze):
    from safetensors import safe_open
    import torch

    torch.set_num_threads(1)
    home = run / "training"
    cfg = stage["train"]
    groups = defaultdict(list)
    for uid in fit:
        groups[items[uid]["parent"]].append(uid)
    groups = {parent: sorted(members, key=lambda uid: items[uid]["variant"]) for parent, members in groups.items()}
    rng = random.Random(cfg["seed"])
    plan = []
    for epoch in range(1, cfg["epochs"] + 1):
        parents = sorted(groups)
        rng.shuffle(parents)
        for parent in parents:
            plan.append({"step": len(plan)+1, "epoch": epoch, "parent": parent, "example_ids": groups[parent]})
    schedule = home / "schedule.json"
    check(read(schedule) == {"epochs": cfg["epochs"], "seed": cfg["seed"], "steps": plan},
          "Training schedules do not reproduce the frozen parent grouping and shuffle")
    schedule_hash = digest(schedule)
    summary = read(home / "summary.json")
    check(summary["schedule_sha256"] == schedule_hash and set(summary["arms"]) == set(TRAIN_ARMS),
          "Both trained arms must declare one shared schedule")
    model_dir = frozen_model_dir(freeze)
    tokens, contrasts = compare_tokens(fit, groups, model_dir)
    model_index = read(model_dir / "model.safetensors.index.json")["weight_map"]
    merger = {name.removeprefix("visual.merger."): value for name, value in model_index.items() if name.startswith("visual.merger.")}
    stock_weights = {}
    for shard in set(merger.values()):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as file:
            stock_weights.update({name: file.get_tensor(f"visual.merger.{name}").to(torch.bfloat16)
                                  for name, selected in merger.items() if selected == shard})
    check(bool(stock_weights), "Could not load the frozen native merger tensors")
    stock_sha = projection_digest(stock_weights, torch)
    expected_exposures = dict(Counter(items[uid]["role"] for step in plan for uid in step["example_ids"]))
    ledgers, outcomes = {}, {}
    for arm in TRAIN_ARMS:
        folder = home / arm
        receipt = summary["arms"][arm]
        check(receipt == read(folder / "summary.json") and receipt["arm"] == arm
              and receipt["initial_projection_sha256"] == stock_sha and receipt["schedule_sha256"] == schedule_hash
              and receipt["seed"] == cfg["seed"] and receipt["checkpoint_selection"] == "fixed_final_step"
              and receipt["optimizer_updates"] == len(plan) and receipt["exposures"] == expected_exposures
              and receipt["optimizer"] == {"name": "AdamW", "learning_rate": cfg["learning_rate"],
                                           "weight_decay": 0.0, "clip_grad_norm": 1.0}
              and math.isfinite(receipt["initial_dev_ce"]) and math.isfinite(receipt["final_dev_ce"]),
              f"Training initialization, role exposure, optimizer, or checkpoint selection differs: {arm}")
        weight = cfg["margin_weight"] if arm == COUNTER else 0.0
        margin = cfg["margin"]
        check((receipt["margin"], receipt["margin_weight"]) == (margin, weight),
              f"Unexpected training-loss coefficient: {arm}")
        outcomes[arm] = audit_weights(folder, receipt, len(plan), schedule_hash, arm, cfg, stock_weights, torch)
        outcomes[arm]["updates_jsonl_sha256"] = digest(folder / "updates.jsonl")
        with (folder / "updates.jsonl").open() as handle:
            rows = list(map(json.loads, handle))
        check(len(rows) == len(plan), f"An actual update was missing, duplicated, or replayed: {arm}")
        effects = Counter()
        views = {}
        for trial, expected in zip(rows, plan, strict=True):
            check(all(trial[key] == value for key, value in expected.items())
                  and math.isfinite(trial["gradient_norm"]) and trial["gradient_norm"] > 0
                  and 0 <= trial["resume_from_step"] < trial["step"]
                  and [example["id"] for example in trial["examples"]] == expected["example_ids"],
                  f"Actual group or gradient differs from frozen schedule: {arm}/{trial['step']}")
            effects["resumed_updates"] += trial["resume_from_step"] > 0
            for example in trial["examples"]:
                uid = example["id"]
                item, contrast = items[uid], contrasts.get(uid)
                check(example["role"] == item["role"] and example["label_ids"] == tokens[uid]
                      and example["contrast"] == contrast and math.isfinite(example["ce"]),
                      f"Teacher-forced label, first-divergence alternative, or common prefix differs: {arm}/{uid}")
                if contrast is None:
                    check(example["gap"] is None and example["hinge"] is None and example["extra_weight"] == 0,
                          f"An unchanged training image received an edited-digit loss: {uid}")
                    total = example["ce"]
                else:
                    gap = example["gap"]
                    check(math.isfinite(gap) and math.isclose(example["hinge"], max(0.0, margin-gap), abs_tol=1e-6)
                          and example["extra_weight"] == weight, f"Sibling first-divergence hinge arithmetic differs: {arm}/{uid}")
                    total = example["ce"] + weight * example["hinge"]
                    effects["positive_hinge_examples"] += example["hinge"] > 0
                    effects["nonzero_extra_examples"] += weight * example["hinge"] > 0
                check(math.isclose(total, example["loss"], rel_tol=2e-6, abs_tol=1e-6),
                      f"Logged objective does not match arm's effective loss: {arm}/{uid}")
                grid, _, wh, pixels, _ = request_view(item, "rres20")
                view = example["view"]
                check(view["grid"] == grid and view["view"] == "native" and view["low_size"] == view["delivered_size"] == wh
                      and view["low_rgb_sha256"] == view["delivered_rgb_sha256"] == pixels
                      and IS_SHA(view["input_ids_sha256"]), f"Training did not use original native pixels: {arm}/{uid}")
                check(views.setdefault(uid, view) == view, f"Native exposure changed across epochs: {arm}/{uid}")
        ledgers[arm] = views
        outcomes[arm].update(dict(effects), initial_dev_ce=receipt["initial_dev_ce"], final_dev_ce=receipt["final_dev_ce"])
    check(ledgers[TRAIN_ARMS[0]] == ledgers[TRAIN_ARMS[1]]
          and outcomes[TRAIN_ARMS[0]]["initial_dev_ce"] == outcomes[TRAIN_ARMS[1]]["initial_dev_ce"]
          and outcomes[TRAIN_ARMS[0]]["checkpoint_projection_sha256"] != outcomes[TRAIN_ARMS[1]]["checkpoint_projection_sha256"]
          and outcomes[COUNTER]["nonzero_extra_examples"] > 0,
          "Training arms differed in control inputs or failed to produce distinct trained states")
    return {"schedule_sha256": schedule_hash, "frozen_initial_projection_sha256": stock_sha, "fit_parents": len(groups),
            "exposures_per_arm": expected_exposures, "edited_directions_per_epoch": len(contrasts), "arms": outcomes}, contrasts


def deployment_action(item, arm):
    from scripts.rres_auto_roi.locator import question_hints

    higher = "uniform118"
    return higher if arm == higher or (arm == BASELINE and question_hints(item["question"])["text_readout"]) else "rres20"


def verify_route_source(run):
    from scripts.rres_auto_roi import locator

    frozen = run / "snapshot/Qwen_vl/scripts/rres_auto_roi/locator.py"
    source_hash = digest(Path(locator.__file__))
    check(source_hash == digest(frozen), "Baseline verifier and frozen worker loaded different question rules")
    return source_hash


def audit_request(key, item, row, training):
    kind, uid, arm, repeat, cap = key
    action = deployment_action(item, arm)
    grid, tokens, wh, rgb, pixels = request_view(item, action)
    expected_checkpoint = training["arms"].get(arm, {}).get("checkpoint_sha256")
    check((row["kind"], row["id"], row["arm"], row["repeat"], row["parent"], row["dataset"], row["role"])
          == (*key[:4], item["parent"], item["dataset"], item["role"])
          and row["prompt"] == item["prompt"] and row["image_path"] == item["image_path"]
          and row["action"] == action and row["checkpoint_sha256"] == expected_checkpoint,
          f"Raw request was not routed to the frozen action, image, or checkpoint: {key}")
    check(row["vision_calls"] == 1 and row["image_grid_thw"] == grid and row["actual_keep_tokens"] == tokens
          and row["initial_visual_tokens"] == tokens and row["pixel_values_shape"][0] == 4*tokens
          and row["image_wh"] == wh and row["source_image_size"] == item["source_wh"] and row["rgb_sha256"] == rgb
          and row["min_pixels"] == row["max_pixels"] == pixels and row["keep_ratio"] == 1
          and row["pruning"]["applied"] is False and row["pruning"]["removed_visual_tokens"] == 0
          and IS_SHA(row["input_ids_sha256"]),
          f"Visual raster, physical token budget, or one-encode measurement differs: {key}")
    check(row["status"] == "complete" and not row["deadline_exceeded_on_return"] and not row["budget_interrupted"]
          and row["runtime_integrity"] and all(row["runtime_integrity"].values())
          and row["force_length"] == (kind != "qa") and row["gate_mode"] == (kind == "gate")
          and 0 < row["generated_tokens"] == len(row["output_token_ids"]) <= cap
          and row["truncated"] == (kind == "qa" and row["cap_reached"] and not row["stopped_on_eos"]),
          f"Decode or verified native runtime mismatch: {key}")
    check(math.isfinite(row["elapsed_ms"]) and 0 < row["first_token_seconds"] <= row["elapsed_seconds"]
          and math.isclose(1000*row["elapsed_seconds"], row["elapsed_ms"], abs_tol=1e-8)
          and 0 <= row["selection_ms"] <= row["elapsed_ms"]
          and (arm == BASELINE or row["selection_ms"] == 0),
          f"Actual end-to-end/selector timing missing: {key}")
    if kind != "qa":
        check(row["generated_tokens"] == cap and row["resource"]["resource_competed"] is False,
              f"Fixed-cap request was short or encountered external GPU compute: {key}")
    if kind == "gate":
        check(row["first_logits_finite"] is True
              and all(IS_SHA(row[name]) for name in ("embeddings_sha256", "first_logits_sha256")),
              f"Raw GPU gate activations missing or non-finite: {key}")


def expected_requests(items, gates, timing, repeats):
    requests = {("qa", uid, arm, 0, NATURAL_CAP) for uid, item in items.items()
                if item["role"] == EVAL_ROLE for arm in ARMS}
    requests.update(("warmup", timing[0], arm, 0, FIXED_CAP) for arm in ARMS)
    requests.update(("timing", uid, arm, repeat, FIXED_CAP)
                    for uid, arm, repeat in product(timing, ARMS, range(repeats)))
    for uid in gates:
        gate_arms = ("rres20", "rres20_roundtrip", *TRAIN_ARMS)
        if items[uid]["native_kind"] == "stock":
            gate_arms += (BASELINE, "uniform118")
        requests.update(("gate", uid, arm, 0, FIXED_CAP) for arm in gate_arms)
    return requests


def request_order(values, salt):
    return sorted(values, key=lambda value: (sha256(f"patch-alignment/{salt}/{value}".encode()).digest(), value))


def validate_execution_order(keys, items, timing, repeats):
    observed = {kind: [(uid, arm, repeat) for row_kind, uid, arm, repeat, _ in keys if row_kind == kind]
                for kind in ("qa", "timing", "warmup")}
    qa_ids = [uid for uid, item in items.items() if item["role"] == EVAL_ROLE]
    expected = {"qa": [(uid, arm, 0) for uid in request_order(qa_ids, "counterfactual/test")
                       for arm in request_order(ARMS, f"counterfactual/qa/{uid}")],
                "timing": [(uid, arm, repeat) for repeat in range(repeats)
                           for uid in request_order(timing, f"counterfactual/timing/{repeat}")
                           for arm in request_order(ARMS, f"counterfactual/timing/{repeat}/{uid}")],
                "warmup": [(timing[0], arm, 0) for arm in ARMS]}
    check(observed == expected, "Inference request execution changed the frozen interleaved arm order")


def ledger(run, manifest, items, stage, status, freeze_hash, training):
    expected = expected_requests(items, manifest["gates"], manifest["timing"], stage["timing_repeats"])
    counts = dict(Counter(row[0] for row in expected))
    check(counts == stage["expected_counts"] == status["counts"], "Completed stage counts do not match frozen request roster")
    sql = run / "requests.sqlite"
    with closing(sqlite3.connect(sql.as_uri() + "?mode=ro", uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity check failed")
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"] == freeze_hash and metadata["expected_counts"] == counts
              and all(metadata[f"{arm}_checkpoint_sha256"] == training["arms"][arm]["checkpoint_sha256"]
                      for arm in TRAIN_ARMS), "Ledger metadata is not attached to the frozen execution and checkpoints")
        rows = db.execute("SELECT kind,id,arm,repeat,cap,record_id,payload_json,dataset,parent FROM records").fetchall()
        by_key = {tuple(row[:5]): row[5:] for row in rows}
        check(len(rows) == len(expected) and by_key.keys() == expected, "Qualified requests differ from the exact frozen IDs and caps")
        validate_execution_order(sorted(by_key, key=lambda key: by_key[key][0]), items, manifest["timing"], stage["timing_repeats"])
        attempts = db.execute(
            "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"
        ).fetchall()
        attempt_states = dict(Counter(row[5] for row in attempts))
        promoted = [row for row in attempts if row[5] == "qualified"]
        check(len(promoted) == len(expected) and {tuple(row[:5]) for row in promoted} == expected
              and all(tuple(row[:5]) in expected and row[8] is not None and 0 < row[7] <= row[8]
                      and row[5] not in {"started", "returned_unvalidated"} for row in attempts)
              and all(row[6] == by_key[tuple(row[:5])][1] for row in promoted),
              "Qualified records do not match the terminal raw attempts byte-for-byte")
        added = {key: body for key, (_, body, _, _) in by_key.items()}
    records = {}
    for key, (record_id, body, dataset, parent) in by_key.items():
        item = items[key[1]]
        check((dataset, parent) == (item["dataset"], item["parent"]), f"SQL columns disagree with parent manifest: {key}")
        row = json.loads(body)
        audit_request(key, item, row, training)
        records[key] = row | {"record_id": record_id}
    evidence = "".join(added[key] + "\n" for key in sorted(added))
    return records, counts, attempt_states, sha256(evidence.encode()).hexdigest()


def audit_gates(run, items, gate_ids, records, contrasts):
    before = read(run / "gpu_gates_before_train.json")
    after = read(run / "gpu_gates.json")
    check(set(before) == set(after) == set(gate_ids), "GPU gate parents do not match manifest")
    for uid in gate_ids:
        arms = {arm: row for (kind, parent_uid, arm, _, _), row in records.items() if kind == "gate" and parent_uid == uid}
        stock = arms["rres20"]
        expected = {"native_roundtrip": all(stock[field] == arms["rres20_roundtrip"][field] for field in IDENTITY)}
        offline = before[uid]["offline_training"]
        check(after[uid]["offline_training"] == offline, f"Offline native gate changed during train/deploy roundtrip: {uid}")
        if offline is not None:
            expected["train_rgb_and_input_match_deploy"] = (
                offline["input"]["delivered_rgb_sha256"] == stock["rgb_sha256"]
                and offline["input"]["input_ids_sha256"] == stock["input_ids_sha256"]
            )
            check(items[uid]["role"] == "fit_edit" and offline["contrast"] == contrasts[uid]
                  and len(offline["checks"]) == 4 and all(offline["checks"].values())
                  and math.isclose(offline["stock_ce"], offline["computed_ce"], rel_tol=1e-6, abs_tol=1e-6)
                  and math.isfinite(offline["gap_gradient_norm"]) and offline["gap_gradient_norm"] > 0
                  and math.isfinite(offline["trained_loss_gradient_norm"]) and offline["trained_loss_gradient_norm"] > 0,
                  f"GPU offline CE or alternate-logit gradient does not verify: {uid}")
        else:
            check(items[uid]["role"] == EVAL_ROLE and BASELINE in arms, f"Missing natural stock gate: {uid}")
            route = arms[BASELINE]
            expected["question_rule_exact"] = all(route[field] == arms[route["action"]][field] for field in IDENTITY)
        check(before[uid]["checks"] == expected and all(expected.values()), f"Pretraining gate does not replay: {uid}")
        for arm in TRAIN_ARMS:
            expected[f"{arm}_native_interface"] = all(stock[field] == arms[arm][field] for field in INTERFACE)
            expected[f"{arm}_actually_changes_embeddings"] = stock["embeddings_sha256"] != arms[arm]["embeddings_sha256"]
        check(after[uid]["checks"] == expected and all(expected.values()), f"Deployment gate does not replay: {uid}")
    return {"passed": True, "ids": gate_ids, "rows": sum(key[0] == "gate" for key in records)}


def bootstrap_matches(values):
    rng = np.random.default_rng(20261127)
    return rng.integers(len(values), size=(20000, len(values)))


def qa_comparison(left, right):
    left, right = np.asarray(left), np.asarray(right)
    delta = left - right
    choices = bootstrap_matches(delta)
    return {"n": len(delta), "left_pct": float(left.mean()*100), "right_pct": float(right.mean()*100),
            "delta_pp": float(delta.mean()*100), "ci95_pp": np.quantile(100*delta[choices].mean(axis=1), [.025, .975]).tolist(),
            "gain": int(np.count_nonzero(delta > 1e-9)), "loss": int(np.count_nonzero(delta < -1e-9)),
            "ties": int(np.count_nonzero(np.abs(delta) <= 1e-9))}


def verify_report(run, records, items, test, timing_ids, stage, freeze_hash, counts, attempts):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normal = OfficialMetrics().namespace["process_answer"]
    reported_scores = read(run / "analysis/scores.json")
    score_rows = {(row["id"], row["arm"]): row for row in reported_scores}
    check(len(reported_scores) == len(test)*len(ARMS) == len(score_rows), "Reported score rows are incomplete or repeated")
    qa_ids = [uid for uid, item in items.items() if item["role"] == EVAL_ROLE]
    scores = {arm: [] for arm in ARMS}
    empty = truncated = competed = 0
    routed = Counter()
    for uid in qa_ids:
        votes = [normal(value) for value in test[uid]["answers"]]
        for arm in ARMS:
            row = records["qa", uid, arm, 0, NATURAL_CAP]
            answer = normal(row["text"])
            matching = sum(value == answer for value in votes)
            score = sum(min(1, (matching - (value == answer))/3) for value in votes)/10
            scores[arm].append(score)
            equivalent({"id": uid, "parent": items[uid]["parent"], "arm": arm, "text": row["text"],
                        "score": score, "record_id": row["record_id"], "visual_tokens": row["actual_keep_tokens"]},
                       score_rows[uid, arm], f"official ten-vote score/{uid}/{arm}")
            empty += not row["text"].strip()
            truncated += row["truncated"]
            competed += row["resource"]["resource_competed"]
            if arm == BASELINE:
                routed[row["action"]] += 1
    times, side = {}, {}
    repeats = stage["timing_repeats"]
    for arm in ARMS:
        by_parent = [[records["timing", uid, arm, repeat, FIXED_CAP] for repeat in range(repeats)] for uid in timing_ids]
        rows = [row for parent in by_parent for row in parent]
        durations = [row["elapsed_ms"] for row in rows]
        times[arm] = {"n": len(rows), "mean_ms": float(np.mean(durations)), "p95_ms": float(np.quantile(durations, .95)),
                      "first_mean_ms": float(1000*np.mean([row["first_token_seconds"] for row in rows])),
                      "mean_visual_tokens": float(np.mean([row["actual_keep_tokens"] for row in rows]))}
        side[arm] = np.array([np.mean([row["elapsed_ms"] for row in parent]) for parent in by_parent])
    cases = bootstrap_matches(side[COUNTER])
    resampled_ratios = side[COUNTER][cases].mean(axis=1) / side[BASELINE][cases].mean(axis=1)
    ratio = {"ratio": float(side[COUNTER].mean()/side[BASELINE].mean()),
             "ci95": np.quantile(resampled_ratios, [.025, .975]).tolist()}
    primary = qa_comparison(scores[COUNTER], scores[BASELINE])
    report = {"freeze_sha256": freeze_hash, "counts": counts, "attempts": attempts, "n": len(qa_ids),
              "quality": {arm: float(100*np.mean(values)) for arm, values in scores.items()},
              "vs_question_rule": primary, "vs_ordinary": qa_comparison(scores[COUNTER], scores["ordinary_ce"]),
              "vs_native": qa_comparison(scores[COUNTER], scores["rres20"]), "timing": times,
              "latency_ratio_vs_question": ratio, "qualified": primary["delta_pp"] > 0 and primary["ci95_pp"][0] > 0
              and ratio["ci95"][1] <= 1.03, "empty": empty, "truncated": truncated, "observed_qa_competition": competed}
    formal = read(run / "analysis/report.json")
    equivalent(report, {key: formal[key] for key in report}, "independent report")
    return report | {"question_baseline_actions": dict(routed)}


def verify_receipt(run, only_data):
    manifest_path = run / "data/manifest.json"
    manifest = read(manifest_path)
    items = {item["id"]: item for item in manifest["items"]}
    check(len(items) == len(manifest["items"]), "Duplicated request ID in frozen input panel")
    labels = {split: read(run / f"data/{split}_targets_private.json")["targets"] for split in ROLES_FOR_LABELS}
    if not only_data:
        status = read(run / "status.json")
        check(status["stage"] == "inference_complete", "Final validation requires completed QA and timing")
    data_result = build_data_audit(run, manifest, items, labels, verify_source_bytes=not only_data)
    result = {"status": "verified", "manifest_sha256": digest(manifest_path), "data": data_result,
              "audit_source_sha256": digest(Path(__file__))}
    if only_data:
        return result
    stage = read(run / "stage.json")
    check(0 < status["elapsed_post_load_s"] <= stage["seconds"], "Completed GPU stage exceeded bounded post-load time")
    freeze_hash, files = verify_frozen_inputs(run)
    route_source_hash = verify_route_source(run)
    training, contrasts = audit_training(run, items, labels["fit"], stage, read(run / "freeze.json"))
    records, counts, attempts, ledger_hash = ledger(run, manifest, items, stage, status, freeze_hash, training)
    gates = audit_gates(run, items, manifest["gates"], records, contrasts)
    observed = verify_report(run, records, items, labels["test"], manifest["timing"], stage, freeze_hash, counts, attempts)
    return result | {"freeze_sha256": freeze_hash, "verified_frozen_files": files, "training": training, "gates": gates,
                     "question_rule_source_sha256": route_source_hash,
                     "qualified_raw_ledger_sha256": ledger_hash, "measured_single_visual_encode_rows": len(records),
                     "a_b_provenance_note": "A/B share a synthetic rerendered target word on an original photo.",
                     "metric_note": "Independent ten-vote computation uses the published source-pinned answer normalization.",
                     "training_observability": "Ledger and optimizer state verify loss arithmetic, steps and exposure. Full token logits were not persisted.",
                     "result": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-only", action="store_true")
    arguments = parser.parse_args()
    run = arguments.run_dir.resolve()
    outcome = verify_receipt(run, arguments.data_only)
    folder = run / "analysis"
    folder.mkdir(exist_ok=True)
    path = folder / ("independent_data_audit.json" if arguments.data_only else "independent_audit.json")
    path.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
