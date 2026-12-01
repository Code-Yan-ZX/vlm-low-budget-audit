"""Independently validate the effect-distillation study from registered inputs."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sqlite3

import numpy as np
from PIL import Image

from scripts.rres_counterfactual_train.audit import (
    ASPECT_TOLERANCE, BASELINE, EVAL_ROLE, FIXED_CAP, IDENTITY, INTERFACE, IS_SHA,
    NATURAL_CAP, audit_request, bootstrap_matches, bounds, check, compare_tokens, digest,
    equivalent, expected_geometry, frozen_model_dir, history_registry, load_view,
    near, original_image, projection_digest, qa_comparison, read, request_order, request_view,
    rgb_digest, verify_frozen_inputs, verify_route_source,
)


SALT = "rres-effect-distill-20261127"
FIT = {"fit_edit": 236, "fit_natural": 256}
FRESH = {"dev_natural": 64, "test_natural": 512}
ORDINARY = "ordinary_ce"
SHUFFLED = "shuffled_delta"
ALIGNED = "intervention_delta"
TRAINED = (ORDINARY, SHUFFLED, ALIGNED)
ARMS = ("rres20", *TRAINED, BASELINE)


def rank(group, value):
    return sha256(f"{SALT}/{group}/{value}".encode()).digest()


def source_annotations(items, targets, pins, verify_bytes):
    import pyarrow.parquet as parquet

    sites = defaultdict(dict)
    for uid, item in items.items():
        sites[item["source_parquet"]][item["source_row"]] = uid
    check(len(pins) == 20 and sites.keys() <= pins.keys(), "Fresh photo annotation points outside pinned sources")
    questions = defaultdict(list)
    seen = set()
    for file in pins:
        if verify_bytes:
            check(digest(Path(file)) == pins[file], f"Official TRAIN shard changed: {file}")
        requested = sites[file]
        reader = parquet.ParquetFile(file)
        rows = reader.read(columns=["image_id", "question_id", "question", "answers", "image_width", "image_height", "set_name"])
        for image_id, question_id in zip(rows["image_id"].to_pylist(), rows["question_id"].to_pylist(), strict=True):
            questions[image_id].append(question_id)
        for row, position in zip(rows.take(sorted(requested)).to_pylist(), sorted(requested), strict=True):
            uid = requested[position]
            item = items[uid]
            check(row["set_name"] == "train" and row["image_id"] == item["source_image_id"]
                  and row["question"] == item["question"] and uid == f"TextVQA_TRAIN_{row['question_id']}"
                  and [row["image_width"], row["image_height"]] == item["original_wh"]
                  and len(row["answers"]) == 10 and targets[uid] == {"answers": row["answers"]},
                  f"Fresh panel's question, source coordinates, or ten human votes differ: {uid}")
            seen.add(uid)
        if verify_bytes:
            start = 0
            for group in range(reader.num_row_groups):
                stop = start + reader.metadata.row_group(group).num_rows
                present = sorted(position for position in requested if start <= position < stop)
                if present:
                    witnesses = reader.read_row_group(group, columns=["image"])["image"]
                    for position in present:
                        payload = witnesses[position-start].as_py()["bytes"]
                        uid = requested[position]
                        check(sha256(payload).hexdigest() == items[uid]["source_image_sha256"],
                              f"Fresh RGB was not copied from the original official image: {uid}")
                start = stop
    check(seen == items.keys() and len(questions) == 21953 and sum(map(len, questions.values())) == 34602,
          "Official TRAIN source annotation roster incomplete")
    for item in items.values():
        parent = item["source_image_id"]
        chosen = min(questions[parent], key=lambda qid: rank("question", f"{parent}/{qid}"))
        check(item["id"] == f"TextVQA_TRAIN_{chosen}", f"Outcome-independent question hash differs: {parent}")


def data_audit(run, verify_bytes=False):
    data = run / "data"
    manifest = read(data / "manifest.json")
    prep = read(data / "preparation_audit.json")
    entries = manifest["items"]
    counts = dict(Counter(row["role"] for row in entries))
    check(counts == FIT | FRESH and manifest["counts"] == prep["counts"] == counts and manifest["edit_families"] == 118
          and prep["selection_salt"] == SALT and len({row["id"] for row in entries}) == len(entries),
          "Frozen data roles, roster uniqueness or fresh hash salt changed")
    previous = run.parents[1] / "rres_counterfactual_train/run_20261127"
    old_manifest_path = previous / "data/manifest.json"
    old_fit_path = previous / "data/fit_targets_private.json"
    old_freeze_path = previous / "freeze.json"
    digests = {str(path): digest(path) for path in (old_manifest_path, old_fit_path, old_freeze_path)}
    check(digests == prep["source_files_sha256"], "Prior immutable fit witnesses differ")
    freeze = {entry["path"]: entry["sha256"] for entry in read(old_freeze_path)["files"]}
    check(all(freeze[str(path)] == digests[str(path)] for path in (old_manifest_path, old_fit_path)),
          "The replayed fit rosters and answers were absent from their original freeze")
    proof = read(previous / "analysis/independent_audit.json")
    check(proof["status"] == "verified" and proof["manifest_sha256"] == digests[str(old_manifest_path)]
          and proof["freeze_sha256"] == digests[str(old_freeze_path)] and proof["data"]["official_shard_and_photo_bytes_verified"],
          "Missing independent prior edit raster/pixel proof")
    frozen = read(old_manifest_path)
    prior_items = frozen["items"]
    fit = [item for item in prior_items if item["role"] in FIT]
    check(entries[:len(fit)] == fit and len(fit) == 492
          and (data / "fit_targets_private.json").read_bytes() == old_fit_path.read_bytes(),
          "Fresh launch modified the replayed fit images, prompts or label bytes")
    fitted_ids = {row["id"] for row in fit}
    check(read(old_fit_path)["targets"].keys() == fitted_ids, "Reused labels are not exclusive to the prior fit roster")
    check(len({item["parent"] for item in fit}) == 374, "Reused fit parent count differs")
    old_parents = {item["source_image_id"]: item for item in prior_items}
    check(len(old_parents) == prep["previous_all_parents_in_exposure_cut"] == 950, "A previous heldout parent was left out of the registry")

    parents, encoded, pixels, history, witnesses = history_registry(run)
    for raw, witness in prep["historical_rosters"].items():
        path = Path(raw)
        check(witnesses[path.parents[2].name] == witness["parents"] and digest(path) == witness["sha256"],
              f"Historical exclusion source changed: {path}")
    for parent, item in old_parents.items():
        parents.add(parent)
        encoded.add(item["source_image_sha256"])
        pixels.add(item["source_pixel_sha256"])
        width, height = item["original_wh"]
        history.append((int(item["source_dhash64"], 16), math.log(width/height)))
    history.sort(key=lambda value: value[1])
    aspects = [value[1] for value in history]
    fresh = entries[len(fit):]
    check([item["role"] for item in fresh] == ["dev_natural"]*64 + ["test_natural"]*512
          and fresh == sorted(fresh, key=lambda item: rank("parent", item["source_image_id"])),
          "Fresh panel is not assigned dev/test in the declared parent hash order")
    selected, selected_bytes, selected_pixels, keys = set(), set(), set(), []
    for item in fresh:
        parent = item["source_image_id"]
        source_sha = item["source_image_sha256"]
        _, rgb, key = original_image(item)
        check(parent not in parents and parent not in selected and source_sha not in encoded and source_sha not in selected_bytes
              and rgb not in pixels and rgb not in selected_pixels, f"Fresh panel repeats a prior or current exact image: {parent}")
        lo, hi = bisect_left(aspects, key[1]-ASPECT_TOLERANCE), bisect_right(aspects, key[1]+ASPECT_TOLERANCE)
        check(not any(near(key, match) for match in history[lo:hi]), f"Fresh panel repeats a prior perceptual image: {parent}")
        check(item["dataset"] == "TextVQA_TRAIN" and item["parent"] == f"TextVQA:image:{parent}"
              and item["variant"] == "base" and item["native_kind"] == "stock"
              and item["image_path"] == item["source_image_path"] and item["image_sha256"] == source_sha
              and item["source_wh"] == item["original_wh"] and item["geometry"] == expected_geometry(item["original_wh"])
              and item["prompt"] == item["question"] + "\nAnswer the question using a single word or phrase.",
              f"Fresh natural/native raster identity differs: {parent}")
        selected.add(parent)
        selected_bytes.add(source_sha)
        selected_pixels.add(rgb)
        keys.append(key)
    check(not any(near(a, b) for a, b in combinations(keys, 2)), "Fresh development and test contain a perceptual duplicate")
    targets = {}
    for split in ("dev", "test"):
        private = read(data / f"{split}_targets_private.json")["targets"]
        check(private.keys() == {item["id"] for item in fresh if item["role"] == split + "_natural"},
              f"Fresh {split} labels do not match its split")
        targets.update(private)
    old_pins = read(previous / "data/preparation_audit.json")["official_train_shards_sha256"]
    check(old_pins == prep["official_train_shards_sha256"], "Official TRAIN source pin changed relative to prior fit")
    source_annotations({item["id"]: item for item in fresh}, targets, old_pins, verify_bytes)
    test = [item for item in fresh if item["role"] == "test_natural"]
    stock_gate = [item["id"] for item in sorted(test, key=lambda item: rank("gate_stock", item["parent"]))[:2]]
    gates = [uid for uid in frozen["gates"] if uid in fitted_ids] + stock_gate
    timing = [item["id"] for item in sorted((item for item in test if item["id"] not in gates),
                                               key=lambda item: rank("timing", item["parent"]))[:32]]
    check(gates == manifest["gates"] and timing == manifest["timing"], "Frozen gate or independent timing roster differs")
    return {"status": "verified", "manifest_sha256": digest(data / "manifest.json"),
            "audit_source_sha256": digest(Path(__file__)), "role_counts": counts, "fresh_parents": len(selected),
            "exact_fit_reused_rows": len(fit), "exact_fit_reused_parents": 374, "fit_edit_families": 118,
            "prior_fit_raster_and_source_audit_sha256": digest(previous / "analysis/independent_audit.json"),
            "fit_target_sha256": digest(old_fit_path), "checked_previous_parent_count": len(old_parents),
            "checked_older_rosters": witnesses, "prior_or_current_fresh_exact_overlap": 0,
            "prior_or_current_fresh_dhash_overlap": 0, "new_timing_parents": len(timing),
            "official_shard_and_photo_bytes_verified": verify_bytes}


def edit_geometry(run, items, pairs):
    actual = read(run / "edit_geometry.json")
    check(actual.keys() == pairs.keys(), "Teacher target-region roster differs from the real fit edits")
    for parent, (a, b) in pairs.items():
        native = [load_view(items[uid]["view"]) for uid in (a, b)]
        height, width, _ = native[0].shape
        highs = [np.asarray(Image.fromarray(view).resize((2*width, 2*height), Image.Resampling.BICUBIC)) for view in native]
        low_diff = bounds(np.any(native[0] != native[1], axis=2))
        high_diff = bounds(np.any(highs[0] != highs[1], axis=2))
        check(low_diff == items[a]["edit"]["changed_rgb_box_native_xyxy"], f"Teacher changed edit ancestry: {parent}")
        union = [op(val, resampled) for op, val, resampled in zip(
            (min, min, max, max), low_diff,
            (high_diff[0]//2, high_diff[1]//2, (high_diff[2]+1)//2, (high_diff[3]+1)//2), strict=True)]
        low_box = [max(0, union[0]//28-1), max(0, union[1]//28-1),
                   min(width//28, (union[2]+27)//28+1), min(height//28, (union[3]+27)//28+1)]
        high_box = [2*edge for edge in low_box]
        low_indices = [y*(width//28)+x for y in range(low_box[1], low_box[3]) for x in range(low_box[0], low_box[2])]
        high_indices = [y*(width//14)+x for y in range(high_box[1], high_box[3]) for x in range(high_box[0], high_box[2])]
        expected = {"id_by_side": {"a": a, "b": b}, "high_rgb": {uid: rgb_digest(view) for uid, view in zip((a,b), highs)},
                    "wh": [width, height], "measured_low_difference_xyxy": low_diff, "measured_high_difference_xyxy": high_diff,
                    "target_low_xyxy": low_box, "target_high_xyxy": high_box, "low_indices": low_indices,
                    "high_indices": high_indices}
        check(expected == actual[parent] and len(high_indices) == 4*len(low_indices),
              f"Teacher merger region does not cover the actual edited pixels and matching high children: {parent}")
    return actual


def pinned_merger(freeze, torch):
    from safetensors import safe_open

    model = frozen_model_dir(freeze)
    index = read(model / "model.safetensors.index.json")["weight_map"]
    members = {name: path for name, path in index.items() if name.startswith("visual.merger.")}
    tensors = {}
    for shard in set(members.values()):
        with safe_open(model / shard, framework="pt", device="cpu") as file:
            tensors.update({name.removeprefix("visual.merger."): file.get_tensor(name).to(torch.bfloat16)
                            for name, path in members.items() if shard == path})
    check(len(tensors) == 5, "Expected the five tensors of the pinned Qwen native merger")
    return model, tensors, projection_digest(tensors, torch)


def input_witness(view, uid, source, geometry, scale):
    grid, _, wh, native_rgb, _ = request_view(source, "rres20")
    if scale == "high":
        delivered_size = [2*edge for edge in wh]
        delivered_rgb = geometry["high_rgb"][uid]
        grid = [[1, delivered_size[1]//14, delivered_size[0]//14]]
        mode = "up"
    else:
        delivered_size, delivered_rgb, mode = wh, native_rgb, "native"
    check(view["view"] == mode and view["grid"] == grid and view["low_size"] == wh
          and view["delivered_size"] == delivered_size and view["low_rgb_sha256"] == native_rgb
          and view["delivered_rgb_sha256"] == delivered_rgb and IS_SHA(view["input_ids_sha256"]),
          f"Recorded receiver does not replay physical RGB, stock geometry and prompt hash: {uid}/{scale}")


def teachers(run, items, pairs, contrasts, geometry, stock_hash):
    folder = run / "teacher"
    path = folder / "effects.json"
    aggregate = read(path)
    contract = {"source_projection_sha256": stock_hash,
                "replay_manifest_sha256": digest(run / "data/manifest.json"),
                "geometry_sha256": digest(run / "edit_geometry.json")}
    check(aggregate["contract"] == contract and aggregate["items"].keys() == contrasts.keys()
          and aggregate["counts"] == {"families": len(pairs), "directed_edit_rows": len(contrasts),
                                      "offline_answer_logit_forwards": 8*len(pairs)},
          "Frozen offline teacher roster, base weights, provenance or cost differs")
    cached = set((folder / "families").glob("*.json"))
    check(len(cached) == len(pairs), "An offline teacher family cache is missing or unregistered")
    rows = aggregate["items"]
    directed = defaultdict(list)
    rate = Counter()
    for parent, group in pairs.items():
        path_family = folder / "families" / (sha256(parent.encode()).hexdigest() + ".json")
        check(path_family in cached and read(path_family) == {"parent": parent, "contract": contract,
                                                              "rows": {uid: rows[uid] for uid in group}},
              f"Offline teacher family cache and aggregate differ: {parent}")
        for uid, sibling in (group, tuple(reversed(group))):
            witness = rows[uid]
            check(witness["contrast"] == contrasts[uid] and set(witness["scales"]) == {"low", "high"},
                  f"Teacher answer context or physical scale changed: {uid}")
            for scale, row in witness["scales"].items():
                input_witness(row["receiver_input"], uid, items[uid], geometry[parent], scale)
                check(row["donor_id"] == sibling and row["target_indices"] == geometry[parent][f"{scale}_indices"]
                      and row["clean_and_mixed_visual_calls"] == [1, 1]
                      and all(IS_SHA(row[key]) for key in (
                          "receiver_embedding_sha256", "donor_embedding_sha256", "mixed_embedding_sha256"))
                      and row["donor_embedding_sha256"] == rows[sibling]["scales"][scale]["receiver_embedding_sha256"]
                      and all(math.isfinite(row[key]) for key in ("clean_gap", "mixed_gap", "delta"))
                      and row["delta"] == row["mixed_gap"] - row["clean_gap"],
                      f"Teacher score or alternate-variant intervention does not replay: {uid}/{scale}")
                directed[scale].append(row["delta"])
                rate[f"{scale}_non_identity"] += row["mixed_embedding_sha256"] != row["receiver_embedding_sha256"]
                rate[f"{scale}_positive_directions"] += row["delta"] > 0
                rate[f"{scale}_clean_and_mixed_sign_flip"] += row["clean_gap"] < 0 < row["mixed_gap"]
            rate["high_positive_larger_than_low"] += witness["scales"]["high"]["delta"] > max(0, witness["scales"]["low"]["delta"])
        for scale in ("low", "high"):
            rate[f"{scale}_both_directions_positive"] += all(rows[uid]["scales"][scale]["delta"] > 0 for uid in group)
            rate[f"{scale}_both_directions_sign_flip"] += all(
                rows[uid]["scales"][scale]["clean_gap"] < 0 < rows[uid]["scales"][scale]["mixed_gap"] for uid in group
            )
    quality = {scale: {"min": float(min(values)), "median": float(np.median(values)), "max": float(max(values))}
               for scale, values in directed.items()}
    return rows, {"teacher_sha256": digest(path), "counts": aggregate["counts"], "source_projection_sha256": stock_hash,
                  "effects": quality, **rate}


def training_plan(fit, items, stage, schedule_path):
    cfg = stage["train"]
    groups = defaultdict(list)
    for uid in fit:
        groups[items[uid]["parent"]].append(uid)
    groups = {p: sorted(ids, key=lambda uid: items[uid]["variant"]) for p, ids in groups.items()}
    pairs = {parent: ids for parent, ids in groups.items() if len(ids) == 2}
    rng = random.Random(cfg["seed"])
    plan = []
    for epoch in range(1, cfg["epochs"]+1):
        order = sorted(groups)
        rng.shuffle(order)
        for parent in order:
            plan.append({"step": len(plan)+1, "epoch": epoch, "parent": parent, "example_ids": groups[parent]})
    order = sorted(pairs)
    random.Random(cfg["seed"]+319).shuffle(order)
    shuffle = dict(zip(order, order[1:]+order[:1], strict=True))
    check(read(schedule_path) == {"seed": cfg["seed"], "epochs": cfg["epochs"], "steps": plan, "sibling_shuffle": shuffle}
          and set(shuffle) == set(shuffle.values()) == set(pairs) and all(k != v for k, v in shuffle.items()),
          "Frozen fit schedule or same-dose family derangement is not reproducible")
    return groups, pairs, plan, shuffle


def checkpoint(folder, receipt, base, binding, cfg, steps, torch):
    path = folder / "projection_bf16.pt"
    check(Path(receipt["checkpoint"]) == path and digest(path) == receipt["checkpoint_sha256"],
          f"BF16 deployment bytes do not match immutable receipt: {folder.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(base.keys() == state.keys() and all(weight.dtype == torch.bfloat16 and weight.shape == base[key].shape
                                             and bool(torch.isfinite(weight).all()) for key, weight in state.items()),
          f"Deployment checkpoint changed shape or contains non-merger weights: {folder.name}")
    meta = receipt["trained_module"]
    check(meta["module"] == "model.visual.merger" and meta["train_dtype"] == "float32"
          and meta["train_autocast"] == meta["deployment_dtype"] == "bfloat16"
          and meta["parameters"] == sum(weight.numel() for weight in state.values())
          and set(meta["tensors"]) == {f"model.visual.merger.{name}" for name in state},
          f"Frozen trained parameter scope differs: {folder.name}")
    after = projection_digest(state, torch)
    check(after == receipt["final_projection_sha256"] != receipt["initial_projection_sha256"],
          f"Deployment weights fail their own projection digest: {folder.name}")
    progress = torch.load(folder / "progress.pt", map_location="cpu", weights_only=True)
    check(progress["arm"] == folder.name and progress["step"] == steps and progress["binding"] == binding
          and progress["projection"].keys() == state.keys()
          and all(torch.equal(weight.to(torch.bfloat16), state[name]) for name, weight in progress["projection"].items()),
          f"Final training projection and BF16 deployment checkpoint differ: {folder.name}")
    group, = progress["optimizer"]["param_groups"]
    moments = progress["optimizer"]["state"]
    check(group["lr"] == cfg["learning_rate"] and group["weight_decay"] == 0
          and len(group["params"]) == len(state) == len(moments) and set(group["params"]) == set(moments)
          and all(float(moment["step"]) == steps and {"exp_avg", "exp_avg_sq"} <= moment.keys()
                  for moment in moments.values()), f"AdamW did not apply matched steps to actual trained tensors: {folder.name}")
    return {"checkpoint_sha256": receipt["checkpoint_sha256"], "final_projection_sha256": after,
            "optimizer_updates": steps, "merger_parameters": meta["parameters"]}


def soft_target_loss(student_delta, teacher_delta, temperature):
    tea, stu = teacher_delta/temperature, student_delta/temperature
    probability = 1/(1+math.exp(-tea)) if tea >= 0 else math.exp(tea)/(1+math.exp(tea))
    softplus = max(stu, 0.0) + math.log1p(math.exp(-abs(stu)))
    return probability, (softplus-probability*stu)*temperature**2


def teacher_dose(teacher, pairs, shuffle, temperature):
    probabilities = {uid: soft_target_loss(0.0, value["scales"]["high"]["delta"], temperature)[0]
                     for uid, value in teacher.items()}
    differences = np.array([abs(probabilities[aligned] - probabilities[control]) for parent, pair in pairs.items()
                            for aligned, control in zip(pair, pairs[shuffle[parent]], strict=True)])
    values = np.array(list(probabilities.values()))
    check(len(differences) == len(values), "Distillation dose audit lost a teacher direction")
    return {"directed_effects": len(values), "high_probability_median": float(np.median(values)),
            "high_probability_at_least_0_99": int(np.count_nonzero(values >= .99)),
            "high_probability_at_most_0_01": int(np.count_nonzero(values <= .01)),
            "aligned_shuffle_absolute_probability_difference_mean": float(differences.mean()),
            "aligned_shuffle_absolute_probability_difference_median": float(np.median(differences)),
            "aligned_shuffle_absolute_probability_difference_at_least_0_05": int(np.count_nonzero(differences >= .05))}


def audit_training(run, items, fit, stage, freeze):
    import torch

    torch.set_num_threads(1)
    folder = run / "training"
    schedule_path = folder / "schedule.json"
    config = stage["train"]
    groups, pairs, plan, shuffle = training_plan(fit, items, stage, schedule_path)
    model, weights, stock_hash = pinned_merger(freeze, torch)
    labels, contrasts = compare_tokens(fit, groups, model)
    geometry = edit_geometry(run, items, pairs)
    teacher, teacher_report = teachers(run, items, pairs, contrasts, geometry, stock_hash)
    teacher_report["soft_target_dose"] = teacher_dose(teacher, pairs, shuffle, config["teacher_temperature"])
    binding = {"schedule_sha256": digest(schedule_path), "teacher_sha256": teacher_report["teacher_sha256"]}
    summary = read(folder / "summary.json")
    check(summary["binding"] == binding and set(summary["arms"]) == set(TRAINED), "Train arms lack matched immutable teacher and data")
    exposures = dict(Counter(items[uid]["role"] for step in plan for uid in step["example_ids"]))
    audits, views, assigned = {}, {}, {}
    for arm in TRAINED:
        local = folder / arm
        receipt = summary["arms"][arm]
        weight = config["effect_weight"] if arm != ORDINARY else 0.0
        temperature = config["teacher_temperature"]
        expected_aux = exposures["fit_edit"] if weight else 0
        check(read(local / "summary.json") == receipt and receipt["arm"] == arm and receipt["binding"] == binding
              and receipt["initial_projection_sha256"] == stock_hash and receipt["optimizer_updates"] == len(plan)
              and receipt["exposures"] == exposures and receipt["auxiliary_mixed_forwards"] == expected_aux
              and receipt["checkpoint_selection"] == "fixed_final_step" and receipt["seed"] == config["seed"]
              and receipt["optimizer"] == {"name":"AdamW","learning_rate":config["learning_rate"],
                                           "weight_decay":0.0,"clip_grad_norm":1.0}
              and receipt["effect_weight"] == weight and receipt["teacher_temperature"] == temperature
              and all(math.isfinite(receipt[col]) for col in ("initial_dev_ce","final_dev_ce","elapsed_seconds")),
              f"Declared training role exposure, optimizer, or loss coefficient differs: {arm}")
        audit = checkpoint(local, receipt, weights, binding, config, len(plan), torch)
        updates_path = local / "updates.jsonl"
        with updates_path.open() as handle:
            actual = list(map(json.loads, handle))
        check(len(actual) == len(plan), f"Matched actual optimizer steps are incomplete or repeated: {arm}")
        views[arm] = {}
        assigned[arm] = Counter()
        active, resumes = 0, 0
        for record, expected in zip(actual, plan, strict=True):
            parent = expected["parent"]
            check(all(record[key] == val for key, val in expected.items())
                  and 0 <= record["resume_from_step"] < expected["step"]
                  and math.isfinite(record["gradient_norm"]) and record["gradient_norm"] > 0
                  and [row["id"] for row in record["examples"]] == expected["example_ids"],
                  f"Actual optimizer group deviates from fixed parent order: {arm}/{expected['step']}")
            resumes += record["resume_from_step"] > 0
            examples = record["examples"]
            for idx, row in enumerate(examples):
                uid = row["id"]
                item = items[uid]
                check(row["label_ids"] == labels[uid] and row["role"] == item["role"] and math.isfinite(row["ce"]),
                      f"Native teacher-forced answer CE changes labels or mask: {arm}/{uid}")
                input_witness(row["view"], uid, item, None, "low")
                check(views[arm].setdefault(uid, row["view"]) == row["view"], f"Actual per-epoch fit image changed: {arm}/{uid}")
                effect = row["effect"]
                if arm == ORDINARY or parent not in pairs:
                    check(effect is None, f"Auxiliary intervention was applied to an ordinary or natural anchor row: {arm}/{uid}")
                    continue
                donor = pairs[parent][1-idx]
                source_parent = shuffle[parent] if arm == SHUFFLED else parent
                source_id = pairs[source_parent][idx]
                target_delta = teacher[source_id]["scales"]["high"]["delta"]
                check(effect["direction"] == {"receiver": uid, "donor": donor} and effect["contrast"] == contrasts[uid]
                      and effect["target_indices"] == geometry[parent]["low_indices"]
                      and effect["teacher_parent"] == source_parent and effect["teacher_id"] == source_id
                      and effect["teacher_delta"] == target_delta and effect["weight"] == weight and effect["vision_calls"] == 1
                      and effect["student_delta"] == effect["student_mixed_gap"]-effect["student_clean_gap"],
                      f"Auxiliary intervention/cache dose or receiver orientation differs: {arm}/{uid}")
                p, loss = soft_target_loss(effect["student_delta"], target_delta, temperature)
                check(math.isclose(p, effect["teacher_probability"], abs_tol=1e-6)
                      and math.isclose(loss, effect["loss"], rel_tol=2e-6, abs_tol=1.5e-5),
                      f"Temperature-scaled soft intervention loss does not match the actual logged effect: {arm}/{uid}")
                assigned[arm][source_id] += 1
                active += 1
        check(active == expected_aux, f"Recorded mixed forward count differs: {arm}")
        audits[arm] = audit | {"effects": active, "resumed_updates": resumes, "updates_sha256": digest(updates_path),
                              "initial_dev_ce": receipt["initial_dev_ce"], "final_dev_ce": receipt["final_dev_ce"]}
    check(assigned[ALIGNED] == assigned[SHUFFLED] == Counter({uid: config["epochs"] for uid in contrasts})
          and not assigned[ORDINARY] and views[ORDINARY] == views[ALIGNED] == views[SHUFFLED]
          and len({entry["final_projection_sha256"] for entry in audits.values()}) == len(TRAINED)
          and len({entry["initial_dev_ce"] for entry in audits.values()}) == 1,
          "Actual directed teacher dose, initial state, or native fit exposure is unmatched")
    return {"fit_parents": len(groups), "exposures_per_arm": exposures, "binding": binding, "arms": audits,
            "teacher": teacher_report, "same_directed_teacher_dose": True}, contrasts


def request_roster(items, manifest, repeats):
    timing = manifest["timing"]
    test = [uid for uid, item in items.items() if item["role"] == EVAL_ROLE]
    roster = {"qa": [("qa", uid, arm, 0, NATURAL_CAP) for uid in request_order(test, "effects/qa")
                    for arm in request_order(ARMS, f"effects/qa/{uid}")],
              "warmup": [("warmup", timing[0], arm, 0, FIXED_CAP) for arm in ARMS],
              "timing": [("timing", uid, arm, rep, FIXED_CAP) for rep in range(repeats)
                         for uid in request_order(timing, f"effects/timing/{rep}")
                         for arm in request_order(ARMS, f"effects/timing/{rep}/{uid}")],
              "gate": []}
    for uid in manifest["gates"]:
        arms = ("rres20", "rres20_roundtrip", *TRAINED)
        if items[uid]["native_kind"] == "stock":
            arms += (BASELINE, "uniform118")
        roster["gate"].extend(("gate", uid, arm, 0, FIXED_CAP) for arm in arms)
    return roster


def audit_ledger(run, items, manifest, stage, status, freeze_sha, training):
    expected = request_roster(items, manifest, stage["timing_repeats"])
    expected_keys = {key for group in expected.values() for key in group}
    counts = {kind: len(rows) for kind, rows in expected.items()}
    check(status["counts"] == counts == stage["expected_counts"], "Completed counts do not match the frozen panel")
    database = (run / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True)) as connection:
        check(connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Incomplete SQLite ledger")
        metadata = {key: json.loads(value) for key, value in connection.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"] == freeze_sha and metadata["expected_counts"] == counts
              and metadata["edit_geometry_sha256"] == digest(run / "edit_geometry.json")
              and all(metadata[f"{arm}_checkpoint_sha256"] == training["arms"][arm]["checkpoint_sha256"]
                      for arm in TRAINED), "Raw journal is not attached to this frozen execution and checkpoints")
        observed = defaultdict(list)
        payloads = {}
        records = {}
        for rid, kind, uid, arm, repeat, cap, body, dataset, parent in connection.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json,dataset,parent FROM records ORDER BY record_id"
        ):
            key = (kind, uid, arm, repeat, cap)
            item = items[uid]
            check(key in expected_keys and key not in payloads and (dataset, parent) == (item["dataset"], item["parent"]),
                  f"Unexpected raw record identity: {key}")
            row = json.loads(body)
            audit_request(key, item, row, training)
            payloads[key] = body
            records[key] = row | {"record_id": rid}
            observed[kind].append(key)
        check(expected_keys == payloads.keys() and all(observed[kind] == expected[kind] for kind in ("warmup","timing","qa")),
              "Actual qualified records did not preserve complete coverage and the fixed interleaved arm order")
        attempts = Counter()
        promoted = set()
        for kind, uid, arm, repeat, cap, state, body, started, finished in connection.execute(
            "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"
        ):
            key = (kind, uid, arm, repeat, cap)
            attempts[state] += 1
            check(key in expected_keys and state not in {"started","returned_unvalidated"} and 0 < started <= finished,
                  f"Terminal journal contains an unexpected or incomplete attempt: {key}")
            if state == "qualified":
                check(key not in promoted and body == payloads[key], f"Promoted row does not match its raw attempt: {key}")
                promoted.add(key)
        check(promoted == expected_keys, "Some qualified rows have no corresponding raw journal attempt")
    ledger = sha256()
    for key in sorted(payloads):
        ledger.update((payloads[key]+"\n").encode())
    return records, counts, dict(attempts), ledger.hexdigest()


def gate_audit(run, items, manifest, contrasts, records):
    before = read(run / "gpu_gates_before_train.json")
    after = read(run / "gpu_gates.json")
    gates = manifest["gates"]
    check(before.keys() == after.keys() == set(gates), "Frozen pre/post checkpoint gate set changed")
    geometry = read(run / "edit_geometry.json")
    effect = read(run / "effect_gpu_gate.json")
    edit_gates = [uid for uid in gates if uid in contrasts]
    parent = items[edit_gates[0]]["parent"]
    check(effect["parent"] == parent and effect["zero_update_identity"] is True
          and effect["directions"].keys() == set(edit_gates), "Unexpected low mixed-feature gradient gate roster")
    target_norms = {}
    names = {"one_visual_encode","fixed_non_target_rows","exact_live_donor_rows",
             "native_donor_replay","gradient_confined_to_target"}
    for uid, donor in (edit_gates, list(reversed(edit_gates))):
        row = effect["directions"][uid]
        norm = row["target_gradient_norm"]
        check(row["donor"] == donor and row["contrast"] == contrasts[uid]
              and row["target_indices"] == geometry[parent]["low_indices"]
              and math.isfinite(norm) and norm > 0 and row["non_target_gradient_norm"] == 0
              and all(math.isfinite(row[key]) for key in ("clean_gap","mixed_gap"))
              and row["checks"].keys() == names and all(row["checks"].values()),
              f"Donor replacement did not confine gradient to the actual target ROI: {uid}")
        target_norms[uid] = norm
    for uid in gates:
        arms = {arm: row for (kind, name, arm, _, _), row in records.items() if kind == "gate" and name == uid}
        native = arms["rres20"]
        reference = arms["rres20_roundtrip"]
        results = {"native_roundtrip": all(native[key] == reference[key] for key in IDENTITY)}
        offline = before[uid]["offline_training"]
        check(offline == after[uid]["offline_training"], f"Offline gate changed after deployment: {uid}")
        if uid in contrasts:
            results["train_rgb_and_input_match_deploy"] = (offline["input"]["delivered_rgb_sha256"] == native["rgb_sha256"]
                                                          and offline["input"]["input_ids_sha256"] == native["input_ids_sha256"])
            check(offline["contrast"] == contrasts[uid] and math.isclose(offline["stock_ce"], offline["computed_ce"], rel_tol=1e-6, abs_tol=1e-6)
                  and all(0 < offline[name] < math.inf for name in ("gap_gradient_norm","trained_loss_gradient_norm"))
                  and all(offline["checks"].values()), f"Native training/QA gate does not replay: {uid}")
        else:
            check(offline is None, f"Holdout examples entered a training path: {uid}")
            route = arms[BASELINE]
            results["question_rule_exact"] = all(route[key] == arms[route["action"]][key] for key in IDENTITY)
        check(results == before[uid]["checks"] and all(results.values()), f"Original GPU identity gate mismatch: {uid}")
        for arm in TRAINED:
            results[f"{arm}_native_interface"] = all(native[key] == arms[arm][key] for key in INTERFACE)
            results[f"{arm}_actually_changes_embeddings"] = native["embeddings_sha256"] != arms[arm]["embeddings_sha256"]
        check(results == after[uid]["checks"] and all(results.values()), f"Trained GPU interface gate mismatch: {uid}")
    return {"passed": True, "generation_gate_requests": sum(record[0] == "gate" for record in records),
            "bidirectional_donor_target_gradient_norms": target_norms, "observed_non_target_gradient_norm": 0.0}


def natural_result(run, records, items, targets, timing, stage, freeze_sha, counts, attempts):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normalize = OfficialMetrics().namespace["process_answer"]
    scores = {arm: [] for arm in ARMS}
    stored_rows = read(run / "analysis/scores.json")
    published = {(row["id"], row["arm"]): row for row in stored_rows}
    check(len(stored_rows) == len(published) == len(targets)*len(ARMS), "Formal score rows contain omissions or duplicates")
    test = [uid for uid, item in items.items() if item["role"] == EVAL_ROLE]
    empty = truncated = competed = 0
    actions = Counter()
    for uid in test:
        votes = [normalize(value) for value in targets[uid]["answers"]]
        for arm in ARMS:
            row = records["qa",uid,arm,0,NATURAL_CAP]
            answer = normalize(row["text"])
            agree = votes.count(answer)
            score = sum(min((agree-(vote==answer))/3,1) for vote in votes)/len(votes)
            scores[arm].append(score)
            equivalent({"id": uid, "parent": items[uid]["parent"], "arm": arm, "score": score, "text": row["text"],
                        "record_id": row["record_id"], "visual_tokens": row["actual_keep_tokens"]},
                       published[uid,arm], f"independent vote arithmetic {uid}/{arm}")
            empty += not row["text"].strip()
            truncated += row["truncated"]
            competed += row["resource"]["resource_competed"]
            if arm == BASELINE:
                actions[row["action"]] += 1
    by_arm, parent_times = {}, {}
    for arm in ARMS:
        rows = [[records["timing",uid,arm,rep,FIXED_CAP] for rep in range(stage["timing_repeats"])] for uid in timing]
        durations = np.array([[record["elapsed_ms"] for record in group] for group in rows])
        parent_times[arm] = durations.mean(axis=1)
        by_arm[arm] = {"n": durations.size, "mean_ms": float(durations.mean()), "p95_ms": float(np.quantile(durations,.95)),
                       "first_mean_ms": float(1000*np.mean([record["first_token_seconds"] for group in rows for record in group])),
                       "mean_visual_tokens": float(np.mean([record["actual_keep_tokens"] for group in rows for record in group]))}
    sample = bootstrap_matches(parent_times[ALIGNED])
    ratio = parent_times[ALIGNED][sample].mean(axis=1)/parent_times[BASELINE][sample].mean(axis=1)
    latency = {"ratio": float(parent_times[ALIGNED].mean()/parent_times[BASELINE].mean()),
               "ci95": np.quantile(ratio,[.025,.975]).tolist()}
    primary = qa_comparison(scores[ALIGNED],scores[BASELINE])
    formal = {"freeze_sha256": freeze_sha, "counts": counts, "attempts": attempts, "n": len(test),
              "quality": {arm: 100*float(np.mean(value)) for arm,value in scores.items()},
              "vs_question_rule": primary, "vs_ordinary": qa_comparison(scores[ALIGNED],scores[ORDINARY]),
              "vs_native": qa_comparison(scores[ALIGNED],scores["rres20"]),
              "vs_shuffled": qa_comparison(scores[ALIGNED],scores[SHUFFLED]),
              "timing": by_arm, "latency_ratio_vs_question": latency,
              "qualified": primary["delta_pp"] > 0 and primary["ci95_pp"][0] > 0 and latency["ci95"][1] <= 1.03,
              "empty": empty, "truncated": truncated, "observed_qa_competition": competed}
    report = read(run / "analysis/report.json")
    equivalent(formal, {key: report[key] for key in formal}, "audited matched natural quality/timing")
    return formal | {"question_baseline_actions": dict(actions)}


def full_audit(run):
    status = read(run / "status.json")
    check(status["stage"] == "inference_complete", "Natural QA or timing is incomplete")
    stage = read(run / "stage.json")
    check(0 < status["elapsed_post_load_s"] <= stage["seconds"], "Worker exceeded the frozen post-load time bound")
    audit = data_audit(run, verify_bytes=True)
    freeze_sha, frozen_n = verify_frozen_inputs(run)
    route_sha = verify_route_source(run)
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    fit = read(run / "data/fit_targets_private.json")["targets"]
    test = read(run / "data/test_targets_private.json")["targets"]
    training, contrasts = audit_training(run, items, fit, stage, read(run / "freeze.json"))
    records, counts, attempts, witness = audit_ledger(run, items, manifest, stage, status, freeze_sha, training)
    gates = gate_audit(run, items, manifest, contrasts, records)
    scored = natural_result(run, records, items, test, manifest["timing"], stage, freeze_sha, counts, attempts)
    return audit | {"freeze_sha256": freeze_sha, "frozen_files_verified": frozen_n, "question_rule_source_sha256": route_sha,
                    "training": training, "gates": gates, "qualified_record_payload_sha256": witness,
                    "actual_measured_single_encode_requests": len(records), "result": scored,
                    "source_limitations": "Audit replays the reported scalar gap arithmetic and provenance. Full logits and regional tensors are not persisted."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-bytes", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = full_audit(run) if args.full else data_audit(run, args.source_bytes)
    folder = run / "analysis"
    folder.mkdir(exist_ok=True)
    path = folder / ("independent_audit.json" if args.full else "independent_data_audit.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
