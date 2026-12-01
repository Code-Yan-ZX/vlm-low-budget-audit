"""Run one bounded same-pixel attention head transplant diagnostic."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .runtime import Transplant


RUN = ROOT / "Qwen_vl/outputs/rres_head_transplant/run_20261125"
LAYERS = HEADS = 28
NATURAL_CAP = 2048
HOLDOUT_COUNT = 640
POST_LOAD_SECONDS = 3600
ROLE_COUNTS = {"smoke": 1, "discovery": 36, "confirmation": HOLDOUT_COUNT}
HEAD_COORDINATES = {(layer, head) for layer in range(LAYERS) for head in range(HEADS)}


def random_match(selected):
    occupied = {(row["layer"], row["head"]) for row in selected}
    random = []
    for index, row in enumerate(selected):
        layer = row["layer"]

        def control_order(head):
            return hashlib.sha256(f"rres-head-transplant-20261125/random/{index}/{layer}/{head}".encode()).digest()

        head = min((head for head in range(HEADS) if (layer, head) not in occupied), key=control_order)
        occupied.add((layer, head))
        random.append({"layer": layer, "head": head})
    return random


def rank_heads(scans):
    if len(scans) != 24:
        raise ValueError(f"Expected 24 strict repair scans, received {len(scans)}")
    gains = defaultdict(list)
    for row in scans:
        index = {(head["layer"], head["head"]): head for head in row["heads"]}
        if len(row["heads"]) != len(HEAD_COORDINATES) or index.keys() != HEAD_COORDINATES:
            raise ValueError(f"Incomplete head scan: {row['sample_id']}")
        for coordinate, entry in index.items():
            layer, _ = coordinate
            reference = row["by_layer"][str(layer)]["packed_native"]["margin"]
            gain = entry["margin"] - reference
            if not math.isfinite(gain):
                raise ValueError(f"Non-finite scan: {row['sample_id']}/{coordinate}")
            gains[coordinate].append(gain)
    ordered = sorted(({
        "layer": layer, "head": head, "mean_margin_gain": math.fsum(values) / len(values),
        "positive_margin_count": sum(value > 0 for value in values),
    } for (layer, head), values in gains.items()),
        key=lambda row: (-row["mean_margin_gain"], row["layer"], row["head"]))
    top = ordered[:3]
    return {"selected": top, "random": random_match(top), "all_heads": ordered,
            "discovery_repair_count": len(scans), "discovery_repair_ids": [row["sample_id"] for row in scans]}


def validate_result(item, result, view):
    grid = item["A_grid" if view == "A" else "C_grid"]
    budget = item["A_pixels" if view == "A" else "C_pixels"]
    tokens = grid[1] * grid[2] // 4
    if not (result["status"] == "complete" and not result["deadline_exceeded_on_return"]
            and result["runtime_integrity"] and all(result["runtime_integrity"].values())
            and 0 < result["generated_tokens"] <= NATURAL_CAP
            and result["image_grid_thw"] == [grid]
            and result["pixel_values_shape"][0] == tokens * 4
            and result["initial_visual_tokens"] == result["actual_keep_tokens"] == tokens
            and result["min_pixels"] == result["max_pixels"] == budget
            and result["source_image_size"] == item["source_wh"]
            and result["prompt"] == item["prompt"]
            and result["rgb_sha256"] == item["expected_rgb_sha256"][view]):
        raise ValueError(f"Invalid stock inference or RGB on {item['id']}/{view}")


def validate_history(uid, native, teacher, reference):
    for arm, current in (("A", native), ("B", teacher)):
        for key in ("text", "output_token_ids", "rendered_prompt", "image_grid_thw", "input_ids_sha256",
                    "actual_keep_tokens"):
            if key in reference[arm] and current[key] != reference[arm][key]:
                raise ValueError(f"Historical replay differs at {uid}/{arm}/{key}")


def output_rows(item, pair, calls, answers, stratum=None):
    role = "holdout" if item["role"] == "confirmation" else item["role"]
    rows = []
    for arm, result, coordinate in calls:
        row = {
            "sample_id": item["id"], "parent_id": item["parent"], "role": role, "arm": arm,
            "answer": result["text"], "answers": answers, "output_token_ids": result["output_token_ids"],
            "no_divergence": not pair.divergent, "prefix_length": len(pair.prefix), "prefix_ids": pair.prefix,
            "native_branch_id": pair.native_token, "teacher_branch_id": pair.teacher_token,
            "elapsed_s": result["elapsed_seconds"] if coordinate is None or pair.divergent else 0.0,
            "physical_generation": coordinate is None or pair.divergent,
            "truncated": result["truncated"], "stopped_on_eos": result["stopped_on_eos"],
            "visual_tokens": result["actual_keep_tokens"],
            "rgb_sha256": result["rgb_sha256"], "historical_stratum": stratum,
            "generation": result,
        }
        if coordinate is not None:
            row.update(layer=coordinate["layer"], head=coordinate["head"])
        rows.append(row)
    return rows


class Study:
    def __init__(self, run, runtime, gpu, monitor, started):
        self.run, self.runtime, self.gpu, self.monitor = run, runtime, gpu, monitor
        self.deadline = started + POST_LOAD_SECONDS
        self.roster = read(run / "data/manifest.json")["items"]
        self.refs = read(run / "data/references.json")
        self.targets = read(run / "data/targets_private.json")["targets"]
        self.count = Counter()
        if Counter(item["role"] for item in self.roster) != ROLE_COUNTS:
            raise ValueError("Manifest role counts differ from the protocol")
        if len({item["parent"] for item in self.roster}) != len(self.roster):
            raise ValueError("Manifest parents are duplicated")

    def phase(self, name, **extra):
        status(self.run, name, count=dict(self.count), **extra)

    def before_case(self):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Post-load budget exhausted")
        before = self.monitor.sample()
        if GPU.external(before):
            wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + remaining,
                       allow_ollama_unload=False)
            before = self.monitor.sample()
        return before["unix"]

    def prepare_pair(self, item):
        pair = self.runtime.prepare(item, self.deadline)
        append(self.run / "baselines.jsonl", {"sample_id": item["id"], "role": item["role"],
               "native": pair.native, "teacher": pair.teacher, "branch": pair.branch})
        for name, result in (("A", pair.native), ("B", pair.teacher)):
            validate_result(item, result, name)
        if item["id"] in self.refs:
            validate_history(item["id"], pair.native, pair.teacher, self.refs[item["id"]])
        if pair.native["rendered_prompt"] != pair.teacher["rendered_prompt"]:
            raise ValueError(f"Native and donor text templates differ: {item['id']}")
        return pair

    def smoke(self, item, ranking_case):
        checks = []
        for example, expected_zero in ((item, True), (ranking_case, False)):
            self.before_case()
            pair = self.prepare_pair(example)
            identity = self.runtime.patch(pair, [(14, 14)], self.deadline, source="native")
            donor = self.runtime.patch(pair, [(14, 14)], self.deadline)
            packed = self.runtime.scan(pair, self.deadline)
            packed_head = next(head for head in packed["heads"] if (head["layer"], head["head"]) == (14, 14))
            exact_gain = donor["patch"]["prediction"]["margin"] - packed["baseline_margin"]
            record = {
                "sample_id": example["id"], "prefix": pair.prefix,
                "native": pair.native, "teacher": pair.teacher, "self": identity, "patched": donor,
                "branch": pair.branch, "fixed_head_scan_audit": {
                    "coordinate": [14, 14], "exact_margin_gain": exact_gain,
                    "packed_margin_gain": packed_head["delta_margin"], "layer": packed["by_layer"]["14"],
                },
                "checks": {
                    "expected_prefix_position": pair.divergent and (not pair.prefix) == expected_zero,
                    "self_generation_identity": identity["output_token_ids"] == pair.native["output_token_ids"],
                    "self_logits_identity": identity["patch"]["branch_logits_equal_native"],
                    "patches_applied": identity["patch"]["applied"] and donor["patch"]["applied"],
                    "same_native_instruction_and_input": all(x["input_ids_sha256"] == pair.native["input_ids_sha256"]
                                                             for x in (identity, donor)),
                    "different_visual_token_count": pair.native["actual_keep_tokens"] != pair.teacher["actual_keep_tokens"],
                },
            }
            checks.append(record)
            save(self.run / "gpu_gates.json", checks)
            validate_result(example, identity, "A")
            validate_result(example, donor, "A")
            if not all(record["checks"].values()):
                raise ValueError(f"Head transplant interface gate failed: {example['id']}")
            self.count["gate_parents"] += 1

    def comparisons(self, item, pair, rank, start, *, ledger="qa.jsonl"):
        calls = [("native", pair.native, None), ("teacher", pair.teacher, None)]
        for mode in ("selected", "random"):
            for index, coordinate in enumerate(rank[mode]):
                if pair.divergent:
                    answer = self.runtime.patch(pair, [(coordinate["layer"], coordinate["head"])], self.deadline)
                else:
                    answer = pair.native
                calls.append((f"{mode}_{index}", answer, coordinate))
        rows = output_rows(item, pair, calls, self.targets[item["id"]]["answers"],
                           self.refs.get(item["id"], {}).get("stratum"))
        end = self.monitor.sample()["unix"]
        competition = self.monitor.competition(start, end)
        with (self.run / ledger).open("a", encoding="utf-8") as output:
            for row in rows:
                row["resource"] = competition
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        for arm, answer, coordinate in calls:
            if coordinate is not None:
                validate_result(item, answer, "A")
                if answer["input_ids_sha256"] != pair.native["input_ids_sha256"]:
                    raise ValueError(f"Patched request input differs: {item['id']}/{arm}")
        if ledger != "qa.jsonl":
            self.count["rosebud_calls"] += sum(row["physical_generation"] for row in rows)
            return
        self.count["qa_rows"] += len(rows)
        self.count["physical_qa_generations"] += sum(row["physical_generation"] for row in rows)
        self.count[f"{item['role']}_pairs"] += 1
        self.count["divergent_qa_pairs"] += pair.divergent

    def execute(self):
        groups = defaultdict(list)
        for item in self.roster:
            groups[item["role"]].append(item)
        repaired = [item for item in groups["discovery"] if self.refs[item["id"]]["A"]["score"] == 0
                    and self.refs[item["id"]]["B"]["score"] == 1]
        later = next(item for item in repaired if self.refs[item["id"]]["A"]["output_token_ids"][0]
                     == self.refs[item["id"]]["B"]["output_token_ids"][0]
                     and item["A_grid"] != item["C_grid"])
        self.phase("gpu_gates")
        self.smoke(groups["smoke"][0], later)
        self.phase("discovery_scan")
        scans = []
        for item in repaired:
            self.before_case()
            pair = self.prepare_pair(item)
            scan = self.runtime.scan(pair, self.deadline)
            scan.update(sample_id=item["id"], parent_id=item["parent"], prefix=pair.prefix,
                        native_branch_id=pair.native_token, teacher_branch_id=pair.teacher_token)
            append(self.run / "scans.jsonl", scan)
            scans.append(scan)
            self.count["discovery_scans"] += 1
            self.phase("discovery_scan")
        rank = rank_heads(scans)
        rank["scans_sha256"] = sha(self.run / "scans.jsonl")
        save(self.run / "ranking.json", rank)
        example = groups["smoke"][0]
        start = self.before_case()
        self.comparisons(example, self.prepare_pair(example), rank, start, ledger="rosebud.jsonl")
        for role in ("discovery", "confirmation"):
            self.phase(role, ranking_sha256=sha(self.run / "ranking.json"))
            for item in groups[role]:
                start = self.before_case()
                self.comparisons(item, self.prepare_pair(item), rank, start)
                if self.count[f"{role}_pairs"] % 5 == 0:
                    self.phase(role)
        return dict(self.count)


def operate(run):
    study = None
    monitor = None
    try:
        freeze = verify_freeze(run)
        gpu = GPU()
        status(run, "waiting_gpu", freeze_sha256=freeze)
        wait_clear(gpu, owner=-1, deadline=time.time() + 1800,
                   minimum_free_bytes=38 * 2**30, allow_ollama_unload=False)
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run / "runtime.json", engine.metadata)
        study = Study(run, Transplant(engine, cap=NATURAL_CAP), gpu, monitor, started)
        count = study.execute()
        status(run, "inference_complete", count=count, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc(),
               count=dict(study.count) if study else {}, exit_code=1)
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    operate(parser.parse_args().run.resolve())
