"""Run a frozen single-image field-localization intervention on Qwen2.5-VL."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_breadth_20261124.worker import execute
from scripts.rres_repair.common import read, save, status

from .operator import ARMS, NATURAL_CAP, TIMING_CAP, TIMING_REPEATS, region_context


POST_LOAD_SECONDS = 900
SEED = 20261124


def order(values, role):
    return sorted(values, key=lambda value: hashlib.sha256(
        f"rres-field-localization/{role}/{value}".encode()).digest())


def tensor_hash(tensor, torch):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def common_interface(result):
    runtime = result["runtime"]
    return (result["image_grid_thw"], result["actual_keep_tokens"], result["input_ids_sha256"],
            result["vision_rgb_sha256"], result["original_prompt_tokens"],
            runtime["prefill"], runtime["prefill_cache_length"], runtime["rope_deltas"],
            runtime["cache_layers"])


class Study:
    def __init__(self, run, journal, gpu, monitor, engine):
        self.run, self.journal, self.gpu, self.monitor, self.engine = run, journal, gpu, monitor, engine
        self.deadline = time.perf_counter() + POST_LOAD_SECONDS
        self.inputs = read(run / "inputs.json")
        self.items = {item["id"]: item for item in self.inputs["items"]}
        self.partials = {}
        self.expected = {"gate": len(ARMS) * len(self.inputs["gates"]), "warmup": len(ARMS),
                         "timing": len(ARMS) * len(self.inputs["timing"]) * TIMING_REPEATS,
                         "qa": len(ARMS) * len(self.items)}
        save(run / "execution_plan.json", {"expected": self.expected, "arms": ARMS,
                                           "post_load_seconds": POST_LOAD_SECONDS})

    def phase(self, stage):
        status(self.run, stage, count=self.journal.counts(), expected=self.expected)

    def call(self, uid, arm, kind, repeat=0):
        gate, forced = kind == "gate", kind != "qa"
        cap = TIMING_CAP if forced else NATURAL_CAP
        item = self.items[uid]
        key = Journal.key(kind, item, arm, repeat, cap)
        existing = self.journal.db.execute(
            "SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key,
        ).fetchone()
        if existing:
            return json.loads(existing[0])
        for _ in range(3 if forced else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left,
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                started = time.perf_counter()
                with region_context(self.engine, item, arm, gate) as operator:
                    result = self.engine.answer(
                        item["image_path"], item["prompt"], variant="rres20", max_new_tokens=cap,
                        force_length=forced, gate_mode=gate, return_first_logits=gate,
                        deadline=self.deadline, seed=SEED,
                    )
                complete_ms = 1000 * (time.perf_counter() - started)
                after = self.monitor.sample()
                rgb = operator.pop("rgb")
                pixel_values = operator.pop("pixel_values")
                embeddings = operator.pop("vision_embeddings")
                vision_calls = operator.pop("vision_forward_calls")
                logits = result.pop("first_logits_cpu", None)
                if gate and logits is not None:
                    torch = self.engine.torch
                    result.update(first_logits_sha256=tensor_hash(logits, torch),
                                  first_logits_finite=bool(torch.isfinite(logits).all()),
                                  pixel_values_sha256=tensor_hash(pixel_values, torch),
                                  vision_embeddings_sha256=tensor_hash(embeddings, torch))
                result.update(id=uid, parent=item["parent"], dataset=item["dataset"],
                              arm_operator=operator, complete_wall_ms=complete_ms,
                              resource=self.monitor.competition(before["unix"], after["unix"]),
                              vision_forward_calls=vision_calls,
                              vision_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                              vision_rgb_size=list(rgb.size))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, result, "returned_unvalidated", False)
            _, h, w = item["image_grid_thw"][0]
            if not (result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                    and all(result["runtime_integrity"].values()) and 0 < result["generated_tokens"] <= cap
                    and (not forced or result["generated_tokens"] == cap)
                    and result["image_grid_thw"] == item["image_grid_thw"]
                    and result["actual_keep_tokens"] == result["initial_visual_tokens"] == item["visual_tokens"]
                    and result["vision_rgb_sha256"] == item["rres_rgb_sha256"]
                    and rgb.mode == "RGB" and rgb.size == (14 * w, 14 * h) and vision_calls == 1
                    and result["min_pixels"] == item["min_pixels"] and result["max_pixels"] == item["max_pixels"]
                    and (not item.get("input_ids_sha256")
                         or result["input_ids_sha256"] == item["input_ids_sha256"])
                    and all(value == 1 for value in operator["prefill_calls"].values())
                    and all(value == result["generated_tokens"] - 1 for value in operator["decode_calls"].values())
                    and (not gate or result.get("first_logits_finite") and operator["selected_edges_only"])):
                self.journal.mark_unqualified(attempt, "native_budget_or_operator_mismatch")
                raise RuntimeError(f"Native interface or operator mismatch for {key}")
            if forced and result["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return result
        raise RuntimeError(f"No uncontended fixed-length call for {key}")

    def gates(self):
        checks = {}
        for uid in self.inputs["gates"]:
            results = {arm: self.call(uid, arm, "gate") for arm in ARMS}
            stock = results["rres20"]
            by_arm = {}
            for arm, row in results.items():
                by_arm[arm] = {
                    "same_prefill_interface": common_interface(row) == common_interface(stock),
                    "same_decode_positions_and_cache_lengths": row["runtime"]["decode"] == stock["runtime"]["decode"]
                    and row["runtime"]["cache_sequence_length"] == stock["runtime"]["cache_sequence_length"],
                    "same_processor_tensor": row["pixel_values_sha256"] == stock["pixel_values_sha256"],
                    "same_vision_embeddings": row["vision_embeddings_sha256"] == stock["vision_embeddings_sha256"],
                    "same_first_logits_as_stock": row["first_logits_sha256"] == stock["first_logits_sha256"],
                    "same_fixed_16_tokens_as_stock": row["raw_generated_ids"] == stock["raw_generated_ids"],
                    "operator": row["arm_operator"],
                }
            checks[uid] = by_arm
            save(self.run / "gpu_gates.json", checks)
            required = ("same_prefill_interface", "same_decode_positions_and_cache_lengths",
                        "same_processor_tensor", "same_vision_embeddings")
            if not all(row[key] for row in by_arm.values() for key in required):
                raise RuntimeError(f"Native interface gate failed for {uid}")

    def stages(self):
        self.journal.put("qualified_arms", list(ARMS), immutable=True)
        self.phase("gpu_gates")
        self.gates()
        self.phase("warmup")
        for arm in ARMS:
            self.call(self.inputs["timing"][0], arm, "warmup")
        self.phase("timing")
        for repeat in range(TIMING_REPEATS):
            for uid in order(self.inputs["timing"], f"timing/{repeat}"):
                self.pair(uid, "timing", repeat)
            self.phase("timing")
        self.phase("qa")
        for uid in order(self.items, "qa"):
            self.pair(uid, "qa", 0)
            self.phase("qa")
        if self.journal.counts() != self.expected:
            raise RuntimeError("Request roster did not finish exactly")
        return ARMS

    def pair(self, uid, kind, repeat):
        rows = [self.call(uid, arm, kind, repeat) for arm in order(ARMS, f"{kind}/{uid}/{repeat}")]
        reference = common_interface(rows[0])
        if not all(common_interface(row) == reference for row in rows):
            raise RuntimeError(f"Fixed-budget pairing failed for {kind}/{uid}/{repeat}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    execute(parser.parse_args().run.resolve(), study_class=Study)
