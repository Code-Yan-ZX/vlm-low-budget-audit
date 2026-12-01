"""Execute the frozen forty-image window mechanism panel after strict identity gates."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_patch_alignment.worker import FIXED_CAP, LOCK, NATURAL_CAP, input_path, rgb_sha, tensor_sha, watch_request
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .bridge import BLOCK, HIGH, bridge_attention, candidate, cumulative, partition


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_window_bridge/mechanism_20261127"
PREDECESSOR = OUTPUTS / "rres_axis_confirm/run_20261127/status.json"
BASELINE = "question_uniform118"
BRIDGE = {"window_identity": "identity", "window_horizontal": "horizontal", "window_vertical": "vertical"}
ARMS = (BASELINE, *BRIDGE)
EXPECTED = {"gate": 16, "restoration": 4, "warmup": 4, "qa": 160, "timing": 128}
FULL_ATTENTION_BLOCKS = [7, 15, 23, 31]
INTERFACE_FIELDS = ("input_ids_sha256", "rendered_prompt", "rgb_sha256", "image_wh", "image_grid_thw",
                    "actual_keep_tokens", "pixel_values_shape", "runtime", "visual_layout")
IDENTITY_FIELDS = (*INTERFACE_FIELDS, "first_logits_sha256", "embeddings_sha256", "output_token_ids", "text")


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        manifest = read(run / "data/manifest.json")
        schedule = read(run / "data/schedule.json")
        self.items = {item["id"]: item for item in manifest["items"]}
        self.gates, self.qa, self.timing = schedule["gate_ids"], schedule["qa_ids"], schedule["timing_ids"]
        self.qa_arms, self.timing_arms = schedule["qa_arms"], schedule["timing_arms_by_repeat"]
        if (manifest["counts"] != {"mechanism": 40, "gate": 4} or len(self.items) != 44 or len(manifest["items"]) != 44
                or len({item["parent"] for item in self.items.values()}) != 44
                or len(self.gates) != 4 or len(set(self.gates)) != 4 or len(self.qa) != 40 or len(set(self.qa)) != 40
                or len(self.timing) != 16 or len(set(self.timing)) != 16 or not set(self.timing) <= set(self.qa)
                or self.gates != manifest["gates"] or self.timing != manifest["timing"]
                or set(self.gates) & set(self.qa) or set(self.gates + self.qa) != self.items.keys()
                or any(self.items[uid]["role"] != "gate" for uid in self.gates)
                or any(self.items[uid]["role"] != "mechanism" for uid in self.qa)):
            raise ValueError("The forty-image mechanism and four independent gate rosters differ from protocol")
        if (self.stage["expected_counts"] != EXPECTED or self.stage["predecessor_status"] != str(PREDECESSOR)
                or not 0 < self.stage["seconds"] <= 900 or len(self.timing_arms) != 2
                or schedule["gate_arms"] != list(ARMS)
                or schedule["planned_request_counts"] != {key: EXPECTED[key] for key in ("gate", "qa", "timing")}):
            raise ValueError("Unexpected call cap, predecessor, or bounded schedule")
        for order, roster in ((self.qa_arms, self.qa), *((order, self.timing) for order in self.timing_arms)):
            if order.keys() != set(roster) or any(len(arms) != len(ARMS) or set(arms) != set(ARMS) for arms in order.values()):
                raise ValueError("A paired request roster omits, duplicates, or alters the preregistered arms")
        if len({tuple(self.items[uid]["geometry"][HIGH]["grid"]) for uid in self.gates}) != 4:
            raise ValueError("The independent gate fixtures must cover four actual window layouts")

    def preflight(self):
        runtime = UPSTREAM / ".runtime/python"
        sys.path.insert(0, str(runtime))
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

        if not Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime):
            raise ValueError("Expected the original pinned Qwen2.5-VL Transformers runtime")
        processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
        original_config = read(MODEL / "config.json")["vision_config"]
        if (original_config["depth"], original_config["patch_size"], original_config["spatial_merge_size"],
                original_config["window_size"], original_config["fullatt_block_indexes"]) != (
                32, 14, 2, 112, FULL_ATTENTION_BLOCKS):
            raise ValueError("The original visual geometry, RoPE locality or global attention stages changed")

        class StockWindowConfig:
            window_size, spatial_merge_size, spatial_merge_unit, patch_size = 112, 2, 4, 14

        checked, digests, layouts = {}, set(), set()
        for uid, item in self.items.items():
            path = input_path(item)
            digest = sha(path)
            if digest != item["image_sha256"] or digest in digests or candidate(item) != (HIGH, "horizontal"):
                raise ValueError(f"Changed or duplicated source or non-activated geometry: {uid}")
            digests.add(digest)
            with Image.open(path) as source:
                if list(source.size) != item["source_wh"]:
                    raise ValueError(f"Incorrect stock source dimensions for {uid}")
            geo = item["geometry"][HIGH]
            area = geo["pixels"]
            messages = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + str(path), "min_pixels": area, "max_pixels": area},
                {"type": "text", "text": item["prompt"]},
            ]}]
            rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info([messages])
            packet = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
            if len(images) != 1 or videos or packet.image_grid_thw.tolist() != [geo["grid"]]:
                raise ValueError(f"Actual stock processor grid differs from the source plan for {uid}")
            grid = tuple(packet.image_grid_thw[0].tolist())
            _, height, width = grid
            if packet.pixel_values.shape[0] != height * width or geo["tokens"] * 4 != height * width:
                raise ValueError(f"Vision processor patch count mismatch for {uid}")
            if grid not in layouts:
                stock, offsets = Qwen2_5_VisionTransformerPretrainedModel.get_window_index(
                    StockWindowConfig(), torch.tensor([grid]))
                expected = partition(height // 2, width // 2)
                if tuple(stock.tolist()) != expected.cells or sorted(set(offsets)) != cumulative(expected.lengths):
                    raise ValueError(f"Official window sizes or sequence differ at actual grid {grid}")
                layouts.add(grid)
            checked[uid] = {"rgb_sha256": rgb_sha(images[0]), "image_wh": list(images[0].size),
                            "visual_tokens": geo["tokens"], "grid": list(grid)}
        return {"preflight": "verified", "gates": self.gates, "qa": self.qa, "timing": self.timing,
                "expected_counts": EXPECTED, "verified_actual_grids": [list(grid) for grid in sorted(layouts)],
                "full_attention_blocks": FULL_ATTENTION_BLOCKS, "inputs": checked}


@contextmanager
def watch_visual_layout(vision, engine):
    records = {}
    with ExitStack() as stack:
        for index in (BLOCK, *FULL_ATTENTION_BLOCKS):
            def record(_module, _inputs, kwargs, index=index):
                if index in records:
                    raise ValueError(f"Vision block {index} executed twice in a single-image request")
                records[index] = {"attention_offsets": kwargs["cu_seqlens"].tolist(),
                                  "physical_rope_sha256": [tensor_sha(t, engine.torch)
                                                           for t in kwargs["position_embeddings"]]}

            handle = vision.blocks[index].register_forward_pre_hook(record, with_kwargs=True)
            stack.callback(handle.remove)
        yield records


class Study:
    def __init__(self, run, panel, preflight, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.preflight, self.engine = run, panel, preflight, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline
        self.vision = engine.model.model.visual
        self.gate_tensors = {}
        if len(self.vision.blocks) != 32 or self.vision.fullatt_block_indexes != FULL_ATTENTION_BLOCKS:
            raise ValueError("The real model's full-attention block configuration changed")

    def phase(self, name, **details):
        status(self.run, name, counts=self.journal.counts(), **details)

    def request(self, uid, arm, kind, repeat=0):
        item = self.panel.items[uid]
        gate = kind in ("gate", "restoration")
        forced = kind != "qa"
        cap = FIXED_CAP if forced else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        for _ in range(3):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("The window mechanism's bounded post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                start = time.perf_counter()
                stock, planned = candidate(item)
                if stock != HIGH or planned != "horizontal":
                    raise ValueError(f"Unexpected mechanism policy fallback: {uid}")
                geo = item["geometry"][stock]
                path = input_path(item)
                altered = (bridge_attention(self.vision, geo["grid"], BRIDGE[arm], check_native_layout=gate)
                           if arm in BRIDGE else nullcontext(None))
                probe = watch_visual_layout(self.vision, self.engine) if gate else nullcontext({})
                with altered as trace, probe as blocks, watch_request(self.engine, path, gate=gate) as capture:
                    engine_begin = time.perf_counter()
                    row = self.engine.answer(path, item["prompt"], variant="full", min_pixels=geo["pixels"],
                                             max_pixels=geo["pixels"], max_new_tokens=cap, deadline=self.deadline,
                                             force_length=forced, gate_mode=gate, return_first_logits=gate)
                    engine_end = time.perf_counter()
                total = time.perf_counter() - start
                after = self.monitor.sample()
                bootstrap = max(0., engine_end - engine_begin - row["elapsed_seconds"] - row["post_generation_audit_seconds"])
                offset = engine_begin - start + bootstrap
                for name in ("first_token_seconds", "first_logits_seconds"):
                    if row[name] is not None:
                        row["engine_" + name] = row[name]
                        row[name] += offset
                image = capture.get("image")
                slots = sum(text.count("<|vision_start|><|image_pad|><|vision_end|>") for text in (row["rendered_prompt"] or []))
                row.update(id=uid, parent=item["parent"], dataset=item["dataset"], role=item["role"], kind=kind,
                           arm=arm, repeat=repeat, action=stock, bridge=trace, visual_layout=blocks,
                           engine_elapsed_seconds=row["elapsed_seconds"], elapsed_seconds=total, elapsed_ms=1000 * total,
                           vision_calls=capture["vision_calls"], image_slots=slots,
                           rgb_sha256=rgb_sha(image) if image else None, image_wh=list(image.size) if image else None,
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if gate:
                    embeddings = capture["embeddings"].detach().cpu()
                    logits = row.pop("first_logits_cpu")
                    torch = self.engine.torch
                    row.update(embeddings_sha256=tensor_sha(embeddings, torch), first_logits_sha256=tensor_sha(logits, torch),
                               gate_finite=bool(torch.isfinite(embeddings).all() and torch.isfinite(logits).all()))
                    self.gate_tensors[kind, uid, arm] = (embeddings, logits)
            except BaseException as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            cpu = self.preflight["inputs"][uid]
            actual_bridge = (trace is None if arm == BASELINE else
                             trace["calls"] == trace["vision_calls"] == 1 and trace["grid_thw"] == geo["grid"])
            valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                     and all(row["runtime_integrity"].values()) and actual_bridge
                     and row["vision_calls"] == row["image_slots"] == 1
                     and row["image_grid_thw"] == [geo["grid"]] and row["rgb_sha256"] == cpu["rgb_sha256"]
                     and row["image_wh"] == cpu["image_wh"] and row["source_image_size"] == item["source_wh"]
                     and row["min_pixels"] == row["max_pixels"] == geo["pixels"]
                     and row["actual_keep_tokens"] == row["initial_visual_tokens"] == geo["tokens"]
                     and row["pixel_values_shape"][0] == 4 * geo["tokens"] and 0 < row["generated_tokens"] <= cap
                     and (not forced or row["generated_tokens"] == cap) and (not gate or row["gate_finite"]))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise RuntimeError(f"Actual single-encode stock interface failed: {key}")
            if row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return row
        raise RuntimeError(f"No uncontended request for {key}")

    def gates(self):
        evidence = {"passed": False, "items": {}}
        for uid in self.panel.gates:
            rows = {arm: self.request(uid, arm, "gate") for arm in ARMS}
            baseline = rows[BASELINE]
            identity = rows["window_identity"]
            restored = self.request(uid, BASELINE, "restoration")
            full_offsets = [0, 4 * baseline["actual_keep_tokens"]]
            counterfactuals = [rows[arm] for arm in ("window_horizontal", "window_vertical")]
            base_embeddings, base_logits = self.gate_tensors["gate", uid, BASELINE]
            identity_embeddings, identity_logits = self.gate_tensors["gate", uid, "window_identity"]
            checks = {
                "same_pixel_position_and_cache_interface": all(
                    row[key] == baseline[key] for row in rows.values() for key in INTERFACE_FIELDS),
                "identity_embeddings_logits_and_output_exact": all(identity[key] == baseline[key] for key in IDENTITY_FIELDS),
                "hook_restoration_exact": all(restored[key] == baseline[key] for key in IDENTITY_FIELDS),
                "four_full_attention_blocks_unchanged": all(baseline["visual_layout"][block]["attention_offsets"] == full_offsets
                                                               for block in FULL_ATTENTION_BLOCKS),
                "equal_window_count_lengths_and_allowed_pairs": all(
                    row["bridge"][key] == identity["bridge"][key] for row in counterfactuals
                    for key in ("window_count", "window_lengths_multiset", "query_key_pairs")),
                "both_axes_change_real_embeddings": len({row["embeddings_sha256"] for row in [baseline, *counterfactuals]}) == 3,
                "real_attention_preserves_each_patch_rope": all(
                    rows[arm]["bridge"]["exact_physical_rope"] for arm in BRIDGE),
            }
            evidence["items"][uid] = {"checks": checks, "identity_max_abs_diff": {
                "embeddings": float((base_embeddings.float() - identity_embeddings.float()).abs().max()),
                "first_logits": float((base_logits.float() - identity_logits.float()).abs().max()),
            }}
            save(self.run / "gpu_gates.json", evidence)
            if not all(checks.values()):
                raise RuntimeError(f"Strict BF16 window mechanism gate failed for {uid}: {checks}")
        evidence["passed"] = True
        save(self.run / "gpu_gates.json", evidence)

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat, orders in enumerate(self.panel.timing_arms):
            for index, uid in enumerate(self.panel.timing, 1):
                for arm in orders[uid]:
                    self.request(uid, arm, "timing", repeat)
                self.phase("timing", repeat=repeat, done=index, total=len(self.panel.timing))
        self.phase("qa")
        for index, uid in enumerate(self.panel.qa, 1):
            for arm in self.panel.qa_arms[uid]:
                self.request(uid, arm, "qa")
            self.phase("qa", done=index, total=len(self.panel.qa))
        if self.journal.counts() != EXPECTED:
            raise RuntimeError(f"Final journal count differs from the registered pair schedule: {self.journal.counts()}")


def predecessor_complete():
    return PREDECESSOR.is_file() and read(PREDECESSOR)["stage"] == "inference_complete"


def run_worker(run):
    if (run / "status.json").exists():
        raise FileExistsError("An earlier mechanism attempt already has durable state")
    try:
        digest = verify_freeze(run)
        panel = Panel(run)
        preflight = read(run / "cpu_preflight.json")
        if preflight["preflight"] != "verified" or preflight["inputs"].keys() != panel.items.keys():
            raise ValueError("The frozen CPU processor witness does not cover the full input roster")
        if not predecessor_complete():
            raise RuntimeError("The axis confirmation has not completed. Preserve the active GPU workload")
        with LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = GPU()
            status(run, "checking_gpu")
            wait_clear(gpu, owner=-1, deadline=time.time() + 20, allow_ollama_unload=False)
            journal = Journal(run / "requests.sqlite")
            monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
            monitor.thread.start()
            try:
                journal.put("freeze_sha256", digest, immutable=True)
                status(run, "model_loading")
                engine = Engine(MODEL, upstream_path=UPSTREAM)
                started = time.perf_counter()
                save(run / "runtime.json", engine.metadata)
                Study(run, panel, preflight, engine, gpu, monitor, journal, started + panel.stage["seconds"]).execute()
                status(run, "inference_complete", counts=journal.counts(), elapsed_post_load_s=time.perf_counter() - started)
            finally:
                monitor.close()
                journal.close()
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(Panel(args.run_dir.resolve()).preflight()), flush=True)
    else:
        run_worker(args.run_dir.resolve())
