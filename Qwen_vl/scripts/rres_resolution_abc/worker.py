"""Run the three whole-image views through the historical Qwen2.5-VL runtime."""

from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
from itertools import permutations
import os
from pathlib import Path
import sys
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, UPSTREAM, read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


ARMS = ("A", "B", "C")
ARM_ORDERS = tuple(permutations(ARMS))
NATURAL_CAP, TIMING_CAP, TIMING_REPEATS = 2048, 16, 2
POST_LOAD_SECONDS = 3600
EXPECTED = {"gate": 12, "warmup": 3, "timing": 72, "qa": 849}
IDENTITY_FIELDS = (
    "text", "output_token_ids", "generated_tokens", "input_ids_sha256", "image_grid_thw",
    "initial_visual_tokens", "actual_keep_tokens", "original_prompt_tokens", "rendered_prompt",
    "min_pixels", "max_pixels",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(tensor):
    return digest(tensor.detach().cpu().contiguous().numpy().tobytes())


def grid_wh(grid):
    _, height, width = grid
    return width * 14, height * 14


def options(item, arm):
    if arm == "A":
        return {"min_pixels": item["A_pixels"], "max_pixels": item["A_pixels"]}
    return {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}


def prepare_view(native_process, batch, item, arm, bicubic):
    if arm == "B":
        message = batch[0][0]
        image, question = message["content"]
        # This is the same image path, RGB conversion and first resize as A.
        batch = [[message | {"content": [image | options(item, "A"), question]}]]
    images, videos = native_process(batch)
    if images is None or len(images) != 1 or videos:
        raise ValueError("Expected one native image")
    source_view = images[0]
    grid = item["C_grid"] if arm == "C" else item["A_grid"]
    if source_view.size != grid_wh(grid) or source_view.mode != "RGB":
        raise ValueError(f"Unexpected native RGB size or mode: {item['id']}/{arm}")
    if arm == "B":
        delivered = source_view.resize(grid_wh(item["C_grid"]), resample=bicubic)
    else:
        delivered = source_view
    return ([delivered], videos), {
        "low": source_view if arm in ("A", "B") else None,
        "delivered": delivered,
    }


@contextmanager
def observe_view(engine, item, arm):
    initial = engine.process_vision_info
    audit = {}

    def prepare(batch):
        packet, views = prepare_view(initial, batch, item, arm, engine.Image.Resampling.BICUBIC)
        audit.update(views)
        return packet

    def observe_position_ids(_module, _args, kwargs):
        if "positions" not in audit:
            audit["positions"] = kwargs.get("position_ids")

    hook = engine.model.model.language_model.register_forward_pre_hook(observe_position_ids, with_kwargs=True)
    engine.process_vision_info = prepare
    try:
        yield audit
    finally:
        engine.process_vision_info = initial
        hook.remove()


def validation_ids(items):
    def area(item, arm):
        width, height = grid_wh(item[f"{arm}_grid"])
        return width * height

    by_c = sorted(items, key=lambda item: (-area(item, "C"), item["id"]))
    maximum_c = by_c[0]
    maximum_a = min(by_c[1:], key=lambda item: (-area(item, "A"), item["id"]))
    used = {maximum_c["id"], maximum_a["id"]}
    positive = sorted(
        (item for item in items if item["group"] == "high_only" and item["id"] not in used),
        key=lambda item: (area(item, "C"), item["id"]),
    )
    ordinary = [
        item for item in items if item["group"] == "ordinary" and item["id"] not in used
    ]
    # Use a native enlargement when available, in addition to the maximum grids.
    ordinary.sort(key=lambda item: (
        area(item, "C") <= item["source_wh"][0] * item["source_wh"][1],
        digest(f"abc-v1/gate/{item['id']}".encode()),
    ))
    return [maximum_c["id"], maximum_a["id"], positive[len(positive)//2]["id"], ordinary[0]["id"]]


def ordered(values, label):
    return sorted(values, key=lambda value: digest(f"abc-v1/{label}/{value}".encode()))


def inspect_manifest(run):
    manifest = read(run/"data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    timing = manifest["timing_ids"]
    if len(items) != 283 or len(manifest["items"]) != len(items):
        raise ValueError("Unexpected QA roster")
    if len(timing) != 12 or len({items[uid]["parent"] for uid in timing}) != 12:
        raise ValueError("Unexpected timing roster")
    if any(items[uid]["group"] != "ordinary" for uid in timing):
        raise ValueError("Timing requires ordinary parents")
    return items, timing


def cpu_gate(run, all_pixels=False):
    # Read the very same processor sources as Engine, without loading the model.
    runtime = (UPSTREAM/".runtime/python").resolve()
    sys.path.insert(0, str(runtime))
    import torch
    import transformers
    import qwen_vl_utils
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor

    if any(not Path(module.__file__).resolve().is_relative_to(runtime)
           for module in (transformers, qwen_vl_utils)):
        raise RuntimeError("CPU gate imported a different processor runtime")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU gate started with CUDA initialized")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    items, _ = inspect_manifest(run)
    refs = read(run/"data/references.json")
    gate_ids = validation_ids(items.values())
    cases = []
    for uid in (ordered(items, "cpu") if all_pixels else gate_ids):
        item = items[uid]
        signatures = {}
        images = {}
        for arm in ARMS:
            message = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + item["image_path"], **options(item, arm)},
                {"type": "text", "text": item["prompt"]},
            ]}]
            rendered = processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
            (image_inputs, _), views = prepare_view(
                process_vision_info, [message], item, arm, Image.Resampling.BICUBIC,
            )
            packet = processor(text=rendered, images=image_inputs, padding=True, return_tensors="pt")
            no_resize = processor.image_processor(images=image_inputs, do_resize=False, return_tensors="pt")
            grid = item["A_grid"] if arm == "A" else item["C_grid"]
            if packet.image_grid_thw.tolist() != [grid] or packet.pixel_values.shape[0] != grid[1]*grid[2]:
                raise ValueError(f"Incorrect processor grid or patch count: {uid}/{arm}")
            if not (torch.equal(packet.image_grid_thw, no_resize.image_grid_thw)
                    and torch.equal(packet.pixel_values, no_resize.pixel_values)):
                raise ValueError(f"Processor changed final RGB samples by resizing: {uid}/{arm}")
            input_ids_sha = tensor_digest(packet.input_ids)
            if arm in ("A", "C"):
                ref = refs[uid][arm]
                if input_ids_sha != ref["input_ids_sha256"] or rendered != ref["rendered_prompt"]:
                    raise ValueError(f"CPU packet disagrees with historical prompt: {uid}/{arm}")
            images[arm] = views
            signatures[arm] = {
                "image_grid_thw": packet.image_grid_thw.tolist(),
                "pixel_values_shape": list(packet.pixel_values.shape),
                "input_ids_sha256": input_ids_sha,
                "attention_mask_sha256": tensor_digest(packet.attention_mask),
                "rendered_prompt_sha256": digest(rendered[0].encode()),
                "pixel_values_sha256": tensor_digest(packet.pixel_values),
                "input_delivered_rgb_sha256": digest(views["delivered"].tobytes()),
            }
        a, b, c = (signatures[arm] for arm in ARMS)
        if any(b[key] != c[key] for key in (
            "image_grid_thw", "pixel_values_shape", "input_ids_sha256",
            "attention_mask_sha256", "rendered_prompt_sha256",
        )):
            raise ValueError(f"Unequal B/C CPU interfaces: {uid}")
        low_sha = digest(images["B"]["low"].tobytes())
        if low_sha != a["input_delivered_rgb_sha256"]:
            raise ValueError(f"B started from different RGB than A: {uid}")
        if images["B"]["delivered"].tobytes() != images["A"]["delivered"].resize(
            grid_wh(item["C_grid"]), resample=Image.Resampling.BICUBIC,
        ).tobytes():
            raise ValueError(f"B differs from direct bicubic enlargement of A: {uid}")
        cases.append({"id": uid, "same_pack_as_do_resize_false": True,
                      "input_a_rgb_sha256": low_sha, "arms": signatures})
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU gate initialized CUDA")
    save(run/"cpu_gates.json", {
        "passed": True, "cuda_initialized": False, "case_count": len(cases),
        "gate_ids": gate_ids, "processor_origin": transformers.__file__,
        "vision_loader_origin": qwen_vl_utils.__file__, "cases": cases,
    })


class Study:
    def __init__(self, run, engine, gpu, monitor, journal, started):
        self.run = run
        self.engine = engine
        self.gpu = gpu
        self.monitor = monitor
        self.journal = journal
        self.items, self.timing = inspect_manifest(run)
        self.gate_ids = validation_ids(self.items.values())
        self.deadline = started + POST_LOAD_SECONDS

    def stage(self, name, **fields):
        status(self.run, name, count=self.journal.counts(), expected=EXPECTED, **fields)

    def request(self, uid, kind, arm, *, repeat=0, cap=NATURAL_CAP, forced=False):
        item = self.items[uid]
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            raise ValueError(f"Duplicate request: {key}")
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time()+self.deadline-time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            if time.perf_counter() >= self.deadline:
                raise TimeoutError("Post-load budget expired")
            attempt = self.journal.begin(key)
            try:
                with observe_view(self.engine, item, arm) as audit:
                    native = self.engine.answer(
                        item["image_path"], item["prompt"], variant="full", **options(item, arm),
                        max_new_tokens=cap, force_length=forced, deadline=self.deadline,
                        gate_mode=kind == "gate", return_first_logits=kind == "gate",
                    )
                after = self.monitor.sample()
                position_ids = audit.get("positions")
                if position_ids is not None and native["runtime"]["prefill"]["position_ids"] is None:
                    native["runtime"]["prefill"]["position_ids"] = {
                        "shape": list(position_ids.shape), "dtype": str(position_ids.dtype),
                        "sha256": tensor_digest(position_ids),
                    }
                logits = native.pop("first_logits_cpu", None)
                low, delivered = audit.get("low"), audit.get("delivered")
                payload = {
                    "id": uid, "dataset": item["dataset"], "parent": item["parent"],
                    "native": native, "elapsed_ms": native["elapsed_ms"],
                    "resource": self.monitor.competition(before["unix"], after["unix"]),
                    "input_a_rgb_sha256": digest(low.tobytes()) if low is not None else None,
                    "input_delivered_rgb_sha256": digest(delivered.tobytes()) if delivered is not None else None,
                }
                if logits is not None:
                    payload["first_logits_sha256"] = tensor_digest(
                        logits.contiguous().view(self.engine.torch.uint8),
                    )
                    payload["first_logits_finite"] = bool(self.engine.torch.isfinite(logits).all())
            except BaseException as error:
                self.journal.finish(attempt, key, item,
                                    {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, payload, "returned_unvalidated", False)

            grid = item["A_grid"] if arm == "A" else item["C_grid"]
            tokens = grid[1] * grid[2] // 4
            valid = (
                native["status"] == "complete" and not native["deadline_exceeded_on_return"]
                and native["runtime_integrity"] and all(native["runtime_integrity"].values())
                and 0 < native["generated_tokens"] <= cap and (not forced or native["generated_tokens"] == cap)
                and native["image_grid_thw"] == [grid] and native["pixel_values_shape"][0] == tokens * 4
                and native["initial_visual_tokens"] == native["actual_keep_tokens"] == tokens
                and native["source_image_size"] == item["source_wh"] and native["prompt"] == item["prompt"]
                and position_ids is not None and native["elapsed_ms"] > 0
                and delivered is not None and delivered.size == grid_wh(grid)
            )
            if not valid:
                self.journal.mark_unqualified(attempt, "native_invalid")
                raise RuntimeError(f"Native interface or geometry failed: {key}")
            if forced and payload["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return payload
        raise RuntimeError(f"No uncontended fixed length request after three attempts: {key}")

    def gpu_gates(self):
        refs = read(self.run/"data/references.json")
        cpu = read(self.run/"cpu_gates.json")
        cpu_cases = {row["id"]: row["arms"] for row in cpu["cases"]}
        if not cpu["passed"] or cpu["gate_ids"] != self.gate_ids:
            raise RuntimeError("CPU and GPU gate rosters differ")
        cases = []
        for uid in self.gate_ids:
            results = {arm: self.request(uid, "gate", arm) for arm in ARMS}
            a, b, c = (results[arm]["native"] for arm in ARMS)
            checks = {
                "A_historical": all(a[key] == refs[uid]["A"][key] for key in IDENTITY_FIELDS),
                "C_historical": all(c[key] == refs[uid]["C"][key] for key in IDENTITY_FIELDS),
                "A_processor_rgb_is_B_source": (
                    results["A"]["input_delivered_rgb_sha256"] == results["B"]["input_a_rgb_sha256"]
                ),
                "ABC_RGB_matches_CPU_gate": all(
                    results[arm]["input_delivered_rgb_sha256"] == cpu_cases[uid][arm]["input_delivered_rgb_sha256"]
                    for arm in ARMS
                ),
                "BC_same_prompt_grid_and_ids": all(b[key] == c[key] for key in (
                    "input_ids_sha256", "image_grid_thw", "pixel_values_shape", "rendered_prompt",
                    "initial_visual_tokens", "actual_keep_tokens", "original_prompt_tokens",
                )),
                "BC_same_native_prefill_positions": (
                    b["runtime"]["prefill"] == c["runtime"]["prefill"]
                    and b["runtime"]["rope_deltas"] == c["runtime"]["rope_deltas"]
                ),
                "ABC_finite_logits": all(result.get("first_logits_finite", False) for result in results.values()),
            }
            cases.append({"id": uid, "checks": checks, "historical_A_fields": {
                key: a[key] == refs[uid]["A"][key] for key in IDENTITY_FIELDS
            }, "historical_C_fields": {key: c[key] == refs[uid]["C"][key] for key in IDENTITY_FIELDS}})
            passed = all(all(row["checks"].values()) for row in cases)
            save(self.run/"gpu_gates.json", {"passed": passed and len(cases) == len(self.gate_ids), "cases": cases})
            if not passed:
                raise RuntimeError(f"Historical reference or paired-interface gate failed: {uid}/{checks}")

    def stages(self):
        self.stage("gpu_gates")
        self.gpu_gates()
        self.stage("timing")
        warmup = self.gate_ids[-1]
        for arm in ARMS:
            self.request(warmup, "warmup", arm, cap=TIMING_CAP, forced=True)
        base_order = ordered(self.timing, "timing-block")
        for repeat in range(TIMING_REPEATS):
            block = list(enumerate(base_order))
            if repeat:
                block.reverse()
            for index, uid in block:
                arm_order = ARM_ORDERS[index % len(ARM_ORDERS)]
                if repeat:
                    arm_order = arm_order[::-1]
                for arm in arm_order:
                    self.request(uid, "timing", arm, repeat=repeat, cap=TIMING_CAP, forced=True)
                self.stage("timing", repeat=repeat)
        self.stage("qa")
        for index, uid in enumerate(ordered(self.items, "qa-block")):
            triplet = {}
            for arm in ARM_ORDERS[index % len(ARM_ORDERS)]:
                triplet[arm] = self.request(uid, "qa", arm)
            a, b, c = (triplet[arm] for arm in ARMS)
            if a["input_delivered_rgb_sha256"] != b["input_a_rgb_sha256"] or any(
                b["native"][key] != c["native"][key] for key in (
                    "input_ids_sha256", "image_grid_thw", "pixel_values_shape", "rendered_prompt",
                )
            ) or (b["native"]["runtime"]["prefill"]["position_ids"]
                  != c["native"]["runtime"]["prefill"]["position_ids"]):
                raise ValueError(f"Paired interface drift: {uid}")
            if (index + 1) % 10 == 0:
                self.stage("qa", processed_questions=index+1)
        if self.journal.counts() != EXPECTED:
            raise ValueError(f"Incomplete output roster: {self.journal.counts()}")
        return self.journal.counts()


def execute(run):
    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        journal = Journal(run/"requests.sqlite")
        journal.put("freeze_sha256", freeze, immutable=True)
        if journal.attempt_count():
            raise ValueError("Use a fresh run directory; existing raw attempts were preserved")
        gpu = GPU()
        monitor = Monitor(gpu, run/"resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", freeze_sha256=freeze, expected=EXPECTED)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run/"runtime.json", engine.metadata)
        count = Study(run, engine, gpu, monitor, journal, started).stages()
        status(run, "complete", count=count, expected=EXPECTED,
               post_load_seconds=time.perf_counter()-started, exit_code=0)
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc(),
               count=journal.counts() if journal is not None else {}, exit_code=1)
        raise
    finally:
        if monitor is not None:
            monitor.close()
        if journal is not None:
            journal.close()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--cpu-gate", action="store_true")
    cli.add_argument("--all-cpu-pixels", action="store_true")
    args = cli.parse_args()
    run_path = args.run.resolve()
    if args.cpu_gate:
        cpu_gate(run_path, args.all_cpu_pixels)
    else:
        execute(run_path)
