"""Evaluate two standalone questions with fair same-grid visual reuse on one model."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_keep_where.runner import geometry as stock_geometry
from scripts.rres_patch_alignment.worker import FIXED_CAP, LOCK, NATURAL_CAP, tensor_sha
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .pair_data import ARMS, BASELINE, COUNTS, EXPECTED, HIGH, NATIVE, RUN, SHARED, TIMING_COUNTS
from .shared_cache import answer_pair, rgb_signature


AXIS = ROOT / "Qwen_vl/outputs/rres_axis_confirm/run_20261127"
WINDOW = ROOT / "Qwen_vl/outputs/rres_window_bridge/mechanism_20261127"
REFERENCE = "isolated_stock"
GATE_FIELDS = ("text", "output_token_ids", "input_ids_sha256", "image_grid_thw", "min_pixels", "max_pixels",
               "actual_keep_tokens", "rendered_prompt", "runtime", "first_logits_sha256", "packed_sha256",
               "embedding_sha256", "rgb_sha256", "logits_steps_sha256", "final_kv_sha256")


def actions(item, arm):
    stock = [HIGH if question_hints(q["question"])["text_readout"] else NATIVE for q in item["questions"]]
    if arm == BASELINE:
        return stock
    if arm == SHARED:
        return [HIGH if HIGH in stock else NATIVE] * 2
    raise ValueError(f"Unknown two-question arm: {arm}")


def reference_actions(item):
    alternatives = [set(pair) for pair in zip(*(actions(item, arm) for arm in ARMS), strict=True)]
    return [(question, action) for question, stock in zip(item["questions"], alternatives, strict=True)
            for action in sorted(stock)]


def input_options(item, action, kind, deadline):
    gate = kind in ("gate", "gate_reference")
    forced = kind != "qa"
    area = item["geometry"][action]["pixels"]
    pixel_args = ({"variant": "rres20"} if action == NATIVE else {"variant": "full", "min_pixels": area, "max_pixels": area})
    return pixel_args | {"max_new_tokens": FIXED_CAP if forced else NATURAL_CAP,
                         "force_length": forced, "deadline": deadline, "gate_mode": gate, "return_first_logits": gate}


def call_plan(item, arm, kind, deadline, resize):
    with Image.open(item["image_path"]) as image:
        dimensions = list(image.size)
    current = stock_geometry(dimensions, resize)
    if dimensions != item["source_wh"] or current != item["geometry"]:
        raise ValueError(f"Live source dimensions or stock geometry changed: {item['id']}")
    selected = actions(item, arm)
    same_grid = item["geometry"][selected[0]]["grid"] == item["geometry"][selected[1]]["grid"]
    return [{"image_path": item["image_path"], "prompt": q["prompt"],
             "options": input_options(item, action, kind, deadline), "keep_for_next": index == 0 and same_grid}
            for index, (q, action) in enumerate(zip(item["questions"], selected, strict=True))]


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        manifest = read(run / "data/manifest.json")
        self.schedule = read(run / "data/schedule.json")
        self.items = {item["id"]: item for item in manifest["items"]}
        self.gates, self.qa, self.timing = (self.schedule[name] for name in ("gates", "qa", "timing"))
        if (len(self.items) != 68 or len(manifest["items"]) != 68 or manifest["counts"] != COUNTS
                or len(set(self.gates)) != len(self.gates) or len(self.gates) != 4
                or len(set(self.qa)) != len(self.qa) or len(self.qa) != 64
                or len(set(self.timing)) != len(self.timing) or len(self.timing) != 16
                or self.gates != manifest["gates"] or self.timing != manifest["timing"]
                or set(self.gates).intersection(self.qa) or not set(self.timing) <= set(self.qa)
                or set(self.gates + self.qa) != self.items.keys()
                or Counter(self.items[uid]["stratum"] for uid in self.qa) != COUNTS
                or Counter(self.items[uid]["stratum"] for uid in self.timing) != TIMING_COUNTS
                or any(self.items[uid]["role"] != "gate" for uid in self.gates)
                or any(self.items[uid]["role"] != "mechanism" for uid in self.qa)
                or len({q["id"] for item in self.items.values() for q in item["questions"]}) != 136):
            raise ValueError("The frozen sixty-four couplets or four independent gates did not qualify")
        if (self.schedule["expected_counts"] != EXPECTED or self.stage["expected_counts"] != EXPECTED
                or self.stage["axis_status"] != str(AXIS / "status.json")
                or self.stage["window_status"] != str(WINDOW / "status.json")
                or not 0 < self.stage["seconds"] <= 900 or len(self.schedule["timing_arms"]) != 2
                or len({row["image_sha256"] for row in self.items.values()}) != 68):
            raise ValueError("The registered call and time caps or source identities changed")
        if ([self.items[uid]["stratum"] for uid in self.gates] != ["mixed", "mixed", "both_readout", "both_native"]
                or [self.items[uid]["questions"][0]["stock_action"] for uid in self.gates[:2]] != [NATIVE, HIGH]):
            raise ValueError("Gates must cover both mixed orders and both identical-grid actions")
        for order, roster in ((self.schedule["qa_arms"], self.qa),
                              *((order, self.timing) for order in self.schedule["timing_arms"])):
            if set(order) != set(roster) or any(sorted(pair) != sorted(ARMS) for pair in order.values()):
                raise ValueError("A paired execution order changed")

    def preflight(self):
        sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
        import torch
        from qwen_vl_utils import process_vision_info, smart_resize
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
        image_id = read(MODEL / "config.json")["image_token_id"]
        results = {}
        for uid, item in self.items.items():
            path = Path(item["image_path"])
            if not path.is_absolute() or sha(path) != item["image_sha256"] or len(item["questions"]) != 2:
                raise ValueError(f"A source photo or two-question menu changed: {uid}")
            plans = {arm: call_plan(item, arm, "timing", None, smart_resize) for arm in ARMS}
            if any(len(plan) != 2 or plan[1]["keep_for_next"] for plan in plans.values()):
                raise ValueError(f"Unexpected two-stage online plan for {uid}")
            if any(q["stock_action"] != (HIGH if question_hints(q["question"])["text_readout"] else NATIVE)
                   for q in item["questions"]):
                raise ValueError(f"The frozen strong question policy changed: {uid}")
            seen = {}
            for q, action in reference_actions(item):
                area = item["geometry"][action]["pixels"]
                messages = [[{"role": "user", "content": [
                    {"type": "image", "image": "file://" + str(path), "min_pixels": area, "max_pixels": area},
                    {"type": "text", "text": q["prompt"]},
                ]}]]
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                images, videos = process_vision_info(messages)
                packet = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
                geo = item["geometry"][action]
                count = packet.input_ids.eq(image_id).sum().item()
                if (not images or len(images) != 1 or videos or packet.image_grid_thw.tolist() != [geo["grid"]]
                        or count != geo["tokens"] or packet.pixel_values.shape[0] != 4 * count):
                    raise ValueError(f"Stock processor no longer matches the archived input: {q['id']}/{action}")
                signature = {"rgb_sha256": rgb_signature(images[0]), "packed_sha256": tensor_sha(packet.pixel_values, torch)}
                observed = seen.setdefault(action, signature)
                if signature != observed:
                    raise ValueError(f"Stock packed RGB depends on the question for {uid}/{action}")
            results[uid] = seen
        return {"verified": True, "photos": len(self.items), "gate_isolated_generations": sum(
            len(reference_actions(self.items[uid])) for uid in self.gates), "expected_counts": EXPECTED, "inputs": results}


@contextmanager
def inspect_gate(engine, *, steps=FIXED_CAP):
    """Observe packed pixels and actual visual rows delivered to the LLM prefill."""
    core = engine.model.model
    torch = engine.torch
    language = core.language_model
    original_process = engine.process_vision_info
    probes = []

    def process(batch):
        images, videos = original_process(batch)
        if images is None or len(images) != 1 or videos:
            raise ValueError("GPU identity gate requires one real stock image per question")
        probes.append({"rgb_sha256": rgb_signature(images[0]), "vision_body_calls": 0,
                       "language_forwards": 0, "logits_steps_sha256": []})
        return images, videos

    def model_input(_module, _args, kwargs):
        pixels = kwargs.get("pixel_values")
        if pixels is None:
            return
        current = probes[-1]
        if "packed_sha256" in current:
            raise ValueError("A question tried to pack two images in one prefill")
        current["packed_sha256"] = tensor_sha(pixels, torch)
        current["mask"] = kwargs["input_ids"][0].eq(engine.model.config.image_token_id)

    def vision_body(_module, _args, _output):
        probes[-1]["vision_body_calls"] += 1

    def language_input(_module, _args, kwargs):
        current = probes[-1]
        current["language_forwards"] += 1
        if "embedding_sha256" in current:
            return
        past = kwargs.get("past_key_values")
        initial_length = int(past.get_seq_length()) if past is not None else 0
        if initial_length or int(kwargs["cache_position"][0]) != 0:
            raise ValueError("Each real pair question must start its own empty language cache")
        embeds = kwargs["inputs_embeds"][0][current.pop("mask")]
        current["embedding_sha256"] = tensor_sha(embeds, torch)
        current["embedding_finite"] = bool(torch.isfinite(embeds).all())
        current["embedding_dtype"] = str(embeds.dtype)

    def language_output(_module, _args, output):
        current = probes[-1]
        if current["language_forwards"] == steps:
            cache = output.past_key_values
            if cache is None or not len(cache):
                raise ValueError("The last stock decode omitted its language KV cache")
            current["final_kv_sha256"] = sha256("/".join(tensor_sha(tensor, torch) for layer in cache
                                                            for tensor in layer).encode()).hexdigest()

    def model_logits(_module, _args, output):
        probes[-1]["logits_steps_sha256"].append(tensor_sha(output[0, -1], torch))

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "process_vision_info", new=process))
        stack.enter_context(core.register_forward_pre_hook(model_input, with_kwargs=True))
        stack.enter_context(core.visual.register_forward_hook(vision_body))
        stack.enter_context(language.register_forward_pre_hook(language_input, with_kwargs=True))
        stack.enter_context(language.register_forward_hook(language_output))
        stack.enter_context(engine.model.lm_head.register_forward_hook(model_logits))
        yield probes


def gate_payload(row, probe, torch):
    logits = row.pop("first_logits_cpu")
    if (not probe["embedding_finite"] or probe["embedding_dtype"] != "torch.bfloat16"
            or probe["language_forwards"] != FIXED_CAP or len(probe["logits_steps_sha256"]) != FIXED_CAP
            or not probe.get("final_kv_sha256")
            or logits is None or not torch.isfinite(logits).all()):
        raise ValueError("Real BF16 identity evidence contains a missing or invalid tensor")
    return probe | {"first_logits_sha256": tensor_sha(logits, torch)}


class Study:
    def __init__(self, run, panel, processor, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.processor, self.engine = run, panel, processor, engine
        self.gpu, self.monitor, self.journal, self.deadline = gpu, monitor, journal, deadline

    def phase(self, stage, **extra):
        status(self.run, stage, counts=self.journal.counts(), **extra)

    def qualify_question(self, item, action, result, proof, gate, forced):
        receipt = self.processor["inputs"][item["id"]][action]
        geo = item["geometry"][action]
        expected_cap = FIXED_CAP if forced else NATURAL_CAP
        slots = sum(text.count("<|vision_start|><|image_pad|><|vision_end|>") for text in result["rendered_prompt"])
        valid = (result["status"] == "complete" and not result["deadline_exceeded_on_return"]
                 and all(result["runtime_integrity"].values()) and slots == 1
                 and result["source_image_size"] == item["source_wh"] and result["image_grid_thw"] == [geo["grid"]]
                 and result["actual_keep_tokens"] == result["initial_visual_tokens"] == geo["tokens"]
                 and result["min_pixels"] == result["max_pixels"] == geo["pixels"]
                 and result["pixel_values_shape"][0] == 4 * geo["tokens"] and proof["rgb_sha256"] == receipt["rgb_sha256"]
                 and 0 < result["generated_tokens"] <= expected_cap
                 and (not forced or result["generated_tokens"] == expected_cap)
                 and (not gate or proof["packed_sha256"] == receipt["packed_sha256"]))
        if not valid:
            raise ValueError(f"Real input/decoding geometry differs from the frozen stock path: {item['id']}/{action}")

    def paired(self, item, arm, kind):
        gate = kind == "gate"
        context = inspect_gate(self.engine) if gate else nullcontext([])
        with context as traces:
            pair = answer_pair(self.engine, lambda: call_plan(item, arm, kind, self.deadline, self.engine.smart_resize))
        if gate and len(traces) != 2:
            raise ValueError("Expected two separate processor and language prefill traces")
        for index, (record, q, action) in enumerate(zip(pair["requests"], item["questions"], actions(item, arm), strict=True)):
            row, cached = record["request"], record["cache"]
            record.update(question_id=q["id"], action=action)
            if gate:
                record["gate"] = gate_payload(row, traces[index], self.engine.torch)
                if record["gate"]["vision_body_calls"] != cached["vision_encoder_calls"]:
                    raise ValueError("A claimed vision cache hit still ran the original visual body")
            self.qualify_question(item, action, row, cached | record.get("gate", {}), gate, kind != "qa")
            if (cached["image_feature_calls"] != 1 or cached["actual_grid"] != item["geometry"][action]["grid"]
                    or cached["vision_encoder_calls"] != int("vision_encoder" in row["stage_milliseconds"])):
                raise ValueError("Actual vision body execution does not match the per-question cache witness")
        expected = len({tuple(item["geometry"][action]["grid"]) for action in actions(item, arm)})
        if (pair["vision_encoder_calls"] != expected or bool(pair["peak_cached_bytes"]) != (expected == 1)
                or [row["cache"]["cache_hit"] for row in pair["requests"]] != [False, expected == 1]):
            raise ValueError(f"Wrong actual base/shared vision cost: {item['id']}/{arm}")
        return pair

    def isolated(self, item):
        records = []
        for question, action in reference_actions(item):
            with inspect_gate(self.engine) as traces:
                row = self.engine.answer(item["image_path"], question["prompt"],
                                         **input_options(item, action, "gate_reference", self.deadline))
            if len(traces) != 1:
                raise ValueError("One fresh standalone reference was required")
            proof = gate_payload(row, traces[0], self.engine.torch)
            self.qualify_question(item, action, row, proof, True, True)
            if proof["vision_body_calls"] != 1:
                raise ValueError("Standalone real reference did not execute vision once")
            records.append({"question_id": question["id"], "action": action, "request": row, "gate": proof})
        return {"references": records}

    def request(self, uid, arm, kind, repeat=0):
        item = self.panel.items[uid]
        key = Journal.key(kind, item, arm, repeat, NATURAL_CAP if kind == "qa" else FIXED_CAP)
        for _ in range(3):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("The shared-grid post-load budget expired")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                payload = self.isolated(item) if kind == "gate_reference" else self.paired(item, arm, kind)
                after = self.monitor.sample()
                payload.update(id=uid, parent=item["parent"], dataset=item["dataset"], kind=kind, arm=arm, repeat=repeat,
                               stratum=item["stratum"], resource=self.monitor.competition(before["unix"], after["unix"]))
            except BaseException as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, payload, "returned_unvalidated", False)
            if payload["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            return payload
        raise RuntimeError(f"No uncontended paired observation for {key}")

    def gates(self):
        receipt = {"passed": False, "items": {}}
        for uid in self.panel.gates:
            before_feature = self.engine.model.model.get_image_features
            before_process = self.engine.process_vision_info
            pairs = {arm: self.request(uid, arm, "gate") for arm in ARMS}
            restored = (self.engine.model.model.get_image_features == before_feature
                        and self.engine.process_vision_info == before_process)
            records = self.request(uid, REFERENCE, "gate_reference")["references"]
            standalone = {(r["question_id"], r["action"]): r["request"] | r["gate"] for r in records}
            checks = {"stock_methods_restored": restored}
            for arm, pair in pairs.items():
                checks[arm] = all((entry["request"] | entry["gate"])[key] ==
                                  standalone[entry["question_id"], entry["action"]][key]
                                  for entry in pair["requests"] for key in GATE_FIELDS)
            receipt["items"][uid] = {"checks": checks, "isolated_generations": len(records),
                                     "real_visual_calls": {arm: row["vision_encoder_calls"] for arm, row in pairs.items()}}
            save(self.run / "gpu_gates.json", receipt)
            if not all(checks.values()):
                raise RuntimeError(f"Strict independent-language or visual cache identity failed: {uid}/{checks}")
        receipt["passed"] = True
        save(self.run / "gpu_gates.json", receipt)

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        self.phase("timing")
        for arm in ARMS:
            self.request(self.panel.timing[0], arm, "warmup")
        for repeat, order in enumerate(self.panel.schedule["timing_arms"]):
            for index, uid in enumerate(self.panel.timing, 1):
                for arm in order[uid]:
                    self.request(uid, arm, "timing", repeat)
                self.phase("timing", repeat=repeat, done=index, total=len(self.panel.timing))
        self.phase("qa")
        for index, uid in enumerate(self.panel.qa, 1):
            for arm in self.panel.schedule["qa_arms"][uid]:
                self.request(uid, arm, "qa")
            self.phase("qa", done=index, total=len(self.panel.qa))
        if self.journal.counts() != EXPECTED:
            raise ValueError("The executed observation counts differ from the bounded family plan")


def predecessors_complete():
    axis, window = AXIS / "status.json", WINDOW / "status.json"
    return (axis.is_file() and read(axis)["stage"] == "inference_complete"
            and window.is_file() and read(window)["stage"] in ("inference_complete", "failed"))


def run_worker(run):
    if (run / "status.json").exists():
        raise FileExistsError("Preserving an earlier shared-grid GPU attempt")
    try:
        digest = verify_freeze(run)
        panel = Panel(run)
        processor = read(run / "cpu_preflight.json")
        if not processor["verified"] or processor["inputs"].keys() != panel.items.keys() or not predecessors_complete():
            raise ValueError("The processor receipt or previous A40 work has not reached the planned state")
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
                Study(run, panel, processor, engine, gpu, monitor, journal, started + panel.stage["seconds"]).execute()
                status(run, "inference_complete", counts=journal.counts(), elapsed_post_load_s=time.perf_counter()-started)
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
