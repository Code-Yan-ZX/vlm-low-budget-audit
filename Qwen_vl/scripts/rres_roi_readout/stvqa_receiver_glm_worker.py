"""Run a bounded cross-architecture ST-VQA three-arm replication on local GLM."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from inspect import getfile
from math import prod
from pathlib import Path
import random
import re
import time
import traceback
from types import SimpleNamespace

from scripts.rres_repair.common import append, read, save, sha, status
from scripts.rres_roi_readout.operational_worker import tensor_digest
from scripts.rres_roi_readout.stvqa_receiver_confirm_worker import build_pair


STUDY = "stvqa_receiver_glm_technical_20261202"
MODEL = Path("/data/models/modelscope/hub/models/ZhipuAI/GLM-4___1V-9B-Thinking")
PROOF_SHA256 = "bbce88e155f0d38140295c52f9af03aa442d153045d3219ed3bdb5975715ef8b"
ARMS = ("low_112", "src_112", "half_112")
SECONDS, MAX_NEW_TOKENS, REQUESTS = 1200, 1024, 12
DECODE = {"do_sample": True, "temperature": .8, "top_p": .6, "top_k": 2,
          "eos_token_id": [151329, 151336, 151338, 151348], "pad_token_id": 151329}
HF_VERSION, TORCH_VERSION = "4.57.3", "2.7.0+cu126"
LAYOUT_FIELDS = ("context_bf16_sha256", "input_ids_sha256", "attention_mask_sha256", "mrope_sha256", "mrope_delta_sha256")
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
UNFINISHED_THINK = re.compile(r"<think>.*\Z", re.DOTALL)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
BOX = re.compile(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", re.DOTALL)


def load_inputs(manifest, qwen, proof_path, model):
    if sha(proof_path) != PROOF_SHA256:
        raise ValueError("Expected the pre-outcome CU126 GLM CPU proof")
    proof = read(proof_path)
    qwen_receipt = qwen / "worker_preflight.json"
    expected = {entry["path"]: entry["sha256"] for entry in proof["inputs"]}
    for path in (manifest, qwen_receipt, qwen / "freeze.json"):
        if expected.get(str(path)) != sha(path):
            raise ValueError(f"The pre-outcome CPU proof does not bind {path}")
    config_files = [path for path in model.iterdir() if str(path) in expected]
    needed = {"config.json", "generation_config.json", "preprocessor_config.json", "chat_template.jinja",
              "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"}
    if set(path.name for path in config_files) < needed or any(sha(path) != expected[str(path)] for path in config_files):
        raise ValueError("The local GLM processor, tokenizer or checkpoint index changed")
    builder = qwen / "snapshot/Qwen_vl/scripts/rres_roi_readout/stvqa_receiver_confirm_worker.py"
    if expected[str(builder)] != sha(builder) or sha(getfile(build_pair)) != expected[str(builder)]:
        raise ValueError("Expected exact source-box and half sampling code from the Qwen experiment")
    for shard in proof["model_checkpoint_shard_stats"]:
        path = model / Path(shard["path"]).name
        stat = path.stat()
        if stat.st_size != shard["size"] or stat.st_mtime_ns != shard["mtime_ns"]:
            raise ValueError(f"Local GLM weight shard identity changed: {path}")
    if len(proof["model_checkpoint_shard_stats"]) != 4:
        raise ValueError("Expected exact four-shard local GLM checkpoint")

    plan = read(qwen_receipt)
    data = read(manifest)
    expected_rows = {row["id"]: row for row in proof["rows"]}
    items = {row["id"]: row for row in data["items"] if row["id"] in expected_rows}
    if (len(items) != len(expected_rows) or len(items) != 4 or len({item["parent"] for item in items.values()}) != 4
            or Counter(item["height_band"] for item in items.values()) != {"h00_06": 2, "h24_64": 2}
            or not plan["passed"] or plan["packed_replays"] != 512
            or data["roster_enrollment"] != "stvqa_receiver_confirm_20261202"):
        raise ValueError("Expected the four preselected fresh ST-VQA probe parents")
    for item in items.values():
        path = (manifest.parent / item["raw"]["path"]).resolve(strict=True)
        if (not path.is_relative_to(manifest.parent) or sha(path) != item["raw"]["sha256"]
                or expected.get(str(path)) != item["raw"]["sha256"]):
            raise ValueError("Original JPEG identity changed")
        item["raw_path"] = str(path)
        item["original_arms"] = item["arms"]
    return [items[row["id"]] for row in proof["rows"]], expected_rows, plan["resolved_arms"]


def make_processor(model):
    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.glm4v.modeling_glm4v import Glm4vModel

    if (transformers.__version__ != HF_VERSION or torch.__version__ != TORCH_VERSION
            or torch.version.cuda != "12.6"):
        raise RuntimeError("Expected the exact GLM CPU-verified CUDA 12.6 runtime")
    processor = AutoProcessor.from_pretrained(model, use_fast=True, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    if config.model_type != "glm4v" or config.vision_config.model_type != "glm4v_vision":
        raise ValueError("The selected checkpoint does not contain the pinned GLM visual encoder")
    return processor, config, torch, Glm4vModel


def tensor_identities(batch, position_ids, delta, torch):
    packed = batch.pixel_values.bfloat16()
    n = int(batch.image_grid_thw[0].prod())
    return {"context_bf16_sha256": tensor_digest(packed[:n], torch),
            "roi_bf16_sha256": tensor_digest(packed[n:], torch),
            "input_ids_sha256": tensor_digest(batch.input_ids, torch),
            "attention_mask_sha256": tensor_digest(batch.attention_mask, torch),
            "mrope_sha256": tensor_digest(position_ids, torch), "mrope_delta_sha256": tensor_digest(delta, torch)}


def cpu_input(item, arm, evidence, qwen, processor, config, torch, model_class):
    images = build_pair(item, arm)
    rgbs = [sha256(image.tobytes()).hexdigest() for image in images]
    if rgbs != evidence["rgb_sha256"] or rgbs != [view["rgb_sha256"] for view in qwen["views"]]:
        raise ValueError(f"Frozen Qwen and GLM physical crops differ at {item['id']}/{arm}")
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
    batch = processor(images=images, text=prompt, return_tensors="pt")
    pos, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                            image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    observed = {"grid_thw": batch.image_grid_thw.tolist(), "visual_k": int((batch.input_ids == config.image_token_id).sum()),
                "packed_vision_rows": len(batch.pixel_values), "rgb_sha256": rgbs,
                **tensor_identities(batch, pos, delta, torch)}
    if (observed["grid_thw"] != qwen["grid_thw"] or observed["grid_thw"][1] != [1, 8, 8]
            or observed["visual_k"] != qwen["actual_visual_k"]
            or any(value != evidence[key] for key, value in observed.items())):
        raise ValueError(f"Stock GLM processor or receiving identity changed at {item['id']}/{arm}")
    return batch, observed


def frozen_seed(parent):
    return int.from_bytes(sha256(f"{STUDY}/seed/{parent}".encode()).digest()[:4], "big")


def preflight(items, proofs, qwen, processor_runtime, manifest, proof_path, run):
    rows = {}
    for item in items:
        uid = item["id"]
        arms = {arm: cpu_input(item, arm, proofs[uid]["arms"][arm], qwen[uid][arm], *processor_runtime)[1]
                for arm in ARMS}
        if (any(len({arm[key] for arm in arms.values()}) != 1 for key in LAYOUT_FIELDS)
                or len({arm["roi_bf16_sha256"] for arm in arms.values()}) != len(ARMS)):
            raise ValueError(f"The GLM crop cases differ outside the deliberately manipulated ROI at {uid}")
        rows[uid] = {"parent": item["parent"], "height_band": item["height_band"],
                     "seed": frozen_seed(item["parent"]), "arms": arms}
    receipt = {"passed": True, "study_kind": STUDY, "parents": len(items), "expected_counts": {"qa": REQUESTS},
               "manifest_sha256": sha(manifest), "proof_sha256": sha(proof_path), "rows": rows,
               "cpu_replays": REQUESTS, "gpu_requests": 0, "training": False, "native_decode": DECODE,
               "max_new_tokens": MAX_NEW_TOKENS}
    target = run / "worker_preflight.json"
    if target.exists():
        raise FileExistsError(f"Preserving the original CPU preflight {target}")
    save(target, receipt)


def extract_answer(text):
    outside_think = UNFINISHED_THINK.sub("", THINK.sub("", text)).strip()
    match = ANSWER.search(outside_think)
    if "<answer>" in outside_think and match is None:
        return "", False, True, outside_think.split("<answer>", 1)[1].strip()
    answer = match.group(1).strip() if match else outside_think
    box = BOX.search(answer)
    if box:
        answer = box.group(1).strip()
    return answer, match is not None, not bool(answer), ""


def generate(model, processor, torch, item, arm, batch, expected, seed, deadline, *, max_new_tokens=MAX_NEW_TOKENS):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Deadline(StoppingCriteria):
        triggered = False

        def __call__(self, input_ids, scores, **kwargs):
            del scores, kwargs
            self.triggered = time.perf_counter() >= deadline
            return torch.full((input_ids.shape[0],), self.triggered, device=input_ids.device, dtype=torch.bool)

    rule = Deadline()
    visual, prefill = [], {}

    def observe_vision(module, args, kwargs):
        del module
        pixels = args[0] if args else kwargs["hidden_states"]
        grid = kwargs["grid_thw"] if "grid_thw" in kwargs else args[1]
        visual.append((pixels.detach(), grid.detach()))

    def observe_prefill(module, args, kwargs):
        del module, args
        if not prefill:
            prefill["positions"] = kwargs["position_ids"].detach()
            prefill["attention_mask"] = kwargs["attention_mask"].detach()
            prefill["cache_begins_at_zero"] = int(kwargs["cache_position"][0]) == 0

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    moved = batch.to(model.device)
    moved.pop("token_type_ids", None)
    torch.cuda.reset_peak_memory_stats(model.device)
    start = time.perf_counter()
    with (model.model.visual.register_forward_pre_hook(observe_vision, with_kwargs=True),
          model.model.language_model.register_forward_pre_hook(observe_prefill, with_kwargs=True),
          torch.inference_mode()):
        generated = model.generate(**moved, max_new_tokens=max_new_tokens,
                                   stopping_criteria=StoppingCriteriaList([rule]))
    torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - start
    ids = generated[0][moved.input_ids.shape[-1]:].detach().cpu().tolist()
    raw = processor.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    visible = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    answer, tagged, absent, partial_visible = extract_answer(visible)
    actual_layout = {}
    if len(visual) == 1 and prefill:
        pixels, grid = visual[0]
        actual = SimpleNamespace(pixel_values=pixels, image_grid_thw=grid,
                                 input_ids=moved.input_ids, attention_mask=prefill["attention_mask"])
        actual_layout = tensor_identities(actual, prefill["positions"], model.model.rope_deltas, torch)
    grids = visual[0][1].tolist() if len(visual) == 1 else []
    integrity = {"one_actual_vision_forward": len(visual) == 1, "actual_vision_grid_matches_frozen": grids == expected["grid_thw"],
                 "actual_packed_vision_rows_match_frozen": len(visual) == 1 and len(visual[0][0]) == expected["packed_vision_rows"],
                 "actual_prefill_begins_at_zero": prefill.get("cache_begins_at_zero") is True,
                 "actual_full_context_roi_mask_and_mrope_match": all(actual_layout.get(key) == expected[key]
                                                                    for key in (*LAYOUT_FIELDS, "roi_bf16_sha256")),
                 "generation_nonempty": bool(ids)}
    ended = bool(ids and ids[-1] in DECODE["eos_token_id"])
    cap_hit = len(ids) >= max_new_tokens
    deadline_hit = rule.triggered or time.perf_counter() > deadline
    return {"status": "deadline_interrupted" if deadline_hit else "complete", "kind": "qa",
            "id": item["id"], "parent": item["parent"], "height_band": item["height_band"], "arm": arm, "seed": seed,
            "answer": answer, "raw_generation_text": raw, "generated_token_ids": ids, "generated_tokens": len(ids),
            "visible_answer_tokens": len(processor.tokenizer.encode(answer, add_special_tokens=False)) if answer else 0,
            "matched_answer_tag": tagged, "answer_absent": absent, "partial_visible_answer": partial_visible,
            "eos_reached": ended, "truncated": bool(deadline_hit or (cap_hit and not ended)),
            "cap_reached": cap_hit, "elapsed_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
            "vision_calls": len(visual), "grids": grids, "visual_k": expected["visual_k"], "actual_layout": actual_layout,
            "rgb_sha256": expected["rgb_sha256"], "runtime_integrity": integrity}


def execute(args, items, proofs, qwen, processor_runtime, run):
    from transformers import Glm4vForConditionalGeneration

    from scripts.hawk_full.resources import GPU

    receipt_path = run / "worker_preflight.json"
    receipt = read(receipt_path)
    if (not receipt["passed"] or receipt["manifest_sha256"] != sha(args.manifest)
            or receipt["proof_sha256"] != sha(args.proof) or receipt["study_kind"] != STUDY
            or receipt["max_new_tokens"] != MAX_NEW_TOKENS or receipt["native_decode"] != DECODE
            or receipt["expected_counts"] != {"qa": REQUESTS} or receipt["gpu_requests"] != 0
            or receipt["rows"].keys() != {item["id"] for item in items}):
        raise ValueError("Run is missing its exact CPU preflight")
    processor, _, torch, _ = processor_runtime
    progress = {"study_kind": STUDY, "counts": {"qa": 0}, "expected_counts": {"qa": REQUESTS}, "parents": len(items),
                "arms": ARMS, "manifest_sha256": sha(args.manifest), "worker_preflight_sha256": sha(receipt_path)}
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before GLM model loading")
        status(run, "loading", **progress)
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            local_files_only=True, trust_remote_code=False, output_loading_info=True,
        )
        model.eval().requires_grad_(False)
        torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Unexpected GLM checkpoint loading report: {loading}")
        if any(getattr(model.generation_config, key) != value for key, value in DECODE.items()):
            raise RuntimeError("The native documented GLM sampling config changed")
        save(run / "runtime.json", {"scope": "same-parent cross-architecture technical QA pilot", "training": False,
                                    "model_path": str(args.model), "transformers": HF_VERSION, "torch": TORCH_VERSION,
                                    "attn_implementation": "sdpa", "dtype": "bfloat16", "native_decode": DECODE,
                                    "max_new_tokens": MAX_NEW_TOKENS, "timing_comparable_to_qwen": False,
                                    "visible_count": "retokenize extracted answer without add_special_tokens",
                                    "worker_sha256": sha(Path(__file__)), "preflight_sha256": sha(receipt_path)})
        deadline = start + args.seconds
        for item in items:
            uid = item["id"]
            registered = receipt["rows"][uid]
            seed = frozen_seed(item["parent"])
            if registered["seed"] != seed:
                raise ValueError(f"Per-parent registered seed changed at {uid}")
            for arm in sorted(ARMS, key=lambda arm: sha256(f"{STUDY}/{uid}/{arm}".encode()).digest()):
                if time.perf_counter() >= deadline:
                    raise TimeoutError("Registered GLM post-load envelope expired")
                batch, identities = cpu_input(item, arm, proofs[uid]["arms"][arm], qwen[uid][arm], *processor_runtime)
                if identities != registered["arms"][arm]:
                    raise ValueError(f"Registered GLM preflight differs at {uid}/{arm}")
                row = generate(model, processor, torch, item, arm, batch, identities, seed, deadline)
                append(run / "requests.jsonl", row)
                if row["status"] != "complete":
                    raise TimeoutError(f"Post-load envelope interrupted GLM at {uid}/{arm}")
                if not all(row["runtime_integrity"].values()):
                    raise RuntimeError(f"Single-encode or actual GLM input gate failed at {uid}/{arm}")
                progress["counts"]["qa"] += 1
                status(run, "qa", **progress, current={"id": uid, "arm": arm})
        status(run, "complete", **progress, post_load_seconds=time.perf_counter() - start)
    except BaseException as error:
        status(run, "failed", **progress, traceback=traceback.format_exc(), error=repr(error))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "qwen-run", "proof", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= SECONDS:
        parser.error("--seconds must be in (0,1200]")
    for key in ("manifest", "qwen_run", "proof", "model"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    run = args.run_dir.resolve()
    if (run / "requests.jsonl").exists():
        raise FileExistsError("Preserving the previous GLM pilot attempt")
    items, proofs, qwen = load_inputs(args.manifest, args.qwen_run, args.proof, args.model)
    processor_runtime = make_processor(args.model)
    if args.preflight:
        preflight(items, proofs, qwen, processor_runtime, args.manifest, args.proof, run)
    else:
        execute(args, items, proofs, qwen, processor_runtime, run)


if __name__ == "__main__":
    main()
