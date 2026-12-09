"""Execute a frozen ten-parent stock Qwen3 source-position replication."""

from argparse import ArgumentParser
from collections import Counter
from inspect import getfile
from math import prod
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

from scripts.rres_budget_boundary import qwen3_collision as qwen3
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_preflight as inputs
from scripts.rres_roi_readout.stroke_filter_prepare import read_rgb


STUDY = "stvqa_source_lowfail_qwen3_position_transfer_20261202"
CPU_PIN = "722a43de18620a37b373c0f3347823f7252593847d48827659db0c0f483d0fea"
WINDOW_PIN = "82bda467a2e4b900e7d2be1e8543fb8a77eb135689b51861111c1b9ef80ed70c"
WINDOW_NAME = "cpu_source_lowfail_glm_window_20261202"
ARMS, LOW, OUTSIDE = inputs.ARMS, inputs.LOW, inputs.OUTSIDE
COUNTS = {"gate": 4, "qa": 40}
SECONDS = 360
REPLAY = tuple(key for key in qwen3.LOW_REPLAY if key not in {"crop_sha256", "crop_rgb_sha256", "resized_rgb_sha256"})


def load_panel(run):
    run_pin = verify_freeze(run)
    stage = read(run / "stage.json")
    prep = Path(stage["preparation"]).resolve(strict=True)
    window = Path(stage["selection_window"]).resolve(strict=True)
    manifest, proof = prep / "manifest.json", prep / "report.json"
    expected = read(proof)
    items = read(manifest)["items"]
    window_rows = read(window / "window.json")["rows"]
    if (verify_freeze(prep) != stage["preparation_freeze_sha256"] or stage["preparation_freeze_sha256"] != CPU_PIN
            or verify_freeze(window) != stage["window_freeze_sha256"] or stage["window_freeze_sha256"] != WINDOW_PIN
            or sha(manifest) != stage["manifest_sha256"] or sha(proof) != stage["processor_report_sha256"]
            or expected["manifest_sha256"] != stage["manifest_sha256"] or expected["window_freeze_sha256"] != WINDOW_PIN
            or expected["cpu_packs"] != 40 or expected["gpu_requests"] or expected["roi_visual_k"] != 16
            or stage["study_kind"] != STUDY or stage["training"] is not False or stage["expected_counts"] != COUNTS
            or stage["max_new_tokens"] != qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or stage["arms"] != list(ARMS) or len(items) != 10 or len({item["parent"] for item in items}) != 10
            or [item["id"] for item in items] != [row["id"] for row in expected["rows"]]
            or [item["id"] for item in items] != [row["id"] for row in window_rows]
            or stage["gate_fixtures"] != [[items[0]["id"], LOW], [items[-1]["id"], OUTSIDE]]):
        raise ValueError("The frozen Qwen3 panel or exact stock preprocessing receipt changed")
    return run_pin, stage, items, expected, window_rows


def qa_schedule(items, arms=ARMS):
    for item in items:
        shift = int(qwen3.source.crossover.digest_text(item["id"]), 16) % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            yield item["id"], arm


def stock_pack_images(images, text, processor, config, model_class, torch, *, local_visual_k=(16,)):
    """Preserve all supported native image slots and their separately registered costs."""
    image_slots = 1 + len(local_visual_k)
    if (len(images) != image_slots or any(
            image.mode != "RGB" or any(side < inputs.MERGE_SIDE or side % inputs.MERGE_SIDE for side in image.size)
            for image in images)):
        raise ValueError("Expected one stock context image and the configured native-multiple local images")
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": text})
    rendered = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                              add_generation_prompt=True)
    batch = processor(text=[rendered], images=list(images), images_kwargs={"do_resize": False}, return_tensors="pt")
    ids, mask = batch.input_ids, batch.attention_mask
    grids = [[1, image.height // inputs.PATCH_SIDE, image.width // inputs.PATCH_SIDE] for image in images]
    rows = [prod(grid) for grid in grids]
    context_rows = rows[0]
    cells = sum(rows) // 4
    slots = torch.nonzero(ids[0] == processor.image_token_id).flatten()
    if (batch.image_grid_thw.tolist() != grids or list(batch.pixel_values.shape) != [4 * cells, 1536]
            or tuple(count // 4 for count in rows[1:]) != local_visual_k
            or image_slots == 2 and local_visual_k == (16,) and grids[1] != [1, 8, 8]
            or ids.shape[0] != 1 or slots.numel() != cells
            or int((ids == config.vision_start_token_id).sum()) != image_slots or not bool((mask == 1).all())
            or rendered.count(processor.image_token) != image_slots):
        raise ValueError(f"The {image_slots} physical images did not produce the expected stock Qwen3 packet")
    mrope, delta = model_class.get_rope_index(SimpleNamespace(config=config), ids, batch.image_grid_thw,
                                              attention_mask=mask)
    bf16 = batch.pixel_values.bfloat16()
    receipt = {"image_grid_thw": grids, "actual_visual_k": cells, "image_slots": image_slots,
               "image_wh": [list(image.size) for image in images], "pixel_values_shape": list(bf16.shape),
               "packed_pixels_sha256": tensor_sha(bf16, torch), "roi_bf16_sha256": tensor_sha(bf16[context_rows:], torch),
               "context_bf16_sha256": tensor_sha(bf16[:context_rows], torch), "input_ids_sha256": tensor_sha(ids, torch),
               "attention_mask_sha256": tensor_sha(mask, torch), "prompt_sha256": qwen3.source.crossover.digest_text(text),
               "rendered_prompt_sha256": qwen3.source.crossover.digest_text(rendered), "same_prompt_tokens": int(ids.shape[1]),
               "text_prompt_tokens": int(ids.shape[1]) - cells, "visual_token_positions_sha256": tensor_sha(slots, torch),
               "cpu_mrope_position_ids_sha256": tensor_sha(mrope, torch), "cpu_mrope_deltas_sha256": tensor_sha(delta, torch),
               "rgb_sha256": [inputs.rgb_sha(image) for image in images]}
    return batch, receipt



def verify_stock_pack(item, arm, cpu, processor, config, model_class, torch):
    target = cpu[item["id"]][arm]
    images = [read_rgb(view) for view in item["arms"][arm]["views"]]
    local_visual_k = tuple(prod(grid) // 4 for grid in target["image_grid_thw"][1:])
    if target["image_slots"] == 2:
        packet, receipt = inputs.stock_pack(*images, item["prompt"], processor, config, model_class, torch)
    else:
        packet, receipt = stock_pack_images(images, item["prompt"], processor, config, model_class, torch,
                                            local_visual_k=local_visual_k)
    if receipt != target:
        raise RuntimeError(f"Live stock processor differs from the frozen {target['image_slots']}-image receipt "
                           f"at {item['id']}/{arm}")
    return packet, receipt


def initialize(expected):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    processor = qwen3.load_processor()
    runtime = qwen3.versions(processor)
    if runtime != expected["runtime"]:
        raise RuntimeError("The Qwen3 processor runtime differs from the frozen CPU pack")
    config = AutoConfig.from_pretrained(qwen3.MODEL, local_files_only=True)
    if config.vision_config.deepstack_visual_indexes != expected["qwen3_deepstack_visual_indexes"]:
        raise RuntimeError("The Qwen3 DeepStack indexes differ from the frozen checkpoint config")
    return processor, config, Qwen3VLModel, torch, runtime


def cpu_entrance(run, *, panel_loader=load_panel):
    _, stage, items, expected, _ = panel_loader(run)
    processor, config, model_class, torch, _ = initialize(expected)
    torch.set_num_threads(4)
    cpu = {row["id"]: row["arms"] for row in expected["rows"]}
    for item in items:
        for arm in stage["arms"]:
            verify_stock_pack(item, arm, cpu, processor, config, model_class, torch)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU entrance replay unexpectedly initialized CUDA")
    print(f"Frozen Qwen3 worker replayed all {len(items) * len(stage['arms'])} CPU packets", flush=True)


def execute(run, *, panel_loader=load_panel):
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use an independent Qwen3 inference run at {run}")
    run_pin, stage, items, expected, _ = panel_loader(run)
    arms = tuple(stage["arms"])
    study, target_counts, seconds = (stage[key] for key in ("study_kind", "expected_counts", "post_load_seconds"))
    processor, config, model_class, torch, runtime = initialize(expected)
    cpu = {row["id"]: row["arms"] for row in expected["rows"]}
    by_id = {item["id"]: item for item in items}
    counts, completed = Counter(), 0
    setup = {"study_kind": study, "freeze_sha256": run_pin, "parents": len(items), "expected_counts": target_counts,
             "preflight_gpu_requests": 0, "cpu_packs": expected["cpu_packs"], "training": False,
             "stage_sha256": sha(run / "stage.json")}
    status(run, "loading", **setup, counts={})
    try:
        from transformers import Qwen3VLForConditionalGeneration

        model, loading_info = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen3.MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True,
            output_loading_info=True, device_map={"": "cuda:0"})
        if any(loading_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Unexpected native Qwen3 checkpoint load: {loading_info}")
        model.eval().requires_grad_(False)
        if (model.model.visual.deepstack_visual_indexes != expected["qwen3_deepstack_visual_indexes"]
                or model.config._attn_implementation != "sdpa"):
            raise RuntimeError("The four native vision streams or attention implementation changed")
        torch.cuda.synchronize()
        save(run / "runtime.json", {**runtime, "model_source": getfile(type(model)), "dtype": "bfloat16",
                                    "attn_implementation": "sdpa", "natural_greedy": True, "training": False,
                                    "loading_info": loading_info, "max_new_tokens": qwen3.CAP,
                                    "deepstack_visual_indexes": model.model.visual.deepstack_visual_indexes})
        started = time.perf_counter()
        deadline = started + seconds

        def invoke(kind, uid, arm, repeat=None):
            row = {"id": uid, "parent": by_id[uid]["parent"], "arm": arm, "kind": kind, "repeat": repeat}
            try:
                packet, witness = verify_stock_pack(by_id[uid], arm, cpu, processor, config, model_class, torch)
                with torch.inference_mode():
                    row.update(qwen3.generate(model, processor, packet, witness, deadline, torch))
                row["status"] = "complete"
            except BaseException as error:
                append(run / "requests.jsonl", {**row, "status": "failed", "error": repr(error)})
                raise
            append(run / "requests.jsonl", row)
            counts[kind] += 1
            return row

        status(run, "gates", **setup, counts={})
        gates = {}
        for uid, arm in stage["gate_fixtures"]:
            first, second = (invoke("gate", uid, arm, repeat) for repeat in range(2))
            gate_result = qwen3.equal_fields(first, second, REPLAY)
            gates[uid] = {"arm": arm, "checks": gate_result}
            if not all(gate_result.values()):
                raise RuntimeError(f"The stock greedy replica changed inputs, features or output at {uid}/{arm}")
        save(run / "gpu_gates.json", {"passed": True, "count": counts["gate"], "checks": gates})
        status(run, "running", **setup, counts=dict(counts), completed_parents=0)
        for uid, arm in qa_schedule(items, arms):
            invoke("qa", uid, arm)
            if counts["qa"] % len(arms) == 0:
                completed += 1
                print(f"Qwen3 source positions {completed}/{len(items)} parents", flush=True)
                status(run, "running", **setup, counts=dict(counts), completed_parents=completed)
        if counts != target_counts:
            raise RuntimeError(f"Incomplete frozen QA or duplicate gates: {counts}")
        status(run, "complete", **setup, counts=dict(counts), completed_parents=completed,
               post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(counts), completed_parents=completed, error=repr(error),
               traceback=traceback.format_exc())
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    options = parser.parse_args()
    run = options.run_dir.resolve(strict=True)
    (cpu_entrance if options.preflight_only else execute)(run)


if __name__ == "__main__":
    main()
