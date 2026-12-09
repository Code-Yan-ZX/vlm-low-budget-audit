"""Run the frozen ten-parent, four-arm natural-position transfer on GLM-4.1V."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import prod
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_glm_preflight as physical
from scripts.rres_roi_readout import stvqa_receiver_glm_worker as glm
from scripts.rres_roi_readout.stroke_filter_prepare import read_rgb


STUDY = "stvqa_source_lowfail_glm_transfer_20261202"
ARMS = physical.ARMS
MAX_NEW_TOKENS = 2048
SECONDS = 1800
GENERATION = {"max_new_tokens": MAX_NEW_TOKENS, "native_decode": glm.DECODE}
COUNTS = {"qa": 40, "gate": 4}
WINDOW_PIN = "82bda467a2e4b900e7d2be1e8543fb8a77eb135689b51861111c1b9ef80ed70c"
PROOF_PIN = "b64dd8b0e1a6c5d0c603c465e7f7fc27318b13bf0c3dfcec8b262a1da7cf6b72"
REPLAY_FIELDS = ("generated_token_ids", "answer", "raw_generation_text", "actual_layout", "grids", "visual_k",
                 "rgb_sha256", "rendered_prompt_sha256", "answer_absent", "truncated", "cap_reached", "seed")


def order_key(value):
    return sha256(f"{STUDY}/{value}".encode()).digest()


def frozen_seed(parent):
    return int.from_bytes(order_key(f"seed/{parent}")[:4], "big")


def load_inputs(run):
    stage = read(run / "stage.json")
    window_dir, proof_dir, positions_dir, position_run = (
        Path(stage[key]) for key in ("window_dir", "proof_dir", "positions_dir", "position_run"))
    window_pin, proof_pin, positions_pin, run_pin = map(verify_freeze, (window_dir, proof_dir, positions_dir, position_run))
    window = read(window_dir / "window.json")
    processor_proof = read(proof_dir / "report.json")
    manifest = positions_dir / "manifest.json"
    historical = read(position_run / "analysis/report.json")
    if (window_pin != WINDOW_PIN or proof_pin != PROOF_PIN or window["study_kind"] != STUDY
            or window["glm_requests"] != 0 or window["training"] or stage["study_kind"] != STUDY or stage["training"]
            or window["glm_cpu_freeze_sha256"] != proof_pin or window["position_run_freeze_sha256"] != run_pin
            or window["position_ledger_sha256"] != historical["audit"]["ledger_sha256"]
            or historical["audit"]["run_freeze_sha256"] != run_pin
            or sha(position_run / "requests.jsonl") != window["position_ledger_sha256"]
            or read(position_run / "status.json")["stage"] != "complete"
            or processor_proof["checkpoint"] != str(glm.MODEL) or processor_proof["gpu_requests"] != 0
            or not processor_proof["passed"] or processor_proof["training"] or processor_proof["qa_results_accessed"]
            or processor_proof["source_freeze_sha256"] != positions_pin or Path(processor_proof["source_manifest_path"]) != manifest
            or processor_proof["source_manifest_sha256"] != sha(manifest) or processor_proof["arms"] != list(ARMS)):
        raise ValueError("Registered holdout, physical anchors or GLM processor lineage changed")
    poses = {row["id"]: row for row in read(manifest)["items"]}
    stamps = {row["id"]: row for row in processor_proof["rows"]}
    roles = {row["id"]: row["qwen_role"] for row in window["rows"]}
    if len(roles) != len(window["rows"]) or Counter(roles.values()) != {
            "target_only": 3, "either_suffices": 2, "qwen_low_and_source_wrong": 2, "qwen_all_four_correct": 3}:
        raise ValueError("The fixed ten-parent witness and guard roster changed")
    items = {uid: poses[uid] for uid in roles}
    proofs = {uid: stamps[uid] for uid in roles}
    if len({item["parent"] for item in items.values()}) != 10:
        raise ValueError("Every registered item must have a different parent photo")
    for row in window["rows"]:
        uid = row["id"]
        item, proof = items[uid], proofs[uid]
        if (not item["stroke_ring_grid"]["physics_qualified"] or not proof["physics_qualified"]
                or not proof["matching_context_language_layout"] or not proof["complementary_roi_bf16_patch_rows_exact"]
                or not min(proof["actual_bf16_delta_inside_rows"], proof["actual_bf16_delta_outside_rows"])
                or proof["parent"] != item["parent"] or proof["height_band"] != item["height_band"]
                or proof["height_band"] != row["height_band"] or set(item["arms"]) != set(ARMS)):
            raise ValueError(f"Target closure, source identity or registered height changed at {uid}")
    gate = min((uid for uid, role in roles.items() if role == "qwen_all_four_correct"), key=lambda uid: order_key(f"gate/{uid}"))
    panel = {"study_kind": STUDY, "roles": roles, "arms": list(ARMS), "counts": COUNTS, "gate_ids": [gate],
             "generation": GENERATION, "manifest_sha256": sha(manifest), "window_freeze_sha256": window_pin,
             "proof_freeze_sha256": proof_pin, "position_freeze_sha256": positions_pin}
    return items, panel, proofs


def schedule(items, panel):
    return tuple((kind, uid, arm) for kind, roster in (("qa", items), ("gate", panel["gate_ids"])) for uid in roster
                 for arm in sorted(ARMS, key=lambda arm: order_key(f"arm/{uid}/{arm}")))


def make_batch(item, arm, runtime):
    processor, config, torch, model_class = runtime
    source = item["arms"][arm]
    images = [read_rgb(view) for view in source["views"]]
    rgb = [sha256(image.tobytes()).hexdigest() for image in images]
    if rgb != [view["rgb_sha256"] for view in source["views"]]:
        raise ValueError(f"Replayed input RGB changed at {item['id']}/{arm}")
    content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=images, text=prompt, return_tensors="pt")
    position, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                                image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    grids = batch.image_grid_thw.tolist()
    observed = {"grid_thw": grids, "visual_k": int((batch.input_ids == config.image_token_id).sum()),
                "packed_vision_rows": len(batch.pixel_values), "rgb_sha256": rgb,
                "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(), **glm.tensor_identities(batch, position, delta, torch)}
    if (grids != source["grid_thw"] or grids[1] != [1, 8, 8]
            or sum(prod(grid) for grid in grids) != observed["packed_vision_rows"]
            or observed["visual_k"] != source["actual_visual_k"]):
        raise ValueError(f"GLM visual receiver differs at {item['id']}/{arm}")
    return batch, observed


def preflight(run):
    items, panel, proof = load_inputs(run)
    path = run / "worker_preflight.json"
    if path.exists():
        raise FileExistsError(f"Preserving existing preflight at {path}")
    physical.verify_checkpoint_receipt(Path(read(run / "stage.json")["physical_receipt"]))
    runtime = glm.make_processor(glm.MODEL)
    rows = {}
    for uid, item in items.items():
        observed = physical.validate_parent(item, *runtime)
        if observed != proof[uid]:
            raise ValueError(f"Shape, position or target/complement packed identity changed at {uid}")
        rows[uid] = {"seed": frozen_seed(item["parent"]), "arms": observed["arms"]}
    if runtime[2].cuda.is_initialized():
        raise RuntimeError("CPU preflight initialized CUDA")
    save(path, {**panel, "passed": True, "gpu_requests": 0, "rows": rows})


def execute(run):
    from transformers import Glm4vForConditionalGeneration
    from scripts.hawk_full.resources import GPU

    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "gpu_gates.json")):
        raise FileExistsError(f"Preserving existing inference at {run}")
    freeze = verify_freeze(run)
    items, panel, proof = load_inputs(run)
    preflight_path, panel_path = (run / name for name in ("worker_preflight.json", "panel.json"))
    receipt, stage = read(preflight_path), read(run / "stage.json")
    if (panel != read(panel_path) or sha(panel_path) != stage["panel_sha256"] or not receipt["passed"]
            or receipt["gpu_requests"] or any(receipt[key] != value for key, value in panel.items())
            or receipt["rows"].keys() != items.keys()):
        raise ValueError("Run does not bind the same fixed processor replay")
    progress = {**panel, "expected_counts": COUNTS, "counts": {"qa": 0, "gate": 0}, "freeze_sha256": freeze,
                "preflight_sha256": sha(preflight_path), "panel_sha256": sha(panel_path)}
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU process appeared after admission")
        status(run, "loading", **progress)
        physical.verify_checkpoint_receipt(Path(stage["physical_receipt"]))
        processor_runtime = glm.make_processor(glm.MODEL)
        processor, _, torch, _ = processor_runtime
        model, loading = Glm4vForConditionalGeneration.from_pretrained(
            glm.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        model.eval().requires_grad_(False)
        torch.cuda.synchronize(model.device)
        started = time.perf_counter()
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Unexpected checkpoint load diagnostics: {loading}")
        if any(getattr(model.generation_config, key) != value for key, value in glm.DECODE.items()):
            raise ValueError("Checkpoint generation parameters changed")
        save(run / "runtime.json", {"study_kind": STUDY, "training": False, "model_path": str(glm.MODEL),
                                    "transformers": glm.HF_VERSION, "torch": glm.TORCH_VERSION, "attn_implementation": "sdpa",
                                    "dtype": "bfloat16", **GENERATION, "proof_freeze_sha256": panel["proof_freeze_sha256"],
                                    "preflight_sha256": sha(preflight_path), "worker_sha256": sha(Path(__file__))})
        gate_rows = {}
        for kind, uid, arm in schedule(items, panel):
            item = items[uid]
            seed = frozen_seed(item["parent"])
            batch, observed = make_batch(item, arm, processor_runtime)
            expected = receipt["rows"][uid]
            if seed != expected["seed"] or observed != expected["arms"][arm] or observed != proof[uid]["arms"][arm]:
                raise ValueError(f"Stock GLM preprocess no longer matches both CPU witnesses at {uid}/{arm}")
            row = glm.generate(model, processor, torch, item, arm, batch, observed, seed, started + SECONDS,
                               max_new_tokens=MAX_NEW_TOKENS)
            row.update(kind=kind, cap_tokens=MAX_NEW_TOKENS, rendered_prompt_sha256=observed["rendered_prompt_sha256"])
            append(run / "requests.jsonl", row)
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()):
                raise RuntimeError(f"Inadmissible generation or live visual input at {uid}/{arm}")
            if kind == "qa" and uid in panel["gate_ids"]:
                gate_rows[arm] = row
            if kind == "gate" and any(row[key] != gate_rows[arm][key] for key in REPLAY_FIELDS):
                raise RuntimeError(f"Actual same-seed replay changed at {uid}/{arm}")
            progress["counts"][kind] += 1
            status(run, kind, **progress, current={"id": uid, "arm": arm})
        if progress["counts"] != COUNTS:
            raise ValueError("Incomplete registered GLM request roster")
        save(run / "gpu_gates.json", {"passed": True, "count": COUNTS["gate"], "gate_ids": panel["gate_ids"]})
        status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        save(run / "gpu_gates.json", {"passed": False, "count": progress["counts"]["gate"], "gate_ids": panel["gate_ids"]})
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    (preflight if args.preflight else execute)(args.run_dir.resolve(strict=True))
