"""Real-model diagnostic queue for ideas 25--29; no GPU work at import.

The root orchestrator owns model loading, device locks and source freezing.
Small panels here are mechanism screens, never confirmation or deployment
claims. Errors are durable records and do not silently become successful QA.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
from statistics import median
import time
import traceback

import numpy as np
from PIL import Image
import torch

from . import systems

SCREEN_LIMIT = 8
FIT_LIMIT = 8
BATCH_REPEATS = 2
MULTIQUESTION_PAGES = 2


def _runtime():
    return importlib.import_module(".runtime", __package__)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_write(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class _Records:
    def __init__(self, store, progress):
        self.store, self.progress = store, progress
        self.existing = {(r["item"], r["arm"], r["cap"], r["block"]): r for r in store.rows("systems")}

    def has(self, item, arm, cap=128, block=0):
        return (item["item_id"], arm, cap, block) in self.existing

    def run(self, idea, item, arm, operation, cap=128, block=0):
        key = (item["item_id"], arm, cap, block)
        if key in self.existing:
            if self.existing[key]["image_sha256"] != item["image_sha256"]:
                raise ValueError("Existing systems row belongs to a different source image SHA256")
            return self.existing[key]
        base = dict(idea=idea, dataset=item["dataset"], parent_id=item.get("parent_id"),
                    image_sha256=item["image_sha256"], source_role=item.get("role"), saved=_now(),
                    confirmation=False, scope="small exploratory mechanism screen")
        try:
            actual = _sha(item["image_path"])
            if actual != item["image_sha256"]:
                raise ValueError("Source image SHA256 changed")
            payload = dict(base, **operation())
            payload.setdefault("status", "OK")
        except Exception:
            payload = dict(base, status="ERROR", error=traceback.format_exc())
        self.store.put("systems", item["item_id"], arm, payload, cap, block)
        row = dict(phase="systems", item=item["item_id"], arm=arm, cap=cap, block=block, **payload)
        self.existing[key] = row
        self.progress(phase="systems", idea=idea, item=item["item_id"], arm=arm,
                      status=payload["status"], calls=len(self.existing))
        return row


def _strip_result(result):
    return {key: value for key, value in result.items() if key != "generation_ready_perf_counter"}


def _finish(rt, item, result, start, *, fixed=False, cap=128, **extra):
    rt.sync()
    ready = result.get("generation_ready_perf_counter", time.perf_counter())
    elapsed = (ready - start) * 1000
    if elapsed <= 0 or (fixed and len(result["token_ids"]) != cap):
        raise ValueError("Invalid fresh end-to-end timing or fixed generation length")
    out = dict(_strip_result(result), elapsed_ms=elapsed, fixed_generation_length=bool(fixed),
               comparable_fixed_length_timing=bool(fixed), **extra)
    if not fixed:
        out["score"] = float(rt.score_item(item, result["text"]))
    return out


def _basic_infer(rt, engine, item, arm, models, *, cap=128, fixed=False):
    rt.sync()
    started = time.perf_counter()
    context = rt.prepare_context(engine, rt.public_item(item), side=512 if arm == "rres512" else 1024)
    keep = None if arm == "rres512" else rt.score_keep(rt.scorer_output(models["bag11"], context)["scores"], 256)
    result = rt.generate(engine, context, keep, cap, fixed)
    return _finish(rt, item, result, started, fixed=fixed, cap=cap,
                   source_visual_count=context["prep"]["n_vis"], fresh_visual_encoding=True)


def _raw_prepare(rt, engine, item, side=1024):
    public = rt.public_item(item)
    message = rt.message_for(public)
    with rt.native.low_resolution(engine, side):
        prep = engine.prepare(message, rt.dataset_name(item["dataset"]))
    if prep["n_vis"] != (side // 32) ** 2:
        raise ValueError("Unexpected native source token count")
    return prep


def _encoded_context(rt, engine, item, prep, V, DS):
    message = rt.message_for(rt.public_item(item))
    ids = engine.tok(message[-1]["value"], add_special_tokens=True, return_tensors="pt",
                     truncation=False)["input_ids"]
    if not 0 < ids.shape[1] <= 4096:
        raise ValueError("Question length outside frozen scorer input guard")
    question = engine.model.get_input_embeddings()(ids.to(V.device))[0].detach().to(torch.bfloat16)
    native_height = int(prep["gthw"][0, 1]) * 16
    return dict(message=message, prep=prep, V=V, DS=list(DS), question_embeddings=question,
                question_token_ids=ids[0].cpu(), source_image_sha256=item["image_sha256"],
                dataset=item["dataset"], sampling=dict(variant="systems_encoded", side=native_height))


def _weighted_quantile(values, weights, quantile):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = min(len(order) - 1, int(np.searchsorted(cumulative, quantile * cumulative[-1], side="left")))
    return float(values[order[index]])


def _roi_from_low(rt, engine, item, models):
    rt.sync()
    started = time.perf_counter()
    public = rt.public_item(item)
    low = rt.prepare_context(engine, public, side=512)
    scores = rt.scorer_output(models["bag11"], low)["scores"].detach().reshape(-1).float()
    if scores.numel() != 256 or not torch.isfinite(scores).all():
        raise ValueError("Low-resolution ROI requires 256 finite bag scores")
    keep = torch.argsort(scores, descending=True, stable=True)[:32]
    weights = torch.softmax(scores[keep], 0).cpu().numpy()
    cells = keep.cpu().numpy()
    xs, ys = (cells % 16 + 0.5) * 32, (cells // 16 + 0.5) * 32
    box = [_weighted_quantile(xs, weights, 0.05) - 16, _weighted_quantile(ys, weights, 0.05) - 16,
           _weighted_quantile(xs, weights, 0.95) + 16, _weighted_quantile(ys, weights, 0.95) + 16]
    _, geometry = rt.stock_image(engine, public, side=512)
    inverse = np.linalg.inv(np.asarray(geometry["source_to_output"], dtype=float))
    corners = np.asarray([[box[0], box[1], 1], [box[2], box[3], 1]]) @ inverse.T
    with Image.open(item["image_path"]) as original:
        width, height = original.size
    x0, y0 = np.maximum([0, 0], corners[:, :2].min(0))
    x1, y1 = np.minimum([width, height], corners[:, :2].max(0))
    if not (x1 > x0 and y1 > y0):
        raise ValueError("Low-resolution ROI landed entirely in image padding")
    rt.sync()
    return [float(x0), float(y0), float(x1), float(y1)], dict(
        method="bag11_low512_top32_softmax_weighted_05_95_bbox",
        source_box_xyxy=[float(x0), float(y0), float(x1), float(y1)],
        low_token_indices=keep.cpu().tolist(), source_to_low=geometry["source_to_output"],
        low_roi_elapsed_ms=(time.perf_counter() - started) * 1000,
        answer_in_selection=False, low_encoder_cost_included=True)


@contextmanager
def _temporary_attribute(instance, name, value):
    missing = object()
    previous = instance.__dict__.get(name, missing)
    setattr(instance, name, value)
    try:
        yield
    finally:
        if previous is missing:
            delattr(instance, name)
        else:
            setattr(instance, name, previous)


@contextmanager
def _stock_ds_audit(engine, expected_total):
    audit = dict(vision_calls=0, ds_output_rows=[], ds_injection_rows=[])
    def vision_hook(module, inputs, output):
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise ValueError("Unrecognized stock Qwen3 vision output")
        V, DS = output
        if V.shape[0] != expected_total or len(DS) != 3 or any(d.shape != V.shape for d in DS):
            raise ValueError("Stock multi-image visual/DeepStack count mismatch")
        audit["vision_calls"] += 1
        audit["ds_output_rows"].append([int(d.shape[0]) for d in DS])
    original = engine.text._deepstack_process
    def inject(*args, **kwargs):
        embeds = kwargs.get("visual_embeds", args[2] if len(args) >= 3 else None)
        if embeds is None or embeds.shape[0] != expected_total:
            raise ValueError("Stock DeepStack injection does not cover every visual token")
        audit["ds_injection_rows"].append(int(embeds.shape[0]))
        return original(*args, **kwargs)
    hook = engine.inner.visual.register_forward_hook(vision_hook)
    try:
        with _temporary_attribute(engine.text, "_deepstack_process", inject):
            yield audit
    finally:
        hook.remove()


@torch.no_grad()
def stock_generate_views(rt, engine, items, views, *, cap=128, fixed=False):
    """Stock batched/multi-image generation with true per-image visual slots.

    ``views[b]`` contains the real PIL images for request b. No NativeEngine
    single-span prefill method is used here. Tokenizer padding is restored.
    """
    if len(items) != len(views) or not items or any(not row for row in views):
        raise ValueError("One nonempty image list is required per stock request")
    processor, tokenizer = engine.vlm.processor, engine.vlm.processor.tokenizer
    texts, expected = [], []
    for item, images in zip(items, views):
        message = rt.message_for(rt.public_item(item))
        message = [dict(type="image", value=item["image_path"]) for _ in images] + [message[-1]]
        messages = engine.vlm._build_messages(message, dataset=rt.dataset_name(item["dataset"]))
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        if any(im.width % 32 or im.height % 32 for im in images):
            raise ValueError("Stock views must be native merged-grid aligned")
        expected.append(sum((im.width // 32) * (im.height // 32) for im in images))
    all_images = [image for request in views for image in request]
    rt.sync()
    start = time.perf_counter()
    with _temporary_attribute(tokenizer, "padding_side", "left"):
        inputs = processor(text=texts, images=all_images, do_resize=False,
                           padding=True, return_tensors="pt")
        inputs = engine.vlm._move_inputs_to_model(inputs)
        grid = inputs["image_grid_thw"]
        actual_each = [int(row.prod()) // 4 for row in grid]
        requested_each = [(im.width // 32) * (im.height // 32) for im in all_images]
        if actual_each != requested_each:
            raise ValueError("Stock processor changed requested per-image token budgets")
        actual_rows = (inputs["input_ids"] == engine.image_token_id).sum(-1).cpu().tolist()
        if actual_rows != expected:
            raise ValueError("Stock batch image placeholders do not match native grid counts")
        kwargs = dict(max_new_tokens=cap, do_sample=False, use_cache=True)
        if fixed:
            kwargs["min_new_tokens"] = cap
        with _stock_ds_audit(engine, sum(expected)) as audit:
            generated = engine.model.generate(**inputs, **kwargs)
        rt.sync()
        ready = time.perf_counter()
        if audit["vision_calls"] != 1 or audit["ds_injection_rows"] != [sum(expected)] * 3:
            raise ValueError("Stock generation did not execute exactly three DeepStack injections")
        prompt_length = inputs["input_ids"].shape[1]
        output = generated[:, prompt_length:]
        if output.shape[0] != len(items) or (fixed and output.shape[1] != cap):
            raise ValueError("Unexpected stock generated batch shape")
        ids = output.cpu().tolist()
        # Batched generate pads completed requests until the longest one ends.
        # Record each request's actual pre-EOS tokens, not those padding steps.
        if not fixed:
            eos = set(engine.eos_ids)
            ids = [row[:next((i for i, token in enumerate(row) if token in eos), len(row))] for row in ids]
        text = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(texts=text, token_ids_batch=ids, generated_steps=int(output.shape[1]),
                truncated=[len(row) >= cap for row in ids], elapsed_ms=(ready - start) * 1000,
                actual_visual_counts=actual_rows, image_visual_counts=actual_each,
                deepstack=True, ds_audit=audit, stock_multi_image=True,
                fixed_generation_length=bool(fixed), answer_in_selection=False)


def _context_region_keep(box, geometry, n=1024, k=256):
    matrix = np.asarray(geometry["source_to_output"], dtype=float)
    points = np.asarray([[box[0], box[1], 1], [box[2], box[3], 1]]) @ matrix.T
    x0, y0 = points[:, :2].min(0)
    x1, y1 = points[:, :2].max(0)
    side = int(round(math.sqrt(n)))
    if side * side != n:
        raise ValueError("Context diagnostic requires a square native grid")
    cells = np.arange(n)
    xs, ys = cells % side * 32, cells // side * 32
    overlap = np.maximum(0, np.minimum(xs + 32, x1) - np.maximum(xs, x0)) * np.maximum(0, np.minimum(ys + 32, y1) - np.maximum(ys, y0))
    distance = (xs + 16 - (x0 + x1) / 2) ** 2 + (ys + 16 - (y0 + y1) / 2) ** 2
    ranked = np.lexsort((cells, distance, -overlap))[:k]
    return torch.tensor(sorted(ranked.tolist()), dtype=torch.long), dict(
        method="same_source_ROI_overlap_priority_then_nearest_exact256",
        positive_overlap_tokens=int((overlap > 0).sum()), selected_overlap_tokens=int((overlap[ranked] > 0).sum()),
        full_image_context_available_in_encoder=True, exact_crop_representation_equivalence=False)


def _crop_action(rt, engine, item, models, action):
    rt.sync()
    started = time.perf_counter()
    box, roi = _roi_from_low(rt, engine, item, models)
    with Image.open(item["image_path"]) as image:
        variants = systems.build_crop_variants(image.convert("RGB"), box)
    if action == "context256":
        context = rt.prepare_context(engine, rt.public_item(item), side=1024)
        _, geometry = rt.stock_image(engine, rt.public_item(item), side=1024)
        keep, diagnostic = _context_region_keep(box, geometry)
        result = rt.generate(engine, context, keep.to(context["V"].device), 128, False)
        return _finish(rt, item, result, started, roi=roi, context_diagnostic=diagnostic,
                       source_visual_count=1024, encoder_cost_included=True)
    variant = variants[action]
    if len(variant.images) == 1:
        context = rt.prepare_context(engine, rt.public_item(item), variant="explicit",
                                     image=variant.images[0], side=512)
        result = rt.generate(engine, context, None, 128, False)
        out = _finish(rt, item, result, started, roi=roi, crop=variant.metadata,
                      source_visual_count=context["prep"]["n_vis"], encoder_cost_included=True)
        if out["actual_visual_count"] != 256:
            raise ValueError("Single crop exceeded its 256 native tokens")
        return out
    generated = stock_generate_views(rt, engine, [item], [list(variant.images)])
    if generated["actual_visual_counts"] != [256]:
        raise ValueError("Global plus crop must total exactly 256 native visual tokens")
    return dict(generated, text=generated["texts"][0], token_ids=generated["token_ids_batch"][0],
                score=float(rt.score_item(item, generated["texts"][0])),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                roi=roi, crop=variant.metadata, encoder_cost_included=True)


def _screen25(rt, engine, manifest, models, records, run):
    for _, splits in manifest["datasets"].items():
        for item in splits["screen"][:SCREEN_LIMIT]:
            for action in ("crop", "halo", "global_plus_crop", "global_plus_halo", "context256"):
                records.run(25, item, "i25_" + action,
                            lambda item=item, action=action: _crop_action(rt, engine, item, models, action))


def _dev_items(manifest):
    return [item for splits in manifest["datasets"].values() for item in splits["dev"]]


def _batch_action(rt, engine, items, side, cap, fixed):
    rt.sync()
    started = time.perf_counter()
    if any(_sha(item["image_path"]) != item["image_sha256"] for item in items):
        raise ValueError("Batch contains a changed source image")
    images = [[rt.stock_image(engine, rt.public_item(item), side=side)[0]] for item in items]
    result = stock_generate_views(rt, engine, items, images, cap=cap, fixed=fixed)
    result["elapsed_ms"] = (time.perf_counter() - started) * 1000
    result["source_items"] = [dict(item_id=i["item_id"], image_sha256=i["image_sha256"]) for i in items]
    result["side"] = side
    result["batch_size"] = len(items)
    result["scope"] = "serial fresh batch latency; image preprocessing and stock generation included"
    if not fixed:
        result["scores"] = [float(rt.score_item(i, t)) for i, t in zip(items, result["texts"])]
    return result


def _screen26(rt, engine, manifest, models, records, run):
    items = _dev_items(manifest)
    if not items:
        raise ValueError("No development images for actual batch measurements")
    for side in (256, 384, 512):
        k = (side // 32) ** 2
        for item in items:
            records.run(26, item, f"i26_utility_k{k}",
                        lambda item=item, side=side: dict(_batch_action(rt, engine, [item], side, 128, False),
                                                         utility_is_answer_dependent=True,
                                                         utility_scope="offline_dev_scheduling_oracle_only"))
        for batch_size in (1, 2, 4):
            if len(items) < batch_size:
                continue
            batch = items[:batch_size]
            for cap in (1, 16):
                arm = f"i26_batch_k{k}_b{batch_size}"
                pending = any(not records.has(items[0], arm, cap, block) for block in range(BATCH_REPEATS))
                if not pending:
                    continue
                # One warmup, then independent measured calls; no reused visual features.
                warm = records.run(26, items[0], arm + "_warmup",
                                   lambda batch=batch, side=side, cap=cap: _batch_action(rt, engine, batch, side, cap, True), cap)
                if warm["status"] == "ERROR":
                    continue
                for block in range(BATCH_REPEATS):
                    records.run(26, items[0], arm,
                                lambda batch=batch, side=side, cap=cap: _batch_action(rt, engine, batch, side, cap, True), cap, block)
    def schedule():
        rows = list(records.existing.values())
        utilities = []
        costs = {}
        for k in (64, 144, 256):
            action = f"k{k}"
            costs[action] = {}
            for size in (1, 2, 4):
                measurements = [r["elapsed_ms"] for r in rows if r["arm"] == f"i26_batch_k{k}_b{size}" and r["cap"] == 16 and r["status"] == "OK"]
                if len(measurements) == BATCH_REPEATS:
                    costs[action][size] = median(measurements)
            if not costs[action]:
                raise ValueError("Missing measured batch costs; scheduling result withheld")
        for item in items:
            values = {}
            for k in (64, 144, 256):
                row = records.existing.get((item["item_id"], f"i26_utility_k{k}", 128, 0))
                if row is None or row["status"] != "OK":
                    raise ValueError("Missing actual dev QA utility; scheduling result withheld")
                values[f"k{k}"] = row["scores"][0]
            utilities.append(values)
        baseline = systems.allocate_batch_budget([{a: 0.0 for a in costs}] * len(items), costs, 1e12)
        # Budget range is prescribed by cheapest/all-high measured schedules,
        # not selected to maximize observed QA gains.
        high = systems.allocate_batch_budget([{"k256": 0.0}] * len(items), costs, 1e12)
        budgets = sorted(set([baseline.cost_ms, (baseline.cost_ms + high.cost_ms) / 2, high.cost_ms]))
        plans = [systems.allocate_batch_budget(utilities, costs, budget) for budget in budgets]
        return dict(measured_costs_ms=costs, utility_item_ids=[i["item_id"] for i in items],
                    plans=[dict(budget_ms=b, actions=list(p.actions), cost_ms=p.cost_ms,
                                utility_sum=p.utility, batches=p.batches) for b, p in zip(budgets, plans)],
                    answer_dependent=True, deployable=False,
                    scope="finite dev-set answer-dependent scheduling oracle; no learned scheduling policy")
    records.run(26, items[0], "i26_offline_schedule", schedule)


def _teacher_keep(run, item):
    """Read the current SHA-verified cache index, including later augmentations."""
    if item.get("role") != "fit" or item.get("original_split") != "train":
        raise ValueError("Depth teacher diagnostic is restricted to original TRAIN fit rows")
    index = json.loads((Path(run) / "cache" / "index.json").read_text())
    matches = [row for row in index["rows"] if row["item_id"] == item["item_id"]]
    if len(matches) != 1 or matches[0]["role"] != "fit":
        raise ValueError("Exactly one fit teacher cache row required")
    entry = matches[0]
    path = Path(entry["path"])
    if not path.is_absolute():
        path = Path(run) / path
    if _sha(path) != entry["sha256"]:
        raise ValueError("Depth teacher cache SHA256 changed")
    row = torch.load(path, map_location="cpu", weights_only=False)
    if row["item_id"] != item["item_id"] or row["role"] != "fit" or row["dataset"] != item["dataset"]:
        raise ValueError("Depth teacher identity/role/dataset mismatch")
    if row.get("image_sha256", row.get("source_image_sha256")) != item["image_sha256"]:
        raise ValueError("Depth teacher source image differs")
    teacher = row["teacher"].reshape(-1).float()
    if teacher.numel() != 1024 or not torch.isfinite(teacher).all():
        raise ValueError("Strong teacher requires 1024 finite scores")
    keep = teacher.argsort(descending=True, stable=True)[:256].sort().values
    return keep, dict(cache_path=str(path), cache_sha256=entry["sha256"],
                      teacher="primary_human_answer_alias_input_gradient_magnitude",
                      answer_dependent=True, teacher_cost_included=False,
                      teacher_correctness=row.get("teacher_correctness"),
                      scope="offline fixed answer-dependent keep; no deployable selector claim")


@torch.no_grad()
def _depth_identity(rt, engine, item):
    prep = _raw_prepare(rt, engine, item)
    reference_v, reference_ds = engine.encode(prep)
    keep = torch.arange(1024, device=prep["pv"].device)
    rows = []
    for depth in (4, 8, 12, 27):
        selected = systems.encode_at_depth(engine, prep, keep, depth, teacher_answer_dependent=False,
                                           selection_source="full_keep_identity_gate")
        errors = []
        for actual, expected in zip((selected.V, *selected.DS), (reference_v, *reference_ds)):
            if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=.005, atol=.015625):
                raise ValueError(f"Full-keep M13 identity failed at layer {depth}")
            errors.append(float((actual.float() - expected.float()).abs().max()))
        rows.append(dict(depth=depth, maximum_absolute_errors=errors))
    return dict(identity_passed=True, depths=rows, rtol=.005, atol=.015625,
                scope="BF16 full-keep native encoder numerical equivalence gate")


def _tensor_sha(tensor):
    raw = tensor.detach().contiguous().cpu()
    return hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.no_grad()
def _depth_action(rt, engine, item, keep, teacher, depth, cap=128, fixed=False):
    rt.sync()
    started = time.perf_counter()
    prep = _raw_prepare(rt, engine, item)
    selected = systems.encode_at_depth(engine, prep, keep, depth)
    state = systems.prefill_depth_selection(engine, prep, selected)
    ids, text = engine.decode(state, cap, ignore_eos=fixed)
    rt.sync()
    ready = time.perf_counter()
    sequence = engine.keep_sequence(prep, selected.keep)
    full_positions = engine.positions_full(prep)[0]
    if not torch.equal(state.keep_idx, selected.keep) or not torch.equal(state.keep_seq, sequence):
        raise ValueError("Depth selection changed retained token order")
    if not torch.equal(state.positions_prefill, full_positions[:, :, sequence]):
        raise ValueError("Depth selection changed native MRoPE positions")
    if state.ds_lengths != [256] * 3 or state.cache.get_seq_length() != state.lk + len(state.decode_positions):
        raise ValueError("Depth DeepStack/cache alignment failed")
    if state.decode_positions and state.decode_positions[0] != int(full_positions.max()) + 1:
        raise ValueError("Depth decode positions drifted")
    result = dict(text=text, token_ids=ids, truncated=len(ids) >= cap,
                  actual_visual_count=256, source_visual_count=1024, deepstack=True,
                  ds_lengths=state.ds_lengths, keep_idx=selected.keep.cpu().tolist(),
                  positions_sha256=_tensor_sha(state.positions_prefill), prefill_length=state.lk,
                  cache_length=int(state.cache.get_seq_length()), decode_positions=state.decode_positions,
                  generation_ready_perf_counter=ready, depth_metadata=selected.metadata,
                  teacher=teacher, answer_in_selection=True, deployable=False,
                  cost_scope="fresh preprocessing, fixed-mask encoder and QA; teacher cost excluded",
                  audit=dict(native=True, ds_streams=3, positions_preserved=True,
                             answer_in_selection=True, fresh_kv=True))
    return _finish(rt, item, result, started, fixed=fixed, cap=cap)


def _screen27(rt, engine, manifest, models, records, run):
    items = [item for split in manifest["datasets"].values() for item in split["fit"][:FIT_LIMIT]]
    if not items:
        return "HOLD_NO_FIT_ITEMS"
    gate_item = (_dev_items(manifest) or items)[0]
    gate = records.run(27, gate_item, "i27_fullkeep_identity", lambda: _depth_identity(rt, engine, gate_item))
    if gate["status"] != "OK":
        return "failed_identity_gate"
    for item in items:
        for depth in (4, 8, 12, 27):
            def action(item=item, depth=depth):
                keep, teacher = _teacher_keep(run, item)
                return _depth_action(rt, engine, item, keep, teacher, depth)
            records.run(27, item, f"i27_teacher_depth{depth}", action)
        records.run(27, item, "i27_rres512", lambda item=item: _basic_infer(rt, engine, item, "rres512", models))
    # Separate short timing panel: actual fixed decode length with the same
    # supplied teacher mask, never count answer-conditioned teacher creation.
    for split in manifest["datasets"].values():
        for item in split["fit"][:1]:
            for cap in (1, 16):
                for depth in (4, 8, 12, 27):
                    def timed(item=item, depth=depth, cap=cap):
                        keep, teacher = _teacher_keep(run, item)
                        return _depth_action(rt, engine, item, keep, teacher, depth, cap=cap, fixed=True)
                    records.run(27, item, f"i27_teacher_depth{depth}", timed, cap)
                records.run(27, item, "i27_rres512", lambda item=item, cap=cap:
                            _basic_infer(rt, engine, item, "rres512", models, cap=cap, fixed=True), cap)
    return "HOLD_OFFLINE_ANSWER_DEPENDENT_DIAGNOSTIC"


@contextmanager
def _attention_rows(visual, expected_rows):
    """Count actual attention inputs; patches touch only MLP submodules."""
    observations, handles = {}, []
    try:
        for index, block in enumerate(visual.blocks):
            observations[index] = []
            def capture(module, inputs, kwargs, index=index):
                tensor = inputs[0] if inputs else kwargs["hidden_states"]
                observations[index].append(int(tensor.shape[0]))
                if tensor.shape[0] != expected_rows:
                    raise ValueError("Sparse FFN unexpectedly removed attention tokens")
            handles.append(block.attn.register_forward_pre_hook(capture, with_kwargs=True))
        yield observations
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def _cuda_mlp_profile(rt, engine, item):
    """Device-event measurements on actual MLP/attention kernels after warmup."""
    prep = _raw_prepare(rt, engine, item)
    if prep["pv"].device.type != "cuda":
        raise ValueError("MLP profiling requires actual CUDA events on the model GPU")
    engine.encode(prep)
    rt.sync()
    stream = torch.cuda.current_stream(prep["pv"].device)
    events, pending, handles = {}, {}, []
    try:
        for index, block in enumerate(engine.inner.visual.blocks):
            for kind, module in (("mlp", block.mlp), ("attention", block.attn)):
                key = (index, kind)
                events[key], pending[key] = [], []
                def before(module, inputs, key=key):
                    start = torch.cuda.Event(enable_timing=True)
                    start.record(stream)
                    pending[key].append(start)
                def after(module, inputs, output, key=key):
                    end = torch.cuda.Event(enable_timing=True)
                    end.record(stream)
                    events[key].append((pending[key].pop(), end))
                handles.extend((module.register_forward_pre_hook(before), module.register_forward_hook(after)))
        beginning, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        beginning.record(stream)
        engine.encode(prep)
        end.record(stream)
        rt.sync()
        rows = []
        for index in range(len(engine.inner.visual.blocks)):
            row = dict(layer=index)
            for kind in ("mlp", "attention"):
                pairs = events[(index, kind)]
                if len(pairs) != 1 or pending[(index, kind)]:
                    raise ValueError("Expected exactly one measured module invocation")
                row[kind + "_ms"] = float(pairs[0][0].elapsed_time(pairs[0][1]))
            rows.append(row)
        return dict(layers=rows, encoder_device_ms=float(beginning.elapsed_time(end)),
                    mlp_device_ms=sum(row["mlp_ms"] for row in rows),
                    attention_device_ms=sum(row["attention_ms"] for row in rows),
                    measurement="synchronized CUDA events around actual module forwards",
                    warmup_calls=1, measured_calls=1, source_patch_rows=int(prep["pv"].shape[0]),
                    scope="one warm dev profile; event/hook overhead included; no deployment speed claim")
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def _mlp_identity(rt, engine, item):
    prep = _raw_prepare(rt, engine, item)
    result = systems.sparse_mlp_identity_gate(engine.inner.visual, prep["pv"], prep["gthw"])
    return dict(result, scope="all-mask bitwise identity gate before sparse execution")


def _ffn_group_mask(prep, mode):
    n = int(prep["n_vis"])
    if n != 1024 or len(prep["pv"]) != n * 4:
        raise ValueError("Sparse MLP screen requires native 1024 groups and 4096 patch rows")
    if mode == "pixelvariance":
        values = prep["pv"].float().var(-1, unbiased=False).reshape(n, 4).mean(-1)
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite pixel variance")
        keep = values.argsort(descending=True, stable=True)[:n // 2]
    elif mode == "uniform":
        cells = torch.arange(n, device=prep["pv"].device)
        keep = cells[((cells // 32) + cells % 32) % 2 == 0]
    else:
        raise ValueError("Unknown sparse FFN input rule")
    mask = torch.zeros(n, dtype=torch.bool, device=prep["pv"].device)
    mask[keep] = True
    return mask


@torch.no_grad()
def _mlp_action(rt, engine, item, models, mode, cap, fixed):
    rt.sync()
    started = time.perf_counter()
    prep = _raw_prepare(rt, engine, item)
    groups = _ffn_group_mask(prep, mode)
    patch_mask = systems.group_mask_to_patch_mask(groups)
    visual = engine.inner.visual
    with _attention_rows(visual, len(prep["pv"])) as attention:
        with systems.sparse_mlp_context(visual, {layer: patch_mask for layer in range(8, 27)}) as mlp:
            V, DS = engine.encode(prep)
    if any(rows != [4096] for rows in attention.values()):
        raise ValueError("Each attention layer must see all 4096 patch rows exactly once")
    if any(row["calls"] != 1 or row["executed_patch_rows"] != 2048 or row["dense_patch_rows"] != 4096 for row in mlp.values()):
        raise ValueError("Sparse MLP did not physically execute precisely half of its rows")
    context = _encoded_context(rt, engine, item, prep, V, DS)
    keep = rt.score_keep(rt.scorer_output(models["bag11"], context)["scores"], 256)
    result = rt.generate(engine, context, keep, cap, fixed)
    return _finish(rt, item, result, started, fixed=fixed, cap=cap,
                   ffn_group_mask_indices=groups.nonzero(as_tuple=True)[0].cpu().tolist(),
                   attention_rows={str(k): v for k, v in attention.items()},
                   mlp_audit={str(k): v for k, v in mlp.items()}, sparse_ffn_layers=list(range(8, 27)),
                   ffn_active_fraction=.5, source_visual_count=1024, answer_in_selection=False,
                   input_rule=mode, attention_token_count_unchanged=True,
                   cost_scope="fresh preprocessing, actual sparse FFN encode, bag11 selection, QA")


def _screen28(rt, engine, manifest, models, records, run):
    dev = _dev_items(manifest)
    if not dev:
        return "HOLD_NO_DEV_PROFILE"
    item = dev[0]
    profile = records.run(28, item, "i28_mlp_cuda_profile", lambda: _cuda_mlp_profile(rt, engine, item))
    identity = records.run(28, item, "i28_allmask_identity", lambda: _mlp_identity(rt, engine, item))
    if profile["status"] != "OK" or identity["status"] != "OK":
        return "failed_profile_or_identity_gate"
    for split in manifest["datasets"].values():
        for item in split["fit"][:FIT_LIMIT]:
            for cap, fixed in ((128, False), (1, True), (16, True)):
                for mode in ("pixelvariance", "uniform"):
                    records.run(28, item, f"i28_{mode}",
                                lambda item=item, mode=mode, cap=cap, fixed=fixed:
                                _mlp_action(rt, engine, item, models, mode, cap, fixed), cap)
                for arm in ("rres512", "bag11"):
                    records.run(28, item, f"i28_{arm}",
                                lambda item=item, arm=arm, cap=cap, fixed=fixed:
                                _basic_infer(rt, engine, item, arm, models, cap=cap, fixed=fixed), cap)
    return "HOLD_SMALL_FIT_MECHANISM_SCREEN"


def _true_questions(item):
    seen, result = set(), []
    for qa in item.get("original_questions", []):
        question = str(qa.get("question", "")).strip()
        normalized = " ".join(question.casefold().split())
        if not question or normalized in seen or not qa.get("answers"):
            continue
        seen.add(normalized)
        row = dict(item, question=question, answers=qa["answers"],
                   item_id=item["item_id"] + ":sourceqa:" + str(qa["question_id"]),
                   source_question_id=str(qa["question_id"]), source_question=qa.get("source"))
        result.append(row)
        if len(result) == 8:
            break
    return result


@torch.no_grad()
def _cached_action(rt, engine, item, models, cache, arm, cap, fixed):
    rt.sync()
    started = time.perf_counter()
    # Match prepare_context's source validation inside the fresh comparator's
    # measured boundary; pixel-signature validation below is also timed.
    if _sha(item["image_path"]) != item["image_sha256"]:
        raise ValueError("Cached source image SHA256 changed")
    message = rt.message_for(rt.public_item(item))
    side = 512 if arm == "rres512" else 1024
    key = (item["image_sha256"], side, "stock", id(engine))
    with rt.native.low_resolution(engine, side):
        encoded = cache.prepare(engine, message, rt.dataset_name(item["dataset"]), key)
    context = _encoded_context(rt, engine, item, encoded.prep, encoded.V, encoded.DS)
    keep = None if arm == "rres512" else rt.score_keep(rt.scorer_output(models["bag11"], context)["scores"], 256)
    result = rt.generate(engine, context, keep, cap, fixed)
    return _finish(rt, item, result, started, fixed=fixed, cap=cap, cache_hit=encoded.hit,
                   visual_cache_timings=encoded.timings, fresh_question_preparation=True,
                   language_kv_cached=False, cache_contains=["V", "DS0", "DS1", "DS2"],
                   source_visual_count=encoded.prep["n_vis"], source_question_id=item["source_question_id"])


def _screen29(rt, engine, manifest, models, records, run):
    doc = manifest["datasets"].get("DocVQA_TRAIN", {})
    candidates = [item for role in ("dev", "fit") for item in doc.get(role, []) if len(_true_questions(item)) >= 2]
    # Ordering uses only the actual count of distinct source questions.
    candidates.sort(key=lambda item: (-len(_true_questions(item)), item["item_id"]))
    pages = candidates[:MULTIQUESTION_PAGES]
    if not pages:
        return "HOLD_NO_PAGES_WITH_TWO_DISTINCT_SOURCE_QUESTIONS"
    for page in pages:
        questions = _true_questions(page)
        for arm in ("rres512", "bag11"):
            for cap, fixed in ((128, False), (1, True), (16, True)):
                name = f"i29_{arm}_fresh_vs_visual_cache"
                summary_name = f"i29_{arm}_amortized"
                if all(records.has(item, name, cap) for item in questions) and records.has(page, summary_name, cap):
                    continue
                cache = systems.VisualFeatureCache(max_entries=1)
                sequence = []
                resume_rebuild = False
                has_pending = any(not records.has(item, name, cap) for item in questions)
                for ordinal, item in enumerate(questions):
                    if records.has(item, name, cap):
                        previous = records.existing[(item["item_id"], name, cap, 0)]
                        sequence.append(previous)
                        # After interruption rebuild the cold visual entry
                        # before the next genuine hit. Disclose this warmup.
                        if ordinal == 0 and has_pending and previous["status"] == "OK":
                            side = 512 if arm == "rres512" else 1024
                            with rt.native.low_resolution(engine, side):
                                cache.prepare(engine, rt.message_for(rt.public_item(item)), rt.dataset_name(item["dataset"]),
                                              (item["image_sha256"], side, "stock", id(engine)))
                            resume_rebuild = True
                        continue
                    def pair(item=item, ordinal=ordinal):
                        if ordinal % 2:
                            cached = _cached_action(rt, engine, item, models, cache, arm, cap, fixed)
                            fresh = _basic_infer(rt, engine, item, arm, models, cap=cap, fixed=fixed)
                        else:
                            fresh = _basic_infer(rt, engine, item, arm, models, cap=cap, fixed=fixed)
                            cached = _cached_action(rt, engine, item, models, cache, arm, cap, fixed)
                        equal = fresh["token_ids"] == cached["token_ids"] and fresh["text"] == cached["text"]
                        if not equal:
                            return dict(status="ERROR", error="Fresh/cached answer identity failed", fresh=fresh, cached=cached,
                                        answer_identity=False, source_question_id=item["source_question_id"])
                        if bool(cached["cache_hit"]) != bool(ordinal):
                            raise ValueError("Cache sequence does not have exactly one cold request")
                        return dict(fresh=fresh, cached=cached, answer_identity=True, ordinal=ordinal,
                                    source_question_id=item["source_question_id"], distinct_source_questions=len(questions),
                                    language_kv_cached=False, checkpoint_frozen=True,
                                    paired_execution_order="cached_first" if ordinal % 2 else "fresh_first",
                                    resume_rebuild_outside_timing=resume_rebuild)
                    sequence.append(records.run(29, item, name, pair, cap))
                def amortization():
                    if len(sequence) != len(questions) or any(row["status"] != "OK" for row in sequence):
                        raise ValueError("Incomplete/failed genuine-question cache sequence")
                    prefixes = []
                    for number in (1, 2, 4, 8):
                        if number > len(sequence):
                            continue
                        rows = sequence[:number]
                        fresh_ms = sum(row["fresh"]["elapsed_ms"] for row in rows)
                        cached_ms = sum(row["cached"]["elapsed_ms"] for row in rows)
                        prefixes.append(dict(distinct_questions=number, fresh_sum_ms=fresh_ms, cached_sum_ms=cached_ms,
                                             fresh_amortized_ms=fresh_ms / number, cached_amortized_ms=cached_ms / number,
                                             cached_over_fresh=cached_ms / fresh_ms))
                    return dict(prefixes=prefixes, distinct_source_questions=len(questions),
                                unsupported_question_counts=[n for n in (1, 2, 4, 8) if n > len(questions)],
                                source_question_ids=[item["source_question_id"] for item in questions],
                                answer_identity=True, language_kv_cached=False, equal_cache_opportunity=True,
                                cost_scope="fresh question processing and hashing included; only V and DS reused",
                                scope="actual multi-question page workload, single exploratory timing pair per request")
                records.run(29, page, summary_name, amortization, cap)
    return "HOLD_MULTIQUESTION_WORKLOAD_DIAGNOSTIC"


def run_system_screens(engine, run_dir, manifest, models, store, progress, *, idea_ids=None):
    """Run real-model screens; caller owns GPU lock and immutable source freeze.

    A full set of measurements is still a diagnostic, not a confirmed method.
    Errors are saved, and the queue continues to the next independent idea.
    """
    functions = {25: _screen25, 26: _screen26, 27: _screen27, 28: _screen28, 29: _screen29}
    requested = tuple(functions) if idea_ids is None else tuple(idea_ids)
    if not requested or any(type(idea) is not int or idea not in functions for idea in requested):
        raise ValueError("idea_ids must contain known integer ideas 25 through 29")
    if len(set(requested)) != len(requested):
        raise ValueError("idea_ids must be unique")
    rt = _runtime()
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    records = _Records(store, progress)
    anchors = _dev_items(manifest) or [item for split in manifest["datasets"].values() for item in split["fit"]]
    summary_path = run / "systems_summary.json"
    previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summaries = dict(previous.get("ideas", {}))
    for idea in requested:
        function = functions[idea]
        progress(phase="systems", idea=idea, status="running")
        try:
            declared = function(rt, engine, manifest, models, records, run)
        except Exception:
            error = traceback.format_exc()
            if anchors:
                records.run(idea, anchors[0], f"i{idea}_queue_failure", lambda error=error: dict(status="ERROR", error=error))
            declared = "failed_queue_exception"
        rows = [row for row in records.existing.values() if row.get("idea") == idea]
        errors = sum(row["status"] == "ERROR" for row in rows)
        summaries[str(idea)] = dict(status=("failed_or_partial" if errors else declared or "HOLD_SMALL_MECHANISM_SCREEN"),
                                    declared_status=declared, recorded_calls=len(rows), errors=errors,
                                    successes=sum(row["status"] == "OK" for row in rows),
                                    datasets={name: len({row["item"] for row in rows if row["dataset"] == name})
                                              for name in manifest["datasets"]},
                                    per_arm={arm: {name: len({row["item"] for row in rows
                                               if row["arm"] == arm and row["dataset"] == name and row["cap"] == 128
                                               and row["status"] == "OK"}) for name in manifest["datasets"]}
                                             for arm in sorted({row["arm"] for row in rows})}, confirmed=False)
        result = dict(schema=1, updated=_now(), ideas=summaries, confirmation=False,
                      latest_requested_ideas=list(requested),
                      scope="small exploratory mechanisms / offline oracles, never confirmation",
                      limits=dict(screen_per_dataset=SCREEN_LIMIT, fit_per_dataset=FIT_LIMIT,
                                  depth_timing_fit_per_dataset=1, batch_timing_repeats=BATCH_REPEATS,
                                  actual_multiquestion_pages=MULTIQUESTION_PAGES))
        _json_write(summary_path, result)
        progress(phase="systems", idea=idea, status=summaries[str(idea)]["status"], calls=len(rows))
    return result
