"""Real, fit-only four-stream KD and differentiable input-prefilter training.

Only separately constructed adapters/prefilters are optimised. Native stock
visual/decoder parameters, all three DeepStack injections, and spatial position
construction remain in the graph and frozen. Validation records losses; the
fixed final update is the checkpoint, never a test-selected checkpoint.
"""
from __future__ import annotations

from contextlib import nullcontext
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.multistream_oracle.oracle import answer_token_ids, build_gold_batch, forward_gold, frozen_decoder
from scripts.idea_sweep.resolution import IdentityAdapter, TinyEvidenceResizer, discernibility_gated_kd

RESIZER_KINDS = {"ordinary_resizer", "discriminative_resizer"}
KINDS = {"ordinaryKD", "randommaskKD", "visibilityKD", *RESIZER_KINDS}
PUBLIC = ("dataset", "item_id", "image_path", "image_sha256", "question")


def _kind(value):
    return {"ordinary_kd": "ordinaryKD", "randommask_kd": "randommaskKD",
            "visibility_kd": "visibilityKD", "resizer_control": "ordinary_resizer",
            "resizer_discriminative": "discriminative_resizer"}.get(value, value)


def _numeric_value(answer):
    candidate = str(answer).strip().replace(",", "").replace("−", "-")
    candidate = re.sub(r"^[\$€£¥]\s*", "", candidate)
    candidate = re.sub(r"\s*%$", "", candidate)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", candidate):
        return None
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


def numeric_negative(item):
    """Validate an explicit digit-mutated silver rival; never fabricate a label.

    It is a distinguishability training candidate, not independently verified
    wrong semantic evidence. No generated answer is used to construct it.
    """
    candidate = item.get("silver_numeric_negative")
    if candidate is None:
        return None
    if not isinstance(candidate, str) or not item.get("answers"):
        raise ValueError("Explicit numeric silver negative and original answers required")
    correct = item["answers"][0]
    value, original = _numeric_value(candidate), _numeric_value(correct)
    if value is None or original is None:
        raise ValueError("Numeric silver margins require numeric original and mutated answers")
    if len(candidate) != len(correct) or any(a != b and not (a.isdigit() and b.isdigit())
                                           for a, b in zip(candidate, correct)) or candidate == correct:
        raise ValueError("Silver numeric negative must mutate digits while preserving other characters")
    if any(_numeric_value(alias) == value for alias in item["answers"]):
        raise ValueError("Numeric silver negative matches an original human answer alias")
    return candidate


def numeric_margin_loss(correct_nll, wrong_nll, margin=.2):
    """Length-normalised native answer margin; smaller correct NLL is preferred."""
    if margin < 0 or correct_nll.numel() != 1 or wrong_nll.numel() != 1:
        raise ValueError("Scalar answer NLLs and nonnegative margin required")
    return F.softplus(correct_nll - wrong_nll + margin)


def _json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _save(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: _move(child, device) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(child, device) for child in value)
    return value


def _public(item):
    return {key: item[key] for key in PUBLIC}


def _check_splits(fit_items, val_items):
    if not fit_items or not val_items:
        raise ValueError("Explicit nonempty fit and validation panels required")
    seen = {key: set() for key in ("item_id", "image_sha256", "pixel_sha256", "parent_id")}
    for expected, items in (("fit", fit_items), ("val", val_items)):
        local = {key: set() for key in seen}
        for item in items:
            if item.get("role") != expected:
                raise ValueError("Training accepts only explicit fit/val roles; no screen/confirm/test")
            if not item.get("answers") or not isinstance(item["answers"][0], str):
                raise ValueError("Original nonempty answer aliases required")
            if hashlib.sha256(Path(item["image_path"]).read_bytes()).hexdigest() != item["image_sha256"]:
                raise ValueError("Frozen training image changed")
            for key in seen:
                identity = item.get(key)
                if identity is None:
                    continue
                # Several questions per fit parent are legal; cross-role overlap is not.
                if identity in seen[key]:
                    raise ValueError(f"Fit/validation overlap in {key}")
                local[key].add(identity)
        for key in seen:
            seen[key].update(local[key])


def independent_visibility(item, tokens: int, key="readability_mask"):
    """Accept independent boolean labels; missing labels are never inferred.

    Annotation/OCR-size silver labels may be supplied with an explicit silver
    source. They remain silver rather than becoming human readability truth.
    """
    if key not in item or not item.get("readability_source"):
        return None
    source = str(item["readability_source"]).lower()
    if any(term in source for term in ("model_output", "teacher_correct", "answer_confidence", "target_prediction")):
        raise ValueError("Model-output-based labels are not independent visibility evidence")
    raw = item[key]
    if isinstance(raw, bool):
        return torch.full((tokens,), raw, dtype=torch.bool)
    if isinstance(raw, list) and len(raw) == tokens and all(type(value) is bool for value in raw):
        return torch.tensor(raw, dtype=torch.bool)
    if isinstance(raw, torch.Tensor) and raw.dtype == torch.bool and raw.shape == (tokens,):
        return raw.detach().cpu()
    raise ValueError("Visibility labels must be independent bool or one bool per original answer token")


def patchify_normalized(image: torch.Tensor, patch_size=16, merge_size=2, temporal_size=2):
    """Differentiable group-major Qwen patch rows from *normalised* RGB."""
    if image.ndim != 4 or image.shape[:2] != (1, 3):
        raise ValueError("One B=1 RGB image required")
    _, channels, height, width = image.shape
    p, m, t = patch_size, merge_size, temporal_size
    if min(p, m, t) < 1 or height % (p*m) or width % (p*m):
        raise ValueError("Patch/merge-aligned image required")
    gh, gw = height // p, width // p
    frames = image[:, None].expand(1, t, channels, height, width)
    rows = frames.reshape(1, t, channels, gh//m, m, p, gw//m, m, p)
    return rows.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(gh*gw, channels*t*p*p)


def unpatchify_normalized(rows: torch.Tensor, grid_thw: torch.Tensor,
                          patch_size=16, merge_size=2, temporal_size=2):
    """Invert single-image processor rows; duplicated temporal frames must agree."""
    grid = torch.as_tensor(grid_thw).reshape(-1, 3)
    if grid.shape != (1, 3) or int(grid[0, 0]) != 1:
        raise ValueError("Single still image required")
    gh, gw = map(int, grid[0, 1:])
    p, m, t = patch_size, merge_size, temporal_size
    expected = (gh*gw, 3*t*p*p)
    if tuple(rows.shape) != expected or gh % m or gw % m:
        raise ValueError("Native pixel rows/grid mismatch")
    image = rows.reshape(1, gh//m, gw//m, m, m, 3, t, p, p)
    frames = image.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(1, t, 3, gh*p, gw*p)
    if not torch.equal(frames[:, 0:1].expand_as(frames), frames):
        raise ValueError("Still-image temporal frames differ")
    return frames[:, 0]


def _processor_config(engine):
    processor = engine.vlm.processor.image_processor
    patch = int(processor.patch_size)
    merge = int(processor.merge_size)
    temporal = int(processor.temporal_patch_size)
    if patch * merge != 32 or temporal != 2:
        raise ValueError("This training protocol requires native Qwen3 16x16 / merge2 / temporal2")
    return processor, patch, merge, temporal


@torch.no_grad()
def processor_identity_gate(engine):
    """Compare custom normalisation/patch order with the real installed processor."""
    processor, p, m, t = _processor_config(engine)
    yy, xx = np.indices((64, 96))
    pixels = np.stack([(xx*7+yy*3) % 256, (xx+yy*11) % 256, (xx*13+yy*5) % 256], -1).astype(np.uint8)
    values = processor(images=Image.fromarray(pixels), do_resize=False, return_tensors="pt")
    tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1)[None].float()
    if bool(getattr(processor, "do_rescale", True)):
        tensor = tensor * float(processor.rescale_factor)
    if bool(getattr(processor, "do_normalize", True)):
        mean, std = tensor.new_tensor(processor.image_mean), tensor.new_tensor(processor.image_std)
        tensor = (tensor - mean[None, :, None, None]) / std[None, :, None, None]
    ours = patchify_normalized(tensor, p, m, t)
    stock = values["pixel_values"].float().cpu()
    if ours.shape != stock.shape or not torch.allclose(ours.cpu(), stock, atol=2e-6, rtol=0):
        raise AssertionError("Differentiable pixel_values differ from the installed processor")
    reconstructed = unpatchify_normalized(stock, values["image_grid_thw"], p, m, t)
    if not torch.equal(patchify_normalized(reconstructed, p, m, t), stock):
        raise AssertionError("Processor pixel row round trip failed")
    return dict(pixel_values_allclose=True, max_absolute_error=float((ours.cpu()-stock).abs().max()),
                pixel_values_roundtrip_bitwise=True, processor_class=type(processor).__name__)


class FourStreamAdapter(nn.Module):
    def __init__(self, dimension, bottleneck=32):
        super().__init__()
        self.dimension, self.bottleneck = dimension, bottleneck
        self.streams = nn.ModuleList(IdentityAdapter(dimension, bottleneck) for _ in range(4))

    def forward(self, visual, deepstack):
        if len(deepstack) != 3 or any(value.shape != visual.shape for value in deepstack):
            raise ValueError("Exactly four aligned native visual streams required")
        values = [adapter(value.float()).to(value.dtype)
                  for adapter, value in zip(self.streams, [visual, *deepstack])]
        return values[0], values[1:]


def _source_tensor(item, device):
    with Image.open(item["image_path"]) as image:
        pixels = np.asarray(image.convert("RGB")).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 255


def resizer_pixel_values(engine, context, item, resizer):
    """Residual prefilter over a fixed, processor-exact PIL baseline.

    Zero initial residual is bitwise equal to the actual native pixel_values.
    The correction is sampled with the baseline's content geometry, so wide
    pages do not apply corrections from a stretched, mismatched image.
    """
    processor, p, m, t = _processor_config(engine)
    baseline = context["prep"]["pv"]
    normalised = unpatchify_normalized(baseline.float(), context["prep"]["gthw"], p, m, t)
    _, _, height, width = normalised.shape
    box = context.get("sampling", {}).get("content_bbox")
    if box is None:
        raise ValueError("Resizer needs an explicit baseline content_bbox from once_bicubic sampling")
    left, top, right, bottom = map(int, box)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Prefilter training requires an unclipped baseline")
    original = _source_tensor(item, baseline.device)
    residual = resizer.prefilter(original)
    residual = F.interpolate(residual, size=(bottom-top, right-left), mode="bilinear",
                             align_corners=False, antialias=True).tanh() * resizer.correction_scale
    residual = F.pad(residual, (left, width-right, top, height-bottom))
    if bool(getattr(processor, "do_normalize", True)):
        residual = residual / residual.new_tensor(processor.image_std)[None, :, None, None]
    # Add after packing to avoid a floating-point round trip changing baseline.
    packed_delta = patchify_normalized(residual, p, m, t)
    return baseline + packed_delta.to(baseline.dtype), residual


def _visual_forward(engine, pixels, grid, checkpointing):
    def call(value):
        visual, deepstack = engine.inner.visual(value, grid_thw=grid)
        if len(deepstack) != 3 or any(stream.shape != visual.shape for stream in deepstack):
            raise ValueError("Visual forward lost native DeepStack alignment")
        return (visual, *deepstack)
    result = checkpoint(call, pixels, use_reentrant=False) if checkpointing and torch.is_grad_enabled() else call(pixels)
    return result[0], list(result[1:])


def adapted_context(engine, context, module, kind, *, item=None, checkpointing=False):
    """Apply a trained module; this same function serves training and generation."""
    kind = _kind(kind)
    if kind not in KINDS:
        raise ValueError("Unknown resolution-training kind")
    result = dict(context)
    if kind in RESIZER_KINDS:
        if item is None:
            raise ValueError("Resizer inference requires the original public image item")
        pixels, residual = resizer_pixel_values(engine, context, item, module)
        visual, deepstack = _visual_forward(engine, pixels, context["prep"]["gthw"], checkpointing)
        result["prefilter_residual"] = residual
    else:
        visual, deepstack = module(context["V"], context["DS"])
    result.update(V=visual, DS=deepstack, trained_input_kind=kind)
    return result


def _forward(engine, context, targets):
    return forward_gold(engine, build_gold_batch(engine, context["prep"], context["V"], context["DS"], targets))


def _teacher(engine, context, answer, teacher_fn):
    targets = answer_token_ids(engine.tok, answer, context["V"].device, max_answer_tokens=128)
    with torch.no_grad():
        value = teacher_fn(engine, context, answer) if teacher_fn else _forward(engine, context, targets)
    if isinstance(value, dict):
        logits, actual_targets = value["logits"], value.get("targets", targets)
    elif isinstance(value, (list, tuple)):
        logits = value[0]
        actual_targets = value[1] if len(value) >= 3 else targets
    else:
        logits, actual_targets = value, targets
    if not torch.equal(torch.as_tensor(actual_targets).to(targets.device), targets):
        raise ValueError("Teacher/student original-answer token prefixes differ")
    if logits.ndim != 2 or logits.shape[0] != len(targets) or not torch.isfinite(logits).all():
        raise ValueError("Full-distribution teacher logits are invalid")
    return logits.detach().cpu(), targets.detach().cpu()


def _cache(engine, items, prepare_fn, run, teacher_fn, low_variant, side):
    directory = run / "cache"
    directory.mkdir(exist_ok=True)
    records = []
    for item in items:
        signature = {key: item[key] for key in (*PUBLIC, "answers", "role")}
        signature.update(low_variant=low_variant, side=side, schema=1)
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        path = directory / (fingerprint + ".pt")
        if not path.exists():
            low = prepare_fn(engine, _public(item), variant=low_variant, side=side)
            high = prepare_fn(engine, _public(item), variant="stock", side=1024)
            logits, targets = _teacher(engine, high, item["answers"][0], teacher_fn)
            low_prep = {key: low["prep"][key] for key in ("ids", "gthw", "img_start", "img_end", "n_vis", "pv")}
            payload = dict(signature=signature, fingerprint=fingerprint, targets=targets, teacher_logits=logits,
                           low=dict(prep=low_prep, V=low["V"], DS=low["DS"], sampling=low.get("sampling", {})),
                           high=dict(V=high["V"], DS=high["DS"]), native_streams=4,
                           answer_in_generation=False, answer_used_for_offline_supervision=True)
            _save(path, _move(payload, "cpu"))
            del low, high, payload
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if loaded["fingerprint"] != fingerprint or loaded["signature"] != signature:
            raise ValueError("Training feature cache provenance mismatch")
        records.append(dict(path=str(path), tokens=len(loaded["targets"]), item=item))
    return records


def _masks(records, kind, seed, visibility_key):
    if kind in ({"ordinaryKD"} | RESIZER_KINDS):
        return [torch.ones(record["tokens"], dtype=torch.bool) for record in records]
    values = [independent_visibility(record["item"], record["tokens"], visibility_key) for record in records]
    if any(value is None for value in values):
        return None
    if kind == "randommaskKD":
        flattened = torch.cat(values)
        generator = torch.Generator().manual_seed(seed)
        shuffled = flattened[torch.randperm(len(flattened), generator=generator)]
        values = list(shuffled.split([record["tokens"] for record in records]))
    return values


def load_trained_input(checkpoint_path, device="cpu"):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    module = (TinyEvidenceResizer(hidden=config["hidden"], correction_scale=config["correction_scale"])
              if config["kind"] in RESIZER_KINDS else
              FourStreamAdapter(config["dimension"], config["bottleneck"]))
    module.load_state_dict(payload["module"], strict=True)
    return module.to(device).eval(), config


def train_input_adapter(engine, fit_items, val_items, prepare_fn, run_dir, kind, seed, steps, *,
                        learning_rate=1e-4, checkpointing=True, teacher_fn=None,
                        low_variant="once_bicubic", side=512, visibility_key="readability_mask",
                        kd_weight=1., ce_weight=.1, distortion_weight=.01,
                        bottleneck=32, hidden=12, correction_scale=.1,
                        numeric_margin_weight=.2, numeric_margin=.2):
    """Train actual native four-stream adapters or a pixel prefilter, then save.

    Updates use fit items only, one image/question per step. Teacher and student
    predict the same original answer prefix. Full vocabulary KL and answer CE
    backpropagate through the frozen native decoder; resizer gradients also
    pass through the native visual encoder, with explicit checkpointing.
    Missing independent visibility annotations produce an explicit blocked
    summary, without substituting model confidence or answer correctness.
    """
    kind = _kind(kind)
    if kind not in KINDS or type(steps) is not int or steps < 1 or learning_rate <= 0:
        raise ValueError("Valid kind, positive steps and learning rate required")
    if side % 32 or side < 32 or min(kd_weight, ce_weight, distortion_weight, numeric_margin_weight, numeric_margin) < 0:
        raise ValueError("Native-aligned resolution and nonnegative losses required")
    fit_items, val_items = list(fit_items), list(val_items)
    _check_splits(fit_items, val_items)
    numeric_labels = {item["item_id"]: numeric_negative(item) for item in (*fit_items, *val_items)} if kind in RESIZER_KINDS else {}
    run = Path(run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    if kind in ("visibilityKD", "randommaskKD"):
        missing = [item["item_id"] for item in (*fit_items, *val_items)
                   if visibility_key not in item or not item.get("readability_source")]
        if missing:
            summary = dict(status="blocked_missing_independent_labels", kind=kind, missing_items=missing,
                           reason="Independent readability annotations are absent; no labels were fabricated",
                           checkpoint=None, optimizer_updates=0)
            _json(run/"summary.json", summary)
            return summary
    torch.manual_seed(seed)
    device = next(engine.model.parameters()).device
    gate = processor_identity_gate(engine) if kind in RESIZER_KINDS else {}
    fit_records = _cache(engine, fit_items, prepare_fn, run, teacher_fn, low_variant, side)
    val_records = _cache(engine, val_items, prepare_fn, run, teacher_fn, low_variant, side)
    fit_masks = _masks(fit_records, kind, seed, visibility_key)
    val_masks = _masks(val_records, kind, seed+1, visibility_key)
    if fit_masks is None or val_masks is None:
        raise AssertionError("Independent visibility labels vanished after cache construction")
    if sum(int(mask.sum()) for mask in fit_masks) == 0:
        summary = dict(status="blocked_no_discernible_fit_tokens", kind=kind, optimizer_updates=0,
                       checkpoint=None, reason="No independently labelled eligible fit token")
        _json(run/"summary.json", summary)
        return summary
    first = torch.load(fit_records[0]["path"], map_location=device, weights_only=False)
    dimension = first["low"]["V"].shape[-1]
    module = (TinyEvidenceResizer(hidden=hidden, correction_scale=correction_scale)
              if kind in RESIZER_KINDS else FourStreamAdapter(dimension, bottleneck)).to(device)
    config = dict(kind=kind, seed=seed, steps=steps, learning_rate=learning_rate, checkpointing=checkpointing,
                  low_variant=low_variant, side=side, dimension=dimension, bottleneck=bottleneck, hidden=hidden,
                  correction_scale=correction_scale, kd_weight=kd_weight, ce_weight=ce_weight,
                  distortion_weight=distortion_weight, visibility_key=visibility_key,
                  numeric_margin_weight=numeric_margin_weight, numeric_margin=numeric_margin,
                  numeric_negative_labels=numeric_labels,
                  fit_ids=[item["item_id"] for item in fit_items], val_ids=[item["item_id"] for item in val_items],
                  checkpoint_selection="fixed_final_update", four_streams=True, native_positions=True,
                  visibility_sources=sorted({str(item.get("readability_source", "none")) for item in (*fit_items, *val_items)}))
    config["supervision_scope"] = ("silver_projection_height_KD"
        if kind in ("visibilityKD", "randommaskKD") and any("silver" in source.lower() for source in config["visibility_sources"])
        else "original_answer_KD")
    config["human_legibility_verified"] = False
    config_path = run/"config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Training configuration changed; use an isolated run directory")
    _json(config_path, config)
    # Identity is tested before optimisation and with the native model in eval.
    with torch.no_grad():
        low = first["low"]
        initial = adapted_context(engine, low, module, kind, item=fit_items[0])
        if kind in RESIZER_KINDS:
            pixels, _ = resizer_pixel_values(engine, low, fit_items[0], module)
            if not torch.equal(pixels, low["prep"]["pv"]):
                raise AssertionError("Zero resizer changed native processor pixel_values")
            gate["initial_pixel_values_bitwise"] = True
        streams_equal = [torch.equal(a, b) for a, b in zip([initial["V"], *initial["DS"]], [low["V"], *low["DS"]])]
        if not all(streams_equal):
            raise AssertionError("Zero adapter/prefilter changed native V or DeepStack")
        original_logits, _ = _forward(engine, low, first["targets"])
        initial_logits, _ = _forward(engine, initial, first["targets"])
        if not torch.equal(original_logits, initial_logits):
            raise AssertionError("Zero adapter/prefilter changed native gold-prefix logits")
        gate.update(initial_four_streams_bitwise=True, initial_logits_bitwise=True)
    _json(run/"identity_gate.json", gate)
    del first, low, initial, original_logits, initial_logits
    optimizer = torch.optim.AdamW(module.parameters(), lr=learning_rate, weight_decay=0.)
    history, start = [], 0
    saved_path = run/"checkpoint.pt"
    if saved_path.exists():
        saved = torch.load(saved_path, map_location=device, weights_only=False)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration mismatch")
        module.load_state_dict(saved["module"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        history, start = saved["history"], int(saved["step"])
        prior_validation_before = saved.get("validation_before")
    else:
        prior_validation_before = None
    rng, schedule = random.Random(seed), []
    while len(schedule) < steps:
        order = list(range(len(fit_records)))
        rng.shuffle(order)
        schedule.extend(order)
    parameter_versions = [parameter._version for parameter in engine.model.parameters()]
    begun = time.perf_counter()

    def objective(record, mask, gradients):
        payload = torch.load(record["path"], map_location=device, weights_only=False)
        context = adapted_context(engine, payload["low"], module, kind, item=record["item"],
                                  checkpointing=checkpointing and gradients)
        logits, correct_nll = _forward(engine, context, payload["targets"])
        losses = discernibility_gated_kd(logits[None].float(), payload["teacher_logits"][None].float(),
                                         mask[None].to(device), labels=payload["targets"][None],
                                         kd_weight=kd_weight, ce_weight=ce_weight)
        distortion = (context["prefilter_residual"].square().mean()
                      if kind in RESIZER_KINDS else losses["loss"]*0)
        answer_margin = losses["loss"]*0
        wrong = numeric_labels.get(record["item"]["item_id"])
        if kind == "discriminative_resizer" and wrong is not None:
            wrong_targets = answer_token_ids(engine.tok, wrong, device, max_answer_tokens=128)
            _, wrong_nll = _forward(engine, context, wrong_targets)
            answer_margin = numeric_margin_loss(correct_nll, wrong_nll, numeric_margin)
        total = losses["loss"] + distortion_weight*distortion + numeric_margin_weight*answer_margin
        return total, dict(kd=float(losses["kd"].detach()), ce=float(losses["ce"].detach()),
                          distortion=float(distortion.detach()), numeric_margin_loss=float(answer_margin.detach()),
                          numeric_negative_available=wrong is not None,
                          numeric_margin_applied=kind == "discriminative_resizer" and wrong is not None,
                          eligible_tokens=int(mask.sum()),
                          answer_tokens=record["tokens"])

    def validation():
        module.eval()
        rows = []
        with torch.no_grad():
            for record, mask in zip(val_records, val_masks):
                loss, diag = objective(record, mask, False)
                rows.append(dict(item_id=record["item"]["item_id"], loss=float(loss), **diag))
        module.train()
        return rows

    with torch.inference_mode(False), torch.enable_grad(), frozen_decoder(engine, checkpointing=checkpointing):
        measured_validation_before = validation()
        validation_before = prior_validation_before if prior_validation_before is not None else measured_validation_before
        module.train()
        for step in range(start, steps):
            index = schedule[step]
            optimizer.zero_grad(set_to_none=True)
            loss, diag = objective(fit_records[index], fit_masks[index], True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite native training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 5., error_if_nonfinite=True)
            if not any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0) for parameter in module.parameters()):
                if fit_masks[index].any():
                    raise AssertionError("Eligible native objective has no gradient to the trainable input module")
            optimizer.step()
            history.append(dict(step=step+1, item_id=fit_records[index]["item"]["item_id"],
                                loss=float(loss.detach()), gradient_norm=float(norm), **diag))
            checkpoint_payload = dict(config=config, module=_move(module.state_dict(), "cpu"),
                                      optimizer=_move(optimizer.state_dict(), "cpu"), step=step+1,
                                      history=history, identity_gate=gate, validation_before=validation_before)
            _save(saved_path, checkpoint_payload)
            _json(run/"progress.json", dict(status="training", kind=kind, step=step+1, total_steps=steps,
                                            latest=history[-1], elapsed_seconds=time.perf_counter()-begun))
        validation_after = validation()
    if parameter_versions != [parameter._version for parameter in engine.model.parameters()]:
        raise AssertionError("Frozen base model weights changed")
    summary = dict(status="complete", kind=kind, checkpoint=str(saved_path), optimizer_updates=steps,
                   parameter_gradients_none=all(parameter.grad is None for parameter in engine.model.parameters()),
                   parameter_versions_unchanged=True, identity_gate=gate, config=config, history=history,
                   validation_before=validation_before, validation_after=validation_after,
                   fit_eligible_tokens=sum(int(mask.sum()) for mask in fit_masks),
                   fit_answer_tokens=sum(record["tokens"] for record in fit_records),
                   numeric_margin_coverage=dict(fit=sum(numeric_labels.get(item["item_id"]) is not None for item in fit_items),
                                                val=sum(numeric_labels.get(item["item_id"]) is not None for item in val_items),
                                                fit_total=len(fit_items), val_total=len(val_items)),
                   numeric_margin_interpretation="digit-mutation silver candidate; wrongness and human readability not independently established",
                   elapsed_seconds=time.perf_counter()-begun,
                   result_scope="training loss only; held-out generation and end-to-end timing still required")
    _json(run/"summary.json", summary)
    return summary
