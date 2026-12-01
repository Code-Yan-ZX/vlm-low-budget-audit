"""Post-answer local readout on the stock R-res generation path."""
from contextlib import nullcontext
import hashlib
import math
import re
import time

from scripts.rres_repair.common import MIN_PIXELS, MAX_PIXELS

from .localize import choose_box, observe
from .reader import crop_low, field_kind


NATURAL_CAP = 2048
FIXED_CAP = 16
FIELD_ARMS = ("rres", "local_hr", "local_lr", "ordinary_ocr")
QUALITY_ARMS = (*FIELD_ARMS, "uniform")
UNIFORM_FACTORS = {"uniform_106": 1.06, "uniform_112": 1.12, "uniform_125": 1.25}
TIMING_REPEATS = 3

# Only skip obvious non-field questions before the probe; the draft-dependent
# policy below is the authority for making replacements.
NON_FIELD = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|has|have)\b|"
    r"^\s*(?:what|which) (?:is the )?colou?r\b|^\s*how many\b(?!\s+(?:ml|cl|mg|kg|oz|g|cm|mm)\b)",
    re.IGNORECASE,
)


def ordered(items, domain):
    return sorted(items, key=lambda v: hashlib.sha256(f"field-readout-v1/{domain}/{v}".encode()).digest())


def uniform_pixels(engine, source_wh, arm):
    full_h, full_w = engine.smart_resize(
        source_wh[1], source_wh[0], factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    budget = math.ceil(full_h * full_w / 784 * .2)
    return math.ceil(budget * UNIFORM_FACTORS[arm]) * 784


def draft_text(engine, result, forced):
    if not forced:
        return result["text"]
    eos = engine.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    token_ids = result["output_token_ids"]
    first_end = next((i for i, token in enumerate(token_ids) if token in eos_ids), len(token_ids))
    return engine.processor.tokenizer.decode(
        token_ids[:first_end], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def validate_native(result, cap, forced):
    return (
        result["status"] == "complete" and not result["deadline_exceeded_on_return"]
        and all(result["runtime_integrity"].values())
        and 0 < result["generated_tokens"] <= cap
        and (not forced or result["generated_tokens"] == cap)
        and result["initial_visual_tokens"] == result["actual_keep_tokens"]
        and result["elapsed_ms"] > 0
    )


def request(engine, reader, item, arms, cap, deadline, *, forced=False, gate=False,
            force_probe=False):
    question = item["question"]
    started = time.perf_counter()
    first_arm = arms[0]
    uniform = first_arm in UNIFORM_FACTORS
    need_loc = any(arm in ("local_hr", "local_lr") for arm in arms)
    active_probe = need_loc and (force_probe or not NON_FIELD.search(question))
    options = dict(max_new_tokens=cap, force_length=forced, deadline=deadline,
                   gate_mode=gate, return_first_logits=gate)
    scope = observe(engine) if active_probe else nullcontext(None)
    if uniform:
        pixels = uniform_pixels(engine, item["source_wh"], first_arm)
        options.update(variant="full", min_pixels=pixels, max_pixels=pixels)
    else:
        options.update(variant="rres20")
    with scope as captured:
        native = engine.answer(item["image_path"], item["prompt"], **options)
    draft = draft_text(engine, native, forced)
    predictions = {first_arm: draft} if uniform else {"rres": draft}
    diagnostics = {}
    locator = None
    localization_ms = 0.0
    kind = field_kind(question, draft) if set(arms) & set(FIELD_ARMS[1:]) else None
    if active_probe and kind is not None:
        mark = time.perf_counter()
        locator = choose_box(captured, item["source_wh"])
        localization_ms = (time.perf_counter() - mark) * 1000
    extra = [arm for arm in arms if arm in FIELD_ARMS[1:]]
    local = [arm for arm in extra if arm in ("local_hr", "local_lr")]
    for arm in extra:
        predictions[arm] = draft
        diagnostics[arm] = {"answer": draft, "changed": False, "reason": "ineligible_field" if kind is None
                            else "not_localized", "reader_ms": 0.0}
    crops_ms = 0.0
    box = locator["box"] if locator else None
    if kind is not None and ("ordinary_ocr" in extra or box):
        from qwen_vl_utils.vision_process import to_rgb

        mark = time.perf_counter()
        crops = {}
        if "ordinary_ocr" in extra or (box and "local_hr" in local):
            with engine.Image.open(item["image_path"]) as image:
                source = to_rgb(image)
                if box and "local_hr" in local:
                    crops["local_hr"] = source.crop(box)
                if "ordinary_ocr" in extra:
                    crops["ordinary_ocr"] = source.copy()
        if box and "local_lr" in local:
            low = captured["low"]
            _, height, width = native["image_grid_thw"][0]
            if low.size != (14 * width, 14 * height):
                raise ValueError("Observed low view does not match the exact native processor grid")
            crops["local_lr"] = crop_low(low, item["source_wh"], box)
        crops_ms = (time.perf_counter() - mark) * 1000
        for arm in extra:
            if arm in crops:
                diagnostic = reader.read(crops[arm], question, draft, kind, ordinary=arm == "ordinary_ocr")
                diagnostics[arm] = diagnostic
                predictions[arm] = diagnostic["answer"]
    elapsed_ms = (time.perf_counter() - started) * 1000
    probe_trace = None
    if captured is not None:
        probe_trace = {"layers": captured["layers"], "vision_calls": captured["vision_calls"],
                       "query_steps": {key: len(value) for key, value in captured["rows"].items()},
                       "observed_low_wh": list(captured["low"].size) if captured["low"] else None}
    return dict(native=native, draft=draft, predictions=predictions, reader=diagnostics,
                field_kind=kind, localization=locator, probe=probe_trace, elapsed_ms=elapsed_ms,
                localization_post_ms=localization_ms, open_and_crop_ms=crops_ms)
