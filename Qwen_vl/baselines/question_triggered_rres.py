#!/usr/bin/env python3
"""Question-triggered whole-image upscale (+18%) — reference baseline.

This is the strongest deployment control audited in this repository: starting
from the native whole-image downscale arm (``R-res``, ~20% of native visual
tokens), ONLY the current question text decides whether the whole image is
requested at 18% more pixels. No detector, no answers, no image access.

Provenance (this file is a faithful standalone re-publication of the frozen
experiment code; behaviour of every branch below matches):
  * trigger predicate ......... scripts/rres_auto_roi/locator.py  (question_hints)
  * grid/budget planning ...... scripts/rres_evidence_full/panel.py (uniform118)
  * arm selection ............. scripts/rres_evidence_full/worker.py (line 111-115)
  * message/pixel plumbing .... scripts/hawk_full/engine.py (answer entry)

Measured end state (Qwen2.5-VL-7B, TextVQA VAL 5,000 / ChartQA TEST 2,500 /
RealWorldQA 765), see results/canonical_tables/three_domain_full_reference.csv:
  TextVQA 79.016% vs native R-res 77.260%  ->  +1.756 pp, 95% CI [+1.08, +2.43]
  fixed-16 latency +0.84%..+3.48% (paired CI) over native; 11.4 ms cheaper on
  average than upsampling every question, with a −0.072 pp point estimate gap.

Two usage modes:
  --route-only  CPU, no model. Prints the routing decision and the actual
                processor grid for each (image, question). This is the whole
                decision content of the baseline and the part worth auditing.
  default       Loads Qwen2.5-VL-7B (CUDA, BF16) and answers, logging which
                branch (native vs +18%) each question took.

Minimal run:

    python Qwen_vl/baselines/question_triggered_rres.py \
        --image /path/to/poster.jpg \
        --question "What is written on the red sign?" \
        --route-only

    QWEN2_5_VL_7B_MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct \
    python Qwen_vl/baselines/question_triggered_rres.py \
        --image /path/to/poster.jpg \
        --question "What is written on the red sign?"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

# ----------------------------------------------------------------------------------
# 1. Budget constants frozen by the audited runs
# ----------------------------------------------------------------------------------
# Qwen2.5-VL packs 2x2 patches of 14 px; the processor resizes to multiples of 28.
FACTOR = 28
TOKEN_PIXELS = FACTOR * FACTOR          # 784 px per visual token (post-merge)
# Native full-resolution budget of the stock processor (qwen_vl_utils defaults
# are widened by the experiment engine; see hawk_full/engine.py line 228).
NATIVE_MIN_PIXELS = 1280 * TOKEN_PIXELS
NATIVE_MAX_PIXELS = 16384 * TOKEN_PIXELS
RRES_RATIO = 0.20                       # native R-res: ceil(0.2 * N) tokens
UPSCALE_RATIO = 1.18                    # the +18% requested-area control
MAX_NEW_TOKENS = 2048                   # natural generation cap of the audit
# Near-greedy sampling of the frozen engine (hawk_full/engine.py).
GENERATION_KWARGS = dict(top_p=0.001, top_k=1, temperature=0.01, repetition_penalty=1.0)

# ----------------------------------------------------------------------------------
# 2. The question-text trigger (verbatim from scripts/rres_auto_roi/locator.py).
#    It only reads the question: "does this question need fine text readout?"
# ----------------------------------------------------------------------------------
_READOUT = re.compile(
    r"\b(read|says?|say(?:ing)?|written|spell\w*|words?|letters?|numbers?|digits?|"
    r"names?|brands?|company|manufacturer|logo|initials?|price|cost|year|dates?|"
    r"time|clock|address|phone|telephone|email|website|link|license|licence|"
    r"registration|slogan|phrase|text|title|author|labeled|labelled|label|"
    r"printed|displayed|caption|headlines?|serial|edition|model|volume)\b"
)
_QUANTITY_UNITS = re.compile(
    r"\bhow (?:many|much) (?:degrees|square|cubic|feet|met(?:er|re)s?|yards?|miles?|"
    r"kilomet(?:er|re)s?|centimet(?:er|re)s?|millimet(?:er|re)s?|inches|pounds?|"
    r"kilograms?|ounces?|grams?|calories|percent|dollars?|euros?)\b"
)


def question_triggers_upscale(question: str) -> bool:
    """True -> request the whole image at +18% pixels; False -> stay at R-res.

    The trigger is deliberately crude keyword/regex matching on the question
    alone: no OCR, no detector, no image access, so its cost is a regex and its
    behaviour is fully inspectable. In the audited runs it activated on 26.9%
    of official TextVQA VAL questions.
    """
    # VLMEvalKit-style prompts append the answer instruction; only the question
    # body is matched, exactly as in the frozen locator.
    text = question.split("\nAnswer the question", 1)[0].lower()
    return bool(_READOUT.search(text) or _QUANTITY_UNITS.search(text))


# ----------------------------------------------------------------------------------
# 3. Grid planning (panel.py / engine.py): from source pixels to requested tokens.
# ----------------------------------------------------------------------------------
try:  # prefer the pinned upstream resize so the plan matches the experiments exactly
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))
    from qwen_vl_utils import smart_resize  # type: ignore
except Exception:  # fallback: same arithmetic as qwen-vl-utils v0.0.8 smart_resize
    def smart_resize(height: int, width: int, factor: int = FACTOR,
                     min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280):
        if min(height, width) < factor:
            raise ValueError("image side shorter than one merge block")
        h_bar = round(height / factor) * factor
        w_bar = round(width / factor) * factor
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((height * width) / max_pixels)
            h_bar = math.floor(height / beta / factor) * factor
            w_bar = math.floor(width / beta / factor) * factor
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (height * width))
            h_bar = math.ceil(height * beta / factor) * factor
            w_bar = math.ceil(width * beta / factor) * factor
        return h_bar, w_bar


def plan_budgets(width: int, height: int) -> dict:
    """Reproduce the frozen geometry pipeline, one image at a time.

    native_n   visual tokens the stock processor would use (up to its budget)
    rres_k     requested R-res tokens = ceil(0.2 * native_n)
    upscale_k  requested +18% tokens  = ceil(1.18 * rres_k)
    grids/tokens per arm are after smart_resize rounding: requested pixels are
    quantised by the processor, so per-question ACTUAL tokens are what counts.
    """
    native_h, native_w = smart_resize(height, width, factor=FACTOR,
                                      min_pixels=NATIVE_MIN_PIXELS, max_pixels=NATIVE_MAX_PIXELS)
    native_n = native_h * native_w // TOKEN_PIXELS
    rres_k = max(1, math.ceil(native_n * RRES_RATIO))
    upscale_k = math.ceil(rres_k * UPSCALE_RATIO)          # panel.py line 66
    rres_h, rres_w = smart_resize(height, width, factor=FACTOR,
                                  min_pixels=rres_k * TOKEN_PIXELS, max_pixels=rres_k * TOKEN_PIXELS)
    up_h, up_w = smart_resize(height, width, factor=FACTOR,
                              min_pixels=upscale_k * TOKEN_PIXELS, max_pixels=upscale_k * TOKEN_PIXELS)
    return {
        "native_visual_tokens_without_encoding": native_n,
        "rres20": {"requested_k": rres_k, "grid": [rres_h, rres_w],
                   "actual_visual_tokens": rres_h * rres_w // TOKEN_PIXELS},
        "uniform118": {"requested_k": upscale_k, "grid": [up_h, up_w],
                       "actual_visual_tokens": up_h * up_w // TOKEN_PIXELS},
    }


def route(image_path: str, question: str) -> dict:
    """Full decision content of the baseline for one request (no model needed)."""
    from PIL import Image
    with Image.open(image_path) as image:
        width, height = image.size
    plan = plan_budgets(width, height)
    triggered = question_triggers_upscale(question)
    chosen = "uniform118" if triggered else "rres20"
    return {"image": str(image_path), "source_wh": [width, height],
            "triggered_by_question_text": triggered, "action": chosen, "plan": plan}


# ----------------------------------------------------------------------------------
# 4. Optional answering path — identical plumbing to the frozen engine:
#    image content dict carries min_pixels/max_pixels of the chosen arm.
# ----------------------------------------------------------------------------------
def load_model(model_path: str, device: str):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForVision2Seq.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval()
    return processor, model


def answer(processor, model, image_path: str, question: str, decision: dict, device: str) -> dict:
    import torch

    arm = decision["plan"][decision["action"]]
    pixels = arm["requested_k"] * TOKEN_PIXELS
    # Same message shape as Qwen2VLChat / engine.py: min=max pins the grid.
    messages = [{"role": "user", "content": [
        {"type": "image", "image": "file://" + str(Path(image_path).resolve()),
         "min_pixels": pixels, "max_pixels": pixels},
        {"type": "text", "text": question},
    ]}]
    from qwen_vl_utils import process_vision_info  # runtime env ships this package

    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=rendered, images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, **GENERATION_KWARGS)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    text = processor.batch_decode(trimmed, skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0]
    return {"answer": text, "action": decision["action"],
            "grid": arm["grid"], "actual_visual_tokens": trimmed[0].shape[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", action="append", default=[],
                        help="question text; repeatable")
    parser.add_argument("--questions-file", help="JSONL/TSV file with columns image<TAB>question")
    parser.add_argument("--model-path", default=os.environ.get(
        "QWEN2_5_VL_7B_MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--route-only", action="store_true",
                        help="CPU decision dump; no model is loaded")
    args = parser.parse_args(argv)

    pairs = [(args.image, q) for q in args.question]
    if args.questions_file:
        for line in Path(args.questions_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                image, question = line.split("\t", 1)
                pairs.append((image.strip(), question.strip()))
    if not pairs:
        parser.error("provide --question and/or --questions-file")

    results = []
    for image, question in pairs:
        decision = route(image, question)
        if not args.route_only:
            if not hasattr(main, "_loaded"):
                main.processor, main.model = load_model(args.model_path, args.device)
                main._loaded = True
            decision.update(answer(main.processor, main.model, image, question, decision, args.device))
        results.append(decision)
        print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
