"""Ground the object carrying a requested detail in the native thumbnail."""

import re

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_auto_roi.run import snap_box
from scripts.rres_foveated_canvas.warp import plan, render


REFERENT = re.compile(r"\b(?:written on|shown on|printed on|displayed on|read on|"
                      r"on|of|behind|above|below|near|under|inside|in)\s+"
                      r"(?:the|this|that|his|her|its|an?)\s+([\w' -]+)", re.I)
PROPERTY = re.compile(r"\b(?:name|brand|logo|number|letters?|word|text|company|"
                       r"manufacturer|year|time|price|cost|serial)\s+(?:is|does|can you read)\s+"
                       r"(?:the|this|that|his|her|its|an?)\s+([\w' -]+)", re.I)
TAIL = re.compile(r"\b(?:say|read|written|printed|displayed|shown|named|made|with the|"
                  r"on the|in the|of the|at the|from the|behind|above|below|to the|that is)\b", re.I)
GENERIC = {"picture", "photograph", "image", "background", "foreground", "photo"}


def referent(question):
    for pattern in (REFERENT, PROPERTY):
        for match in pattern.finditer(question):
            phrase = TAIL.split(match.group(1), maxsplit=1)[0].strip().lower()
            if phrase and phrase not in GENERIC and 1 <= len(phrase.split()) <= 6:
                return phrase
    return None


def decision_box(box, max_area=.40):
    x0, y0, x1, y1 = [max(0., min(1., value)) for value in box]
    if x1 <= x0 or y1 <= y0:
        return None
    padding_x = max(.014, .05 * (x1 - x0))
    padding_y = max(.014, .05 * (y1 - y0))
    x0, y0, x1, y1 = max(0., x0-padding_x), max(0., y0-padding_y), min(1., x1+padding_x), min(1., y1+padding_y)
    if (x1-x0)*(y1-y0) > max_area or max(x1-x0, y1-y0) > .84:
        return None
    return (x0, y0, x1, y1)


def shift_box(box):
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    center = (x0+x1)/2, (y0+y1)/2
    x, y = max(((x, y) for x in (0., 1.-w) for y in (0., 1.-h)),
               key=lambda loc: (loc[0]+w/2-center[0])**2+(loc[1]+h/2-center[1])**2)
    return (x, y, x+w, y+h)


def build(engine, assets, mode):
    if mode not in ("original", "low_pixels", "shifted"):
        raise ValueError(mode)
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    loc = assets / "grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(loc, local_files_only=True, use_fast=False)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        loc, local_files_only=True, use_safetensors=True).to(engine.device).eval().requires_grad_(False)
    model.config.disable_custom_kernels = True

    def run(source_rgb, question, native_rgb):
        metadata = {"grounding_model": "IDEA-Research/grounding-dino-tiny",
                    "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71", "mode": mode}
        phrase = referent(question) if question_hints(question)["text_readout"] else None
        metadata["phrase"] = phrase
        if phrase is None:
            return native_rgb, dict(metadata, reason="no_local_reading_referent")
        thumbnail = native_rgb.copy()
        thumbnail.thumbnail((448, 448))
        packet = processor(images=thumbnail, text=phrase + ".", do_resize=False, return_tensors="pt").to(engine.device)
        with engine.torch.inference_mode():
            output = model(**packet)
            found, = processor.post_process_grounded_object_detection(output, packet.input_ids,
                threshold=.30, text_threshold=.25, target_sizes=[(1, 1)])
            scores = found["scores"].detach().cpu().tolist()
            boxes = found["boxes"].detach().cpu().tolist()
        hints = question_hints(question)
        ranked = []
        for score, raw_box in zip(scores, boxes, strict=True):
            box = decision_box(raw_box)
            if box is not None:
                x0, y0, x1, y1 = box
                distance = sum(abs(pos - expected) for pos, expected in
                    (((x0+x1)/2, hints["x"]), ((y0+y1)/2, hints["y"])) if expected is not None)
                ranked.append((score - .16 * distance, score, box))
        if not ranked:
            return native_rgb, dict(metadata, reason="no_confident_local_object", detected=len(scores))
        _, score, box = max(ranked)
        action_box = shift_box(box) if mode == "shifted" else box
        selected = snap_box(action_box, native_rgb.size)
        raster = render(native_rgb if mode == "low_pixels" else source_rgb, plan(selected, native_rgb.size))
        return raster, dict(metadata, reason="local_object", detected=len(scores), box=box,
                            transformed_box=selected, confidence=score)

    return run
