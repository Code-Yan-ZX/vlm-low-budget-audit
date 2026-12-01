"""Exact GPU request roster for a bounded diagnostic."""

import hashlib

from .prepare import SUFFIX

NATURAL_CAP = 32
GATE_CAP = 16


def roster(items):
    requests = []
    for row in items:
        identity = row["id"]
        if identity in ("controlled_00_base", "TextVQA_TRAIN_15296"):
            for view in ("low", "low_frozen"):
                requests.append(("gate", identity, view, "target", GATE_CAP))
        for question in row["questions"]:
            requests.append(("qa", identity, "low", question, NATURAL_CAP))
        if row["role"] == "exposed" or (row["role"] == "controlled" and row["edition"] != "distractor_edit"):
            for view in ("high", "low_up"):
                requests.append(("qa", identity, view, "target", NATURAL_CAP))
    gates = [row for row in requests if row[0] == "gate"]
    quality = [row for row in requests if row[0] == "qa"]
    return gates + sorted(quality, key=lambda row: hashlib.sha256("/".join(row[1:4]).encode()).digest())


def call(engine, row, view, question, cap, deadline, gate):
    if view == "low":
        geometry = row["views"]["low_frozen"]["wh"]
        options = {"variant": "rres20"}
    else:
        geometry = row["views"][view]["wh"]
        budget = geometry[0] * geometry[1]
        options = {"variant": "full", "min_pixels": budget, "max_pixels": budget}
    prompt = row.get("original_prompt") if question == "natural" else None
    prompt = prompt or row["questions"][question] + SUFFIX
    result = engine.answer(row["paths"][view], prompt, **options, deadline=deadline, force_length=gate,
                           gate_mode=gate, return_first_logits=gate, max_new_tokens=cap)
    width, height = geometry
    ok = (
        result["status"] == "complete" and not result["deadline_exceeded_on_return"]
        and all(result["runtime_integrity"].values())
        and result["initial_visual_tokens"] == result["actual_keep_tokens"] == width * height // 784
        and result["image_grid_thw"] == [[1, height // 14, width // 14]]
        and 0 < result["generated_tokens"] <= cap
        and (not gate or result["generated_tokens"] == cap)
    )
    return result, ok
