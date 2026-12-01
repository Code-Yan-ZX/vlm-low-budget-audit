"""Freeze label-free resolution policies and execute one stock request per arm."""

import hashlib
import math
import time

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS


ACTIONS = ("rres", "uniform")
POLICIES = ("question", "global", "local", "random", "sham")
TIMED_ARMS = (*ACTIONS, *POLICIES[:-1])
TIMING_REPEATS = 2
SHARE = .25
UNIFORM_FACTOR = 1.06
NATURAL_CAP = 2048
FIXED_CAP = 16
SHAM_QUESTION = "text in this image"


def hashed(domain, value):
    return int.from_bytes(hashlib.sha256(f"rres-resolution-v1/{domain}/{value}".encode()).digest(), "big")


def ordered(values, domain):
    return sorted(values, key=lambda value: hashed(domain, value))


def geometry(resize, source_wh):
    w, h = source_wh
    full_h, full_w = resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    requested = (full_h * full_w // 784 + 4) // 5
    budgets = (requested * 784, math.ceil(requested * UNIFORM_FACTOR) * 784)
    grids = []
    for budget in budgets:
        target_h, target_w = resize(h, w, factor=28, min_pixels=budget, max_pixels=budget)
        grids.append([target_w, target_h])
    return dict(zip(ACTIONS, ({"pixels": b, "wh": wh} for b, wh in zip(budgets, grids))))


def score_key(value, item):
    return [float(value), f"{hashed('ties', item['parent']):064x}"]


def threshold(values):
    """Top quarter of disjoint development requests, using parent hash to break ties."""
    count = math.ceil(len(values) * SHARE)
    return sorted(values, reverse=True)[count - 1]


def decisions(item, features, thresholds, arms=POLICIES):
    scores = {"question": "question_score", "global": "global_score",
              "local": "local_score", "sham": "control_score"}
    output = {}
    for arm in arms:
        if arm == "random":
            higher = hashed("random", item["parent"]) < (1 << 254)
        else:
            higher = score_key(features[scores[arm]], item) >= thresholds[arm]
        output[arm] = "uniform" if higher else "rres"
    return output


def extract(engine, selector, item, grid, arm):
    from .selector import pixel_scores, question_score

    if arm == "random":
        return {}
    if arm == "question":
        return {"question_score": question_score(item["question"])}
    from qwen_vl_utils.vision_process import to_rgb

    low, high = (tuple(grid[a]["wh"]) for a in ACTIONS)
    with engine.Image.open(item["image_path"]) as image:
        source = to_rgb(image)
        if source.size != tuple(item["source_wh"]):
            raise ValueError("Frozen source geometry changed")
        if arm == "global":
            return {"global_score": float(pixel_scores(source, low, high)["global_score"])}
        mismatch = SHAM_QUESTION if arm == "all" else None
        return selector.select(source, low, high, item["question"], mismatched_question=mismatch)


def request(engine, selector, item, grid, arm, cap, deadline, *, thresholds=None, gate=False, forced=False):
    started = time.perf_counter()
    if arm in ACTIONS:
        action, router_ms = arm, 0.0
    else:
        features = extract(engine, selector, item, grid, arm)
        action = decisions(item, features, thresholds, (arm,))[arm]
        router_ms = (time.perf_counter() - started) * 1000
    options = {"variant": "rres20"} if action == "rres" else {
        "variant": "full", "min_pixels": grid[action]["pixels"], "max_pixels": grid[action]["pixels"]}
    native = engine.answer(item["image_path"], item["prompt"], **options, max_new_tokens=cap,
                           deadline=deadline, force_length=forced, gate_mode=gate, return_first_logits=gate)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {"native": native, "action": action, "elapsed_ms": elapsed_ms, "router_ms": router_ms}


def valid(result, grid, cap, forced):
    native = result["native"]
    wh = grid[result["action"]]["wh"]
    return (
        native["status"] == "complete" and not native["deadline_exceeded_on_return"]
        and all(native["runtime_integrity"].values())
        and 0 < native["generated_tokens"] <= cap
        and (not forced or native["generated_tokens"] == cap)
        and native["initial_visual_tokens"] == native["actual_keep_tokens"] == wh[0] * wh[1] // 784
        and native["image_grid_thw"] == [[1, wh[1] // 14, wh[0] // 14]]
        and result["elapsed_ms"] > 0
    )
