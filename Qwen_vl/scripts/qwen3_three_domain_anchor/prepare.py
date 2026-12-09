"""Freeze items, targets, per-question grids, the trigger and the timing roster."""

from argparse import ArgumentParser
from collections import Counter
import importlib.util
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):                      # allow `python -m scripts.qwen3_three_domain_anchor.prepare`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.qwen3_three_domain_anchor.common import *  # noqa: F401,F403
    from scripts.qwen3_three_domain_anchor import common as C
else:
    from . import common as C

TRIGGER_PATH = C.REPO / "Qwen_vl/baselines/question_triggered_rres.py"


def load_trigger():
    spec = importlib.util.spec_from_file_location("question_triggered_rres", str(TRIGGER_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(run: Path):
    panel_path = run / "panel.json"
    if panel_path.exists():
        raise FileExistsError(f"frozen panel already exists: {panel_path}")
    run.mkdir(parents=True, exist_ok=True)

    items = C.read_json(C.LEGACY_DATA / "manifest.json")["items"]
    targets = C.read_json(C.LEGACY_DATA / "targets_private.json")["targets"]
    sizes = C.read_json(C.LEGACY_DATA / "source_sizes.json")
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items) or set(by_id) != set(targets) or len(targets) != 8265:
        raise RuntimeError("manifest/targets identity mismatch")
    if Counter(i["dataset"] for i in items) != Counter(C.COUNTS):
        raise RuntimeError("official dataset counts differ from the protocol")
    for uid, item in by_id.items():
        if not Path(item["image_path"]).exists():
            raise RuntimeError(f"missing frozen image for {uid}")

    trigger = load_trigger()
    plan = {}
    for uid, item in by_id.items():
        width, height = sizes[uid]
        entry = C.plan_pixels(width, height)
        entry["triggered"] = bool(trigger.question_triggers_upscale(item["question"]))
        plan[uid] = entry

    # Timing roster: TIMING_PARENTS parents per domain (stable hash), one question each.
    timing = {}
    for domain in C.DATASETS:
        parents = sorted({i["parent"] for i in items if i["dataset"] == domain})
        chosen = C.stable_order(parents, f"q3-anchor-timing-{domain}")[:C.TIMING_PARENTS]
        picked = []
        for parent in chosen:
            picked.append(C.stable_order([u for u in by_id if by_id[u]["parent"] == parent],
                                         f"q3-anchor-question-{parent}")[0])
        if len(picked) != C.TIMING_PARENTS:
            raise RuntimeError(f"timing roster incomplete for {domain}")
        timing[domain] = picked
    biggest = max((u for u in by_id if by_id[u]["dataset"] == "TextVQA_VAL"),
                  key=lambda u: plan[u]["rres20"]["k"])

    # Gates: per domain one triggered + one non-triggered timing item
    # (when available), plus the largest planned grid.
    gates = []
    for domain in C.DATASETS:
        pool = timing[domain]
        trig = [u for u in pool if plan[u]["triggered"]]
        rest = [u for u in pool if not plan[u]["triggered"]]
        if trig:
            gates.append(trig[0])
        if rest:
            gates.append(rest[0])
    gates.append(biggest)
    gates = list(dict.fromkeys(gates))

    C.save_json(run / "plan.json", plan)
    C.save_json(panel_path, {
        "datasets": C.COUNTS, "arms": list(C.ARMS), "factor": C.FACTOR,
        "token_pixels": C.TOKEN_PIXELS,
        "native_pixels": [C.NATIVE_MIN_PIXELS, C.NATIVE_MAX_PIXELS],
        "rres_ratio": C.RRES_RATIO, "upscale_ratio": C.UPSCALE_RATIO,
        "timing": timing, "timing_repeats": C.TIMING_REPEATS, "fixed_caps": list(C.FIXED_CAPS),
        "gates": gates, "deadlines_seconds": C.DEADLINE_SECONDS,
        "bootstrap": {"seed": C.BOOT_SEED, "draws": C.BOOT_DRAWS},
        "counts": {"items": len(items),
                   "triggered": sum(p["triggered"] for p in plan.values()),
                   "triggered_by_domain": {d: sum(1 for u, i in by_id.items()
                                                  if i["dataset"] == d and plan[u]["triggered"])
                                           for d in C.DATASETS}},
        "sha256": {
            "manifest": C.sha256_file(C.LEGACY_DATA / "manifest.json"),
            "targets": C.sha256_file(C.LEGACY_DATA / "targets_private.json"),
            "source_sizes": C.sha256_file(C.LEGACY_DATA / "source_sizes.json"),
            "prereg": C.sha256_file(C.PREREG),
            "trigger_module": C.sha256_file(TRIGGER_PATH),
            "model_config": C.sha256_file(C.MODEL / "config.json"),
            "model_processor": C.sha256_file(C.MODEL / "preprocessor_config.json"),
        },
    })

    snapshot = run / "snapshot"
    snapshot.mkdir(exist_ok=True)
    shutil.copy2(C.PREREG, snapshot / C.PREREG.name)
    shutil.copy2(TRIGGER_PATH, snapshot / TRIGGER_PATH.name)
    shutil.copy2(C.REPO / "AGENTS.md", snapshot / "AGENTS.md")
    C.save_json(run / "status.json", {"stage": "prepared", "items": len(items)})
    print(f"prepared {len(items)} items; gates={len(gates)}; "
          f"triggered={sum(p['triggered'] for p in plan.values())}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(C.RUN))
    prepare(Path(parser.parse_args().run))
