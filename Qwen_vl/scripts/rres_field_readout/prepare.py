"""Qualify concrete inputs and freeze a field-readout run."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil
import sys

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha

from .experiment import TIMING_REPEATS, ordered
from .launch import PRIOR
from .localize import CaptureInputs
from .reader import Reader, ocr_assets


DOC = "rres_field_readout_prereg_20261120.md"
BASE_COUNTS = {"confirm": 320, "dev": 24, "transfer": 64, "challenge": 32}
PRIOR_CONTRACT = "0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7"


def qualify(items):
    import torch
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoConfig, AutoProcessor

    from scripts.rres_repair.common import MIN_PIXELS, MAX_PIXELS

    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    outcomes = {}
    for item in items:
        w, h = item["source_wh"]
        full_h, full_w = smart_resize(h, w, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        pixels = ((full_h * full_w // 784 + 4) // 5) * 784
        messages = [{"role": "user", "content": [
            {"type": "image", "image": "file://" + item["image_path"],
             "min_pixels": pixels, "max_pixels": pixels}, {"type": "text", "text": item["prompt"]}]}]
        images, videos = process_vision_info([messages])
        rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        wrapper = CaptureInputs(processor, config.image_token_id)
        encoded = wrapper(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
        _, gh, gw = encoded.image_grid_thw.tolist()[0]
        if images[0].size != (14 * gw, 14 * gh):
            raise RuntimeError("R-res PIL view and native processor grid disagree")
        outcomes[item["id"]] = {"visual_grid_hw": [gh // 2, gw // 2], "actual_k": gh * gw // 4,
                                "low_wh": list(images[0].size)}
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU checks initialized CUDA")
    with Reader() as reader:
        return {"stock_cpu_inputs": outcomes, "reader_version": reader.version}


def prepare(run):
    run = run.resolve()
    if (run / "freeze.json").exists() or (run / "launch.json").exists():
        raise FileExistsError("Existing frozen run")
    items = read(run / "data/manifest.json")
    keys = {"id", "parent", "dataset", "image_path", "source_wh", "prompt", "question", "role"}
    if (Counter(item["role"] for item in items) != BASE_COUNTS
            or len({item["id"] for item in items}) != len(items)
            or len({item["parent"] for item in items}) != len(items)
            or any(set(item) != keys for item in items)
            or not (run / "data/lineage.json").is_file()):
        raise ValueError("Missing fixed panel or inconsistent public schema")
    by_role = {role: [item["id"] for item in items if item["role"] == role] for role in BASE_COUNTS}
    main = [item["id"] for item in items if item["role"] != "dev"]
    timing = []
    for role, count in (("confirm", 48), ("challenge", 16), ("transfer", 16)):
        timing.extend(ordered(by_role[role], "timing-" + role)[:count])
    gates = [ordered(by_role[role], "identity-gate-" + role)[0] for role in ("dev", "challenge", "transfer")]
    calibration = ordered(by_role["dev"], "calibration")
    panel = dict(items=items, main=main, timing=timing, calibration=calibration, gates=gates,
                 post_load_seconds=1800, hard_seconds=2100,
                 expected={"gate": 2 * len(gates), "warmup": 5, "calibration": 10 * len(calibration),
                           "timing": 5 * TIMING_REPEATS * len(timing), "qa": 2 * len(main)})
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    cpu = qualify([item for item in items if item["id"] in set(gates + calibration)])
    save(run / "panel.json", panel)
    save(run / "cpu_gates.json", cpu)
    source = ROOT / "Qwen_vl/scripts/rres_field_readout"
    copy_files = list(source.glob("*.py")) + [ROOT / "docs" / name for name in (DOC, "RESEARCH_CURRENT.md")]
    copied = []
    for file in copy_files:
        destination = run / "snapshot" / file.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, destination)
        copied.append(destination)

    inherited = sha(PRIOR / "freeze.json")
    if inherited != PRIOR_CONTRACT:
        raise ValueError("Inherited frozen runtime contract changed")
    runtime = [
        entry for entry in read(PRIOR / "freeze.json")["files"]
        if Path(entry["path"]).is_relative_to(PRIOR / "snapshot/Qwen_vl")
        or Path(entry["path"]).is_relative_to(UPSTREAM)
        or Path(entry["path"]).is_relative_to(MODEL)
        or ("site-packages/vlmeval/" in entry["path"]
            and entry["path"].endswith(("vqa_eval.py", "misc.py", "matching_util.py",
                                        "multiple_choice.py", "image_mcq.py", "image_vqa.py")))
    ]
    from .report import OLD_SCORES
    files = set(copied + [PRIOR / "freeze.json", run / "panel.json", run / "cpu_gates.json", OLD_SCORES])
    files.update((run / "data").glob("*.json"))
    files.update(Path(item["image_path"]) for item in items)
    files.update(ocr_assets())
    entries = {entry["path"]: entry for entry in runtime}
    entries.update({str(p): {"path": str(p), "sha256": sha(p)} for p in files})
    save(run / "freeze.json", {"schema": 1, "files": [entries[k] for k in sorted(entries)],
                               "prior_runtime_contract_sha256": inherited})
    print({"frozen_files": len(entries), "freeze_sha256": sha(run / "freeze.json"),
           "expected": panel["expected"], "cpu_inputs": len(cpu["stock_cpu_inputs"])})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    prepare(parser.parse_args().run)
