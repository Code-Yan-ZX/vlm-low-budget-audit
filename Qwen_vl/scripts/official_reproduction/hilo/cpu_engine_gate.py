"""Exercise Engine.answer with native local processor and tiny random models."""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration as Stock
import qwen_vl_utils

from . import adapter_v2 as fixed
from .cpu_qualification import tiny_config
from .engine_v2 import Engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve attempts by selecting a fresh output path")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    module = fixed.model_module()
    from hilo_prune.patches import image_to_merged_patch_features
    config = tiny_config(module)
    # Keep the real native tokenizer IDs and 16-pixel patch format, while
    # retaining tiny hidden widths, depth and random initialized weights.
    config.text_config.vocab_size = 151936
    config.vision_config.patch_size = 16
    config.image_token_id = 151655
    config.video_token_id = 151656
    config.vision_start_token_id = 151652
    config.vision_end_token_id = 151653
    custom = module.Qwen3VLForConditionalGeneration(config).eval()
    stock = Stock(copy.deepcopy(config)).eval()
    stock.load_state_dict(custom.state_dict(), strict=True)
    engines = []
    for stock_mode, model in [(False, custom), (True, stock)]:
        # Deliberately avoid Engine.__init__: no pretrained weights are loaded.
        # All answer(), native processing, generation and state-reset code is
        # the production wrapper, with a real tiny model supplied here.
        engine = Engine.__new__(Engine)
        engine.device = torch.device("cpu")
        engine.stock = stock_mode
        engine.model_path = "tiny_random_weight_fixture"
        engine.processor_path = str(args.processor.resolve())
        engine.upstream_dir = str(fixed.DEFAULT_UPSTREAM)
        engine.attn_implementation = "eager"
        engine.min_pixels = 4 * 32 * 32
        engine.max_pixels = 16 * 32 * 32
        engine.keep_ratio = 0.1
        engine.candidate_ratio, engine.prune_layer, engine.fusion = 0.3, 2, True
        engine.local_files_only = True
        engine._AutoProcessor = AutoProcessor
        engine._processors = {}
        engine.process_vision_info = qwen_vl_utils.process_vision_info
        engine.vision_utils_file = qwen_vl_utils.__file__
        engine.processor = engine._processor_for(engine.min_pixels, engine.max_pixels)
        engine.tokenizer = AutoTokenizer.from_pretrained(args.processor, local_files_only=True)
        engine.patch_features = image_to_merged_patch_features
        engine.model = model
        engine.loading_info = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}
        engines.append(engine)
    image = args.output / "synthetic_64_rgb.png"
    Image.new("RGB", (64, 64), (30, 90, 150)).save(image)
    a = engines[0].answer(image, "What color is the image?", max_new_tokens=3,
                          keep_ratio=1, fusion=False, force_length=True,
                          return_input_token_ids=True)
    b = engines[1].answer(image, "What color is the image?", max_new_tokens=3,
                          force_length=True, return_input_token_ids=True)
    assert a["input_token_ids"] == b["input_token_ids"]
    assert a["output_token_ids"] == b["output_token_ids"]
    assert a["keep_tokens"] == b["keep_tokens"] == a["visual_tokens"]
    c = engines[0].answer(image, "What color is the image?", max_new_tokens=3,
                          keep_ratio=0.1, force_length=True)
    d = engines[0].answer(image, "What color is the image?", max_new_tokens=3,
                          keep_ratio=0.1, force_length=True)
    assert c["output_token_ids"] == d["output_token_ids"]
    assert c["keep_tokens"] == max(1, round(c["visual_tokens"] * 0.1))
    assert engines[0].model.model.language_model.config.hilo_keep_ratio == config.text_config.hilo_keep_ratio
    assert all(layer.self_attn.use_pre_prune_fusion for layer in engines[0].model.model.language_model.layers)
    report = {
        "kind": "CPU production Engine.answer gate with native processor and tiny random vision/language weights",
        "pretrained_weights_loaded": False, "gpu_used": False,
        "processor_path": str(args.processor.resolve()),
        "qwen_vl_utils": importlib.metadata.version("qwen-vl-utils"),
        "qwen_vl_utils_path": qwen_vl_utils.__file__,
        "full_keep_stock_input_and_output_ids_identical": True,
        "pruned_repeat_fresh_state_identical": True,
        "keep_ratio_and_fusion_settings_restored": True,
        "stock_and_custom_keep_all": [a, b], "pruned": [c, d],
        "scope_limit": "Real wrapper/native preprocessing and tiny generation only; constructor pretrained loading and A40 identity remain for root GPU owner.",
        "all_passed": True,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("stock_and_custom_keep_all", "pruned")}, indent=2))


if __name__ == "__main__":
    main()
