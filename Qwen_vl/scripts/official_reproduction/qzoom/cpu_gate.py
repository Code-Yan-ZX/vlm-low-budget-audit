"""CPU import and local-processor gate; no model weights or CUDA context."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
from adapter import UPSTREAM, UPSTREAM_COMMIT, official_modules, build_messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor-path", type=Path)
    args = parser.parse_args()
    result = {"upstream_commit": UPSTREAM_COMMIT, "gpu_used": False,
              "model_weights_loaded": False, "checks": {}, "versions": {}}
    try:
        for name in ["torch", "torchvision", "transformers", "flash-attn", "numpy", "accelerate"]:
            result["versions"][name] = importlib.metadata.version(name)
        assert result["versions"]["torch"].startswith("2.4.0")
        assert result["versions"]["transformers"] == "4.57.1"
        assert result["versions"]["flash-attn"].startswith("2.7.3")
        import torch
        import flash_attn
        custom, process = official_modules()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        result["checks"]["custom_and_stock_import"] = custom is not Qwen3VLForConditionalGeneration
        from PIL import Image
        image = Image.new("RGB", (64, 64), "white")
        on = build_messages(image, "Question?", True)
        off = build_messages(image, "Question?", False)
        result["checks"]["official_system_asymmetry"] = on[0]["role"] == "system" and off[0]["role"] == "user"
        result["checks"]["no_cuda_initialization"] = not torch.cuda.is_initialized()
        if args.processor_path:
            processor = AutoProcessor.from_pretrained(args.processor_path, local_files_only=True,
                min_pixels=256*32*32, max_pixels=576*32*32, use_fast=True)
            text = processor.apply_chat_template(on, tokenize=False, add_generation_prompt=True)
            images, videos = process([on])
            inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
            result["processor_smoke"] = {"input_shape": list(inputs.input_ids.shape),
                "image_grid_thw": inputs.image_grid_thw.tolist(), "prompt_text": text}
            result["checks"]["processor_cpu"] = bool(inputs.input_ids.numel())
        result["source_sha256"] = {str(p.relative_to(UPSTREAM)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [UPSTREAM/"qwen_src/qwen3_vl/modeling_qwen3_vl.py", UPSTREAM/"qwen_src/mm_utils.py",
                      UPSTREAM/"qwen-vl-utils/src/qwen_vl_utils/vision_process.py"]}
        result["status"] = "pass" if all(result["checks"].values()) else "fail"
    except Exception:
        result["status"] = "fail"
        result["error"] = traceback.format_exc()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
