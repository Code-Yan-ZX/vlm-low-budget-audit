"""Count unchanged InternVL3 stock multimage placeholders, without loading weights."""

from argparse import ArgumentParser
import ast
from collections import Counter
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_glm_run as tat
from scripts.rres_roi_readout.stroke_filter_prepare import pin


MODEL = Path("/data/models/huggingface/hub/models--OpenGVLab--InternVL3-8B/snapshots/853e3a797a661694b1b8ece0cb72dc2b23e3dac9")
OUT = tat.ROOT / "cpu_internvl3_native_three_image_budget_20261203"
CONFIGS = ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
           "conversation.py", "configuration_internvl_chat.py", "modeling_internvl_chat.py", "modeling_intern_vit.py")


def inspect_native():
    import torch
    from transformers import AutoTokenizer

    config = read(MODEL / "config.json")
    conversation = MODEL / "conversation.py"
    integration = MODEL / "modeling_internvl_chat.py"
    functions = {}
    exec(compile(conversation.read_text(), str(conversation), "exec"), functions)
    source = ast.parse(integration.read_text())
    chat_model = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "InternVLChatModel")
    chat = next(node for node in chat_model.body if isinstance(node, ast.FunctionDef) and node.name == "chat")
    exec(compile(ast.Module(body=[chat], type_ignores=[]), str(integration), "exec"), functions)
    observed = {}

    def capture(pixel_values, input_ids, attention_mask, **_):
        observed.update(tile_tensor_shape=list(pixel_values.shape), token_ids=input_ids[0].tolist(),
                        unpadded_text_length=int(attention_mask.sum()))
        return input_ids[:, :1]

    vision = config["vision_config"]
    resolution = config["force_image_size"]
    patch = vision["patch_size"]
    downsample = config["downsample_ratio"]
    tile_k = int((resolution // patch) ** 2 * downsample**2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    dummy = SimpleNamespace(device="cpu", num_image_token=tile_k, template=config["template"], system_message="", generate=capture)
    functions["chat"](dummy, tokenizer, torch.zeros(3, 3, resolution, resolution),
                      "<image>\n<image>\n<image>\nRead the number.", {}, num_patches_list=[1, 1, 1])
    slots = []
    for idx, ident in enumerate(observed.pop("token_ids")):
        if ident != dummy.img_context_token_id:
            continue
        if not slots or idx != slots[-1][-1] + 1:
            slots.append([])
        slots[-1].append(idx)
    counts = [len(group) for group in slots]
    if torch.cuda.is_initialized() or counts != [256, 256, 256] or (resolution, patch, downsample) != (448, 14, .5):
        raise ValueError("The exact local stock InternVL3 three-image placeholder route changed")
    return {**observed, "native_forced_tile_side": resolution, "patch_side": patch, "pixel_shuffle_factor": downsample,
            "slots_per_tile": tile_k, "tile_counts": [1, 1, 1], "native_total_visual_slots": sum(counts),
            "language_model_family": config["llm_config"]["model_type"],
            "visual_slots_in_token_sequence": [{"first_zero_based": g[0], "last_zero_based": g[-1], "count": len(g)} for g in slots],
            "vision_absolute_positions": "Native ViT keeps a 32×32 learned patch grid (+CLS) and bicubically interpolates to the "
                                         "incoming patch shape. The chat projection still reconstructs projection input as square "
                                         "using integer sqrt and reserves a fixed 256 language image positions per complete tile.",
            "evidence_scope": "Actual local tokenizer and unedited checkpoint chat method, stopping at a synthetic generate callback. "
                              "The token positions are measured. No learned features, answers, or decoding were evaluated."}


def run(out):
    if verify_freeze(tat.SOURCE) != tat.SOURCE_SHA:
        raise ValueError("The original 48-input low-budget comparison changed")
    receipt = inspect_native()
    zero = "anchor_low"
    source = read(tat.SOURCE / "manifest.json")["items"]
    shapes = Counter(tuple(tuple(v["wh"]) for v in row["arms"][zero]["views"]) for row in source)
    configs = [pin(MODEL / name) for name in CONFIGS]
    out.mkdir(exist_ok=False)
    report = out / "receipt.json"
    save(report, {"model_directory": str(MODEL), "readonly_model_files": configs, "stock_internvl": receipt,
                  "original_qwen3_freeze_sha256": tat.SOURCE_SHA,
                  "original_qwen3_context_and_crops_wh": [{"views_wh": shape, "groups": count} for shape, count in shapes.items()],
                  "original_qwen3_actual_k": dict(Counter(row["actual_visual_k"] for row in source)),
                  "same_80_86k_stock_multimage_supported": False,
                  "reason": "Three stock InternVL inputs require at least 768 language image slots and square 448px tiles. "
                            "Interpolation of the learned absolute vision table does not change chat's native tile token formula "
                            "or support arbitrary rectangles in the stock projector. One-tile-per-image is a separate higher-budget setting.",
                  "gpu_requests": 0, "checkpoint_weights_loaded": False, "generated_answers": 0, "training": False})
    script = Path(copy2(__file__, out / Path(__file__).name))
    files = [pin(path) for path in (report, script, tat.SOURCE / "freeze.json", tat.SOURCE / "manifest.json")]
    save(out / "freeze.json", {"files": [*files, *configs]})
    print("Stock InternVL3 exact three-image placeholder audit", verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
