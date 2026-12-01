"""CPU integration checks on the real Qwen classes and released method code."""

from PIL import Image
import torch
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

from scripts.rres_evidence_full.foveated_eval import FoveatedRunner
from scripts.rres_evidence_full.foveated_official import ASSETS, BASE, MODEL, author_imports, read


def check():
    config = author_imports(ASSETS)
    from evaluation.metrics import task_of
    from models.foveated_merger import FoveatedMerger
    from models.foveated_selector import FoveatedSelector
    from models.qwen2_5_vl import ModelWrapper, teacher_topk
    from training.train_merger import merger_step
    from utils.geometry import training_view

    torch.manual_seed(42)
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tiny = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    t, v = tiny.text_config, tiny.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 32, 64, 2
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    t.rope_scaling = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    t.layer_types = ["full_attention"] * 2
    v.depth, v.hidden_size, v.intermediate_size = 2, 32, 64
    v.num_heads, v.out_hidden_size, v.fullatt_block_indexes, v.window_size = 4, 32, [1], 56
    tiny.dtype = t.dtype = v.dtype = torch.float32
    model = Qwen2_5_VLForConditionalGeneration(tiny).float().eval().requires_grad_(False)
    mw = ModelWrapper(model, processor, config.BACKBONE["system_prompt"],
                      config.BACKBONE["min_pixels"], config.BACKBONE["max_pixels"])
    merger = FoveatedMerger(dim=32, hidden=16)
    selector = FoveatedSelector(d_token=32, hidden=32, heads=4)
    runner = FoveatedRunner(mw, merger, selector, 4)
    row = read(BASE / "run_20261126/foveated_official/training.json")["items"][0]
    row["prompt"], row["parent"] = row["question"] + config.INSTRUCTION, row["parent_id"]
    conditions = ["selector", *(f"cell{i}" for i in range(9)), "fixed", "matched_downsample",
                  "uniform", "aligned_native"]
    records = {c: runner.answer(row, c, cap=2, fixed=True) for c in conditions}
    assert records["selector"]["output_token_ids"] == records["cell0"]["output_token_ids"]
    assert records["fixed"]["output_token_ids"] == records["cell4"]["output_token_ids"]
    assert all(records[f"cell{i}"]["actual_keep_tokens"] * 81 ==
               records["aligned_native"]["actual_keep_tokens"] * 17 for i in range(9))
    assert records["uniform"]["actual_keep_tokens"] * 9 == records["aligned_native"]["actual_keep_tokens"]
    task = task_of(row["name"])
    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    image.thumbnail((450, 450))
    view = training_view(image, task, 84, 900)
    ids, top_ids, logps, _, _ = teacher_topk(mw, config.image_entry(view, "native"),
                                            row["question"], task, 256)

    class Cache:
        def get(self, name, device):
            assert name == row["name"]
            return tuple(torch.as_tensor(v, dtype=d, device=device) for v, d in
                         ((ids, torch.long), (top_ids, torch.long), (logps, torch.float32)))

    runner.injector.active = True
    loss, _ = merger_step(mw, merger, runner.injector, Cache(),
                          (row["name"], image, row["question"], []), 900)
    loss.backward()
    grad = merger.head.weight.grad
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.norm() > 0
    print("CPU tiny Qwen passed 14 real two-token generations, all nine budget checks, "
          f"fixed/selected identities, author top-256 teacher KL and backward (loss={float(loss.detach()):.5f})")


if __name__ == "__main__":
    check()
