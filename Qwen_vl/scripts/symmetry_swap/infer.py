"""Single-process, offline, frozen Qwen3-VL swap pilot. Run from repo root."""
import json
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from panel import HERE, ROOT, digest

os.environ.update(HF_HUB_OFFLINE="1", QWEN3_VLM_ATTN_IMPL="sdpa",
                  QWEN3_VL_8B_MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct")
sys.path.insert(0, str(HERE.parent/"binding_oracle"))
from run import NativeEngine, common, encode_vz, message, predict, resolution, select_binding, torch
from scripts.rres_auto_roi.locator import question_hints
from qwen_vl_utils.vision_process import smart_resize


def evaluate(eng, page, tag, image, stream):
    order = [(page["page"]//8 + ("V" in tag)) % 2]
    order.append(1-order[0])
    area = math.ceil(256 * 1.18)*1024
    high, width = smart_resize(1024, 1024, factor=32, min_pixels=area, max_pixels=area)
    assert high == width == 544
    for side in (1024, 512, high):
        with resolution(eng, side):
            selection = None
            for j, target in enumerate(order):
                question = page["questions"][target]
                assert question_hints(question)["text_readout"]
                prep = eng.prepare(message(image, question), "DocVQA_VAL")
                budget = (side//32)**2
                assert prep["n_vis"] == budget and prep["gthw"].tolist() == [[1, side//16, side//16]]
                if j == 0:
                    pixels = prep["pv"]
                    if side == 1024:
                        V, DS, attn, key = encode_vz(eng, prep)
                        selection = select_binding(V, DS, attn, key, 256, None, None, "baseline_fixed")
                        diag = selection[3]
                        assert (diag["dominant_num"], diag["contextual_num"]) == (205,51)
                        assert diag["all_tokens_accounted_once"]
                    else:
                        V, DS = eng.encode(prep)
                else:
                    assert torch.equal(pixels, prep["pv"])
                arms = {1024: ["full", "visionzip"], 512: ["rres"], high: ["question118"]}[side]
                for arm in arms:
                    sel = selection if arm == "visionzip" else None
                    answer, info = predict(eng, prep, V, DS, sel, max_tokens=24)
                    k = 256 if sel else budget
                    assert info["n_vis"] == k and info["ds_lengths"] == [k]*3
                    row = dict(page=page["page"], variant=tag, target=target, arm=arm,
                               side=side, question=question, prediction=answer, **info)
                    if sel:
                        row.update(kept=sel[0].tolist(), dominant=diag["dominant_idx"])
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()


@torch.no_grad()
def main(out):
    seal = json.loads((out/"freeze.json").read_text())
    for name, sha in seal["snapshot"].items():
        assert digest(out/"snapshot"/name) == sha
        if name.endswith(".py"):
            assert digest(ROOT/name) == sha
    assert digest(out/"panel.json") == seal["panel_sha256"]
    pages = json.loads((out/"panel.json").read_text())
    torch.manual_seed(seal["seed"])
    eng = NativeEngine(common.load_model(common.BASELINE_MODEL, max_new_tokens=24))
    meta = dict(gpu=torch.cuda.get_device_name(), dtype=str(eng.model.dtype),
                attn=eng.text.config._attn_implementation, vision_attn=eng.inner.visual.config._attn_implementation,
                revision=eng.model.config._commit_hash, freeze_sha256=digest(out/"freeze.json"),
                versions={k:version(k) for k in ("torch","transformers","qwen-vl-utils","Pillow","numpy")})
    print(meta, flush=True)
    assert meta["attn"] == meta["vision_attn"] == "sdpa" and eng.model.dtype == torch.bfloat16
    start = time.monotonic()
    with (out/"predictions.jsonl").open("x") as stream:
        (out/"runtime.json").write_text(json.dumps(meta, indent=2))
        for page in pages:
            for tag, rec in page["images"].items():
                path = out / rec["file"]
                assert digest(path) == rec["sha256"]
                evaluate(eng, page, tag, path, stream)
            print(f'page {page["page"]+1}/{len(pages)}, {time.monotonic()-start:.1f}s', flush=True)
    print("completed", digest(out/"predictions.jsonl"))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
