"""Evaluate the locally trained author modules with the project's frozen prompts."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sqlite3
import time

from PIL import Image

from scripts.rres_evidence_full.foveated_official import ASSETS, author_imports, backbone, read, save, sha


def capture_switch(visual):
    """Keep the official capture active only for passes that need its features."""
    from models.token_injection import TokenInjector

    class Capture(TokenInjector):
        active = True

        def _pre(self, module, args, kwargs):
            if self.active:
                super()._pre(module, args, kwargs)

        def _grab(self, module, args):
            if self.active:
                super()._grab(module, args)

        def _post(self, module, args, output):
            if self.active:
                return super()._post(module, args, output)

    return Capture(visual, capture_patch=True)


class FoveatedRunner:
    def __init__(self, mw, merger, selector, fixed_cell):
        from models.question_embedding import QuestionEmbedder
        self.mw, self.merger, self.selector = mw, merger, selector
        self.qemb = QuestionEmbedder(mw.model, mw.tokenizer)
        self.injector = capture_switch(mw.model.model.visual)
        self.fixed_cell = fixed_cell

    def answer(self, item, condition, cap=2048, fixed=False):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList
        import config
        from evaluation.evaluate import downsample_entry
        from models import mixed_resolution as mixed
        from models.foveated_compression import FoveatedEncoding
        from qwen_vl_utils import process_vision_info
        from utils.geometry import aligned_size

        model, proc = self.mw.model, self.mw.processor
        device = model.device
        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        with torch.inference_mode():
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            with Image.open(item["image_path"]) as image:
                if image.mode == "RGBA":
                    rgb = Image.new("RGB", image.size, "white")
                    rgb.paste(image, mask=image.getchannel("A"))
                else:
                    rgb = image.convert("RGB")
            cell, scores = None, None
            frame_context = nullcontext()
            self.injector.active = False
            if condition in ("matched_downsample", "aligned_native"):
                wh = aligned_size(*rgb.size)
                aligned = rgb.resize(wh, Image.Resampling.BICUBIC)
                n_native = (wh[0] // 28) * (wh[1] // 28)
                if condition == "aligned_native":
                    entry, n = config.image_entry(aligned, "native"), n_native
                else:
                    # The upstream entry uses only the aligned source raster.
                    from types import SimpleNamespace
                    geometry = SimpleNamespace(image=aligned, n_native=n_native, ms=2, patch_size=14)
                    entry, n = downsample_entry(geometry, n_native * 17 / 81)
            else:
                self.injector.active = True
                try:
                    enc = FoveatedEncoding(self.mw, self.injector, self.merger, rgb)
                finally:
                    self.injector.active = False
                    self.injector.out = self.injector.patch = self.injector._raw_in = None
                n_native = enc.n_native
                if condition == "selector":
                    scores = enc.cell_scores(self.selector, self.qemb.tokens(item["question"]))
                    cell = int(scores.argmax().item())
                    scores = scores.tolist()
                elif condition == "fixed":
                    cell = self.fixed_cell
                elif condition.startswith("cell") and condition[4:] in tuple(map(str, range(9))):
                    cell = int(condition[4:])
                elif condition != "uniform":
                    raise ValueError(f"Unknown token condition {condition}")
                layout, tokens = enc.uniform() if cell is None else enc.preserve([cell])
                n = layout.n_tokens
                frame_context = mixed.MixedFrame(self.mw, tokens, layout)
                entry = enc.frame_entry(n)
            sync()
            selection_ms = (time.perf_counter() - start) * 1000
            first, emitted = [], []
            def first_logits(_module, _args, _output):
                if not first:
                    sync()
                    first.append(time.perf_counter())

            class ObserveFirst(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    if not emitted:
                        sync()
                        emitted.append(time.perf_counter())
                    return False

            with frame_context:
                messages = [{"role": "system", "content": self.mw.system_prompt},
                            {"role": "user", "content": [entry, {"type": "text", "text": item["prompt"]}]}]
                prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                imgs, _ = process_vision_info(messages)
                inp = proc(text=[prompt], images=imgs, return_tensors="pt",
                           min_pixels=config.PROCESSOR_MIN_PIXELS, max_pixels=10 ** 9).to(device)
                count = int((inp.input_ids == model.config.image_token_id).sum())
                if count != n:
                    raise ValueError(f"Actual visual placeholders {count} differ from planned {n}")
                kwargs = {"do_sample": False, "num_beams": 1, "max_new_tokens": cap,
                          "min_new_tokens": cap if fixed else 0, "use_cache": True,
                          "pad_token_id": self.mw.tokenizer.pad_token_id,
                          "stopping_criteria": StoppingCriteriaList([ObserveFirst()])}
                with model.lm_head.register_forward_hook(first_logits):
                    ids = model.generate(**inp, **kwargs)[0, inp.input_ids.shape[1]:].tolist()
                text = self.mw.tokenizer.decode(ids, skip_special_tokens=True).strip()
            sync()
            elapsed = (time.perf_counter() - start) * 1000
            if not first or not emitted or (fixed and len(ids) != cap):
                raise RuntimeError("Missing first logits or incomplete fixed-length generation")
            return {"id": item["id"], "parent": item["parent"], "dataset": item["dataset"],
                    "arm": condition, "text": text, "output_token_ids": ids,
                    "actual_keep_tokens": n, "native_visual_tokens": n_native,
                    "input_ids_count": inp.input_ids.shape[1], "cell": cell, "cell_scores": scores,
                    "elapsed_ms": elapsed, "before_prompt_ms": selection_ms,
                    "first_token_ms": (emitted[0] - start) * 1000,
                    "truncated": not fixed and len(ids) == cap and ids[-1] != self.mw.tokenizer.eos_token_id,
                    "first_logits_ms": (first[0] - start) * 1000, "cap": cap,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--repo", default=ASSETS, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    author_imports(args.repo)
    from data.selector_labels import best_fixed_cell, load_winner_sets
    from evaluation.evaluate import load_merger_and_selector
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    out = args.training
    for step, name in (("merger", "merger.pt"), ("selector", "selector.pt"), ("labels", "labels.json")):
        receipt = read(out / f"{step}.complete.json")
        if receipt["artifacts"][name] != sha(out / name):
            raise RuntimeError(f"Changed training artifact {name}")
    panel, items = read(args.run / "panel.json"), read(args.run / "items.json")
    mw = backbone(args.device)
    merger, selector = load_merger_and_selector(str(out / "merger.pt"), str(out / "selector.pt"), args.device)
    runner = FoveatedRunner(mw, merger, selector, best_fixed_cell(load_winner_sets(str(out / "labels.json"))))
    monitor = Monitor(GPU(), out / "resources.jsonl", os.getpid())
    monitor.thread.start()
    db = sqlite3.connect(out / "eval.sqlite")
    db.execute("pragma journal_mode=wal")
    db.execute("create table if not exists requests (kind text, id text, arm text, repeat integer, "
               "payload text not null, primary key(kind,id,arm,repeat))")
    def one(kind, uid, arm, repeat=0):
        key = (kind, uid, arm, repeat)
        old = db.execute("select 1 from requests where kind=? and id=? and arm=? and repeat=?", key)
        if old.fetchone():
            return json.loads(db.execute(
                "select payload from requests where kind=? and id=? and arm=? and repeat=?", key
            ).fetchone()[0])
        fixed = kind != "qa"
        while True:
            before = monitor.sample()
            if GPU.external(before):
                time.sleep(10)
                continue
            result = runner.answer(items[uid], arm, 16 if fixed else 2048, fixed=fixed)
            after = monitor.sample()
            result["resource"] = monitor.competition(before["unix"], after["unix"])
            if kind != "timing" or not result["resource"]["resource_competed"]:
                break
            with (out / "rejected_timings.jsonl").open("a") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        with db:
            db.execute("insert into requests values(?,?,?,?,?)", (*key, json.dumps(result, ensure_ascii=False)))
        return result
    arms = ("selector", "fixed", "matched_downsample")
    for uid in panel["gates"]:
        for arm in arms:
            row = one("gate", uid, arm)
            if arm == "selector":
                fixed = one("gate", uid, "cell" + str(row["cell"]))
                if row["output_token_ids"] != fixed["output_token_ids"] or (
                        row["actual_keep_tokens"] * 81 != 17 * row["native_visual_tokens"]):
                    raise RuntimeError(f"Selected-cell identity or token budget failed for {uid}")
    for rep in range(2):
        for j, uid in enumerate(panel["timing"]):
            for k in range(len(arms)):
                one("timing", uid, arms[(k + j + rep) % len(arms)], rep)
    for domain, uids in panel["main"].items():
        for j, uid in enumerate(uids):
            for k in range(len(arms)):
                one("qa", uid, arms[(k + j) % len(arms)])
            if (j + 1) % 25 == 0:
                print(f"{domain} {j + 1}/{len(uids)}", flush=True)
    monitor.close()
    save(out / "eval.complete.json", {"counts": db.execute(
        "select kind,arm,count(*) from requests group by kind,arm").fetchall(),
        "fixed_cell": runner.fixed_cell, "panel_sha256": sha(args.run / "panel.json")})


if __name__ == "__main__":
    main()
