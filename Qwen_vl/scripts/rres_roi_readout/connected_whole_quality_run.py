"""Compare original connected-field crops with stock whole-page resolution controls."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from math import ceil, log
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_reserve_digit_sham_run as digit
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as image_io
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


BASE = image_io.ROOT
ROOT = BASE / "connected_whole_quality_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.connected_whole_quality_run"
STUDY = "qwen3_connected_whole_quality_same_original_questions"
SOURCES = {"tatdqa_dev": ("tatdqa_native_connected_fields_qwen3_20261203", "cpu_tatdqa_native_cue_band_20261203"),
           "tatdqa_independent": ("tatdqa_fresh_native_connected_fields_qwen3_20261203", "cpu_tatdqa_fresh_native_connected_fields98_20261203"),
           "dude_independent": ("dude_native_connected_reserve_qa_qwen3_20261203", "cpu_dude_native_connected_reserve_20261203_v2")}
SLOTS = {"whole": (), "connected": (14, 14)}
POLICIES = ("rres_native", "question_uniform118", "stock_atmost98", "whole_letterbox96")
ARM = "answer"
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
NATIVE_REQUEST = 96
FINE_REQUEST = ceil(NATIVE_REQUEST * 1.18)
CONNECTED_K = 98
SECONDS = 480


def order_fixtures(items):
    return [[items[0]["id"], ARM], [items[-1]["id"], ARM]]


def native_wh(raw, request):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    size = 32**2 * request
    height, width = smart_resize(raw.height, raw.width, factor=32, min_pixels=size, max_pixels=size)
    return width, height


def matched_request(raw):
    candidates = [(req, native_wh(raw, req)) for req in range(64, 145)]
    eligible = [(w * h // 32**2, -abs(w * raw.height - h * raw.width) / (h * raw.width), -req)
                for req, (w, h) in candidates if w * h // 32**2 <= CONNECTED_K]
    _, _, neg_request = max(eligible)
    return -neg_request


def letterbox_whole(raw, renderer):
    pairs = [(96 // height, height) for height in range(1, 97) if 96 % height == 0]
    cols, rows = min(pairs, key=lambda pair: abs(log(pair[0] * raw.height / (pair[1] * raw.width))))
    wh = (32 * cols, 32 * rows)
    fit = renderer.fitted_size(*raw.size, wh)
    raster, _ = renderer.canvas(raw, wh, fit)
    return raster


def stock_whole(raw, prompt, request, cfg):
    processor, _, _, torch = cfg
    rendered = processor.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": raw},
                                                                              {"type": "text", "text": prompt}]}],
                                             tokenize=False, add_generation_prompt=True)
    resize = processor.image_processor.resize
    resized = []

    def retain(*args, **kwargs):
        tensor = resize(*args, **kwargs)
        resized.append(tensor[0].detach().cpu())
        return tensor

    size = 32**2 * request
    with patch.object(processor.image_processor, "resize", side_effect=retain):
        direct = processor(text=[rendered], images=[raw], images_kwargs={"do_resize": True,
                      "size": {"shortest_edge": size, "longest_edge": size}}, return_tensors="pt")
    if len(resized) != 1 or resized[0].dtype != torch.uint8:
        raise ValueError("Expected the exact stock resize before normalization")
    canvas = Image.fromarray(resized[0].permute(1, 2, 0).contiguous().numpy())
    packed, proof = worker.stock_pack_images([canvas], prompt, *cfg, local_visual_k=())
    if canvas.size != native_wh(raw, request) or any(not torch.equal(packed[key], direct[key])
                                                   for key in ("input_ids", "image_grid_thw", "attention_mask", "pixel_values")):
        raise ValueError("Frozen raster does not replay the actual stock requested-resolution whole-page operation")
    return canvas, proof


def raw_specs(group, root):
    pages = read(root / "report.json")["pages"]
    if group != "dude_independent":
        return {page["parent"]: page["raw"] for page in pages}
    specs = {}
    for doc in pages:
        for page in doc.get("pages", []):
            path = Path(page["source_rendered_path"]) if "source_rendered_path" in page else None
            if path is None:
                continue
            with Image.open(path) as original:
                rgb = original.convert("RGB")
            specs[page["parent"]] = {"path": str(path), "wh": list(rgb.size), "sha256": sha(path),
                                     "rgb_sha256": image_io.rgb_sha(rgb)}
    return specs


def prepare(root, mode):
    root.mkdir(parents=True, exist_ok=False)
    images = root / "images"
    images.mkdir()
    source = BASE / SOURCES["tatdqa_dev"][0]
    old_processor = read(source / "processor.json")
    *cfg, versions = worker.initialize(old_processor)
    cfg[-1].set_num_threads(4)
    renderer = image_io.frozen_renderer()
    items, proofs, pins = [], [], {}
    visual = ("packed_pixels_sha256", "image_grid_thw", "actual_visual_k", "rgb_sha256", "context_bf16_sha256", "roi_bf16_sha256")
    for group, (qa_name, raw_name) in SOURCES.items():
        qa_root, raw_root = BASE / qa_name, BASE / raw_name
        for path in (qa_root, raw_root):
            verify_freeze(path)
            pins.update({line["path"]: line for line in read(path / "freeze.json")["files"]})
            pins[str(path / "freeze.json")] = pin(path / "freeze.json")
        historical = {row["id"]: row["arms"]["real"] for row in read(qa_root / "processor.json")["rows"]}
        raw = raw_specs(group, raw_root)
        for source_row in read(qa_root / "manifest.json")["items"]:
            if source_row["image_order"] != "as_registered":
                continue
            raw_spec = raw[source_row["parent"]]
            path = Path(raw_spec["path"])
            if sha(path) != raw_spec["sha256"]:
                raise ValueError("Source document identity changed before whole-page comparison")
            pins[str(path)] = pin(path)
            original = read_rgb(raw_spec)
            prompt = source_row["question"] + PROMPT_SUFFIX
            selected = FINE_REQUEST if locator.question_hints(source_row["question"])["text_readout"] else NATIVE_REQUEST
            widths = (NATIVE_REQUEST, selected, matched_request(original), 96)
            policies = dict(zip(POLICIES, widths, strict=True)) if mode == "whole" else {"connected98": None}
            fields = ("original_id", "parent", "question", "answers", "printed_number", "other_printed", "strict_two_numbers_only")
            raw_fields = {key: source_row[key] for key in fields}
            for policy, request in policies.items():
                uid = f"{source_row['original_id']}/whole-comparison/{policy}"
                if request is None:
                    views = source_row["arms"]["real"]["views"]
                    _, proof = worker.stock_pack_images([read_rgb(view) for view in views], prompt, *cfg, local_visual_k=SLOTS[mode])
                    if any(proof[key] != historical[source_row["id"]][key] for key in visual) or proof["actual_visual_k"] != CONNECTED_K:
                        raise ValueError("Connected visual inputs differ under the common question prompt")
                else:
                    if policy == "whole_letterbox96":
                        raster = letterbox_whole(original, renderer)
                        _, proof = worker.stock_pack_images([raster], prompt, *cfg, local_visual_k=())
                        if proof["actual_visual_k"] != 96:
                            raise ValueError("Explicit near-budget whole page must have 96 actual tokens")
                    else:
                        raster, proof = stock_whole(original, prompt, request, cfg)
                    views = [image_io.view_spec(raster, "whole_context", images / f"{len(items):02d}.png", patch=16)]
                    if policy == "stock_atmost98" and proof["actual_visual_k"] > CONNECTED_K:
                        raise ValueError("The matched whole-page result exceeds the actual connected visual budget")
                items.append({**raw_fields, "id": uid, "cohort": group, "policy": policy, "prompt": prompt,
                              "requested_visual_k": request, "raw_source": raw_spec,
                              "arms": {ARM: {"views": views, "actual_visual_k": proof["actual_visual_k"],
                                             "grid_thw": proof["image_grid_thw"]}}})
                proofs.append({"id": uid, "arms": {ARM: proof}})
    if cfg[-1].cuda.is_initialized() or len(items) != (64 if mode == "whole" else 16):
        raise ValueError("All eight native comparison parents must enter CPU preparation")
    mp, pp, sp = (root / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "mode": mode, "items": items, "training": False,
              "scope": "All eight prior connected parents. Original questions, single registered order, same literal prompt across all policies. Coordinates in the connected arm are given."})
    save(pp, {"rows": proofs, "runtime": versions, "cpu_packs": len(proofs), "gpu_requests": 0, "model_weights_loaded": False,
              "manifest_sha256": sha(mp), "qwen3_deepstack_visual_indexes": old_processor["qwen3_deepstack_visual_indexes"]})
    save(sp, {"study_kind": STUDY, "training": False, "mode": mode, "arms": [ARM], "image_slots": 1 + len(SLOTS[mode]),
              "local_visual_k": SLOTS[mode], "expected_counts": {"qa": len(items), "gate": 4}, "gate_fixtures": order_fixtures(items),
              "max_new_tokens": worker.qwen3.CAP, "post_load_seconds": SECONDS, "manifest_sha256": sha(mp),
              "processor_report_sha256": sha(pp), "preparation_freeze_sha256": sha(source / "freeze.json")})
    snapshot = root / "snapshot"
    copytree(source / "snapshot", snapshot)
    scripts = snapshot / "Qwen_vl/scripts"
    for file, dest in ((Path(__file__), scripts / "rres_roi_readout"), (Path(locator.__file__), scripts / "rres_auto_roi"),
                       (Path(worker.qwen3.__file__), scripts / "rres_budget_boundary")):
        dest.mkdir(exist_ok=True)
        copy2(file, dest)
    paths = {mp, pp, sp, *images.glob("*.png"), *(path for path in snapshot.rglob("*") if path.is_file())}
    pins.update({str(path): pin(path) for path in paths})
    save(root / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    digest, *_ = panel(root)
    subprocess.run(command(root, "cpu-entrance"), cwd=snapshot / "Qwen_vl",
                   env=dict(environment(snapshot / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(mode, digest, flush=True)


def panel(root):
    digest = verify_freeze(root)
    manifest, proof, stage = (read(root / filename) for filename in ("manifest.json", "processor.json", "stage.json"))
    items, mode = manifest["items"], stage["mode"]
    if (stage["study_kind"] != STUDY or mode != manifest["mode"] or stage["training"] is not False
            or stage["arms"] != [ARM] or stage["expected_counts"] != {"qa": len(items), "gate": 4}
            or stage["image_slots"] != 1 + len(SLOTS[mode]) or stage["gate_fixtures"] != order_fixtures(items)
            or proof["cpu_packs"] != len(items) or len({item["parent"] for item in items}) != 8
            or sha(root / "manifest.json") != stage["manifest_sha256"] or sha(root / "processor.json") != stage["processor_report_sha256"]):
        raise ValueError("Frozen comparator packets, inputs or roster changed")
    return digest, stage, items, proof, ()


def command(root, mode):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(root), f"--{mode}"]


def report(root):
    items, scores, _, _, proof = audit.audit(root, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM)
    rows = []
    for item in items:
        reply = scores[item["id"]][ARM]
        label = "incomplete" if reply["truncated"] or not reply["answer"].strip() else digit.classify(item, reply["answer"])
        rows.append({**{key: item[key] for key in ("id", "original_id", "parent", "policy", "cohort", "strict_two_numbers_only")},
                     "actual_visual_k": reply["actual_visual_k"], "requested_visual_k": item["requested_visual_k"],
                     "class": label, "prediction": reply["answer"]})
    target = root / "analysis/report.json"
    if target.exists():
        raise FileExistsError("Preserve the original baseline score")
    save(target, {"study_kind": STUDY, "audit": proof, "rows": rows,
                  "counts": {policy: Counter(row["class"] for row in rows if row["policy"] == policy)
                             for policy in sorted({row["policy"] for row in rows})}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(SLOTS), default="whole")
    parser.add_argument("--run-dir", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        actions.add_argument(f"--{action}", action="store_true")
    opts = parser.parse_args()
    run = (opts.run_dir or ROOT / ("whole_v2" if opts.mode == "whole" else opts.mode)).resolve()
    if opts.freeze_only:
        prepare(run, opts.mode)
    elif opts.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif opts.worker:
        generator = partial(worker.qwen3.generate, allow_truncated=True)
        with patch.object(worker.qwen3, "generate", generator):
            worker.execute(run, panel_loader=panel)
    elif opts.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"), "Qwen3 whole-page budget comparator", SECONDS)
