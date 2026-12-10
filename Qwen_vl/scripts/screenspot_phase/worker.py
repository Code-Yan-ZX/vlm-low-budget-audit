"""ScreenSpot-Pro phase sweep on Qwen3-VL-8B: whole@K vs 256-global + known-ROI crop.

Stock processor/model path (multi-image supported natively); append-only journal
with resume. Phases: gates -> run. Launch after experiment 1 releases the GPU.

    /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m scripts.screenspot_phase.worker
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.screenspot_phase import common as C  # noqa: E402

POINT = re.compile(r"(-?\d+)\s*[, ]\s*(-?\d+)")


def external_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    mine = {os.getpid(), os.getppid()}
    return sorted(int(p) for p in out.split() if p.strip() and int(p) not in mine)


def make_crop(task, crops_dir):
    x1, y1, x2, y2 = task["bbox"]
    w, h = task["original_wh"]
    mx, my = (x2 - x1) * C.MARGIN, (y2 - y1) * C.MARGIN
    cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    cx2, cy2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    path = crops_dir / f"{task['id']}.png"
    if not path.exists():
        from PIL import Image
        with Image.open(task["image_path"]) as im:
            im.convert("RGB").crop((cx1, cy1, cx2, cy2)).save(path)
    return str(path), [cx1, cy1, cx2, cy2]


def parse_point(text):
    match = POINT.search(text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def project(point, processed_wh, original_wh, offset=(0, 0)):
    px, py = point
    sw = original_wh[0] / processed_wh[0]
    sh = original_wh[1] / processed_wh[1]
    return offset[0] + px * sw, offset[1] + py * sh


def hits(bbox, x, y):
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(C.RUN))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    run = Path(args.run)

    panel = C.read_json(run / "panel.json")
    tasks = C.read_json(run / "tasks.json")
    journal = C.Journal(run / "requests.jsonl")
    status = C.read_json(run / "status.json")
    crops_dir = run / "crops"
    crops_dir.mkdir(exist_ok=True)
    blockers = external_pids()
    if blockers:
        raise RuntimeError(f"GPU busy with external processes {blockers}")

    if str(C.ROOT) not in sys.path:
        sys.path.insert(0, str(C.ROOT))
    os.environ.setdefault("QWEN3_VL_8B_MODEL_PATH",
                          "/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/"
                          "snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(os.environ["QWEN3_VL_8B_MODEL_PATH"],
                                              local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        os.environ["QWEN3_VL_8B_MODEL_PATH"], dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True).to("cuda:0").eval()
    device = "cuda:0"

    def message(images, text):
        return [{"role": "user", "content": images + [{"type": "text", "text": text}]}]

    prompts = C.PROMPTS[panel.get("convention", "processed_dual")]

    def request(tid, arm, kind, repeat=-1):
        task = tasks[tid]
        images, grid_tokens, total_k = [], [], 0
        if arm.startswith("whole"):
            k = int(arm[5:])
            images = [{"type": "image", "image": "file://" + task["image_path"],
                       "min_pixels": k * C.TOKEN_PIXELS, "max_pixels": k * C.TOKEN_PIXELS}]
            text = prompts[0].format(instruction=task["instruction"])
            orig_wh = task["original_wh"]
            offset = (0, 0)
        else:
            k = int(arm[3:])
            crop_path, crop_box = make_crop(task, crops_dir)
            images = [{"type": "image", "image": "file://" + task["image_path"],
                       "min_pixels": C.ROI_GLOBAL * C.TOKEN_PIXELS,
                       "max_pixels": C.ROI_GLOBAL * C.TOKEN_PIXELS},
                      {"type": "image", "image": "file://" + crop_path,
                       "min_pixels": (k - C.ROI_GLOBAL) * C.TOKEN_PIXELS,
                       "max_pixels": (k - C.ROI_GLOBAL) * C.TOKEN_PIXELS}]
            text = prompts[1].format(instruction=task["instruction"])
            orig_wh = [crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]]
            offset = (crop_box[0], crop_box[1])
        started = time.perf_counter()
        rendered = processor.apply_chat_template(images and message(images, text),
                                                 tokenize=False, add_generation_prompt=True)
        vision_images, _ = process_vision_info(message(images, text), image_patch_size=16)
        inputs = processor(text=rendered, images=vision_images, videos=None,
                           padding=True, return_tensors="pt").to(device)
        prep_ms = (time.perf_counter() - started) * 1e3
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False)
        total_ms = (time.perf_counter() - started) * 1e3
        gen = out[0][inputs.input_ids.shape[1]:]
        text_out = processor.decode(gen, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
        grids = [[int(v) for v in g] for g in inputs["image_grid_thw"].tolist()]
        per_image_tokens = [g[1] * g[2] // 4 for g in grids]
        processed_sizes = [(g[2] * 16, g[1] * 16) for g in grids]  # (w, h) pixels
        point = parse_point(text_out)
        hit = None
        out_of_range = False
        if point is not None:
            if panel.get("convention") == "normalized1000":
                # Amendment 2: one frozen mapping, identical across arms.
                out_of_range = not (0 <= point[0] <= 1000 and 0 <= point[1] <= 1000)
                mapped = (offset[0] + point[0] / 1000.0 * orig_wh[0],
                          offset[1] + point[1] / 1000.0 * orig_wh[1])
                hit = hits(task["bbox"], *mapped)
            elif arm.startswith("whole"):
                hit = hits(task["bbox"], *project(point, processed_sizes[0], orig_wh))
            else:
                crop_hit = hits(task["bbox"], *project(point, processed_sizes[1], orig_wh, offset))
                whole_scale = (task["original_wh"][0] / processed_sizes[0][0],
                               task["original_wh"][1] / processed_sizes[0][1])
                global_hit = hits(task["bbox"], point[0] * whole_scale[0], point[1] * whole_scale[1])
                hit = bool(crop_hit or global_hit)
        row = {
            "kind": kind, "id": tid, "parent": task["parent"], "arm": arm, "repeat": repeat,
            "grids": grids, "actual_tokens": per_image_tokens,
            "total_actual_tokens": sum(per_image_tokens),
            "text": text_out, "point": point, "hit": hit,
            "out_of_range": out_of_range,
            "parse_failed": point is None, "truncated": gen.shape[0] >= C.MAX_NEW_TOKENS,
            "preprocess_ms": round(prep_ms, 2), "total_wall_ms": round(total_ms, 2),
            "ids_sha": hashlib.sha256(gen.tolist().__str__().encode()).hexdigest(),
            "resource_competed": bool(external_pids()) if kind == "gate" else False,
            "status": "complete",
        }
        journal.append(row)
        return row

    def cached_gate(tid, arm, repeat=-1):
        if journal.has("gate", tid, arm, repeat):
            for r in journal.rows():
                if (r["kind"], r["id"], r["arm"], r.get("repeat", -1)) == ("gate", tid, arm, repeat):
                    return r
        return request(tid, arm, "gate", repeat)

    def gates():
        checks = {}
        for tid in panel["gates"]:
            first = cached_gate(tid, "whole1024")
            replay = cached_gate(tid, "whole1024", "replay")
            roi = cached_gate(tid, "roi1024")
            checks[tid] = {
                "replay_identical": first["ids_sha"] == replay["ids_sha"],
                "roi_crop_budget": roi["actual_tokens"][1] >= 64,
                "roi_total_within_tolerance":
                    roi["total_actual_tokens"] <= first["total_actual_tokens"] * 1.15 + 1,
            }
        C.save_json(run / "gpu_gates.json", checks)
        if not all(all(v.values()) for v in checks.values()):
            raise RuntimeError("gates failed; see gpu_gates.json")
        status.update(stage="gates_pass")
        C.save_json(run / "status.json", status)

    def run_phase():
        started = time.time()
        arms = [f"whole{k}" for k in panel["budgets_whole"]] + [f"roi{k}" for k in panel["budgets_roi"]]
        roster = panel["roster"]
        if args.limit:
            roster = roster[:args.limit]
        for index, tid in enumerate(roster, 1):
            for arm in C.stable_order(arms, f"ssv2-arms-{tid}"):
                if not journal.has("qa", tid, arm, -1):
                    request(tid, arm, "qa")
            if index % 25 == 0 or index == len(roster):
                status.update(stage="run", tasks_done=index, tasks_total=len(roster),
                              elapsed_seconds=round(time.time() - started, 1))
                C.save_json(run / "status.json", status)
                if time.time() - started > panel["deadline_seconds"]:
                    status.update(stage="deadline_partial")
                    C.save_json(run / "status.json", status)
                    raise SystemExit(3)

    gates()
    run_phase()
    status.update(stage="complete")
    C.save_json(run / "status.json", status)
    print("screenspot worker complete")


if __name__ == "__main__":
    main()
