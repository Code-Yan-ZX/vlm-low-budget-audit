"""Run the four whole-image/pruning arms on Qwen3-VL-8B with wall-clock timing.

Phases: gpu_gates -> timing (cap1/cap16 panels) -> natural QA. Append-only JSONL
journal with resume; a background sampler marks rows that overlapped an external
compute process. Run with the pinned interpreter, e.g.:

    /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m \
        scripts.qwen3_three_domain_anchor.worker --phase all
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]          # Qwen_vl/
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE / "scripts/discovery") not in sys.path:
    sys.path.insert(0, str(HERE / "scripts/discovery"))

from scripts.qwen3_three_domain_anchor import common as C  # noqa: E402

MATCH_FIELDS = ("text", "output_ids_sha", "grid", "n_vis_full", "n_vis_kept", "requested_pixels")


def check_environment():
    if Path(sys.executable).resolve() != C.PYTHON.resolve():
        raise RuntimeError(f"must run with {C.PYTHON}")
    import transformers
    if transformers.__version__ != C.TRANSFORMERS_VERSION:
        raise RuntimeError(f"transformers {transformers.__version__} != pinned {C.TRANSFORMERS_VERSION}")


def external_compute_pids():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        mine = {os.getpid(), os.getppid()}
        return sorted(int(p) for p in out.split() if p.strip() and int(p) not in mine)
    except Exception:
        return []


class ResourceMonitor(threading.Thread):
    def __init__(self, interval=8.0):
        super().__init__(daemon=True)
        self.samples = []
        self.interval = interval
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            self.samples.append((time.time(), external_compute_pids()))
            self.stop_flag.wait(self.interval)

    def competed(self, start, end):
        return any(pid for stamp, pid in self.samples if start - 0.05 <= stamp <= end + 0.05)


class ArmRunner:
    """One NativeEngine; the per-request orchestration lives in main()."""

    def __init__(self, eng):
        self.eng = eng
        self.device = next(eng.model.parameters()).device

    def build_prep(self, image_path, prompt, pixels):
        from qwen_vl_utils import process_vision_info
        import torch
        processor = self.eng.vlm.processor
        content = [{"type": "image", "image": "file://" + str(Path(image_path).resolve())}]
        if pixels:
            content[0].update(min_pixels=int(pixels), max_pixels=int(pixels))
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages, image_patch_size=16)
        inputs = processor(text=rendered, images=images, videos=None,
                           padding=True, return_tensors="pt").to(self.device)
        ids = inputs["input_ids"]
        pos = (ids[0] == self.eng.image_token_id).nonzero(as_tuple=True)[0]
        prep = dict(inputs=inputs, ids=ids, has_image=True,
                    message=[{"type": "image", "value": str(image_path)},
                             {"type": "text", "value": prompt}], ds=None,
                    img_start=int(pos[0]), img_end=int(pos[-1]) + 1,
                    n_vis=int(pos[-1] - pos[0] + 1), gthw=inputs["image_grid_thw"],
                    pv=inputs["pixel_values"].type(self.eng.inner.visual.dtype))
        return prep



def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(C.RUN))
    parser.add_argument("--phase", default="all", choices=("gates", "timing", "qa", "all"))
    parser.add_argument("--limit", type=int, default=0, help="cap QA rows for smoke tests")
    args = parser.parse_args(argv)
    run = Path(args.run)

    check_environment()
    panel = C.read_json(run / "panel.json")
    plan = C.read_json(run / "plan.json")
    items = C.read_json(C.LEGACY_DATA / "manifest.json")["items"]
    by_id = {i["id"]: i for i in items}
    journal = C.Journal(run / "requests.jsonl")
    status = C.read_json(run / "status.json")

    blockers = external_compute_pids()
    if blockers:
        raise RuntimeError(f"GPU busy with external processes {blockers}")
    monitor = ResourceMonitor()
    monitor.start()

    os.environ.setdefault("QWEN3_VL_8B_MODEL_PATH", str(C.MODEL))
    os.environ.setdefault("QWEN3_VLM_ATTN_IMPL", "sdpa")
    from model.native_qwen3 import NativeEngine
    import common as discovery_common
    load_started = time.perf_counter()
    vlm = discovery_common.load_model("Qwen3-VL-8B-Instruct-1024", max_new_tokens=C.NATURAL_CAP)
    eng = NativeEngine(vlm)
    eng.model.eval().requires_grad_(False)
    if getattr(eng.text.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError("requires SDPA backend")
    runner = ArmRunner(eng)

    def make_selector(uid, arm):
        entry = plan[uid]

        def pixels_for(prep):
            if arm == "rres20":
                return entry["rres20"]["pixels"], entry["rres20"]["k"], "rres20"
            if arm == "uniform118":
                return entry["uniform118"]["pixels"], entry["uniform118"]["k"], "uniform118"
            if arm == "question_uniform118":
                key = "uniform118" if entry["triggered"] else "rres20"
                return entry[key]["pixels"], entry[key]["k"], key
            # eadp20: full-resolution native encoding; K after actual n_vis
            if prep is None:
                return None, 10 ** 9, "native_full"
            k = max(1, math.ceil(prep["n_vis"] * C.RRES_RATIO))
            return None, k, "native_full"
        return pixels_for

    # --- rewrite ArmRunner.request to use closures (pixels selector resolution) ---
    def request(uid, arm, kind, cap, repeat=-1):
        item = by_id[uid]
        sel = make_selector(uid, arm)
        eng = runner.eng
        original = eng.prepare
        cache = {}

        def prepare(message, dataset_name=None):
            if "prep" not in cache:
                pixels = sel(None)[0]
                cache["prep"] = runner.build_prep(message[0]["value"], message[1]["value"], pixels)
            return cache["prep"]

        pixels, k_probe, action = sel(None)
        if arm == "eadp20":
            probe = runner.build_prep(item["image_path"], item["prompt"], None)
            cache["prep"] = probe
            _, k, action = sel(probe)
        else:
            k = 10 ** 9  # identity keep-all
        eng.prepare = prepare
        started = time.perf_counter()
        timings = {}
        try:
            out = eng.generate([{"type": "image", "value": item["image_path"]},
                                {"type": "text", "value": item["prompt"]}],
                               dataset_name=None, K=k,
                               selector="b1" if arm == "eadp20" else "identity",
                               max_new_tokens=cap, ignore_eos=bool(cap in C.FIXED_CAPS),
                               timings=timings)
        finally:
            eng.prepare = original
        total = (time.perf_counter() - started) * 1e3
        prep = cache["prep"]
        meta = out["meta"]
        grid = [int(v) for v in prep["gthw"][0].tolist()]
        blob = b"".join(int(t).to_bytes(4, "little", signed=False) for t in out["gen_ids"])
        row = {
            "kind": kind, "id": uid, "dataset": item["dataset"], "parent": item["parent"],
            "arm": arm, "repeat": repeat, "cap": cap, "action": action,
            "requested_pixels": pixels, "grid": grid, "native_plan_n": plan[uid]["native_n"],
            "n_vis_full": int(meta["n_vis_full"]), "n_vis_kept": int(meta["n_vis_kept"]),
            "text": out["text"], "generated_tokens": len(out["gen_ids"]),
            "eos_stop": len(out["gen_ids"]) < cap, "truncated": len(out["gen_ids"]) >= cap,
            "output_ids_sha": hashlib.sha256(blob).hexdigest(),
            "timings_ms": {key: round(value, 3) for key, value in timings.items() if key != "ctx"},
            "total_wall_ms": round(total, 3),
            "resource_competed": monitor.competed(started, started + total / 1e3),
            "status": "complete",
        }
        for key in ("no_dup", "in_range", "ascending"):
            if key in meta:
                row["invariant_" + key] = meta[key]
        journal.append(row)
        return row

    all_rows = None

    def cached(uid, arm, kind, cap, repeat=-1):
        nonlocal all_rows
        if journal.has(kind, uid, arm, repeat):
            if all_rows is None:
                all_rows = {(r["kind"], r["id"], r["arm"], r.get("repeat", -1)): r
                            for r in journal.rows()}
            return all_rows[(kind, uid, arm, repeat)]
        return request(uid, arm, kind, cap, repeat)

    def gate_checks():
        checks = {}
        for uid in panel["gates"]:
            rows = {}
            for arm in panel["arms"]:
                rows[arm] = cached(uid, arm, "gate", C.NATURAL_CAP)
            question = rows["question_uniform118"]
            control = rows[question["action"]]
            replay = cached(uid, "rres20", "replay", C.NATURAL_CAP)
            entry = plan[uid]
            checks[uid] = {
                "route_identity": all(question[f] == control[f] for f in MATCH_FIELDS),
                "natural_replay_identical": replay["output_ids_sha"] == rows["rres20"]["output_ids_sha"],
                "eadp_kept_ratio": rows["eadp20"]["n_vis_kept"]
                                   == max(1, math.ceil(rows["eadp20"]["n_vis_full"] * C.RRES_RATIO)),
                # The Qwen3 processor quantizes the requested area DOWN to the
                # 32-px merge grid twice over, so actual K <= requested K.  The
                # repo convention is "actual visual tokens per question decide";
                # the hard gates therefore check requested-area ordering, actual
                # ordering (never inverted) and plan tolerance, not equality.
                "budget_order_actual": rows["uniform118"]["n_vis_full"]
                                       >= rows["rres20"]["n_vis_full"],
                "plan_tolerance": all(
                    abs(rows[arm]["n_vis_full"] - entry[arm]["k"]) / entry[arm]["k"] <= 0.15
                    for arm in ("rres20", "uniform118") if arm in entry),
                "invariants": all(rows[arm].get("invariant_no_dup", True)
                                  and rows[arm].get("invariant_in_range", True)
                                  and rows[arm].get("invariant_ascending", True)
                                  for arm in panel["arms"]),
                "no_truncation": not any(r["truncated"] for r in rows.values()),
            }
        C.save_json(run / "gpu_gates.json", checks)
        if not all(all(v.values()) for v in checks.values()):
            raise RuntimeError("GPU identity gates failed; see gpu_gates.json")
        status.update(stage="gates_pass", checked=len(checks))
        C.save_json(run / "status.json", status)

    def timing_phase():
        for domain, uids in panel["timing"].items():
            for repeat in range(panel["timing_repeats"]):
                for uid in C.stable_order(uids, f"q3-time-{domain}-{repeat}"):
                    for arm in C.stable_order(panel["arms"], f"q3-time-{uid}-{repeat}"):
                        for cap in panel["fixed_caps"]:
                            if not journal.has("timing", uid, arm, f"{cap}#{repeat}"):
                                row = request(uid, arm, "timing", cap, repeat=f"{cap}#{repeat}")
                status.update(stage="timing", domain=domain, repeats_done=repeat + 1)
                C.save_json(run / "status.json", status)

    def qa_phase():
        phase_started = time.time()
        deadline = panel["deadlines_seconds"]["qa"]
        for domain in panel["datasets"]:
            uids = C.stable_order([i["id"] for i in items if i["dataset"] == domain],
                                  f"q3-anchor-qa-{domain}")
            total = len(uids)
            done = 0
            for uid in uids:
                for arm in C.stable_order(panel["arms"], f"q3-qa-arm-{uid}"):
                    if not journal.has("qa", uid, arm, -1):
                        request(uid, arm, "qa", C.NATURAL_CAP)
                done += 1
                if args.limit and done >= args.limit:
                    break
                if done % 50 == 0 or done == total:
                    status.update(stage="qa", domain=domain, questions_done=done,
                                  questions_total=total,
                                  phase_elapsed_seconds=round(time.time() - phase_started, 1))
                    C.save_json(run / "status.json", status)
                    if time.time() - phase_started > deadline:
                        status.update(stage="qa_deadline", note="deadline exceeded; resume later")
                        C.save_json(run / "status.json", status)
                        raise SystemExit(3)
            if args.limit and done >= args.limit:
                break

    phases = {"gates": gate_checks, "timing": timing_phase, "qa": qa_phase}
    order = ["gates", "timing", "qa"] if args.phase == "all" else [args.phase]
    started = {}
    for name in order:
        started[name] = time.time()
        phases[name]()
        status.setdefault("stage_order", {})[name] = "done"
        status["phase_seconds"] = {**status.get("phase_seconds", {}),
                                   name: round(time.time() - started[name], 1)}
        C.save_json(run / "status.json", status)
    monitor.stop_flag.set()
    status.update(stage="complete")
    C.save_json(run / "status.json", status)
    print("worker complete:", journal.path)


if __name__ == "__main__":
    main()
