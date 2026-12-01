"""Test paired image edits by replacing native post-merger visual tokens."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

from PIL import Image, ImageChops

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_patch_alignment.worker import (
    FIXED_CAP, LOCK, NATURAL_CAP, budget, input_path, ordered, rgb_sha, tensor_sha,
)
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor


RUN = ROOT / "Qwen_vl/outputs/rres_edit_transplant/run_20261127"
CLEAN = ("low_clean", "high_clean")
ACTIVE = ("low_target", "high_target", "high_coarse", "high_offtarget")
ARMS = (*CLEAN, *ACTIVE)
SELF = ("low_self", "high_self")
GATE_ARMS = (*ARMS, *SELF)
VIEW = {"low": "center_a", "high": "upsample"}
HEADER_FIELDS = ("input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens")
GATE_INTERFACE = (*HEADER_FIELDS, "runtime")
REPLAY_FIELDS = (*GATE_INTERFACE, "first_logits_sha256", "output_token_ids", "text")


def level(arm):
    return arm.split("_", 1)[0]


def raster_box(box):
    return tuple(cell * 28 for cell in box)


def doubled(box):
    return [2 * cell for cell in box]


def contains(box, other):
    return (box[0] <= other[0] < other[2] <= box[2] and box[1] <= other[1] < other[3] <= box[3])


def overlaps(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def rectangle_indices(box, width):
    left, top, right, bottom = box
    return [row * width + col for row in range(top, bottom) for col in range(left, right)]


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.manifest = read(run / "data/manifest.json")
        self.items = self.manifest["items"]
        self.families = defaultdict(dict)
        ids = {}
        for item in self.items:
            uid = item["id"]
            self_side = item["variant"]
            family = self.families[item["parent"]]
            if uid in ids or self_side not in ("a", "b") or self_side in family:
                raise ValueError(f"Duplicate ID or edit version: {uid}/{self_side}")
            if item["cohort"] not in ("prior", "fresh") or set(item["views"]) != set(VIEW.values()):
                raise ValueError(f"Invalid cohort or canonical raster roster: {uid}")
            if not all(isinstance(item[name], str) and item[name].strip()
                       for name in ("id", "parent", "question", "prompt", "dataset")):
                raise ValueError(f"Missing prompt or identity: {uid}")
            ids[uid] = item["parent"]
            family[self_side] = item
        if not self.families or not 0 < self.stage["seconds"] <= 86400:
            raise ValueError("Invalid frozen roster or post-load deadline")
        for parent, family in self.families.items():
            if family.keys() != {"a", "b"}:
                raise ValueError(f"Partner edit version missing: {parent}")
            a, b = (family[side] for side in ("a", "b"))
            common = ("dataset", "question", "prompt", "cohort", "source_image_sha256", "token_boxes_low",
                      "token_boxes_high")
            if any(a[key] != b[key] for key in common):
                raise ValueError(f"Edit pair inputs or geometry disagree: {parent}")
            wa, ha = a["views"][VIEW["low"]]["wh"]
            for item in (a, b):
                for scale in VIEW:
                    view = item["views"][VIEW[scale]]
                    grid, tokens, _ = budget(view)
                    expected_wh = [wa, ha] if scale == "low" else [2 * wa, 2 * ha]
                    if view["wh"] != expected_wh or view["grid"] != grid or view["visual_tokens"] != tokens:
                        raise ValueError(f"Incorrect native/post-merge budget: {item['id']}/{scale}")
                for scale in VIEW:
                    boxes = item[f"token_boxes_{scale}"]
                    scale_factor = 1 if scale == "low" else 2
                    canvas = [0, 0, scale_factor * wa // 28, scale_factor * ha // 28]
                    if boxes.keys() != {"target", "offtarget"}:
                        raise ValueError(f"Unexpected boxes: {item['id']}/{scale}")
                    target, off = boxes["target"], boxes["offtarget"]
                    if not all(isinstance(cell, int) and not isinstance(cell, bool) for box in boxes.values() for cell in box):
                        raise ValueError(f"Noninteger box: {item['id']}/{scale}")
                    if not (contains(canvas, target) and contains(canvas, off)
                            and not overlaps(target, off)
                            and target[2] - target[0] == off[2] - off[0]
                            and target[3] - target[1] == off[3] - off[1]):
                        raise ValueError(f"Invalid, overlapping or shape-mismatched ROI: {item['id']}/{scale}")
                if any(item["token_boxes_high"][name] != doubled(box) for name, box in item["token_boxes_low"].items()):
                    raise ValueError(f"Cross-scale ROI mapping changed: {item['id']}")
        prior = [key for key, family in self.families.items() if family["a"]["cohort"] == "prior"]
        default_gate = ([ids[uid] for uid in self.manifest["gates"]]
                        if self.manifest.get("gates") else ordered(prior or self.families, "transplant-gate")[:1])
        self.gates = self.stage.get("gate_parents", default_gate)
        if (not self.gates or len(set(self.gates)) != len(self.gates)
                or not set(self.gates) <= set(self.families)):
            raise ValueError("Invalid frozen gate-family roster")
        self.expected = {"qa": len(ids) * len(ARMS), "gate": len(self.gates) * 2 * len(GATE_ARMS)}
        if self.stage.get("expected_counts", self.expected) != self.expected:
            raise ValueError(f"Execution counts differ from frozen plan: {self.expected}")

    @staticmethod
    def load_view(item, scale):
        view = item["views"][VIEW[scale]]
        path = input_path(view)
        with Image.open(path) as image:
            if (image.format != "PNG" or image.mode != "RGB" or list(image.size) != view["wh"]
                    or rgb_sha(image) != view["rgb_sha256"] or sha(path) != view["image_sha256"]):
                raise ValueError(f"Materialized image bytes, RGB or size changed: {item['id']}/{scale}")
            return image.copy()

    def preflight(self):
        rasters = 0
        for parent, family in self.families.items():
            views = {scale: [] for scale in VIEW}
            for side in ("a", "b"):
                item = family[side]
                low, high = (self.load_view(item, scale) for scale in VIEW)
                if rgb_sha(low.resize(high.size, Image.Resampling.BICUBIC)) != item["views"]["upsample"]["rgb_sha256"]:
                    raise ValueError(f"High RGB is not a bicubic transform of the low RGB: {item['id']}")
                views["low"].append(low)
                views["high"].append(high)
                rasters += 2
            for scale in VIEW:
                pixel_diff_box = ImageChops.difference(*views[scale]).getbbox()
                if pixel_diff_box is None:
                    raise ValueError(f"No realized image edit: {parent}/{scale}")
                boxes = family["a"][f"token_boxes_{scale}"]
                if not (contains(raster_box(boxes["target"]), pixel_diff_box)
                        and not overlaps(raster_box(boxes["offtarget"]), pixel_diff_box)):
                    raise ValueError(f"Paired edit escapes the target ROI: {parent}/{scale}/{pixel_diff_box}")
        return {"items": len(self.items), "families": len(self.families), "rasters": rasters,
                "gate_parents": self.gates, "planned_qualified_requests": self.expected}


def transplant(torch, source, arm, item, opposite, cache):
    """Apply one intervention to the row-major native merger output."""
    scale = level(arm)
    side = item["variant"]
    own = cache[(side, scale)]
    other = own if arm in SELF else cache[(opposite, scale)]
    roi_name = "offtarget" if arm == "high_offtarget" else "target"
    box = item[f"token_boxes_{scale}"][roi_name]
    width = item["views"][VIEW[scale]]["wh"][0] // 28
    count = item["views"][VIEW[scale]]["visual_tokens"]
    if source.shape[0] != count or source.shape != own["tensor"].shape or source.shape != other["tensor"].shape:
        raise ValueError("Cached donor and receiver do not share the native visual interface")
    if source.dtype != own["tensor"].dtype or source.dtype != other["tensor"].dtype:
        raise ValueError("Unexpected donor and receiver visual dtype")
    own_hash = tensor_sha(source, torch)
    if own_hash != own["sha256"]:
        raise ValueError("Receiver clean features failed exact native replay")
    indices = rectangle_indices(box, width)
    select = torch.tensor(indices, dtype=torch.long, device=source.device)
    regional = source.index_select(0, select)
    sibling = other["tensor"].index_select(0, select)
    desired = sibling
    high_target_rms = low_raw_rms = scale_factor = float_rms = None
    mapped_indices = None
    low_provenance = None
    def rms(tensor):
        return float(torch.sqrt(torch.mean(tensor.float().square())))
    if scale == "high":
        target_indices = rectangle_indices(item["token_boxes_high"]["target"], width)
        target_index_tensor = torch.tensor(target_indices, dtype=torch.long, device=source.device)
        high_delta = (other["tensor"].index_select(0, target_index_tensor).float()
                      - source.index_select(0, target_index_tensor).float())
        high_target_rms = rms(high_delta)
    if arm == "high_coarse":
        width_low = width // 2
        mapped_indices = [(index // width // 2) * width_low + (index % width) // 2 for index in indices]
        mapped_tensor = torch.tensor(mapped_indices, dtype=torch.long, device=source.device)
        own_low, other_low = cache[(side, "low")], cache[(opposite, "low")]
        low_delta = (other_low["tensor"].index_select(0, mapped_tensor).float()
                     - own_low["tensor"].index_select(0, mapped_tensor).float())
        low_raw_rms = rms(low_delta)
        scale_factor = high_target_rms / low_raw_rms if low_raw_rms else 0.0
        matched = low_delta * scale_factor
        if not torch.isfinite(matched).all():
            raise FloatingPointError("Non-finite matched coarse residual")
        float_rms = rms(matched)
        desired = (regional.float() + matched).to(dtype=source.dtype)
        low_provenance = {"receiver": own_low["receipt"], "donor": other_low["receipt"]}
    modified = source.clone()
    modified.index_copy_(0, select, desired)
    retain = torch.ones((count,), dtype=torch.bool, device=source.device)
    retain[select] = False
    actual = modified.index_select(0, select)
    actual_rms = rms(actual.float() - regional.float())
    details = {
        "arm": arm, "scale": scale, "region": roi_name, "box_xyxy": box, "indices": indices,
        "coarse_mapped_low_indices": mapped_indices, "raw_receiver_sha256": own_hash,
        "raw_receiver_clean": own["receipt"], "cached_donor": other["receipt"],
        "coarse_low_sources": low_provenance, "region_unchanged": bool(torch.equal(modified[retain], source[retain])),
        "region_replacement_exact": bool(torch.equal(actual, desired)),
        "region_source_sha256": tensor_sha(regional, torch),
        "region_desired_sha256": tensor_sha(desired, torch),
        "region_after_sha256": tensor_sha(actual, torch),
        "high_target_delta_rms": high_target_rms, "mapped_low_raw_delta_rms": low_raw_rms,
        "coarse_scale_factor": scale_factor, "coarse_float_delta_rms": float_rms,
        "realized_region_delta_rms": actual_rms,
        "realized_to_high_target_rms_ratio": actual_rms / high_target_rms if high_target_rms else None,
        "coarse_rms_degenerate": bool(arm == "high_coarse" and not (high_target_rms and low_raw_rms)),
    }
    if not (details["region_unchanged"] and details["region_replacement_exact"]):
        raise RuntimeError("Regional transplant changed unselected rows or missed the selected payload")
    return modified, details


@contextmanager
def capture_request(engine, item, arm, opposite, cache, check_llm):
    torch = engine.torch
    stock_process = engine.process_vision_info
    model = engine.model.model
    trace = {"vision_calls": 0}

    def process(batch):
        images, videos = stock_process(batch)
        if "image" in trace or images is None or len(images) != 1 or videos:
            raise ValueError("Expected exactly one canonical RGB image")
        trace["image"] = images[0]
        return images, videos

    def capture_input(_module, _args, kwargs):
        if "image_token_mask" not in trace:
            ids = kwargs.get("input_ids")
            if ids is None or ids.shape[0] != 1:
                raise ValueError("Expected one native prompt at prefill")
            trace["image_token_mask"] = ids[0].eq(engine.model.config.image_token_id)

    def verify_language(_module, _args, kwargs):
        if "language_region_exact" not in trace:
            mask = trace["image_token_mask"]
            embeds = kwargs["inputs_embeds"][0]
            sent = trace["sent_visual"]
            trace["language_region_exact"] = bool(torch.equal(embeds[mask], sent.to(dtype=embeds.dtype)))

    def visual_hook(_module, _args, output):
        trace["vision_calls"] += 1
        if trace["vision_calls"] != 1 or not torch.is_tensor(output) or output.ndim != 2:
            raise RuntimeError("Expected one flat native visual embedding tensor")
        trace["native_visual"] = output
        if arm in CLEAN:
            trace["sent_visual"] = output
            return None
        patched, trace["transplant"] = transplant(torch, output, arm, item, opposite, cache)
        trace["sent_visual"] = patched
        return patched

    engine.process_vision_info = process
    try:
        with ExitStack() as stack:
            stack.enter_context(model.visual.register_forward_hook(visual_hook))
            if check_llm:
                stack.enter_context(model.register_forward_pre_hook(capture_input, with_kwargs=True))
                stack.enter_context(model.language_model.register_forward_pre_hook(verify_language, with_kwargs=True))
            yield trace
    finally:
        engine.process_vision_info = stock_process


class Study:
    def __init__(self, run, panel, engine, gpu, monitor, journal, deadline):
        self.run, self.panel, self.engine, self.gpu = run, panel, engine, gpu
        self.monitor, self.journal, self.deadline = monitor, journal, deadline

    def phase(self, name, **details):
        status(self.run, name, counts=self.journal.counts(), **details)

    def existing(self, key):
        found = self.journal.db.execute(
            "SELECT record_id,payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?",
            key,
        ).fetchone()
        return (found[0], json.loads(found[1])) if found else (None, None)

    def request(self, item, arm, kind, opposite, cache, repeat=0):
        scale = level(arm)
        view = item["views"][VIEW[scale]]
        grid, count, pixels = budget(view)
        gate = kind == "gate"
        cap = FIXED_CAP if gate else NATURAL_CAP
        key = Journal.key(kind, item, arm, repeat, cap)
        rid, row = self.existing(key)
        needs_tensor = arm in CLEAN and (item["variant"], scale) not in cache
        if row is not None:
            if needs_tensor:
                # Only an unfinished family needs a new forward on resume.
                self.request(item, arm, "cache_replay", opposite, cache, self.journal.attempt_count())
                cache_key = (item["variant"], scale)
                replay = cache[cache_key]
                if replay["sha256"] != row["native_visual_sha256"]:
                    raise RuntimeError(f"Resumed clean cache changed: {key}")
                replay["receipt"].update(replayed_from_kind=kind, replayed_from_record_id=rid)
            return row
        for _ in range(3 if gate else 1):
            left = self.deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError("Post-load transplant budget exhausted")
            before = self.monitor.sample()
            if GPU.external(before, os.getpid()):
                wait_clear(self.gpu, owner=os.getpid(), deadline=time.time() + left, allow_ollama_unload=False)
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                with capture_request(self.engine, item, arm, opposite, cache, gate) as trace:
                    row = self.engine.answer(input_path(view), item["prompt"], variant="full",
                                             min_pixels=pixels, max_pixels=pixels, max_new_tokens=cap,
                                             force_length=gate, gate_mode=gate, return_first_logits=gate,
                                             deadline=self.deadline)
                after = self.monitor.sample()
                torch = self.engine.torch
                native = trace.get("native_visual")
                sent = trace.get("sent_visual")
                raster = trace.get("image")
                intervention = trace.get("transplant")
                native_hash = (intervention["raw_receiver_sha256"] if intervention is not None
                               else tensor_sha(native, torch) if native is not None else None)
                sent_hash = native_hash if sent is native else tensor_sha(sent, torch)
                row.update(id=item["id"], dataset=item["dataset"], parent=item["parent"],
                           cohort=item["cohort"], variant_id=item["variant"], arm=arm, kind=kind, repeat=repeat,
                           donor_variant_id=item["variant"] if arm in SELF else (opposite if arm in ACTIVE else None),
                           resolution=scale, source_view=VIEW[scale], vision_calls=trace["vision_calls"],
                           native_visual_sha256=native_hash, sent_visual_sha256=sent_hash,
                           visual_shape=list(native.shape) if native is not None else None,
                           rgb_sha256=rgb_sha(raster) if raster is not None else None,
                           image_wh=list(raster.size) if raster is not None else None,
                           language_region_exact=trace.get("language_region_exact"),
                           transplant=intervention,
                           resource=self.monitor.competition(before["unix"], after["unix"]))
                if gate:
                    logits = row.pop("first_logits_cpu", None)
                    if logits is not None:
                        row.update(first_logits_sha256=tensor_sha(logits, torch),
                                   first_logits_finite=bool(torch.isfinite(logits).all()))
            except Exception as error:
                self.journal.finish(attempt, key, item, {"error": repr(error), "traceback": traceback.format_exc()},
                                    "request_exception", False)
                raise
            self.journal.finish(attempt, key, item, row, "returned_unvalidated", False)
            valid = (row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                     and row["runtime_integrity"] and all(row["runtime_integrity"].values())
                     and row["vision_calls"] == 1 and row["image_grid_thw"] == [grid]
                     and row["actual_keep_tokens"] == row["initial_visual_tokens"] == count
                     and row["pixel_values_shape"][0] == 4 * count and row["visual_shape"][0] == count
                     and row["rgb_sha256"] == view["rgb_sha256"] and row["image_wh"] == view["wh"]
                     and row["source_image_size"] == view["wh"] and 0 < row["generated_tokens"] <= cap
                     and (not gate or (row["generated_tokens"] == cap and row.get("first_logits_finite")
                                       and row["language_region_exact"] is True)))
            if not valid:
                self.journal.mark_unqualified(attempt, "native_interface_mismatch")
                raise ValueError(f"Frozen raster, visual embeddings, or native interface changed: {key}")
            if gate and row["resource"]["resource_competed"]:
                self.journal.mark_unqualified(attempt, "external_resource")
                continue
            self.journal.qualify(attempt, key, item)
            if arm in CLEAN:
                rid, _ = self.existing(key)
                cache[(item["variant"], scale)] = {
                    "tensor": native.detach(), "sha256": native_hash,
                    "receipt": {"id": item["id"], "variant": item["variant"], "scale": scale,
                                "arm": arm, "kind": kind, "record_id": rid, "rgb_sha256": row["rgb_sha256"],
                                "visual_sha256": native_hash},
                }
            return row
        raise RuntimeError(f"No uncontended gate attempt: {key}")

    def run_family(self, family, kind):
        cache = {}
        gate = kind == "gate"
        rows = {}
        for side in ("a", "b"):
            opposite = "b" if side == "a" else "a"
            rows[side] = {arm: self.request(family[side], arm, kind, opposite, cache) for arm in CLEAN}
        for side in ("a", "b"):
            opposite = "b" if side == "a" else "a"
            for arm in (*ACTIVE, *SELF) if gate else ACTIVE:
                rows[side][arm] = self.request(family[side], arm, kind, opposite, cache)
                clean = rows[side][f"{level(arm)}_clean"]
                item = rows[side][arm]
                if (item["native_visual_sha256"] != clean["native_visual_sha256"]
                        or any(item[key] != clean[key] for key in (GATE_INTERFACE if gate else HEADER_FIELDS))):
                    raise ValueError(f"Intervention altered its receiver or native interface: {item['id']}/{arm}")
        return rows

    def gates(self):
        report = {}
        for parent in self.panel.gates:
            family = self.panel.families[parent]
            rows = {side: {arm: self.existing(Journal.key("gate", item, arm, 0, FIXED_CAP))[1]
                           for arm in GATE_ARMS} for side, item in family.items()}
            if any(row is None for arms in rows.values() for row in arms.values()):
                rows = self.run_family(family, "gate")
            checks = {}
            for side, sides in rows.items():
                this = {}
                for scale in VIEW:
                    clean, copied = sides[f"{scale}_clean"], sides[f"{scale}_self"]
                    this[f"{scale}_stock_self_identity"] = (all(clean[key] == copied[key] for key in REPLAY_FIELDS)
                         and copied["native_visual_sha256"] == copied["sent_visual_sha256"])
                for arm in (*ACTIVE, *SELF):
                    detail = sides[arm]["transplant"]
                    this[f"{arm}_exact_region"] = bool(detail["region_unchanged"] and detail["region_replacement_exact"])
                this["every_language_input_matches_hook"] = all(row["language_region_exact"] for row in sides.values())
                this["every_request_one_visual_encode"] = all(row["vision_calls"] == 1 for row in sides.values())
                checks[side] = this
            report[parent] = checks
        save(self.run / "gpu_gates.json", report)
        if not all(all(all(chk.values()) for chk in edits.values()) for edits in report.values()):
            raise RuntimeError(f"Real GPU transplant identity gate failed: {report}")

    def execute(self):
        self.phase("gpu_gates")
        self.gates()
        families = ordered(self.panel.families, "transplant-qa")
        self.phase("qa", families_done=0, families_total=len(families))
        for index, parent in enumerate(families, 1):
            family = self.panel.families[parent]
            complete = all(self.journal.has(Journal.key("qa", item, arm, 0, NATURAL_CAP))
                           for item in family.values() for arm in ARMS)
            if not complete:
                self.run_family(family, "qa")
            if index % 5 == 0 or index == len(families):
                self.phase("qa", families_done=index, families_total=len(families))
        actual = self.journal.counts()
        qualified = {kind: count for kind, count in actual.items() if kind != "cache_replay"}
        if qualified != self.panel.expected:
            raise ValueError(f"Unqualified inference counts: {actual}")


def execute_locked(run):
    journal = monitor = None
    try:
        digest = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        gpu = GPU()
        status(run, "waiting_gpu")
        wait_clear(gpu, owner=-1, deadline=time.time() + 7200, allow_ollama_unload=False)
        journal = Journal(run / "requests.sqlite")
        journal.put("freeze_sha256", digest, immutable=True)
        journal.put("expected_counts", panel.expected, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "model_loading", counts=journal.counts())
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started, unix = time.perf_counter(), time.time()
        deadline_unix = journal.get("deadline_unix", unix + panel.stage["seconds"])
        journal.put("deadline_unix", deadline_unix, immutable=True)
        save(run / "runtime.json", engine.metadata)
        Study(run, panel, engine, gpu, monitor, journal, started + deadline_unix - unix).execute()
        status(run, "inference_complete", counts=journal.counts(), elapsed_post_load_s=time.perf_counter() - started)
    except BaseException as error:
        status(run, "failed", counts=journal.counts() if journal else None,
               error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()
        if journal is not None:
            journal.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=RUN, type=Path)
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    run = options.run_dir.resolve()
    if options.preflight:
        print(json.dumps(Panel(run).preflight()))
        return
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
            return
        execute_locked(run)


if __name__ == "__main__":
    main()
