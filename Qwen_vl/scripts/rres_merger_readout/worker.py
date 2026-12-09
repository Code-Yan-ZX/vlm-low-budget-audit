"""Run paired visual-stage observations and native-grid merger interventions."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
import math
import os
import time
import traceback

import numpy as np
from PIL import Image

from scripts.hawk_full.engine import Engine
from scripts.rres_patch_alignment.worker import budget, rgb_sha, tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


FIELDS = ("left", "right")
VARIANTS = ("00", "10", "01", "11")
SCALES = ("native", "same_pixels", "source")
STAGES = ("patch", "prem", "norm", "postm")
INTERVENTIONS = ("prem", "postm")
DOSE_TOLERANCE = .01


def cell_indices(box, grid):
    """Return physical row-major merger-cell rows with centers in a normalized ROI."""
    _, patch_h, patch_w = grid
    height, width = patch_h // 2, patch_w // 2
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Invalid normalized box: {box}")
    return [row * width + col for row in range(height) for col in range(width)
            if x0 <= (col + .5) / width < x1 and y0 <= (row + .5) / height < y1]


def donor_variant(base, field):
    index = FIELDS.index(field)
    return base[:index] + str(1 - int(base[index])) + base[index + 1:]


def prepare(manifest, limit):
    root = manifest.parent
    families = read(manifest)["families"]
    if not families or len({family["id"] for family in families}) != len(families):
        raise ValueError("Expected a nonempty roster with unique family IDs")
    if limit is not None:
        if not 1 <= limit <= len(families):
            raise ValueError("Family limit must select a nonempty roster prefix")
        families = families[:limit]
    panel = []
    for family in families:
        uid = family["id"]
        if not uid or Path(uid).name != uid or uid in {".", ".."} or ":" in uid:
            raise ValueError(f"Invalid family ID: {uid}")
        if set(family["rois"]) != set(FIELDS) or set(family["variants"]) != set(VARIANTS):
            raise ValueError(f"Invalid ROI or factorial variant roster: {uid}")
        variants = family["variants"]
        a, b = [variants["00"][field] for field in FIELDS]
        if (a == b or any(d not in "0123456789" or len(d) != 1 for d in (a, b))
                or [(variants[v]["left"], variants[v]["right"]) for v in VARIANTS]
                != [(a, b), (b, b), (a, a), (b, a)]):
            raise ValueError(f"Invalid factorial digits: {uid}")
        views, indices, grids = {}, {}, {}
        for variant in VARIANTS:
            images = variants[variant]["images"]
            if set(images) != set(SCALES):
                raise ValueError(f"Unexpected raster conditions: {uid}/{variant}")
            for scale in SCALES:
                rel = Path(images[scale])
                if rel.is_absolute() or not (root / rel).resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Expected a run-relative raster path: {rel}")
                path = root / rel
                with Image.open(path) as image:
                    if image.mode != "RGB" or image.format != "PNG":
                        raise ValueError(f"Expected an RGB PNG: {path}")
                    grid, k, area = budget({"wh": image.size})
                    view = {"path": path, "wh": list(image.size), "grid": grid, "k": k, "area": area,
                            "rgb": rgb_sha(image), "sha": sha(path)}
                if scale in grids and grid != grids[scale]:
                    raise ValueError(f"Factorial variants do not share the same grid: {uid}/{scale}")
                grids[scale] = grid
                views[scale, variant] = view
        if grids["same_pixels"] != grids["source"]:
            raise ValueError(f"Same-pixel and source rasters need matched grids: {uid}")
        for scale, grid in grids.items():
            by_field = {field: cell_indices(family["rois"][field], grid) for field in FIELDS}
            left, right = (by_field[field] for field in FIELDS)
            if (not left or not right or set(left) & set(right)
                    or (scale == "native" and len(left) != len(right))):
                raise ValueError(f"Invalid, overlapping or mismatched readout ROIs: {uid}/{scale}")
            indices[scale] = by_field
        panel.append({"id": uid, "variants": variants, "views": views, "indices": indices})
    return panel


def rms(value):
    return float(value.float().square().mean().sqrt().item())


def matched_wrong_delta(receiver, delta, desired_rms):
    """Keep the donor direction while matching its realized BF16 dose in the other ROI."""
    original = receiver.float()

    def candidate(scale):
        values = (original + scale * delta).to(receiver.dtype)
        return values, rms(values.float() - original)

    scale = 1.0
    values, actual = candidate(scale)
    if desired_rms == 0 or abs(actual / desired_rms - 1) <= DOSE_TOLERANCE:
        return values, scale, actual
    # Quantized RMS is monotone in positive scalar dose. Retain the closest attainable dose.
    lower, upper = 0.0, 1.0
    best = (values, scale, actual)
    while actual < desired_rms and upper < 64:
        lower, upper = upper, upper * 2
        values, actual = candidate(upper)
        if abs(actual - desired_rms) < abs(best[2] - desired_rms):
            best = (values, upper, actual)
    for _ in range(12):
        scale = (lower + upper) / 2
        values, actual = candidate(scale)
        if abs(actual - desired_rms) < abs(best[2] - desired_rms):
            best = (values, scale, actual)
        if abs(best[2] / desired_rms - 1) <= DOSE_TOLERANCE:
            break
        if actual < desired_rms:
            lower = scale
        else:
            upper = scale
    return best


def grouped(tensor, count, stage):
    slots = 1 if stage == "postm" else 4
    if tensor.ndim != 2 or tensor.shape[0] != count * slots:
        raise ValueError(f"Unexpected {stage} feature shape: {tuple(tensor.shape)}")
    return tensor.reshape(count, -1)


def intervene(engine, stage, live, destination, target, own, donor_features, kind):
    """Change only the intended physical merger cells, expressed in the stage's native order."""
    torch = engine.torch
    destination_before = live.index_select(0, destination)
    target_before = live.index_select(0, target)
    if not torch.equal(target_before, own):
        raise RuntimeError(f"{stage} source ROI differs from its clean replay")
    delta = donor_features.float() - own.float()
    desired_rms = rms(delta)
    if kind == "wrong":
        values, scale, actual = matched_wrong_delta(destination_before, delta, desired_rms)
    else:
        values, scale, actual = donor_features, 1.0, desired_rms
    if not math.isfinite(actual) or not math.isfinite(desired_rms):
        raise ValueError(f"Non-finite {stage} intervention")
    patched = live.clone()
    patched.index_copy_(0, destination, values)
    untouched = torch.ones(len(live), dtype=torch.bool, device=live.device)
    untouched[destination] = False
    if not (torch.equal(patched[untouched], live[untouched])
            and torch.equal(patched.index_select(0, destination), values)):
        raise RuntimeError(f"{stage} mutation changed rows outside permitted ROI or failed to write payload")
    ratio = actual / desired_rms if desired_rms else None
    return patched, {"delta_rms": desired_rms, "actual_rms": actual, "dose_scale": scale,
                     "dose_ratio": ratio, "dose_matched": (actual == 0 if ratio is None
                                                            else abs(ratio - 1) <= DOSE_TOLERANCE),
                     "outside_stage_roi_exact": True, "delta_nonzero": desired_rms > 0}


@contextmanager
def watch(engine, view, indices, observe=False, stage=None, kind="clean", field=None,
          cached_own=None, cached_donor=None, gate=False):
    torch = engine.torch
    vision = engine.model.model.visual
    trace = {"vision_calls": 0, "features": {}, "stage_shapes": {}}
    stock_process = engine.process_vision_info
    count = view["k"]
    selected = {name: torch.tensor(cells, device=engine.device, dtype=torch.long)
                for name, cells in indices.items()}
    destination_name = (FIELDS[1 - FIELDS.index(field)] if kind == "wrong" else field)
    # Sorting the stock window permutation translates physical cells to stage rows.
    # Do not route the stock vision forward through this permutation or any extra gather.
    if observe or stage == "prem" or gate:
        grid = torch.tensor([view["grid"]], dtype=torch.long)
        window_order, _ = vision.get_window_index(grid)
        if window_order.tolist() and sorted(window_order.tolist()) != list(range(count)):
            raise ValueError("Stock window index is not a merger-cell permutation")
        window_order = window_order.to(engine.device)
        inverse = window_order.argsort()
        window_selected = {name: inverse.index_select(0, cells) for name, cells in selected.items()}
    else:
        inverse, window_selected = None, None

    def process(batch):
        images, videos = stock_process(batch)
        if "image" in trace or images is None or len(images) != 1 or videos:
            raise ValueError("Expected one native Qwen image")
        trace["image"] = images[0]
        return images, videos

    def vision_input(_module, args, kwargs):
        pixels = args[0]
        grid = kwargs["grid_thw"]
        if trace["vision_calls"] != 0 or list(pixels.shape[:1]) != [4 * count]:
            raise ValueError("Expected one stock packed image with four patches per merger cell")
        if grid.tolist() != [view["grid"]]:
            raise ValueError("Live visual grid differs from the materialized raster")
        trace["vision_calls"] += 1
        if gate:
            trace["packed_pixels_sha256"] = tensor_sha(pixels, torch)

    def capture(stage_name, tensor, rows):
        trace["stage_shapes"][stage_name] = list(tensor.shape)
        trace["features"][stage_name] = {name: tensor.index_select(0, cells).clone()
                                         for name, cells in rows.items()}

    def patch_output(_module, _args, output):
        capture("patch", grouped(output, count, "patch"), selected)

    def merger_input(_module, args):
        tensor = args[0]
        live = grouped(tensor, count, "prem")
        if observe:
            capture("prem", live, window_selected)
        if stage != "prem":
            return None
        if kind == "noop":
            return (tensor.clone(), *args[1:])
        patched, details = intervene(engine, "prem", live, window_selected[destination_name],
                                     window_selected[field], cached_own["prem"][field],
                                     cached_donor["prem"][field], kind)
        trace.update(details)
        return (patched.reshape_as(tensor), *args[1:])

    def norm_output(_module, _args, output):
        capture("norm", grouped(output, count, "norm"), window_selected)

    def merger_output(_module, _args, output):
        trace["window_merger"] = grouped(output, count, "postm")

    def vision_output(_module, _args, output):
        live = grouped(output, count, "postm")
        final = live
        if observe:
            capture("postm", live, selected)
        if gate and not torch.equal(trace["window_merger"].index_select(0, inverse), live):
            raise ValueError("Stock post-merger restoration does not match its physical order")
        if stage == "postm":
            if kind == "noop":
                final = live.clone()
            else:
                final, details = intervene(engine, "postm", live, selected[destination_name],
                                           selected[field], cached_own["postm"][field],
                                           cached_donor["postm"][field], kind)
                trace.update(details)
        trace["final_merger"] = final
        return None if final is live else final

    engine.process_vision_info = process
    try:
        with ExitStack() as stack:
            stack.enter_context(vision.register_forward_pre_hook(vision_input, with_kwargs=True))
            stack.enter_context(vision.register_forward_hook(vision_output))
            if observe:
                stack.enter_context(vision.patch_embed.register_forward_hook(patch_output))
                stack.enter_context(vision.merger.ln_q.register_forward_hook(norm_output))
            if observe or stage == "prem":
                stack.enter_context(vision.merger.register_forward_pre_hook(merger_input))
            if gate:
                stack.enter_context(vision.merger.register_forward_hook(merger_output))
            yield trace
    finally:
        engine.process_vision_info = stock_process


def save_features(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class Study:
    def __init__(self, run, engine, seconds, cap):
        self.run = run
        self.engine = engine
        self.cap = cap
        self.deadline = time.perf_counter() + seconds
        self.counts = Counter()
        tokenizer = engine.processor.tokenizer
        self.digit_ids = {}
        for digit in "0123456789":
            ids = tokenizer.encode(digit, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != digit:
                raise ValueError(f"Expected a distinct bare digit token: {digit}")
            self.digit_ids[digit] = ids[0]
        if len(set(self.digit_ids.values())) != len(self.digit_ids):
            raise ValueError("Bare digit tokens are not distinct")
        save(run / "digit_token_ids.json", self.digit_ids)

    def call(self, family, scale, variant, field, kind="clean", stage=None, cached=None,
             observe=False, gate=False):
        view = family["views"][scale, variant]
        if sha(view["path"]) != view["sha"]:
            raise ValueError(f"Frozen raster changed: {view['path']}")
        indices = family["indices"][scale]
        active = kind in ("target", "wrong")
        donor = donor_variant(variant, field) if active else None
        target = family["variants"][donor or variant][field]
        other = FIELDS[1 - FIELDS.index(field)]
        uid = ":".join((family["id"], scale, variant, field, kind, stage or "-"))
        prompt = f"What digit is shown in the {field.upper()} field? Answer with one digit only."
        row = {"id": uid, "family": family["id"], "scale": scale, "variant": variant, "field": field,
               "target": target, "original_label": family["variants"][variant][field], "kind": kind,
               "stage": stage, "donor": donor, "source_sha256": view["sha"], "prompt": prompt,
               "target_indices": indices[field],
               "actual_indices": indices[other if kind == "wrong" else field] if active else None}
        try:
            with watch(self.engine, view, indices, observe=observe, stage=stage, kind=kind, field=field,
                       cached_own=cached[variant] if active else None,
                       cached_donor=cached[donor] if active else None, gate=gate) as trace:
                result = self.engine.answer(view["path"], prompt, variant="full", min_pixels=view["area"],
                                            max_pixels=view["area"], max_new_tokens=1 if gate else self.cap,
                                            force_length=gate, gate_mode=gate, return_first_logits=True,
                                            deadline=self.deadline)
            torch = self.engine.torch
            logits = result.get("first_logits_cpu")
            visual = trace.get("final_merger")
            pixel_sha256 = rgb_sha(trace["image"]) if "image" in trace else None
            digit_logits = ({digit: float(logits[token_id].float().item())
                             for digit, token_id in self.digit_ids.items()} if logits is not None else None)
            row.update(answer=result["text"], token_ids=result["output_token_ids"],
                       grid_thw=result["image_grid_thw"], visual_k=result["actual_keep_tokens"],
                       vision_calls=trace["vision_calls"], pixel_sha256=pixel_sha256,
                       first_logits_sha256=tensor_sha(logits, torch) if logits is not None else None,
                       digit_logits=digit_logits,
                       final_merger_sha256=tensor_sha(visual, torch) if visual is not None else None,
                       seconds=result["elapsed_seconds"], truncated=result["truncated"],
                       input_ids_sha256=result["input_ids_sha256"],
                       packed_pixels_sha256=trace.get("packed_pixels_sha256"),
                       pixel_values_shape=result["pixel_values_shape"],
                       runtime_integrity=result["runtime_integrity"], runtime=result["runtime"] if gate else None,
                       stage_shapes=trace["stage_shapes"] if observe else None)
            for name in ("delta_rms", "actual_rms", "dose_scale", "dose_ratio", "dose_matched",
                         "outside_stage_roi_exact", "delta_nonzero"):
                row[name] = trace.get(name)
            if (result["status"] != "complete" or result["deadline_exceeded_on_return"]
                    or not all(row["runtime_integrity"].values()) or row["vision_calls"] != 1
                    or row["grid_thw"] != [view["grid"]] or row["visual_k"] != view["k"]
                    or result["initial_visual_tokens"] != view["k"] or pixel_sha256 != view["rgb"]
                    or visual is None or logits is None or not row["token_ids"]
                    or not all(math.isfinite(value) for value in digit_logits.values())
                    or (observe and set(trace["features"]) != set(STAGES))
                    or (active and not row["outside_stage_roi_exact"])):
                raise RuntimeError(f"Native request integrity failed: {uid}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row, trace["features"]

    def gates(self, family):
        arguments = (family, "native", "00", "left")
        baseline, baseline_features = self.call(*arguments, kind="stock", observe=True, gate=True)
        evidence = {"passed": False, "stock": baseline["id"], "comparisons": {}}
        for stage in INTERVENTIONS:
            row, features = self.call(*arguments, kind="noop", stage=stage, observe=True, gate=True)
            compare = {name: row[name] == baseline[name] for name in (
                "first_logits_sha256", "final_merger_sha256", "token_ids", "answer", "input_ids_sha256",
                "grid_thw", "visual_k", "pixel_sha256", "packed_pixels_sha256", "runtime")}
            for name in STAGES:
                compare[f"observed_{name}"] = all(self.engine.torch.equal(
                    features[name][field], baseline_features[name][field]) for field in FIELDS)
            evidence["comparisons"][stage] = compare
        evidence["passed"] = all(all(items.values()) for items in evidence["comparisons"].values())
        save(self.run / "gpu_gates.json", evidence)
        if not evidence["passed"]:
            raise RuntimeError("Real BF16 stock/identity gates failed")

    def family(self, family):
        cache, arrays = {}, {}
        for scale in SCALES:
            arrays[f"{scale}__grid_thw"] = np.array(family["views"][scale, "00"]["grid"], dtype=np.int64)
            for field in FIELDS:
                arrays[f"{scale}__indices__{field}"] = np.array(family["indices"][scale][field], dtype=np.int64)
            for variant in VARIANTS:
                first, features = self.call(family, scale, variant, "left", observe=True)
                second, _ = self.call(family, scale, variant, "right")
                if first["final_merger_sha256"] != second["final_merger_sha256"]:
                    raise RuntimeError(f"Visual encoder output changed between queries: {family['id']}/{scale}/{variant}")
                if scale == "native":
                    cache[variant] = features
                for stage, parts in features.items():
                    for field, values in parts.items():
                        arrays[f"{scale}__{variant}__{stage}__{field}"] = values.float().cpu().numpy()
        save_features(self.run / "features" / f"{family['id']}.npz", arrays)
        for variant in ("00", "11"):
            for field in FIELDS:
                for stage in INTERVENTIONS:
                    for kind in ("target", "wrong"):
                        self.call(family, "native", variant, field, kind=kind, stage=stage, cached=cache)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=int, default=2400)
    parser.add_argument("--cap", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1 or args.cap < 1:
        parser.error("--seconds and --cap must be positive")
    run = args.run_dir.resolve()
    manifest = args.manifest.resolve(strict=True)
    panel = prepare(manifest, args.limit)
    expected = {"stock": 1, "noop": 2, "clean": 0, "target": 0, "wrong": 0}
    if not args.gate_only:
        expected.update(clean=len(panel) * 24, target=len(panel) * 8, wrong=len(panel) * 8)
    setup = {"families": len(panel), "family_ids": [family["id"] for family in panel],
             "expected_counts": expected, "manifest": str(manifest), "manifest_sha256": sha(manifest),
             "natural_cap": args.cap, "gate_cap": 1, "dose_tolerance": DOSE_TOLERANCE}
    if args.preflight:
        save(run / "worker_preflight.json", setup)
        print(setup, flush=True)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "features")):
        raise FileExistsError(f"Create a fresh isolated result directory: {run}")
    status(run, "loading", **setup, counts={})
    study = None
    try:
        engine = Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        study = Study(run, engine, args.seconds, args.cap)
        status(run, "gates", **setup, counts={})
        study.gates(panel[0])
        if not args.gate_only:
            for index, family in enumerate(panel):
                status(run, "running", **setup, counts=dict(study.counts), completed_families=index,
                       active_family=family["id"])
                study.family(family)
                print(f"Completed {index + 1}/{len(panel)}: {family['id']}", flush=True)
        if any(study.counts[kind] != n for kind, n in expected.items()):
            raise RuntimeError(f"Incomplete or extra requests: {study.counts}")
        status(run, "complete", **setup, counts=dict(study.counts),
               completed_families=0 if args.gate_only else len(panel))
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {},
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
