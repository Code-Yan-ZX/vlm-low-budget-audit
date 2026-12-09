"""Trace and exchange exterior-donor Qwen2.5 vision slots on three witnessed questions."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import source_lowfail_positions_worker as positions
from scripts.rres_roi_readout.source_lowfail_worker import audit_row
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import MODEL_IDENTITY


STUDY = "stvqa_source_lowfail_slots_20261202"
LOW, OUTSIDE = positions.LOW, positions.OUTSIDE
FULL, TARGET, EXTERIOR = "outside_full_transfer", "outside_target_slots", "outside_exterior_slots"
ARMS = (LOW, OUTSIDE, FULL, TARGET, EXTERIOR)
EARLY_STAGES = {"outside_target_block0": "block_0", "outside_target_prem": "prem"}
SWEEP_STAGES = {f"outside_target_block{index}": f"block_{index}" for index in (3, 7, 15, 23, 27)}
ALL_EARLY_STAGES = {**EARLY_STAGES, **SWEEP_STAGES}
SECONDS = 240
ARCHIVE_FREEZE = "704934774d399e4f3dba2f17a5bbea0991bae41489daa0618804e5fd548b5275"


def load_inputs(run):
    stage = read(run / "stage.json")
    freeze = verify_freeze(run)
    archive, prep = (Path(stage[key]) for key in ("archive_run", "prep_dir"))
    archive_pin, prep_pin = verify_freeze(archive), verify_freeze(prep)
    report_path, ledger = archive / "analysis/report.json", archive / "requests.jsonl"
    report = read(report_path)
    if (archive_pin != ARCHIVE_FREEZE or archive_pin != stage["archive_freeze_sha256"]
            or sha(report_path) != stage["archive_report_sha256"] or prep_pin != stage["prep_freeze_sha256"]
            or sha(ledger) != stage["archive_requests_sha256"] or sha(ledger) != report["audit"]["ledger_sha256"]
            or report["audit"]["manifest_sha256"] != sha(prep / "manifest.json")
            or read(archive / "status.json")["stage"] != "complete" or report["training"]):
        raise ValueError("This diagnostic requires exact position-study outcomes and frozen inputs")
    paths = report["paths"]["canonical_exact_paths"]
    exterior = paths["either_suffices"]
    if len(exterior) != 2 or len(paths["target_only"]) != 3:
        raise ValueError("The registered two exterior witnesses or target-only comparators changed")
    control = min(paths["target_only"], key=lambda uid: sha256(f"{STUDY}/control/{uid}".encode()).digest())
    arms = (*ARMS, *EARLY_STAGES) if stage.get("early_swaps") else ARMS
    if stage.get("sweep_swaps"):
        arms = (*arms, *SWEEP_STAGES)
    spec = {"study_kind": STUDY, "roles": {**dict.fromkeys(exterior, "exterior_rescue"), control: "target_only_control"},
            "gate_ids": [exterior[0]], "counts": {"gate": len(arms), "qa": 3 * len(arms), "timing": 0}, "arms": list(arms)}
    all_items, panel, expected = positions.load_inputs(prep, archive)
    ledger_rows = load_rows(ledger)
    items = {uid: all_items[uid] for uid in spec["roles"]}
    recorded = {uid: {arm: ledger_rows["qa", uid, arm, None] for arm in (LOW, OUTSIDE)} for uid in items}
    if panel["source_freeze_sha256"] != prep_pin or stage["training"] is not False:
        raise ValueError("The natural source checkpoint or training scope changed")
    return items, {**spec, "freeze_sha256": freeze}, {uid: expected[uid] for uid in items}, recorded


def request_schedule(items, panel):
    return tuple((kind, uid, arm) for kind, roster in (("gate", panel["gate_ids"]), ("qa", items))
                 for uid in roster for arm in panel["arms"])


def audit_identity(row, item, expected):
    arm = row["arm"]
    receiver = OUTSIDE if arm == OUTSIDE else LOW
    if row["receiver_arm"] != receiver or arm not in (*ARMS, *ALL_EARLY_STAGES):
        raise ValueError(f"Wrong receiver pixels for {arm}")
    reference = expected[receiver]
    audit_row(item, {**row, "arm": receiver}, reference, row["kind"], receiver)


def invoke(engine, item, arm, kind, deadline, loader, saved):
    core, torch = engine.model.model, engine.torch
    vision = core.visual
    receiver = OUTSIDE if arm == OUTSIDE else LOW
    grids = item["arms"][receiver]["grid_thw"]
    slot_count = item["arms"][receiver]["actual_visual_k"]
    context_count = slot_count - 16
    patch_rows = item["stroke_ring_grid"]["closure_audit"]["merge"]["closure_patch_rows_zero_based"]
    local_ids = sorted({row // 4 for row in patch_rows})
    if patch_rows != [4 * index + offset for index in local_ids for offset in range(4)] or grids[1] != [1, 8, 8]:
        raise ValueError("Target patch rows must cover exactly the frozen closed merger groups")
    context_ids = list(range(context_count))
    target_ids = [context_count + offset for offset in local_ids]
    exterior_ids = [index for index in range(context_count, slot_count) if index not in target_ids]
    ids = {name: torch.tensor(values, dtype=torch.long, device=engine.device)
           for name, values in (("context", context_ids), ("target", target_ids), ("exterior", exterior_ids))}
    original_window = vision.get_window_index
    trace = {"layers": {}}

    def vision_input(_module, args, kwargs):
        if "raw_target" in trace or kwargs["grid_thw"].tolist() != grids:
            raise ValueError("Expected one actual packed vision call at the exact double-image grid")
        packed = args[0].reshape(slot_count, 4, -1)
        trace["raw_target"] = packed.index_select(0, ids["target"]).detach().clone()

    def observe_window(image_grid):
        permutation, cu = original_window(image_grid)
        if "window" in trace or sorted(permutation.tolist()) != list(range(slot_count)):
            raise ValueError("Native window map must be one permutation of all physical groups")
        trace["window"] = permutation.tolist()
        trace["window_cu"] = [int(value) for value in cu]
        trace["window_target"] = permutation.to(engine.device).argsort().index_select(0, ids["target"])
        return permutation, cu

    def capture(name, tensor, canonical=False):
        selected = ids["target"] if canonical else trace["window_target"]
        trace["layers"][name] = tensor.reshape(slot_count, 4, -1).index_select(0, selected).detach().clone()

    def layer_output(name, module, args, output):
        del module, args
        capture(name, output, canonical=name == "patch_embed")

    def attention_split(index, _module, _args, kwargs):
        observed = kwargs["cu_seqlens"].tolist()
        expected = [0, context_count * 4, slot_count * 4] if index in vision.fullatt_block_indexes else list(dict.fromkeys(trace["window_cu"]))
        if observed != expected or observed[-2:] != [context_count * 4, slot_count * 4]:
            raise ValueError("A vision block did not keep whole image and crop in separate stock attention segments")

    def before_merge(_module, args):
        capture("prem", args[0])

    def move_target(tensor, stage):
        indices = trace["window_target"]
        live = tensor.reshape(slot_count, 4, -1)
        unchanged = torch.ones(slot_count, dtype=torch.bool, device=engine.device)
        unchanged[indices] = False
        target = live.index_select(0, indices)
        same_bits = lambda left, right: torch.equal(left.view(torch.int16), right.view(torch.int16))
        if not same_bits(target, saved[LOW]["layers"][stage]) or "intermediate_splice" in trace:
            raise ValueError("Intermediate low receiver differs from the clean branch at the same stage")
        donor = saved[OUTSIDE]["layers"][stage]
        restored = live.clone()
        restored.index_copy_(0, indices, donor)
        if not same_bits(live[unchanged], restored[unchanged]) or not same_bits(restored.index_select(0, indices), donor):
            raise ValueError("Intermediate target replacement changed unpermitted rows")
        digest = partial(operational.tensor_digest, torch=torch)
        trace["intermediate_splice"] = {"stage": stage, "receiver_target_sha256": digest(target),
                                         "donor_target_sha256": digest(donor), "delivered_target_sha256": digest(restored.index_select(0, indices)),
                                         "receiver_rest_sha256": digest(live[unchanged]), "delivered_rest_sha256": digest(restored[unchanged])}
        return restored.reshape_as(tensor)

    def move_after_block(stage, _module, _args, output):
        return move_target(output, stage)

    def move_before_merge(_module, args):
        return (move_target(args[0], "prem"), *args[1:])

    def after_merge(_module, _args, output):
        trace["native_merger_output"] = output.detach().clone()

    def after_vision(_module, _args, output):
        if output.ndim != 2 or output.shape[0] != slot_count or output.dtype != torch.bfloat16 or "received" in trace:
            raise ValueError("Wrong post-merger feature layout or a repeated visual forward")
        if "native_merger_output" in trace:
            inverse = torch.tensor(trace["window"], device=engine.device, dtype=torch.long).argsort()
            restored = trace["native_merger_output"].index_select(0, inverse)
            if not torch.equal(restored.view(torch.int16), output.view(torch.int16)):
                raise ValueError("Visual output did not restore the native merged-cell order")
        trace["received"] = output.detach().clone()
        if arm in (LOW, OUTSIDE) or arm in ALL_EARLY_STAGES:
            trace["delivered"] = output.detach().clone()
            return None
        if not torch.equal(output, saved[LOW]["delivered"]):
            raise ValueError("A transfer's stock low receiver differs from its clean replay")
        donor = saved[OUTSIDE]["delivered"]
        if not torch.equal(output.index_select(0, ids["context"]), donor.index_select(0, ids["context"])):
            raise ValueError("The whole-image context cannot change across exterior transfers")
        chosen = {FULL: ("target", "exterior"), TARGET: ("target",), EXTERIOR: ("exterior",)}[arm]
        moved = output.clone()
        for name in chosen:
            moved.index_copy_(0, ids[name], donor.index_select(0, ids[name]))
        trace["delivered"] = moved.detach().clone()
        return moved

    def receive_language_ids(_module, _args, kwargs):
        if kwargs.get("pixel_values") is not None:
            trace["input_ids"] = kwargs["input_ids"]

    def language_prefill(_module, _args, kwargs):
        if "consumed" not in trace:
            mask = trace["input_ids"][0] == engine.model.config.image_token_id
            embeds = kwargs["inputs_embeds"][0][mask]
            trace["consumed"] = torch.equal(embeds, trace["delivered"].to(embeds))
            if not trace["consumed"]:
                raise ValueError("Language-token inputs disagree with the delivered vision vectors")

    with ExitStack() as stack:
        stack.enter_context(vision.register_forward_pre_hook(vision_input, with_kwargs=True))
        stack.enter_context(vision.register_forward_hook(after_vision))
        stack.enter_context(core.register_forward_pre_hook(receive_language_ids, with_kwargs=True))
        stack.enter_context(core.language_model.register_forward_pre_hook(language_prefill, with_kwargs=True))
        stack.enter_context(patch.object(vision, "get_window_index", new=observe_window))
        if arm in (LOW, OUTSIDE):
            stack.enter_context(vision.patch_embed.register_forward_hook(partial(layer_output, "patch_embed")))
            for index, block in enumerate(vision.blocks):
                stack.enter_context(block.register_forward_pre_hook(partial(attention_split, index), with_kwargs=True))
                stack.enter_context(block.register_forward_hook(partial(layer_output, f"block_{index}")))
            stack.enter_context(vision.merger.register_forward_pre_hook(before_merge))
            stack.enter_context(vision.merger.register_forward_hook(after_merge))
        elif (stage := ALL_EARLY_STAGES.get(arm)) == "prem":
            stack.enter_context(vision.merger.register_forward_pre_hook(move_before_merge))
        elif stage is not None:
            index = int(stage.removeprefix("block_"))
            stack.enter_context(vision.blocks[index].register_forward_hook(partial(move_after_block, stage)))
        row = operational.run_request(engine, item, receiver, kind, None, deadline, pair_loader=loader)
    if not trace.get("consumed"):
        raise ValueError("Language model received no inspected prefill")
    if LOW in saved:
        low = saved[LOW]
        if (trace["window"] != low["window"] or trace["window_cu"] != low["window_cu"]
                or not torch.equal(trace["raw_target"].view(torch.int16), low["raw_target"].view(torch.int16))):
            raise ValueError("The target patches must stay bitwise low before encoder mixing")
    reference = saved[OUTSIDE]["delivered"] if arm not in (LOW, OUTSIDE) else trace["received"]
    evidence = {f"{label}_{region}_sha256": operational.tensor_digest(tensor.index_select(0, slots), torch)
                for label, tensor in (("receiver", trace["received"]), ("donor", reference), ("delivered", trace["delivered"]))
                for region, slots in ids.items()}
    evidence.update(consumer_matches_delivery=True, closure_slot_ids=local_ids, total_local_slots=16,
                    vision_calls=row["vision_calls"], raw_target_sha256=operational.tensor_digest(trace["raw_target"], torch),
                    window_index_sha256=operational.digest(str(trace["window"]).encode()),
                    window_offsets_sha256=operational.digest(str(trace["window_cu"]).encode()))
    captured = {name: operational.tensor_digest(value, torch) for name, value in trace["layers"].items()}
    if captured:
        captured.update(postm=evidence["delivered_target_sha256"])
    row.update(arm=arm, receiver_arm=receiver, feature_slot_audit=evidence, target_trace_sha256=captured)
    if arm in ALL_EARLY_STAGES:
        row["intermediate_splice"] = trace["intermediate_splice"]
    return row, trace


def run(output, *, input_loader=load_inputs, seconds=SECONDS):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if (output / "status.json").exists() or (output / "requests.jsonl").exists():
        raise FileExistsError(f"Preserving prior visual slot outputs at {output}")
    items, panel, expected, historical = input_loader(output)
    stage = read(output / "stage.json")
    loader = partial(raster_pair, Path(stage["prep_dir"]))
    state = {**panel, "expected_counts": panel["counts"], "counts": dict.fromkeys(panel["counts"], 0)}
    gpu, monitor = GPU(), None
    stored, gates, family, receipts = {}, {}, None, {}
    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("Another GPU job appeared before model admission")
        monitor = Monitor(gpu, output / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(output, "loading", **state)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        start = time.perf_counter()
        reference_path = output / "snapshot/runtime_reference.json"
        reference = read(reference_path)
        if any(reference[key] != engine.metadata[key] for key in MODEL_IDENTITY):
            raise ValueError("Model checkpoint or runtime differs from the position assay")
        save(output / "runtime.json", {**engine.metadata, "study_kind": panel["study_kind"], "training": False,
                                       "reference_runtime_sha256": sha(reference_path), "worker_sha256": sha(Path(__file__))})
        for kind, uid, arm in request_schedule(items, panel):
            if (kind, uid) != family:
                family, stored, receipts = (kind, uid), {}, {}
            row, features = invoke(engine, items[uid], arm, kind, start + seconds, loader, stored)
            append(output / "requests.jsonl", row)
            state["counts"][kind] += 1
            status(output, kind, **state, current={"id": uid, "arm": arm})
            audit_identity(row, items[uid], expected[uid])
            if arm in (LOW, OUTSIDE):
                stored[arm] = features
                if any(row[key] != historical[uid][arm][key] for key in (*OLD_INPUT, *OLD_METRIC)):
                    raise ValueError(f"Previously observed input or answer failed exact replay at {uid}/{arm}")
            if arm == FULL and (not engine.torch.equal(features["delivered"], stored[OUTSIDE]["delivered"])
                               or any(row[key] != receipts[OUTSIDE][key] for key in OLD_METRIC)):
                raise ValueError(f"Full slot transfer does not exactly replay outside-source generation at {uid}")
            if ALL_EARLY_STAGES.get(arm) == "prem":
                matched = receipts[TARGET]
                if (any(row[key] != matched[key] for key in OLD_METRIC)
                        or any(row["feature_slot_audit"][f"delivered_{region}_sha256"]
                               != matched["feature_slot_audit"][f"delivered_{region}_sha256"] for region in ("context", "target", "exterior"))):
                    raise ValueError(f"Pre-merger and final target replacement did not deliver identical vectors at {uid}")
            receipts[arm] = row
            if kind == "gate":
                gates[arm] = row
            elif uid in panel["gate_ids"]:
                keys = (*OLD_INPUT, *OLD_METRIC, "feature_slot_audit", "target_trace_sha256", "intermediate_splice")
                if any(row.get(key) != gates[arm].get(key) for key in keys):
                    raise ValueError(f"Feature and answer repeat failed at {uid}/{arm}")
        if state["counts"] != panel["counts"]:
            raise ValueError("Incomplete visual slot request roster")
        save(output / "gpu_gates.json", {"passed": True, "count": state["counts"]["gate"], "gate_ids": panel["gate_ids"]})
        status(output, "complete", **state, post_load_seconds=time.perf_counter() - start)
    except BaseException as error:
        save(output / "gpu_gates.json", {"passed": False, "count": state["counts"]["gate"], "gate_ids": panel["gate_ids"]})
        status(output, "failed", **state, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    run(parser.parse_args().run_dir.resolve(strict=True))
