"""Isolate prefix and answer attention to one visible crop, preserving frozen vision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from math import prod
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as source
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = source.original.ROOT
REFERENCE = source.RUN
REFERENCE_SHA = "580102bcd17635c3685d2b5526922fbfc2ca4aa8edbfa2fff6cf5ba92f9ce777"
RUN = ROOT / "tatdqa_language_source_intervention_qwen3_20261203"
MODULE = "scripts.rres_roi_readout.tatdqa_language_source_intervention"
STUDY = "tatdqa_two_phase_language_attention_to_alternative_numeral"
WORKER = source.WORKER
LOW, TRUE, SHAM = source.ARMS
ARM = "fixed"
CAP, SECONDS = source.CAP, 1200
COUNTS = {"qa": 768, "gate": 4}
MODES = {
    "native": (False, False),
    "dense": (False, False),
    "prefix": (True, False),
    "readout": (False, True),
    "both": (True, True),
    "neutral": (True, True),
}


def planned_masks(query, ref_keys, keys, first_answer_query, mode, torch):
    """Build the ordinary causal mask and remove only the registered legal edges."""
    span = torch.arange(int(query[-1]) + 1, device=query.device)
    allowed = span[None, :] <= query[:, None]
    prefix, readout = MODES[mode]
    query_rows = (query > ref_keys[-1]) & (query < first_answer_query) if prefix else torch.zeros_like(query, dtype=torch.bool)
    if readout:
        query_rows = query_rows | (query >= first_answer_query)
    mask = allowed.clone()
    if prefix or readout:
        key_cols = span[:, None].eq(torch.tensor(keys, device=query.device)[None, :]).any(dim=1)
        mask &= ~(query_rows[:, None] & key_cols[None, :])
    return allowed, mask


def validate_masks(torch):
    p = torch.arange(15)
    base, prefix = planned_masks(p, [7, 8], [7, 8], 14, "prefix", torch)
    _, readout = planned_masks(p, [7, 8], [7, 8], 14, "readout", torch)
    _, both = planned_masks(p, [7, 8], [7, 8], 14, "both", torch)
    _, neutral = planned_masks(p, [7, 8], [2, 3], 14, "neutral", torch)
    _, dense = planned_masks(p, [7, 8], [7, 8], 14, "dense", torch)
    cached_query = torch.tensor([15])
    cached, cached_prefix = planned_masks(cached_query, [7, 8], [7, 8], 14, "prefix", torch)
    _, cached_readout = planned_masks(cached_query, [7, 8], [7, 8], 14, "readout", torch)
    if not (torch.equal(dense, base) and torch.equal(both, prefix & readout)
            and torch.equal(base.sum(dim=1) - both.sum(dim=1), base.sum(dim=1) - neutral.sum(dim=1))
            and (base & ~prefix).nonzero().tolist() == [[q, k] for q in range(9, 14) for k in (7, 8)]
            and (base & ~readout).nonzero().tolist() == [[14, 7], [14, 8]]
            and torch.equal(cached, cached_prefix) and (cached & ~cached_readout).nonzero().tolist() == [[0, 7], [0, 8]]
            and bool(both.any(dim=-1).all())):
        raise RuntimeError("Mask circuit failed endpoint, phase, or placement invariants")
    return {"prefix_edges": 10, "first_answer_edges": 2, "next_answer_edges": 2, "neutral_row_matched": True}


def selection_for(item):
    if item["asked_edited_slot"]:
        return [(TRUE, key) for key in ("dense", "both")]
    return ([(TRUE, key) for key in MODES]
            + [(visual, key) for visual in (LOW, SHAM) for key in ("dense", "prefix", "readout", "both")])


def source_keys(item, expected, packet, image_token):
    slots = (packet.input_ids[0] == image_token).nonzero().flatten().tolist()
    counts = [prod(grid) // 4 for grid in expected["image_grid_thw"]]
    if (counts[1:] != [8, 8] or sum(counts) != len(slots)
            or any(slots[i] != slots[i - 1] + 1 for i in range(counts[0] - 7, counts[0]))
            or item["asked_image_slot"] not in (2, 3)):
        raise RuntimeError("Frozen token locations do not align with native image slots")
    start = counts[0] + (3 - item["asked_image_slot"]) * 8
    keys = slots[start:start + 8]
    neutral = slots[counts[0] - 8:counts[0]]
    if keys != list(range(keys[0], keys[0] + 8)) or max(neutral) >= min(keys):
        raise RuntimeError("The opposite crop and the whole-page control should be disjoint token spans")
    return keys, neutral


def gates(items):
    return [[next(row["id"] for row in items if row["mode"] == mode and row["visual_arm"] == TRUE), ARM]
            for mode in ("native", "both")]


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def panel(run):
    checksum = verify_freeze(run)
    mp, pp, sp = (run / part for part in ("manifest.json", "processor.json", "stage.json"))
    m, cpu, stage = map(read, (mp, pp, sp))
    items = m["items"]
    if (m["study_kind"] != STUDY or m["reference_sha256"] != REFERENCE_SHA or stage["study_kind"] != STUDY
            or stage["training"] or stage["expected_counts"] != COUNTS or stage["max_new_tokens"] != CAP
            or stage["arms"] != [ARM] or stage["gate_fixtures"] != gates(items)
            or stage["manifest_sha256"] != sha(mp) or stage["processor_report_sha256"] != sha(pp)
            or len(items) != COUNTS["qa"] or [i["id"] for i in items] != [r["id"] for r in cpu["rows"]]):
        raise ValueError("Registered phase intervention changed")
    return checksum, stage, items, cpu, ()


def freeze(run):
    digest, _, probes, original, _ = source.panel(REFERENCE)
    if digest != REFERENCE_SHA or run.exists():
        raise ValueError("The fixed single-position source or destination changed")
    cfg = WORKER.initialize(original)
    cfg[3].set_num_threads(4)
    logic = validate_masks(cfg[3])
    lookup = {entry["id"]: entry["arms"] for entry in original["rows"]}
    items, rows = [], []
    for probe in probes:
        by_arm = {}
        for visual in {key for key, _ in selection_for(probe)}:
            packet, old = WORKER.verify_stock_pack(probe, visual, lookup, *cfg[:4])
            key_span, neutral = source_keys(probe, old, packet, cfg[0].image_token_id)
            by_arm[visual] = (old, key_span, neutral)
        for visual, mode in selection_for(probe):
            uid = f"{probe['id']}/{visual}/{mode}"
            old, keys, neutral = by_arm[visual]
            items.append({**probe, "id": uid, "source_id": probe["id"], "visual_arm": visual, "mode": mode,
                          "keys": keys, "neutral_keys": neutral, "arms": {ARM: probe["arms"][visual]}})
            rows.append({"id": uid, "arms": {ARM: old}})
    if len(items) != COUNTS["qa"] or cfg[3].cuda.is_initialized():
        raise RuntimeError("CPU phase preparation included incorrect request count or CUDA")
    run.mkdir()
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "reference_run": str(REFERENCE), "reference_sha256": digest, "items": items})
    save(pp, {**original, "rows": rows, "cpu_packs": len(rows), "manifest_sha256": sha(mp),
              "mask_logic": logic, "unique_replayed_visual_prompt_packs": 192})
    save(sp, {"study_kind": STUDY, "training": False, "arms": [ARM], "image_slots": 3, "local_visual_k": [8, 8],
              "expected_counts": COUNTS, "gate_fixtures": gates(items), "preparation_freeze_sha256": digest,
              "max_new_tokens": CAP, "post_load_seconds": SECONDS, "manifest_sha256": sha(mp), "processor_report_sha256": sha(pp)})
    snapshot = run / "snapshot"
    copytree(REFERENCE / "snapshot", snapshot)
    this = Path(__file__).resolve()
    copy2(this, snapshot / "Qwen_vl/scripts/rres_roi_readout" / this.name)
    nav = snapshot / "navigation"
    nav.mkdir(exist_ok=True)
    copy2(this.parents[3] / "docs/rres_roi_language_probe_20261203.md", nav)
    pins = {r["path"]: r for r in read(REFERENCE / "freeze.json")["files"]
            if not Path(r["path"]).is_relative_to(REFERENCE / "snapshot")}
    paths = (mp, pp, sp, REFERENCE / "freeze.json", *(p for p in snapshot.rglob("*") if p.is_file()))
    pins.update({str(p): pin(p) for p in paths})
    save(run / "freeze.json", {"files": [pins[p] for p in sorted(pins)]})
    checksum, *_ = panel(run)
    work = snapshot / "Qwen_vl"
    subprocess.run(command(run, "cpu-entrance"), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Frozen {COUNTS['qa']} preregistered phase interventions {checksum}", flush=True)


def attention_generate(stock, model, processor, packet, expected, deadline, torch):
    config = expected["mask_design"]
    mode = config["mode"]
    if mode == "native":
        output = stock(model, processor, packet, expected, deadline, torch, allow_truncated=True)
        return {**output, "mask_steps": [], "mask_layers": 0}
    first_answer_query = packet.input_ids.shape[1] - 1
    layers = model.model.language_model.layers
    masks, steps = {}, []
    keys = config["neutral_keys"] if mode == "neutral" else config["keys"]

    def use_mask(layer, args, kwargs):
        step = kwargs["cache_position"]
        if layer.layer_idx == 0:
            base, mask = planned_masks(step, config["keys"], keys, first_answer_query, mode, torch)
            old = kwargs["attention_mask"]
            if old is not None:
                keep = old if old.dtype == torch.bool else old == 0
                if old.shape[-2:] != base.shape or not bool((keep == base[None, None]).all()):
                    raise RuntimeError("Unexpected native attention structure in the fixed one-packet batch")
            edited_edges = base & ~mask
            steps.append({"query_rows": len(step), "key_columns": mask.shape[1],
                          "prefix_edges": int(edited_edges[step < first_answer_query].sum()),
                          "readout_edges": int(edited_edges[step >= first_answer_query].sum())})
            masks["current"] = mask[None, None].contiguous()
            masks["layers"] = 0
        if layer.layer_idx != masks["layers"]:
            raise RuntimeError("An attention layer was reordered or skipped by the phase intervention")
        masks["layers"] += 1
        return args, {**kwargs, "attention_mask": masks["current"]}

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.self_attn.register_forward_pre_hook(use_mask, with_kwargs=True))
        output = stock(model, processor, packet, expected, deadline, torch, allow_truncated=True)
    if len(steps) != output["generated_tokens"] or masks["layers"] != len(layers):
        raise RuntimeError("A language inference call escaped its registered mask")
    return {**output, "mask_steps": steps, "mask_layers": len(layers)}


def worker(run):
    pack, generate = WORKER.verify_stock_pack, WORKER.qwen3.generate

    def registered_packet(item, arm, cpu, *cfg):
        packet, witness = pack(item, arm, cpu, *cfg)
        keys, neutral = source_keys(item, witness, packet, cfg[0].image_token_id)
        if keys != item["keys"] or neutral != item["neutral_keys"]:
            raise RuntimeError("Phase cut did not reach the frozen key positions")
        return packet, {**witness, "mask_design": {key: item[key] for key in ("mode", "keys", "neutral_keys")}}

    with (patch.object(WORKER, "verify_stock_pack", registered_packet),
          patch.object(WORKER.qwen3, "generate", partial(attention_generate, generate)),
          patch.object(WORKER.qwen3, "CAP", CAP)):
        WORKER.execute(run, panel_loader=panel)


def audit_phase(item, row):
    mode, steps = item["mode"], row["mask_steps"]
    if mode == "native":
        if steps or row["mask_layers"]:
            raise RuntimeError("Native control unexpectedly applied an explicit mask")
        return
    n, k = row["same_prompt_tokens"], len(item["keys"])
    prefix, readout = MODES[mode]
    expected = [{"query_rows": n, "key_columns": n,
                 "prefix_edges": max(0, n - 2 - item["keys"][-1]) * k if prefix else 0,
                 "readout_edges": k if readout else 0}]
    expected.extend({"query_rows": 1, "key_columns": n + i, "prefix_edges": 0, "readout_edges": k if readout else 0}
                    for i in range(1, row["generated_tokens"]))
    if expected != steps or not row["mask_layers"]:
        raise RuntimeError("Real language inference applied a different phase edge count")


def report(run):
    manifest = read(run / "manifest.json")
    ref = Path(manifest["reference_run"])
    auditor = source.original.auditor.audit
    with patch.object(WORKER.qwen3, "CAP", CAP):
        items, scores, _, _, checked = auditor(run, panel_loader=panel, require_untruncated=False,
                                                        layout_reference_arm=ARM)
        _, old, _, _, baseline = auditor(ref, panel_loader=source.panel, require_untruncated=False, layout_reference_arm=LOW)
    roster = {item["id"]: item for item in items}
    for (kind, uid, _, _), row in source.original.auditor.load_rows(run / "requests.jsonl").items():
        if kind == "gate":
            audit_phase(roster[uid], row)
    groups = defaultdict(dict)
    response_counts = defaultdict(Counter)
    for item in items:
        row = scores[item["id"]][ARM]
        reference = old[item["source_id"]][item["visual_arm"]]
        if any(row[key] != reference[key] for key in (*source.original.VISUAL, *source.original.STREAMS)):
            raise RuntimeError("An attention mask changed visual input or any of the four vision output streams")
        audit_phase(item, row)
        slot = item["asked_image_slot"] - 2
        values = [source.original.score.numeric(x, "") for x in item["ordered_printed_values"]]
        label = source.classify(row, values[slot], values[1 - slot])
        role = "edited" if item["asked_edited_slot"] else "unedited"
        condition = f"{role}/{item['visual_arm']}/{item['mode']}"
        response_counts[condition][label] += 1
        groups[item["joint_probe_id"]][condition] = {"classification": label, "answer": row["answer"],
                                                     "token_ids": row["token_ids"], "first_logits_sha256": row["first_logits_sha256"],
                                                     "parent": item["parent"], "order": item["image_order"],
                                                     "native_replay_exact": row["token_ids"] == reference["token_ids"]
                                                     and row["first_logits_sha256"] == reference["first_logits_sha256"]}

    def check_equal(cells, labels, key):
        first, *rest = (cells[label][key] for label in labels)
        return all(x == first for x in rest)

    summary = {"complete_groups": len(groups), "responses": dict(response_counts), "equality": {}, "by_order": {}}
    dense_pair = (f"unedited/{TRUE}/native", f"unedited/{TRUE}/dense")
    isolated = tuple(f"unedited/{arm}/both" for arm in (TRUE, LOW, SHAM))
    for order, cells in (("all", list(groups.values())), *((o, [cell for cell in groups.values()
                                                            if cell[dense_pair[0]]["order"] == o]) for o in source.original.source_panel.ORDERS)):
        summary["equality"][order] = {"groups": len(cells),
            "native_exact_replays": sum(cell[dense_pair[0]]["native_replay_exact"] for cell in cells),
            "dense_native_same_tokens": sum(check_equal(cell, dense_pair, "token_ids") for cell in cells),
            "dense_native_same_first_logits": sum(check_equal(cell, dense_pair, "first_logits_sha256") for cell in cells),
            "isolated_across_visual_arms_same_tokens": sum(check_equal(cell, isolated, "token_ids") for cell in cells),
            "isolated_across_visual_arms_same_first_logits": sum(check_equal(cell, isolated, "first_logits_sha256") for cell in cells)}
        grouped = defaultdict(Counter)
        for cell in cells:
            for condition, result in cell.items():
                grouped[condition][result["classification"]] += 1
        summary["by_order"][order] = dict(grouped)
    save(run / "analysis/report.json", {"study_kind": STUDY, "audit": checked, "source_audit": baseline,
                                      "summary": summary, "groups": dict(groups)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        modes.add_argument(f"--{action}", action="store_true")
    args = parser.parse_args()
    path = args.run_dir.resolve()
    if args.freeze_only:
        freeze(path)
    elif args.cpu_entrance:
        import torch

        validate_masks(torch)
        WORKER.cpu_entrance(path, panel_loader=panel)
    elif args.worker:
        worker(path)
    elif args.report:
        report(path)
    else:
        digest, *_ = panel(path)
        execute_bound(path, digest, command(path, "worker"), command(path, "report"),
                      "Qwen3 language prefix/readout mask diagnostic", post_load_seconds=SECONDS)
