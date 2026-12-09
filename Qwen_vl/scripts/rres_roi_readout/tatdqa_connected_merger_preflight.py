"""Verify which native merger slot groups can be intervened on in four connected TAT pages."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from inspect import getfile
from math import prod
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_qwen3_field_slots as dogs
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as source
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = source.joint.ROOT / "cpu_tatdqa_connected_merger_preflight_20261203"
PREP_SHA = "96beae84c4452d5246bc39279d75c9bf63bc8103e0f41dbaf9695c7c9f473ad9"
worker, prior = source.worker, source.prior
LOW, REAL, SHAM = ARMS = prior.ARMS
SEED = 61103
K = 98
SUITES = {
    "none": (REAL, ()),
    "label_only": (REAL, ("label",)),
    "sham_label_only": (SHAM, ("label",)),
    "numeral_only": (REAL, ("numeral",)),
    "remainder_only": (REAL, ("remainder",)),
    "keep_label_low": (REAL, ("numeral", "remainder")),
    "keep_numeral_low": (REAL, ("label", "remainder")),
    "full_local": (REAL, ("label", "numeral", "remainder")),
}


def slot_map(item, geometry, receipt):
    by_id = {field["original_id"]: field for field in geometry["fields"]}
    slots = [by_id[uid] for uid in item["armed_field_order"]]
    images = [read_rgb(view) for view in item["arms"][LOW]["views"]]
    labels, digits = source.patch_rows(images[0], images[1:], slots)
    grids = receipt["arms"][LOW]["image_grid_thw"]
    if grids != [[1, 20, 14], [1, 2, 28], [1, 2, 28]] or labels != set(receipt["allowed_label_patch_rows"]) or digits != set(
            receipt["protected_numeric_patch_rows"]):
        raise ValueError("The exact frozen processor lattice or physical guard projection changed")
    lab, num = ({row // 4 for row in group} for group in (labels, digits))
    context_size = prod(grids[0]) // 4
    local = set(range(context_size, K))
    if lab & num or not (lab | num) <= local:
        raise ValueError("Both label and numeral guards must be disjoint at native 32px merger closure")
    groups = {"context": list(range(context_size)), "label": sorted(lab), "numeral": sorted(num),
              "remainder": sorted(local - lab - num)}
    per_crop = []
    for slot, first in zip(slots, (70, 84), strict=True):
        crop = set(range(first, first + 14))
        by_group = {name: sorted(crop.intersection(group)) for name, group in groups.items() if name != "context"}
        if not all(by_group.values()):
            raise ValueError("One of the two connected crop slots lost a physical group")
        per_crop.append({"field": slot["original_id"], "label_guard_xyxy": slot["label_support_xyxy"],
                         "numeral_guard_xyxy": slot["numeric_keep_xyxy"], "merged_slots": by_group})
    return groups, per_crop, sorted(labels), sorted(digits)


def stock_packs(item, ref, runtime, labels):
    processor, config, cls, torch = runtime
    packets = {arm: worker.verify_stock_pack(item, arm, {item["id"]: ref["arms"]}, processor, config, cls, torch)
               for arm in ARMS}
    arrays = {arm: packet.pixel_values.bfloat16() for arm, (packet, _) in packets.items()}
    changes = {arm: torch.nonzero(torch.any(values != arrays[LOW], dim=-1)).flatten().tolist()
               for arm, values in arrays.items() if arm != LOW}
    layout = packets[LOW][1]
    if (any(receipt[key] != layout[key] for _, receipt in packets.values() for key in prior.LAYOUT)
            or any(not rows or not set(rows) <= set(labels) for rows in changes.values())):
        raise ValueError("The frozen three-way raster match changed positions or pixels outside the registered labels")
    return {arm: packet for arm, (packet, _) in packets.items()}, changes


def tiny_stock(config, cls, torch):
    adapted = deepcopy(config)
    vision, text = adapted.vision_config, adapted.text_config
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size, vision.num_heads = 32, 64, 64, 4
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 128, 3
    text.num_attention_heads, text.num_key_value_heads = 2, 2
    adapted._attn_implementation = "sdpa"
    torch.manual_seed(SEED)
    return cls(adapted).to(torch.bfloat16).eval().requires_grad_(False)


def observe(core, proc, packet, torch, *, boundary=None, chosen=(), donor=None):
    """Use the Dogs native pre-merger pre-hooks and post-vision return replacement ordering."""
    vision, language = core.visual, core.language_model
    mergers = (vision.merger, *vision.deepstack_merger_list)
    pre, post, consumed, injected = {}, [], [], []
    original_inject = language._deepstack_process
    placeholder = packet.input_ids == proc.image_token_id
    positions, deltas = core.get_rope_index(packet.input_ids, packet.image_grid_thw, attention_mask=packet.attention_mask)

    def substitute(receiver, giving, before):
        result = receiver.clone()
        rows = dogs.ordered_rows(chosen, before)
        result[rows] = giving[rows]
        return result

    def before(index, positional):
        first, = positional
        if first.ndim != 2 or first.shape[0] != 4 * K or index in pre:
            raise ValueError("A native merger input hook changed its expected 392-row footprint")
        revised = substitute(first, donor.pre[index], True) if boundary == "pre" else first
        pre[index] = revised.clone()
        return (revised,)

    def after(_module, _positional, output):
        main, deepstack = output
        streams = (main, *deepstack)
        if post or len(streams) != 4 or any(x.ndim != 2 or x.shape[0] != K for x in streams):
            raise ValueError("A stock visual forward failed to produce all four aligned 98-row streams")
        values = streams if boundary != "post" else tuple(substitute(a, b, False)
                                                           for a, b in zip(streams, donor.post, strict=True))
        post.extend(x.clone() for x in values)
        return values[0], list(values[1:])

    def language_ingress(_module, _positional, kw):
        if (consumed or not torch.equal(kw["visual_pos_masks"], placeholder)
                or not torch.equal(kw["position_ids"], positions)):
            raise ValueError("Actual stock Qwen3 language ingress moved a placeholder or mRoPE position")
        consumed.extend([kw["inputs_embeds"][placeholder], *kw["deepstack_visual_embeds"]])

    def native_injection(hidden, mask, features):
        if not torch.equal(mask, placeholder):
            raise ValueError("Actual Qwen3 DeepStack injection moved its visual mask")
        injected.append(features.clone())
        return original_inject(hidden, mask, features)

    with torch.inference_mode(), ExitStack() as hooks:
        for index, merger in enumerate(mergers):
            def capture(_module, args, index=index):
                return before(index, args)

            hooks.enter_context(merger.register_forward_pre_hook(capture))
        hooks.enter_context(vision.register_forward_hook(after))
        hooks.enter_context(language.register_forward_pre_hook(language_ingress, with_kwargs=True))
        hooks.enter_context(patch.object(language, "_deepstack_process", new=native_injection))
        run = core(**packet, use_cache=False)
    if (not all(torch.equal(a, b) for a, b in zip(post, consumed, strict=True))
            or not all(torch.equal(a, b) for a, b in zip(post[1:], injected, strict=True))
            or not torch.equal(run.rope_deltas, deltas)):
        raise ValueError("A graft failed stock main-stream insertion, DeepStack injection, or mRoPE identity")
    return dogs.Features(tuple(pre[i] for i in range(4)), tuple(post)), run.last_hidden_state


def structural_test(core, proc, packets, groups, torch):
    physical = {arm: observe(core, proc, packet, torch) for arm, packet in packets.items()}
    low, low_hidden = physical[LOW]
    true, true_hidden = physical[REAL]
    context = groups["context"]
    if any(not torch.equal(x[context], y[context]) for anchor in (REAL, SHAM)
           for x, y in zip(low.post, physical[anchor][0].post, strict=True)):
        raise ValueError("The real or sham optical donor affected the fixed whole-image stream")
    checks = {}
    for name, (giving, selected_groups) in SUITES.items():
        chosen = sorted({idx for label in selected_groups for idx in groups[label]})
        stay = sorted(set(range(K)) - set(chosen))
        donor = physical[giving][0]
        after, after_hidden = observe(core, proc, packets[LOW], torch, boundary="post", chosen=chosen, donor=donor)
        before, before_hidden = observe(core, proc, packets[LOW], torch, boundary="pre", chosen=chosen, donor=donor)
        if (not all(torch.equal(a[chosen], d[chosen]) and torch.equal(a[stay], r[stay])
                    and torch.equal(a, b) for a, b, d, r in zip(after.post, before.post, donor.post, low.post, strict=True))
                or not all(torch.equal(a, b) for a, b in zip(after.pre, low.pre, strict=True))
                or not torch.equal(after_hidden, before_hidden)):
            raise ValueError("A native per-2x2 slot failed before/after equivalence or touched an unselected group")
        for anchor_name, endpoint in (("none", low_hidden), ("full_local", true_hidden)):
            if name == anchor_name and not torch.equal(after_hidden, endpoint):
                raise ValueError("The empty graft or full local donor failed its stock endpoint identity")
        checks[name] = {"selected_slots": chosen, "both_hook_boundaries_and_actual_language_hidden_equal": True,
                        "fixed_low_nontarget_stream_rows": True, "endpoint_identity_checked": name in {"none", "full_local"},
                        "changed_rows_per_stream_in_random_tiny_model": [int((x != y).any(dim=1).sum().item()) for x, y in
                                                                        zip(after.post, low.post, strict=True)]}
    return checks


def run(out):
    if verify_freeze(source.OUT) != PREP_SHA or verify_freeze(source.CONNECTED) != source.CONNECTED_SHA:
        raise ValueError("Expected the exact past native fixed four-strict-page stage")
    geometry = {row["parent"]: row for row in read(source.CONNECTED / "views.json")["items"]}
    roster = [row for row in read(source.OUT / "manifest.json")["items"] if geometry[row["parent"]]["no_extra_printed_numbers"]]
    original_cpu = read(source.OUT / "processor.json")
    receipts = {row["id"]: row for row in original_cpu["rows"]}
    if set(Counter(row["parent"] for row in roster).values()) != {4} or len(roster) != 16:
        raise ValueError("Retain all four strict optical parents, both original questions and both crop orders")
    proc, config, cls, torch, versions = worker.initialize(original_cpu)
    torch.set_num_threads(3)
    if (config.vision_config.patch_size != 16 or config.vision_config.spatial_merge_size != 2
            or config.vision_config.deepstack_visual_indexes != [8, 16, 24]):
        raise ValueError("The exact registered Qwen3 native patch/merger structure differs")
    core = tiny_stock(config, cls, torch)
    rows, tested = [], {}
    for item in roster:
        ref = receipts[item["id"]]
        groups, per_crop, labels, digits = slot_map(item, geometry[item["parent"]], ref)
        packets, changed = stock_packs(item, ref, (proc, config, cls, torch), labels)
        positions = torch.nonzero(packets[LOW].input_ids[0] == proc.image_token_id).flatten().tolist()
        actual = [tuple(packets[LOW].image_grid_thw[i].tolist()) for i in range(3)]
        offset = 0
        for grid in actual:
            size = prod(grid) // 4
            if positions[offset:offset + size] != list(range(positions[offset], positions[offset] + size)):
                raise ValueError("Stock language image placeholders are not ordered one-to-one with the physical slots")
            offset += size
        family = (item["parent"], item["image_order"])
        if family not in tested:
            print(f"Checking native slot hooks {len(tested) + 1}/8", flush=True)
            tested[family] = {"parent": item["parent"], "image_order": item["image_order"], "question_id": item["id"],
                              "hooks": structural_test(core, proc, packets, groups, torch)}
        rows.append({"id": item["id"], "parent": item["parent"], "image_order": item["image_order"],
                     "context_k": 70, "local_k": [14, 14], "merged_slot_groups": groups, "physical_slots": per_crop,
                     "label_patch_rows": labels, "numeral_patch_rows": digits, "pixel_change_bf16_rows": changed,
                     "language_token_positions": {name: [positions[i] for i in idx] for name, idx in groups.items()},
                     "official_stock_layout_and_grid": ref["arms"][LOW]})
    if len(tested) != 8 or torch.cuda.is_initialized():
        raise ValueError("All eight physical orders must verify and CUDA must stay untouched")
    out.mkdir(exist_ok=False)
    target, report = out / "manifest.json", out / "report.json"
    save(target, {"items": rows, "source_freeze_sha256": PREP_SHA, "roster": "Four exposed strict optical parents, no QA selection",
                  "source_anchor_arms": ARMS, "candidate_stage_arms": SUITES, "planned_boundary": "post, every native merger together",
                  "planned_check": "Control none equals actual low; transplant full local donor equals actual true; label-only versus "
                  "numeric- and remainder-slot donor plus keep-label/keep-numeric-low. Match sham with the same label slots. "
                  "Patch comparisons at each source merger validate the hook. Testing native stream subsets is a separate question.",
                  "digit_interpretation": "Donor and receiver digit pixels/patches already coincide. Numeral-slot rescue would reflect "
                  "information propagated from source label edits by the visual encoder.", "vlm_requests": 0, "training": False})
    save(report, {"parent_count": 4, "exact_stock_question_packs": 48, "all_four_stream_cpu_order_checks": list(tested.values()),
                  "native_streams": ["main", *[f"deepstack_block_{i}" for i in config.vision_config.deepstack_visual_indexes]],
                  "execution": "Stock Transformers Qwen3VLModel, smaller random-width vision and text, native depth/DeepStack indices, "
                  "no LM head, CPU BF16 prefill only; no trained weights or generated answers.",
                  "runtime": versions, "validation_seed": SEED, "gpu_requests": 0, "cuda_initialized": False,
                  "model_outcomes_read": False, "learned_model_weights_loaded": False})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    upstream = Path(getfile(cls)).resolve()
    paths = (snap, target, report, upstream, Path(dogs.__file__).resolve(), source.OUT / "freeze.json",
             source.OUT / "manifest.json", source.OUT / "processor.json", source.CONNECTED / "freeze.json",
             source.CONNECTED / "views.json", Path(worker.__file__).resolve(), Path(source.__file__).resolve(),
             worker.qwen3.MODEL / "config.json")
    save(out / "freeze.json", {"files": [pin(path) for path in paths]})
    print("Connected four-page CPU merger feasibility frozen", verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
