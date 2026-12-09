"""Isolate one printed value at a time and freeze exact native-patch sham controls."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_label_swap as shuffle
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask


SOURCE = native.ROOT / "cpu_infovqa_field_natural_holdout_reserve_qwen3_20261203"
OUTPUT = native.ROOT / "cpu_infovqa_field_natural_holdout_reserve_digit_sham_20261203"
SOURCE_SHA = "924e788e947d568f6bf72aee1677d3861d1ceba6749bb31a8dbf8734b6825c74"
PATCH = 16
MOVED_MIN = .75
ORDERS = {"as_registered": (0, 1), "reversed": (1, 0)}
ARMS = {"real_low_labels": (False, False), "sham_low_labels": (True, False),
        "real_source_labels": (False, True), "sham_source_labels": (True, True)}
FIXED_KEYS = ("input_ids_sha256", "mrope_sha256", "mrope_deltas_sha256", "visual_slots_sha256",
              "attention_mask_sha256", "image_grid_thw", "total_visual_k")


def isolate(images, geom, printed, reader):
    low, real, label, both = (np.asarray(images[arm], dtype=np.int16)
                              for arm in (native.LOW, native.VALUE, native.LABEL, native.BOTH))
    value_box = tuple(geom["guard_xyxy"]["value"])
    numeric = rect_mask(low.shape[:2], value_box)
    label_support = rect_mask(low.shape[:2], geom["guard_xyxy"]["label"])
    if (np.any(numeric & label_support) or np.any((real - low)[~numeric]) or np.any((label - low)[~label_support])
            or not np.array_equal(both, real + label - low)):
        raise ValueError("The frozen label and digit factors do not compose on disjoint supports")
    sham_img, evidence = shuffle.matched_shuffle(images[native.LOW], images[native.VALUE], value_box, patch=PATCH)
    sham = np.asarray(sham_img, dtype=np.int16)
    with_label = label + sham - low
    if (np.any((sham - low)[~numeric]) or not np.array_equal(with_label[numeric], sham[numeric])
            or not np.array_equal(with_label[~numeric], label[~numeric]) or with_label.min() < 0 or with_label.max() > 255):
        raise ValueError("The exact matched numeral sham changed an unrelated pixel")
    tight = ocr.tight_box(geom["projected_boxes"]["value"], geom["content_xyxy"])
    probes = {name: ocr.witness.transcribe(*reader, image.crop(tight)) for name, image in
              (("low", images[native.LOW]), ("real", images[native.VALUE]), ("sham", sham_img))}
    proof = {**evidence, "guard_xyxy": list(value_box), "tight_ocr_xyxy": tight,
             "dose_admissible": evidence["moved_energy_fraction"] >= MOVED_MIN,
             "outside_guard_rgb_identical": True, "disjoint_label_composition_exact": True,
             "changed_pixel_count": int(np.count_nonzero(np.any(real != low, axis=2))),
             "independent_ocr": {"printed": printed, "probes": probes,
                                 "real_exact_confident": ocr.trusted(printed, probes["real"]),
                                 "sham_exact": ocr.exact(printed, probes["sham"])}}
    return (sham_img, Image.fromarray(with_label.astype(np.uint8))), proof


def verify_packets(members, prefix, views, geom, order, selected, processor_stack):
    torch, processor, config, model = processor_stack
    offset = (members[0]["actual_visual_k"] - 16) * 4
    patch_rows = {offset + 32 * order.index(selected) + row for row in geom[selected]["patch_rows"]["value"]}
    outside = [index for index in range(members[0]["actual_visual_k"] * 4) if index not in patch_rows]
    audits = {}
    all_images = {key: [read_rgb(view) for view in value] for key, value in (views | prefix).items()}
    for member in members:
        packets, tensors = {}, {}
        for arm, images in all_images.items():
            tensors[arm], packets[arm] = native.stock_pack(images, member["prompt"], PATCH, processor, config, model, torch)
        if any(packets[arm][key] != packets["anchor_low"][key] for arm in packets for key in FIXED_KEYS):
            raise ValueError("Selected digit condition moved an input slot, prompt, budget or position")
        for arm, (_, labels) in ARMS.items():
            baseline = "anchor_labels" if labels else "anchor_low"
            if (not torch.equal(tensors[arm][outside], tensors[baseline][outside])
                    or torch.equal(tensors[arm], tensors[baseline])):
                raise ValueError("Digit editing escaped its frozen native closure or failed to change its BF16 input")
        images = {key: packet["image_bf16_sha256"] for key, packet in packets.items()}
        if audits and images != next(iter(audits.values()))["image_bf16_sha256_by_arm"]:
            raise ValueError("Both original questions must share the same BF16 image tensors at each condition")
        audits[member["id"]] = {"image_bf16_sha256_by_arm": images, "packets": packets}
    return audits


def prepare(source, out):
    import torch

    digest = verify_freeze(source)
    data, processor = (read(source / name) for name in ("manifest.json", "processor.json"))
    if (digest != SOURCE_SHA or data["model"] != "qwen3" or data["training"] or data["model_requests"]
            or processor["gpu_requests"] or processor["model_weights_loaded"]):
        raise ValueError("Expected the previously frozen CPU-only Qwen3 reserve")
    by_parent = defaultdict(list)
    for row in data["items"]:
        by_parent[row["parent"]].append(row)
    if len(by_parent) != 2:
        raise ValueError("The untouched two-chart reserve changed")
    packed = {row["id"]: row for row in processor["rows"]}
    reader_path, deps = ocr.model_files()
    reader = ocr.recognizer(reader_path)
    torch.set_num_threads(4)
    processor_stack = (torch, *native.load_processor("qwen3"))
    out.mkdir(exist_ok=False)
    snap = Path(copy2(__file__, out / Path(__file__).name))
    rows, assets = [], set()
    for parent, members in by_parent.items():
        first, second = members
        specs = first["arms"]
        geom = packed[first["id"]]["view_geometry"]
        if specs != second["arms"] or [view["original_id"] for view in geom] != [row["id"] for row in members]:
            raise ValueError("Original pair does not share its fixed registered charts and field sequence")
        directory = out / "images" / parent.rsplit(":", 1)[-1]
        directory.mkdir(parents=True)
        for selected, member in enumerate(members):
            originals = {arm: read_rgb(spec[selected + 1]) for arm, spec in specs.items()}
            sham, proof = isolate(originals, geom[selected], member["printed_number"], reader)
            shm = {labels: native.view_spec(image, "digit_sham", directory / f"digit{selected + 1}_labels{int(labels)}.png", PATCH)
                   for labels, image in zip((False, True), sham, strict=True)}
            cases = {}
            for order_name, order in ORDERS.items():
                low, label = (specs[arm] for arm in (native.LOW, native.LABEL))
                context = low[0]
                prefix = {key: [context, *(variant[i + 1] for i in order)]
                          for key, variant in (("anchor_low", low), ("anchor_labels", label))}
                views = {}
                for arm, (shuffled, labels) in ARMS.items():
                    restore = specs[native.BOTH if labels else native.VALUE][selected + 1]
                    anchors = label if labels else low
                    local_specs = [shm[labels] if shuffled else restore, anchors[2 - selected]]
                    if order[0] != selected:
                        local_specs.reverse()
                    views[arm] = [context, *local_specs]
                receipts = verify_packets(members, prefix, views, geom, order, selected, processor_stack)
                cases[order_name] = {"chart_fields_by_visual_order": [members[i]["id"] for i in order],
                                     "arms": views, "cpu_receipts": receipts}
                assets.update(Path(view["path"]) for layout in (views | prefix).values() for view in layout)
            rows.append({"parent": parent, "selected_digit_own_question_id": member["id"],
                         "selected_digit_rival_question_id": members[1 - selected]["id"],
                         "actual_visual_k": member["actual_visual_k"], "physical_receipt": proof, "orders": cases})
    if torch.cuda.is_initialized():
        raise ValueError("Unexpected CUDA initialization during CPU preflight")
    save(out / "report.json", {"source_freeze_sha256": digest, "charts": 2, "numeric_slots": len(rows),
                               "numeric_slots_passing_dose": sum(row["physical_receipt"]["dose_admissible"] for row in rows),
                               "charts_fully_dose_admissible": sum(all(row["physical_receipt"]["dose_admissible"]
                                                                       for row in rows if row["parent"] == parent)
                                                                   for parent in by_parent),
                               "native_16px_sham_move_gate": MOVED_MIN, "rows": rows, "model_weights_loaded": False,
                               "model_outcomes_consulted": False, "gpu_requests": 0, "training": False,
                               "scope": "Two untouched reserve charts. CPU physical/optical feasibility only."})
    paths = {snap, out / "report.json", source / "freeze.json", source / "manifest.json", source / "processor.json",
             Path(native.__file__), Path(shuffle.__file__), *deps, *assets}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("Moved energy by numeral:", [row["physical_receipt"]["moved_energy_fraction"] for row in rows], verify_freeze(out))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.out.resolve())
