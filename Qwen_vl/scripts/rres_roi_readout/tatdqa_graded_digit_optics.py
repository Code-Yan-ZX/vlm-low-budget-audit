"""Check whether two true printed numerals remain legible at unequal source-pixel doses."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = joint.ROOT / "cpu_tatdqa_graded_digit_optics_20261203"
EIGHTHS = (0, 2, 3, 4, 5, 6, 7, 8)


def doses(low, real, guard, tight, printed, reader):
    base = np.asarray(low, dtype=np.int16)
    delta = np.asarray(real, dtype=np.int16) - base
    x0, y0, x1, y1 = guard
    outside = delta.copy()
    outside[y0:y1, x0:x1] = 0
    if base.shape != delta.shape or np.any(outside) or not np.any(delta):
        raise ValueError("Registered original restoration must affect only the numeric pixel guard")
    reference_energy = np.square(delta, dtype=np.int32).sum(dtype=np.int64)
    ladder = {}
    for eighth in EIGHTHS:
        step = np.rint(delta * (eighth / 8)).astype(np.int16)
        energy = np.square(step, dtype=np.int32).sum(dtype=np.int64)
        pixels = Image.fromarray((base + step).astype(np.uint8))
        reading = ocr.witness.transcribe(*reader, pixels.crop(tight))
        ladder[str(eighth)] = {"source_residual_fraction": eighth / 8,
                               "measured_rgb_rms_relative_to_full": float(np.sqrt(energy / reference_energy)),
                               "known_box_ocr": reading, "trusted": ocr.trusted(printed, reading), "raster": pixels}
    return ladder


def prepare(out):
    run_id, _, items, _, _ = joint.panel(joint.RUN)
    optical = read(joint.RUN / "optical.json")["audits"]
    qualifications = {row["parent"]: row["numeric_checks"] for row in read(joint.SOURCE / "qualification.json")["parents"]
                      if row["eligible"]}
    source = {(row["parent"], row["registered_slot"]): row for row in optical}
    candidates = {item["parent"]: item for item in items if item["image_order"] == joint.ORDERS[0]}
    if len(candidates) != 12 or len(source) != 24:
        raise ValueError("Expected all known source-numeric fields on the 12 exposed pages")
    model, deps = ocr.model_files()
    reader = ocr.recognizer(model)
    out.mkdir(exist_ok=False)
    images = out / "images"
    images.mkdir()
    report = defaultdict(list)
    for index, (parent, item) in enumerate(sorted(candidates.items())):
        for slot, proof in enumerate(qualifications[parent], start=1):
            old = source[parent, slot]
            if old["field"] != item["armed_field_order"][slot - 1]:
                raise ValueError("OCR references changed physical field positions")
            old_views = {key: item["arms"][key]["views"][slot] for key in (joint.LOW, joint.REAL)}
            low, real = (read_rgb(old_views[key]) for key in (joint.LOW, joint.REAL))
            ladder = doses(low, real, proof["guard_xyxy"], proof["tight_ocr_xyxy"], old["printed"], reader)
            if (ladder["0"]["known_box_ocr"] != old["recognition"][joint.LOW]
                    or ladder["8"]["known_box_ocr"] != old["recognition"][joint.REAL]
                    or not ladder["8"]["trusted"]):
                raise ValueError("Original low or full OCR changed on the exact registered receiver box")
            for level, entry in ladder.items():
                raster = entry.pop("raster")
                if level in ("0", "8"):
                    entry["view"] = old_views[joint.LOW if level == "0" else joint.REAL]
                else:
                    path = images / f"{index:02d}_{slot}_{level}.png"
                    entry["view"] = joint.original.native.view_spec(raster, old_views[joint.REAL]["role"], path, patch=16)
            report[parent].append({"original_id": old["field"], "printed_number": old["printed"],
                                   "numeric_guard": old["guard_xyxy"], "tight_ocr_box": proof["tight_ocr_xyxy"], "doses": ladder})
    by_level = {str(eighth): [parent for parent, fields in report.items() if all(field["doses"][str(eighth)]["trusted"]
                                                                               for field in fields)] for eighth in EIGHTHS}
    output = out / "report.json"
    save(output, {"method": "Fixed geometric receiver, exact native high-minus-low residual confined to original number guard",
                  "qualification": "Independent known-box exact OCR and fixed CTC thresholds on both original digits",
                  "limits": "Relative source RGB RMS is physical dose. This probe does not show visual-language model accessibility.",
                  "joint_source_freeze_sha256": run_id, "gpu_requests": 0, "training": False, "parents": dict(report),
                  "both_trusted_by_eighths": by_level})
    script = Path(copy2(__file__, out / Path(__file__).name))
    inputs = [output, script, joint.RUN / "freeze.json", joint.SOURCE / "freeze.json", *deps, *sorted(images.glob("*.png"))]
    save(out / "freeze.json", {"files": [pin(path) for path in inputs]})
    print({key: len(value) for key, value in by_level.items()}, verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out.resolve())
