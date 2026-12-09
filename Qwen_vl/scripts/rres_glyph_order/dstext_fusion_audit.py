"""Independently re-read CPU OCR replies and fixed-grid crops after the trial."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from statistics import median

import numpy as np
from PIL import Image

from scripts.rres_glyph_order import dstext_temporal_fusion as trial
from scripts.rres_repair.common import read, save, sha, verify_freeze


PILOT = trial.OUT.with_name("cpu_dstext_v2_temporal_fusion_camera_20261203")
OUT = trial.OUT.with_name("cpu_dstext_v2_independent_temporal_audit_20261203")


def normalized(text):
    return text.strip().casefold()


def key(row):
    return row["clip"], row["track_id"]


def compare(a, b):
    return {"rescues": sum(x and not y for x, y in zip(a, b, strict=True)),
            "harms": sum(y and not x for x, y in zip(a, b, strict=True)), "net": sum(a) - sum(b)}


def audit(source, output):
    if output.exists():
        raise FileExistsError(output)
    fingerprint = verify_freeze(source)
    stage, report = read(source / "stage.json"), read(source / "report.json")
    if stage["stage"] not in ("complete", "complete_with_failures") or stage["report_sha256"] != sha(source / "report.json"):
        raise ValueError("The CPU experiment is incomplete or the report changed")
    roster = {key(row): row for row in report["expected"]}
    actual = {key(row): row for row in report["results"]}
    failures = {key(row): row for row in report["failures"]}
    if (len(roster) != stage["planned_tracks"] or len(actual) != stage["completed_tracks"] or len(failures) != stage["failures"]
            or actual.keys() & failures.keys() or actual.keys() | failures.keys() != roster.keys()):
        raise ValueError("Some registered tracks lack a unique result or named failure")

    raw_scores = defaultdict(list)
    outcomes_by_clip = defaultdict(lambda: defaultdict(list))
    perturbations = defaultdict(list)
    for uid, setup in roster.items():
        row = actual.get(uid)
        values = dict.fromkeys(trial.ARMS, False)
        if row:
            label = normalized(row["label"])
            values.update({name: normalized(reading["text"]) == label for name, reading in row["reader"].items()})
            values["oracle_any_single_low"] = any(normalized(frame["ocr"]["text"]) == label for frame in row["frames"])
            if (any(values[name] != row["scores"][name]["exact"] for name in trial.ARMS)
                    or len(row["frames"]) != 8 or any(f["author_frame_index"] - 1 != f["decoded_index_zero_based"] for f in row["frames"])):
                raise ValueError("Raw OCR replies or frame mappings differ from the published score")
            images = {}
            for name, reading in row["reader"].items():
                image_file = source / row["crop_path"] / f"{name}.png"
                with Image.open(image_file) as im:
                    if im.mode != "RGB" or im.size != (112, 112) or sha256(im.tobytes()).hexdigest() != reading["reader_rgb_sha256"]:
                        raise ValueError("A scored OCR crop differs from its fixed-grid pixel receipt")
                    images[name] = np.asarray(im, dtype=float)
            for name in ("aligned_mean", "wrong_phase", "repeated_anchor_splat"):
                diff = images["phase_fusion"] - images[name]
                perturbations[name].append(float(np.sqrt(np.mean(diff**2))))
        for name, value in values.items():
            raw_scores[name].append(value)
            outcomes_by_clip[setup["clip"]][name].append(value)
    if {name: sum(values) for name, values in raw_scores.items()} != {name: r["exact"] for name, r in report["whole"]["arms"].items()}:
        raise ValueError("Published arm totals differ from independent ledger recomputation")

    output.mkdir(parents=True)
    result = output / "report.json"
    save(result, {"cpu_trial_freeze": fingerprint, "denominator": len(roster), "tracks_scored": len(actual),
                  "fixed_crop_wh": [112, 112], "arm_exact_counts": {k: sum(v) for k, v in raw_scores.items()},
                  "fusion_minus": {name: compare(raw_scores["phase_fusion"], values) for name, values in raw_scores.items() if name != "phase_fusion"},
                  "clip_level_rescues_over_oracle": {clip: compare(values["phase_fusion"], values["oracle_any_single_low"])
                                                      for clip, values in outcomes_by_clip.items()},
                  "pixel_rms_fusion_minus_other_fixed_crops": {name: {"nonzero": sum(v > 0 for v in values), "median": median(values)}
                                                              for name, values in perturbations.items()},
                  "median_availability_ms": 1000 * median(r["optical_latency_seconds"] for r in actual.values()) if actual else None,
                  "failure_phases": dict(Counter(r["phase"] for r in failures.values())), "gpu_requests": 0})
    files = [result, source / "freeze.json", source / "report.json", Path(copy2(__file__, output))]
    save(output / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in files]})
    print(verify_freeze(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    audit(args.run.resolve(), args.out.resolve())
