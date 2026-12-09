"""Freeze the visually reviewed physical-camera subset of the DSText V2 intake."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_glyph_order.dstext_camera_inventory import OUT as BASE, census
from scripts.rres_repair.common import read, save, sha, verify_freeze


OUT = BASE.with_name("cpu_dstext_v2_camera_provenance_20261203")
REVIEW = {
    "Activity/Video_170_7_0.mp4": (True, "Handheld grocery shelf footage."),
    "Activity/Video_173_7_3.mp4": (False, "Game stream occupies the main image. Webcam inset occupies one corner."),
    "Activity/Video_177_7_7.mp4": (True, "Handheld store footage with shelving and flower displays."),
    "Activity/Video_187_8_7.mp4": (True, "Live-action outdoor footage with a costumed performer and visible edits."),
    "Activity/Video_188_8_8.mp4": (False, "Rendered shooter game with HUD, mini-map and weapon scope."),
    "Activity/Video_179_7_9.mp4": (True, "Handheld grocery footage with packaged snacks."),
    "Activity/Video_181_8_1.mp4": (True, "Street-level camera footage with pedestrians, shops and buses."),
    "Driving/Video_227_2_7.mp4": (True, "Physical vehicle camera footage on city streets, with electronic billboards."),
    "Driving/Video_234_3_4.mp4": (True, "Physical vehicle camera footage on city streets."),
    "Driving/Video_240_4_0.mp4": (True, "Physical vehicle camera footage at a city intersection."),
    "Driving/Video_226_2_6.mp4": (True, "Physical dashboard footage following vehicles along a city street."),
    "Driving/Video_229_2_9.mp4": (True, "Physical dashboard footage at a toll approach."),
    "Driving/Video_241_4_1.mp4": (True, "Physical vehicle camera footage on city streets."),
}


def nominal_cohort(clip):
    path = Path(clip)
    number, tens, units = map(int, path.stem.removeprefix("Video_").split("_"))
    if (tens, units) != divmod(number % 100, 10):
        raise ValueError(f"Author filename suffix does not match the numeric ID: {clip}")
    return f"{path.parent.name}/{tens}"


def freeze(base, scan, out):
    base_id = verify_freeze(base)
    first = read(base / "inventory.json")
    raw = read(scan / "provenance_scan.json")
    ids = {row["clip"] for row in first["clips"]}
    if ids != set(REVIEW) or not ids.issubset(raw["frames_reviewed"]):
        raise ValueError("Visual provenance and annotation roster do not match")
    out.mkdir(parents=True, exist_ok=False)
    paths = [Path(copy2(scan / name, out)) for name in ("Activity.jpg", "Driving.jpg", "provenance_scan.json")]

    included, excluded, decisions = [], [], []
    grouped = defaultdict(list)
    for row in first["clips"]:
        key = row["clip"]
        keep, notes = REVIEW[key]
        cover = raw["frames_reviewed"][key]
        if len(cover) < 3 or cover[0] < 1 or cover[-1] > row["annotated_frames"]:
            raise ValueError(f"Incomplete reviewed frames: {key}")
        group = nominal_cohort(key)
        tag = "physical_camera_sampled" if keep else "gameplay_excluded"
        decisions.append({"clip": key, "source_classification": tag, "note": notes, "nominal_cohort": group,
                          "reviewed_frame_ids": cover, "strict_geometric_tracks": len(row["tracks"])})
        if keep:
            included.append({**row, "camera_provenance": tag, "nominal_cohort": group})
            grouped[group].append(included[-1])
        else:
            excluded.append(key)

    review_path = out / "review.json"
    save(review_path, {"base_freeze_sha256": base_id, "reviewed_clips": decisions,
                       "method": ("Visual review of downsized full RGB frames, sampled at frame 3, floor of annotated "
                                  "midpoint, two frames from end, and earliest eligible window midpoint when available. "
                                  "Frame positions are 1-based OpenCV FFmpeg output indices for this provenance review."),
                       "edge_frame_check": ("Compared first and last five annotated frames from the 13 new clips and "
                                            "three already-admitted Driving clips. Nonblank condition was RGB sample "
                                            "standard deviation >12 at 320x180. Exact matches hashed full decoded RGB; "
                                            "mean luma comparison used unregistered 320x180 INTER_AREA thumbnails."),
                       "provenance_limits": ("Named upstream recording IDs were unavailable. Exact edge matches and "
                                             "visually repeated shots cannot exclude related recordings or a shared uploader. "
                                             "The filename suffix encodes the last two digits of the clip number. Cohorts "
                                             "of author category and tens digit give a sensitivity grouping only. Scene "
                                             "cuts and digital displays in physical footage require track-level optics checks."),
                       "ocr_used": False, "gpu_requests": 0})

    report = out / "inventory.json"
    save(report, {**first, "camera_provenance": ("Full-frame visual provenance checked. The physical-camera roster "
                                                "uses official scene tracks and excludes verified game footage."),
                  "scope": "Exact source custody, annotation geometry and sampled visual provenance. No OCR or model outcomes.",
                  "base_inventory_freeze_sha256": base_id, "visual_review": str(review_path),
                  "video_parents": len(included), "clips": included, "excluded_gameplay": excluded,
                  "census_all_new": census(included), "census_by_source": {
                      group: census([row for row in included if row["source_stratum"] == group])
                      for group in sorted({row["source_stratum"] for row in included})},
                  "census_by_nominal_cohort": {
                      cohort: {"clips": len(rows), **census(rows)} for cohort, rows in sorted(grouped.items())}})
    paths.extend((report, review_path, Path(copy2(__file__, out)), base / "freeze.json", base / "inventory.json"))
    paths.extend(Path(row[key]) for row in included for key in ("media_path", "labels_path"))
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})
    print(verify_freeze(out), read(report)["census_by_nominal_cohort"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    freeze(options.base.resolve(), options.scan.resolve(), options.out.resolve())
