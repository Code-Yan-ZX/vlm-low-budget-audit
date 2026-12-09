"""Screen the frozen grayscale reserve and complete the independent TextVQA roster."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_roi_readout import operational_confirm_prepare as primary
from scripts.rres_roi_readout.operational_confirm_candidates import exclusion_registry
from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze


BAND = "h12_24"
RESERVES = 3
SUPPLEMENT = "review_grayscale"
HAWK_PYTHON = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python")


def replay_with_request_python(preview, review, examined):
    temporary = Path(preview) / ".cpu-replay"
    temporary.mkdir()
    verdict_stubs = {row["blind_id"]: {"decision": "unreviewed_cpu_probe"} for row in examined}
    rendered = primary.render_inputs(temporary, review, examined, verdict_stubs)
    for row in rendered:
        row["raw_path"] = str(temporary / row["raw"]["path"])
    plan = temporary / "cpu_plan.json"
    save(plan, {"items": rendered})
    probe = """
import sys
from pathlib import Path
from scripts.rres_repair.common import read
from scripts.rres_roi_readout.operational_worker import cpu_preflight
directory = Path(sys.argv[1]); manifest = directory / 'cpu_plan.json'
rows = {row['id']: row for row in read(manifest)['items']}
cpu_preflight(rows, [], [], manifest, manifest, directory)
"""
    subprocess.run([str(HAWK_PYTHON), "-B", "-c", probe, str(temporary)], check=True,
                   env={**os.environ, "PYTHONPATH": str(UPSTREAM / ".runtime/python")})
    verified = read(temporary / "worker_preflight.json")
    report = {"python": str(HAWK_PYTHON), "parents": len(examined), "rgb_replays": verified["rgb_replays"],
              "images_match": verified["passed"], "gpu_requests": verified["gpu_requests"],
              "probe_plan_sha256": sha(plan)}
    if not report["images_match"] or report["rgb_replays"] != 4 * len(examined) or report["gpu_requests"] != 0:
        raise ValueError("Supplementary grayscale images failed the stock four-arm runtime replay")
    shutil.rmtree(temporary)
    return report


def prepare(run):
    destination = run / SUPPLEMENT
    if destination.exists():
        raise FileExistsError(f"Preserving frozen supplemental stimuli: {destination}")
    review = run / "review"
    source_freeze = verify_freeze(review)
    physical = read(review / "physical_audit.json")
    candidates = Path(physical["candidate_manifest"])
    if sha(candidates) != physical["candidate_manifest_sha256"]:
        raise ValueError("The candidate manifest changed after the original exposure check")
    original_review = read(review / "private_index.json")["items"]
    frame_rejects = {row["id"] for row in physical["raster_rejected"][BAND] if row["reason"] == "frame"}
    reserve = [row for row in read(candidates)["items"] if row["height_band"] == BAND and row["id"] in frame_rejects]
    shards = sorted(pilot.TEXT.glob("train-*.parquet"))
    registry, _ = exclusion_registry(pilot.text_candidates(shards))
    for row in original_review:
        registry.add(row["source_image_id"], row["identity"], row["blind_id"])
    unchanged = registry.snapshot_counts()
    records = primary.candidate_payloads(reserve)
    with TemporaryDirectory(dir=run, prefix=".grayscale-stage-") as scratch:
        output = Path(scratch) / SUPPLEMENT
        (output / "raw").mkdir(parents=True)
        examined, rejected = [], []
        for row in reserve:
            source = records[(row["source_parquet"], row["source_row"])]
            if not primary.matching_source(row, source):
                raise ValueError(f"Official question fields changed for {row['id']}")
            raw = source["image"]["bytes"]
            try:
                info = pilot.visual_identity(raw)
            except (OSError, ValueError, Image.DecompressionBombError):
                rejected.append({"id": row["id"], "reason": "unreadable"})
                continue
            reason = registry.reason(row["source_image_id"], info)
            if reason or (info["image_mode"] != "L" or info["image_format"] != "JPEG"
                          or info["image_size"] != [row["image_width"], row["image_height"]]):
                rejected.append({"id": row["id"], "reason": reason or "not_exact_grayscale_source"})
                continue
            opaque = "RV-" + primary.rank("grayscale-reserve", row["parent"])[:10].upper()
            path = Path("raw") / f"{opaque}{info['suffix']}"
            (output / path).write_bytes(raw)
            examined.append({**row, "blind_id": opaque, "raw_rel": str(path), "identity": info})
            registry.add(row["source_image_id"], info, opaque)
            if len(examined) == RESERVES:
                break
        if not examined:
            raise ValueError("The grayscale reserve supplied no independently eligible physical inputs")
        primary.contact_sheets(output, examined)
        replay = replay_with_request_python(output, output, examined)
        save(output / "private_index.json", {"items": examined})
        save(output / "physical_audit.json", {"primary_review_freeze_sha256": source_freeze,
             "candidate_manifest_sha256": sha(candidates), "grayscale_frame_reserve": len(reserve),
             "selection": "Original candidate rank, taken only after all RGB semantic acceptances",
             "before": unchanged, "after": registry.snapshot_counts(), "rejected": rejected,
             "stock_runtime_replay": replay, "historical_model_outcomes_accessed": False})
        files = [primary.entry(p, destination / p.relative_to(output)) for p in sorted(output.rglob("*")) if p.is_file()]
        files += [primary.entry(Path(__file__).resolve()), primary.entry(review / "freeze.json")]
        save(output / "freeze.json", {"files": files})
        output.rename(destination)
    verify_freeze(destination)
    return destination / "stimuli.json"


def supplemental_rows(run, primary_receipt, supplemental_receipt):
    review, reserve = run / "review", run / SUPPLEMENT
    primary_rows = read(review / "private_index.json")["items"]
    diverse_rows = read(reserve / "private_index.json")["items"]
    primary_decisions = primary.load_decisions(primary_receipt, review)
    reserve_decisions = primary.load_decisions(supplemental_receipt, reserve)
    if set(primary_decisions) & reserve_decisions.keys():
        raise ValueError("The supplemental review reused an existing blind ID")
    count = sum(row["height_band"] == BAND and primary_decisions.get(row["blind_id"], {}).get("decision") == "accept"
                for row in primary_rows)
    need = primary.TARGETS[BAND] - count
    if need != 1 or any(row["height_band"] != BAND for row in diverse_rows):
        raise ValueError("The supplemental protocol is restricted to filling the one 12–24 pixel shortage")
    chosen = []
    for row in diverse_rows:
        verdict = reserve_decisions.get(row["blind_id"])
        if verdict is None:
            raise ValueError(f"Earlier grayscale reserve is unreviewed: {row['blind_id']}")
        if verdict["decision"] == "accept":
            chosen.append(row)
            break
    if len(chosen) != need:
        raise ValueError("No grayscale reserve passed the independent visual review")
    all_decisions = primary_decisions | reserve_decisions
    chosen_ids = {row["blind_id"] for row in chosen}
    rows = primary.select(primary_rows + chosen, all_decisions)
    if len(rows) != sum(primary.TARGETS.values()) or len({row["parent"] for row in rows}) != len(rows):
        raise ValueError("The independently selected panel has the wrong count or duplicate parents")
    return [row for row in rows if row["blind_id"] not in chosen_ids], chosen, all_decisions


def finalize(run, primary_receipt, supplemental_receipt):
    if (run / "manifest.json").exists() or (run / "images").exists():
        raise FileExistsError(f"Preserving the existing confirmation manifest: {run}")
    review, reserve = run / "review", run / SUPPLEMENT
    review_sha, reserve_sha = verify_freeze(review), verify_freeze(reserve)
    physical = read(review / "physical_audit.json")
    rows, chosen, verdicts = supplemental_rows(run, primary_receipt, supplemental_receipt)
    with TemporaryDirectory(dir=run, prefix=".inputs-stage-") as scratch:
        output = Path(scratch) / "prepared"
        output.mkdir()
        rgb = primary.render_inputs(output, review, rows, verdicts)
        grayscale = primary.render_inputs(output, reserve, chosen, verdicts)
        items = [{**row, "source_original_mode": "RGB"} for row in rgb]
        items.extend({**row, "source_original_mode": "L"} for row in grayscale)
        items.sort(key=lambda row: (row["height_band"], row["selection_rank"]))
        counts = dict(Counter(row["height_band"] for row in items))
        raw_receipts = [read(primary_receipt), read(supplemental_receipt)]
        save(output / "review_receipt.json", {"source_receipts": raw_receipts, "items": list(verdicts.values()),
             "primary_receipt_sha256": sha(primary_receipt), "supplemental_receipt_sha256": sha(supplemental_receipt),
             "review_method": "Pooled outcome-blind source box visual audit over primary RGB and grayscale reserve stimuli"})
        receipt_sha = sha(output / "review_receipt.json")
        prep = {"candidate_manifest": physical["candidate_manifest"], "candidate_manifest_sha256": physical["candidate_manifest_sha256"],
                "candidate_freeze_sha256": physical["candidate_freeze_sha256"], "review_freeze_sha256": review_sha,
                "supplemental_review_freeze_sha256": reserve_sha, "renderer_sha256": primary.RENDERER_SHA,
                "selected_by_band": counts, "registered_targets_by_band": primary.TARGETS, "known_model_outcomes_accessed": False,
                "topic_upsampled": sum(row["topic_upsampled"] for row in items),
                "physical_checks": [str(directory / "physical_audit.json") for directory in (review, reserve)],
                "review_stimuli_sha256": physical["stimuli_sha256"], "review_receipt_sha256": receipt_sha,
                "review_decisions": dict(Counter(row["decision"] for row in verdicts.values())),
                "supplemental_grayscale_parents": [row["parent"] for row in chosen]}
        save(output / "preparation_audit.json", prep)
        save(output / "manifest.json", {"schema": 1, "study_kind": "operational_oracle_independent",
             "source_kind": "independent_TextVQA_TRAIN", "cohort": "independent_TextVQA_TRAIN",
             "outcome_exposure": "previously_unanswered_in_project", "review_receipt_sha256": receipt_sha,
             "source_manifest_sha256": prep["candidate_manifest_sha256"], "source_freeze_sha256": prep["candidate_freeze_sha256"],
             "items": items, "preparation_audit": "preparation_audit.json"})
        pinned = [primary.entry(path, run / path.relative_to(output)) for path in sorted(output.rglob("*")) if path.is_file()]
        seen = {row["path"]: row for row in pinned}
        for directory in (review, reserve):
            for row in read(directory / "freeze.json")["files"] + [primary.entry(directory / "freeze.json")]:
                seen[row["path"]] = row
        for path in (primary.RENDERER, Path(pilot.__file__).resolve(), primary_receipt, supplemental_receipt):
            seen[str(path)] = primary.entry(path)
        save(output / "freeze.json", {"files": list(seen.values()), "source_review_verified": True})
        for name in ("images", "review_receipt.json", "preparation_audit.json", "manifest.json", "freeze.json"):
            (output / name).rename(run / name)
    verify_freeze(run)
    save(run / "stage.json", {"stage": "independent_cpu_frozen", "parents": len(items), "height_bands": counts,
                             "manifest_sha256": sha(run / "manifest.json"), "gpu_requests": 0})
    return run / "manifest.json"


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    screen, finish = modes.add_parser("prepare"), modes.add_parser("finalize")
    finish.add_argument("--primary-receipt", type=Path, required=True)
    finish.add_argument("--supplemental-receipt", type=Path, required=True)
    for mode in (screen, finish):
        mode.add_argument("--run-dir", type=Path, default=primary.RUN)
    args = parser.parse_args()
    run = args.run_dir.resolve(strict=True)
    if args.mode == "prepare":
        result = prepare(run)
    else:
        result = finalize(run, args.primary_receipt.resolve(strict=True), args.supplemental_receipt.resolve(strict=True))
    print(result, flush=True)


if __name__ == "__main__":
    main()
