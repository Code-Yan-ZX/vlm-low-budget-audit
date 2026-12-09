"""Recompute the natural OCR contrasts from independently checked Qwen3 requests."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.rres_natural_roi.qwen3_worker import MATCHED_LAYOUT, REPLAY_FIELDS
from scripts.rres_natural_roi.report import audit, emit
from scripts.rres_repair.common import read


def verify_request(row, view, witness):
    expected_k = view["wh"][0] ** 2 // 784
    donor, consumed, injected = (row[name] for name in ("donor_streams_sha256", "consumed_streams_sha256", "deepstack_injections_sha256"))
    if (row["status"] != "complete" or row["vision_calls"] != 1 or row["truncated"]
            or any(row[key] != value for key, value in witness.items())
            or row["crop_sha256"] != view["sha256"] or row["crop_rgb_sha256"] != view["rgb_sha256"]
            or row["actual_visual_k"] != expected_k or row["image_wh"] != [n * 8 // 7 for n in view["wh"]]
            or row["image_grid_thw"] != [view["grid"]] or row["image_slots"] != 1
            or len(donor) != 4 or donor != consumed or injected != consumed[1:]):
        raise ValueError(f"Unexpected stock Qwen3 image or four-stream consumption for {row['id']}/{row['arm']}")
    length = row["generated_tokens"]
    if (not 0 < length == len(row["token_ids"]) == len(row["step_logits_sha256"])
            or row["prefill_cache_length_before"] != 0 or row["prefill_cache_length"] != row["same_prompt_tokens"]
            or row["final_cache_length"] != row["same_prompt_tokens"] + length - 1
            or row["first_logits_sha256"] != row["step_logits_sha256"][0]):
        raise ValueError(f"Incomplete Qwen3 generation or cache audit for {row['id']}/{row['arm']}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    run, manifest = args.run_dir.resolve(), args.manifest.resolve(strict=True)
    prepared = read(manifest)
    runtime = read(run / "runtime.json")
    if runtime["dtype"] != "bfloat16" or runtime["attn_implementation"] != "sdpa" or not runtime["natural_greedy"]:
        raise ValueError("Expected stock Qwen3 BF16 SDPA and natural greedy decoding")
    ledger, proof = audit(run, manifest, prepared, verify_request, MATCHED_LAYOUT, REPLAY_FIELDS)
    proof["actual_four_stream_requests"] = sum(proof["counts"].values())
    emit(run, prepared, ledger, proof)


if __name__ == "__main__":
    main()
