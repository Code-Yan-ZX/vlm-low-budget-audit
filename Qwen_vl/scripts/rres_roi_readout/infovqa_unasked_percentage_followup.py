"""Extend the frozen InfoVQA percentage census without consulting model or optical outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import dumps
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_keep_where.data import NearIndex
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_distractor_intake as original,
)
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_distractor_optics as optical,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = original.ROOT
FIRST = original.OUT
FIRST_PIN = "e234a9bb518a7e57027e024c7376d38ff8da0f785a57938d216a36d6d5d86954"
INTAKE = ROOT / "cpu_infovqa_unasked_percentage_followup24_intake86_20261203"
OPTICS = ROOT / "cpu_infovqa_unasked_percentage_followup24_optics86_20261203"
SLICES = ("08–15", "16–23")
HASHES = ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")
INPUT_FILENAMES = frozenset(
    (
        "manifest.json",
        "stage.json",
        "train_manifest.json",
        "window.json",
        "roster.json",
        "panel.json",
    )
)
EXCLUDED_PARTS = frozenset(
    (
        "analysis",
        "evaluation",
        "snapshot",
        "source_snapshot",
        "hf_cache",
        "research_archive",
    )
)


def recent_input_exposures(candidates):
    cutoff = (FIRST / "protocol.json").stat().st_mtime_ns
    sources = (
        ROOT.parent,
        original.supply.dataset.OLD,
        original.supply.dataset.INNOVATION,
    )
    tokens = {
        name: tuple(
            value.encode()
            for value in (
                name,
                row["parent"],
                *(row["identity"][key] for key in HASHES),
            )
            if value
        )
        for name, row in candidates.items()
    }
    pins, matches = [], defaultdict(list)
    for root in sources:
        for path in sorted(root.rglob("*.json")):
            relative = path.relative_to(root)
            if (
                path.name not in INPUT_FILENAMES
                or len(relative.parts) > 6
                or EXCLUDED_PARTS.intersection(relative.parts)
                or path.is_relative_to(FIRST)
                or path.stat().st_mtime_ns < cutoff
            ):
                continue
            payload = path.read_bytes()
            pins.append(pin(path))
            for name, needles in tokens.items():
                if any(needle in payload for needle in needles):
                    matches[name].append(str(path))
    return pins, dict(matches)


def original_population():
    if verify_freeze(FIRST) != FIRST_PIN or sha(Path(original.__file__)) != sha(
        FIRST / Path(original.__file__).name
    ):
        raise ValueError(
            "Expected the original metadata freeze and identical intake code"
        )
    first = read(FIRST / "roster.json")["items"]
    prior = read(FIRST / "report.json")
    inventory, shards, dependencies, history, reserved = original.source_inputs()
    indexed = {row["source_image_id"]: row for row in inventory["rows"]}
    seed_exclusions = set(prior["fully_excluded_known_or_protected_parent_names"])
    candidates, _, scanned = original.scan(shards, indexed, {}, seed_exclusions)
    if (
        scanned.total() != prior["author_rows"]
        or len(candidates) != prior["metadata_candidate_parents"]
        or Counter(row["slice"] for row in candidates.values())
        != prior["candidate_parents_by_shard_half"]
        or dumps(original.shortlist(candidates), sort_keys=True)
        != dumps(first, sort_keys=True)
    ):
        raise ValueError("Recomputed population or ranked first slate changed")
    return first, candidates, dependencies, set(history) | reserved


def next_roster(first, candidates, historical):
    prior_names = {row["source_image_id"] for row in first}
    prior_hashes = {row["identity"][key] for row in first for key in HASHES}
    prior_urls = {row["source_url"] for row in first if row["source_url"]}
    near = NearIndex()
    for row in first:
        identity = row["identity"]
        near.add(identity["dhash64"], identity["image_size"], row["parent"])
    remaining = {}
    exclusions = {}
    recent = {name: row for name, row in candidates.items() if name not in prior_names}
    audited, exposed = recent_input_exposures(recent)
    for name, row in candidates.items():
        identity = row["identity"]
        reasons = []
        if name in prior_names:
            reasons.append("first_frozen_12")
        if name in historical:
            reasons.append("known_historical_or_protected")
        if name in exposed:
            reasons.append("recent_registered_input")
        if (
            {identity[key] for key in HASHES} & prior_hashes
            or row["source_url"] in prior_urls
            or near.match(identity["dhash64"], identity["image_size"])
        ):
            reasons.append("first_slate_source_or_near_duplicate")
        if reasons:
            exclusions[name] = reasons
        else:
            remaining[name] = row
    with patch.object(original, "LIMIT_EACH", 12):
        picked = original.shortlist(remaining)
    by_slice = Counter(row["slice"] for row in picked)
    if by_slice != {slice_name: 12 for slice_name in SLICES}:
        raise ValueError(
            f"Known exposures leave an incomplete 12-per-half roster: {dict(by_slice)}"
        )
    return picked, remaining, exclusions, audited, exposed


def freeze_intake():
    if INTAKE.exists():
        raise FileExistsError(INTAKE)
    first, candidates, dependencies, historical = original_population()
    picked, eligible, exclusions, checked, exposed = next_roster(
        first, candidates, historical
    )
    INTAKE.mkdir(exist_ok=False)
    protocol, roster, report = (
        INTAKE / name for name in ("protocol.json", "roster.json", "report.json")
    )
    save(
        protocol,
        {
            **read(FIRST / "protocol.json"),
            "source_first_intake_freeze_sha256": FIRST_PIN,
            "scope": "Reproduce the 97-parent pre-outcome metadata population, exclude all first-slate source/near identities "
            "and known or newly registered exposure, then select the next 12 independent parents per shard half. "
            "Same salt, field selection ranks, geometry and optical thresholds.",
            "roster_cap_each": 12,
            "previous_slate_colour_or_gate_reads": 0,
            "first_panel_model_outcome_reads": 0,
        },
    )
    save(
        roster,
        {
            "items": picked,
            "status": "prospective_before_optics",
            "model_requests": 0,
            "raster_column_reads": 0,
        },
    )
    save(
        report,
        {
            "first_slate_reproduced": 12,
            "preoutcome_metadata_parents_reproduced": len(candidates),
            "available_independent_by_shard_half": dict(
                Counter(row["slice"] for row in eligible.values())
            ),
            "selected_parents_by_shard_half": dict(
                Counter(row["slice"] for row in picked)
            ),
            "excluded_parent_reasons": exclusions,
            "post_first_registration_matching_inputs": exposed,
            "post_first_registration_inputs_checked": checked,
            "model_requests": 0,
            "raster_column_reads": 0,
        },
    )
    code = Path(copy2(__file__, INTAKE / Path(__file__).name))
    stable = {
        FIRST / "freeze.json",
        Path(original.__file__),
        code,
        protocol,
        roster,
        report,
        *dependencies,
    }
    pins = {str(path): pin(path) for path in stable}
    pins.update({row["path"]: row for row in checked})
    save(INTAKE / "freeze.json", {"files": [pins[name] for name in sorted(pins)]})
    print(
        "Frozen follow-up roster",
        sha(INTAKE / "freeze.json"),
        len(picked),
        len(exclusions),
        flush=True,
    )


def prepare_optics():
    run_pin = verify_freeze(INTAKE)
    items = read(INTAKE / "roster.json")["items"]
    if (
        Counter(row["slice"] for row in items) != {name: 12 for name in SLICES}
        or len({row["parent"] for row in items}) != 24
        or OPTICS.exists()
    ):
        raise ValueError(
            "Follow-up optics requires a new output and 24 independently frozen parents"
        )
    OPTICS.mkdir(exist_ok=False)
    review = OPTICS / "review"
    review.mkdir()
    status(
        OPTICS, "loading_cpu", parents=len(items), completed_parents=0, gpu_requests=0
    )
    grouped = defaultdict(list)
    for row in items:
        grouped[row["source_parquet"]].append(row["source_row"])
    sources = {
        path: original.supply.intake.parquet_rows(Path(path), indices)
        for path, indices in grouped.items()
    }
    model, dependencies = optical.OCR.model_files()
    recognizer = optical.OCR.recognizer(model)
    renderer = original.layout.frozen_renderer()
    cases, prompts = [], []
    with patch.object(optical, "OUT", OPTICS):
        for row in items:
            case, prompt = optical.measure(
                row,
                sources[row["source_parquet"]][row["source_row"]],
                renderer,
                recognizer,
            )
            cases.append(case)
            prompts.append(prompt)
            status(
                OPTICS,
                "running_cpu",
                parents=len(items),
                completed_parents=len(cases),
                gpu_requests=0,
            )
    public = review / "stimuli.json"
    save(
        public,
        {
            "method": "Read only the original author question and the marked source previews. Confirm a unique directly printed "
            "answer at orange and a distinct same-measure peer category at blue. Reject arithmetic, nested groups, "
            "duplicates, axis ticks, unrelated predicates, or uncertain roles. Do not open private optical receipts.",
            "items": prompts,
        },
    )
    report = OPTICS / "report.json"
    save(
        report,
        {
            "preregistration_freeze_sha256": run_pin,
            "scope": "Same independent PP-OCRv4 and source raster screen as the prior slate. No semantic or model outcomes used.",
            "registered_parents": len(items),
            "optics_gate_pass_count": sum(case["both_gates_passed"] for case in cases),
            "raster_network_fetches": 0,
            "gpu_requests": 0,
            "training": False,
            "cases": cases,
        },
    )
    code = Path(copy2(__file__, OPTICS / Path(__file__).name))
    files = (
        report,
        public,
        code,
        INTAKE / "freeze.json",
        Path(optical.__file__),
        *dependencies,
        *((OPTICS / "cases").rglob("*.*")),
        *(review.glob("*.jpg")),
    )
    save(OPTICS / "freeze.json", {"files": [pin(path) for path in sorted(set(files))]})
    checksum = sha(OPTICS / "freeze.json")
    status(
        OPTICS,
        "complete",
        parents=len(items),
        completed_parents=len(cases),
        gpu_requests=0,
        freeze_sha256=checksum,
    )
    print("Frozen follow-up CPU optics", checksum, len(cases), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "optics"))
    args = cli.parse_args()
    (freeze_intake if args.action == "freeze" else prepare_optics)()


if __name__ == "__main__":
    main()
