"""Run the frozen nine-parent InfoVQA follow-up with the original author-Q scorer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from itertools import product
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_author_dose_qwen3_run as original,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = original.RUN.parent
RUN = ROOT / "infovqa_unasked_percentage_followup24_author_dose_qwen3_20261203"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = original.STUDY + "_followup_nine"
WORKER, BASE, REFS = original.WORKER, original.BASE, original.refs
ARMS, LOW, REAL, SHAM = original.ARMS, original.LOW, original.REAL, original.SHAM
CAP, SECONDS, LEVELS, ORDERS = (
    original.CAP,
    original.SECONDS,
    original.LEVELS,
    original.ORDERS,
)
COUNTS = {"qa": 162, "gate": 4}
LOCAL_NAMES = {
    "admission": "cpu_infovqa_unasked_percentage_followup24_admission86_20261203",
    "optics": "cpu_infovqa_unasked_percentage_followup24_optics86_20261203",
    "blind": "cpu_infovqa_unasked_percentage_followup24_blind86_20261203",
}
PINS = {
    "admission": "731766cf7de315cbb274fa34acbdb067b91ebe52e8ec9d5226bb0169fdd10841",
    "optics": "740f9afa7e856242ad283844a2a225a205f47450137ce892837f94acdc148014",
    "blind": "1cb88d12b38a484225fc8953a3b6c01636d5b8b67619688d34e2ffbb2084a09a",
    "template": "a3ca75b15cee992b6b0ccce26d86f312342e2a7529d3ca6c0750598e33502031",
}
ELLIPTICAL = frozenset(("32b735cafd0f",))
READABILITY = {
    (True, True): "both_locally_exact_at_low",
    (True, False): "target_only_locally_exact_at_low",
    (False, True): "rival_only_locally_exact_at_low",
    (False, False): "neither_locally_exact_at_low",
}


def command(run, action):
    return [
        str(WORKER.qwen3.PYTHON),
        "-B",
        "-u",
        "-m",
        MODULE,
        "--run-dir",
        str(run),
        f"--{action}",
    ]


def optics_stratum(case):
    roles = ("target", "competitor")
    flags = {}
    for role in roles:
        field = case["fields"][role]
        proof = field["optics"]
        witness = proof["ocr"][LOW]
        exact = REFS.optics.exact(field["printed"], witness)
        if exact != proof["low_exact"]:
            raise ValueError(
                f"Registered low OCR exactness changed for {case['uid']}/{role}"
            )
        flags[role] = {
            "low_local_exact": exact,
            "low_local_exact_confident": REFS.optics.trusted(field["printed"], witness),
            "low_context_exact": proof["whole_exact"],
            "low_local_ocr": witness,
        }
    return {
        "uid": case["uid"],
        "parent": case["parent"],
        "original_question_id": case["original_question_id"],
        "elliptical_original_question": case["uid"] in ELLIPTICAL,
        "low_local_ocr_stratum": READABILITY[
            tuple(flags[role]["low_local_exact"] for role in roles)
        ],
        "by_role": flags,
    }


def source_inputs(root):
    directories = {key: root / name for key, name in LOCAL_NAMES.items()}
    if any(verify_freeze(path) != PINS[key] for key, path in directories.items()):
        raise ValueError("A follow-up intake, optical or blind freeze changed")
    optical = read(directories["optics"] / "report.json")
    admissions = read(directories["admission"] / "report.json")
    selected = {
        row["uid"]
        for row in admissions["row_audits"]
        if row["qualified_for_input_design"]
    }
    cases = [row for row in optical["cases"] if row["uid"] in selected]
    if (
        len(cases) != 9
        or len(selected) != 9
        or not ELLIPTICAL <= selected
        or not all(row["both_gates_passed"] for row in cases)
        or admissions["blind_freeze_sha256"] != PINS["blind"]
        or admissions["optics_freeze_sha256"] != PINS["optics"]
        or len({row["parent"] for row in cases}) != 9
    ):
        raise ValueError(
            "The fixed follow-up should have nine independently admitted parents"
        )
    dependencies = {directory / "freeze.json" for directory in directories.values()}
    dependencies.update(
        (
            directories["admission"] / "report.json",
            directories["optics"] / "report.json",
            directories["blind"] / "review.json",
        )
    )
    return cases, dependencies


def dose_rasters(run, cases):
    directory = run / "target_dose"
    directory.mkdir()
    model, dependencies = REFS.optics.model_files()
    recognizer = REFS.optics.recognizer(model)
    rows = []
    for case in cases:
        target = case["fields"]["target"]
        low, high = (target["variants"][arm] for arm in (LOW, REAL))
        grid = [1, low["wh"][1] // 16, low["wh"][0] // 16]
        if low["wh"] != high["wh"] or grid[1] * grid[2] // 4 != 8:
            raise ValueError(
                "Target dose must replay the original eight-token receiver"
            )
        images, readings = REFS.render_target(
            directory,
            {**low, "grid": grid},
            {**high, "grid": grid},
            target["optics"],
            target["printed"],
            recognizer,
        )
        rows.append(
            {
                "uid": case["uid"],
                "target_0_optional_context": low,
                "target_25": images[2],
                "target_100": images[8],
                "rival_variants": case["fields"]["competitor"]["variants"],
                "optics": readings,
            }
        )
    target = directory / "report.json"
    save(
        target,
        {"source_freeze_sha256": PINS["optics"], "items": rows, "gpu_requests": 0},
    )
    return list(zip(cases, rows, strict=True)), {
        target,
        *dependencies,
        *directory.glob("*.png"),
    }


def cross_dose_proof(items, receipts):
    receipt_map = {row["id"]: row["arms"] for row in receipts}
    groups = defaultdict(list)
    for item in items:
        for arm in ARMS:
            groups[item["parent"], item["image_order"], arm].append(item)
    audits = []
    for (parent, order, arm), unordered in groups.items():
        matched = sorted(unordered, key=lambda row: row["dose_eighths"])
        if tuple(row["dose_eighths"] for row in matched) != LEVELS:
            raise ValueError(
                "Target dose group does not contain all three registered levels"
            )
        target_slot = 1 if order == "as_registered" else 2
        views = [row["arms"][arm]["views"] for row in matched]
        protected = [
            (sequence[0]["rgb_sha256"], sequence[3 - target_slot]["rgb_sha256"])
            for sequence in views
        ]
        targets = [sequence[target_slot]["rgb_sha256"] for sequence in views]
        packets = [receipt_map[row["id"]][arm] for row in matched]
        keys = (
            "image_grid_thw",
            "actual_visual_k",
            "input_ids_sha256",
            "cpu_mrope_position_ids_sha256",
            "visual_token_positions_sha256",
            "context_bf16_sha256",
        )
        if (
            len(set(protected)) != 1
            or len(set(targets)) != 3
            or any(
                packet[key] != packets[0][key] for packet in packets[1:] for key in keys
            )
        ):
            raise ValueError(
                "A target dose changed the context, rival, prompt or native mRoPE"
            )
        audits.append(
            {
                "parent": parent,
                "image_order": order,
                "rival_arm": arm,
                "context_rgb_sha256": protected[0][0],
                "rival_rgb_sha256": protected[0][1],
                "target_rgb_sha256_by_level": dict(zip(LEVELS, targets, strict=True)),
                "shared_native_processor_layout": {
                    key: packets[0][key] for key in keys
                },
            }
        )
    if len(audits) != 9 * 2 * 3:
        raise ValueError("Missing parent/order/arm cross-dose proof")
    return audits


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp, strat = (
        run / name
        for name in ("manifest.json", "processor.json", "stage.json", "strata.json")
    )
    manifest, proof, stage, strata = map(read, (mp, pp, sp, strat))
    items = manifest["items"]
    parents = {row["parent"] for row in items}
    parent_rows = {row["parent"]: row for row in strata["followup_nine"]}
    roster = Counter(
        (row["parent"], row["image_order"], row["dose_eighths"]) for row in items
    )
    if (
        manifest["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or manifest["training"]
        or stage["training"]
        or stage["expected_counts"] != COUNTS
        or stage["gate_fixtures"] != REFS.gates(items)
        or stage["max_new_tokens"] != CAP
        or stage["post_load_seconds"] != SECONDS
        or stage["image_slots"] != 3
        or tuple(stage["local_visual_k"]) != BASE.LOCAL
        or tuple(stage["arms"]) != ARMS
        or roster != Counter(product(parents, ORDERS, LEVELS))
        or len(parents) != 9
        or parents != set(parent_rows)
        or proof["cpu_packs"] != COUNTS["qa"]
        or proof["model_weights_loaded"]
        or proof["gpu_requests"]
        or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
        or any(
            row["prompt"]
            != row["question"] + BASE.source_panel.native.factorial.PROMPT_SUFFIX
            for row in items
        )
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
        or sha(strat) != stage["strata_sha256"]
        or stage["preparation_freeze_sha256"] != PINS["admission"]
        or stage["stock_template_freeze_sha256"] != PINS["template"]
    ):
        raise ValueError("Nine-parent author-question protocol changed")
    return digest, stage, items, proof, ()


def freeze(run):
    if run.exists():
        raise FileExistsError(run)
    template = run.parent / original.RUN.name
    template_pin, _, _, expected, _ = original.panel(template)
    first_blind = (
        run.parent
        / "cpu_infovqa_unasked_percentage_distractor_blind86_20261203/review.json"
    )
    first, _ = original.admission(template, first_blind)
    original_rel = (
        Path("Qwen_vl/scripts/rres_roi_readout") / Path(original.__file__).name
    )
    if template_pin != PINS["template"] or sha(Path(original.__file__)) != sha(
        template / "snapshot" / original_rel
    ):
        raise ValueError(
            "The original stock build and scorer do not match their frozen snapshot"
        )
    cases, dependencies = source_inputs(run.parent)
    run.mkdir(exist_ok=False)
    selected, assets = dose_rasters(run, cases)
    items, receipts, versions, indexes = original.build(selected, expected)
    audits = cross_dose_proof(items, receipts)
    strata = {
        "registered_before_inference": True,
        "low_local_primary": "Exact printed word from the previous independent low PP-OCRv4 observation, without a confidence cut.",
        "additional_readability_receipts": "Keep confidence-qualified low and exact low whole-context flags for both roles.",
        "no_elliptical": "Drop the single abbreviated author question whose caption supplied the measurement context.",
        "first_four_reference": [optics_stratum(case) for case, _ in first],
        "followup_nine": [optics_stratum(case) for case in cases],
    }
    mp, pp, sp, protocol = (
        run / name
        for name in ("manifest.json", "processor.json", "stage.json", "strata.json")
    )
    save(protocol, strata)
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "items": items,
            "preparation_freeze_sha256": PINS["admission"],
            "scope": "Only the independently frozen nine. Same untouched author question, suffix, native 70+8+8 budget, "
            "target at 0/25/100%, both image orders, and matched rival true/low/shuffle.",
            "score": "Reuse the initial strict entire-answer exact printed percent scorer and bare percentage sensitivity.",
            "model_outcomes_read_for_admission": 0,
        },
    )
    save(
        pp,
        {
            "rows": receipts,
            "cpu_packs": COUNTS["qa"],
            "runtime": versions,
            "gpu_requests": 0,
            "model_weights_loaded": False,
            "qwen3_deepstack_visual_indexes": indexes,
            "stock_within_dose_invariance": "The original builder checks target and context BF16 and visual mRoPE per arm.",
            "independent_cross_dose_audits": audits,
        },
    )
    save(
        sp,
        {
            "study_kind": STUDY,
            "training": False,
            "expected_counts": COUNTS,
            "arms": ARMS,
            "image_slots": 3,
            "local_visual_k": BASE.LOCAL,
            "gate_fixtures": REFS.gates(items),
            "max_new_tokens": CAP,
            "post_load_seconds": SECONDS,
            "manifest_sha256": sha(mp),
            "processor_report_sha256": sha(pp),
            "strata_sha256": sha(protocol),
            "preparation_freeze_sha256": PINS["admission"],
            "stock_template_freeze_sha256": template_pin,
        },
    )
    snapshot = run / "snapshot"
    copytree(template / "snapshot", snapshot)
    copy2(__file__, snapshot / original_rel.with_name(Path(__file__).name))
    pins = {
        row["path"]: row
        for row in read(template / "freeze.json")["files"]
        if Path(row["path"]).is_relative_to(WORKER.qwen3.MODEL)
        or "/site-packages/" in row["path"]
    }
    images = {
        Path(view["path"])
        for row in items
        for arm in ARMS
        for view in row["arms"][arm]["views"]
    }
    files = {
        mp,
        pp,
        sp,
        protocol,
        template / "freeze.json",
        first_blind,
        first_blind.parent / "freeze.json",
        *dependencies,
        *assets,
        *images,
        *(path for path in snapshot.rglob("*") if path.is_file()),
    }
    files.update(
        run.parent / name / component
        for name in original.PINS
        for component in ("freeze.json", "report.json")
    )
    pins.update((str(path), pin(path)) for path in files)
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    work = snapshot / "Qwen_vl"
    subprocess.run(
        command(run, "cpu-entrance"),
        cwd=work,
        env=dict(environment(work), CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    digest = sha(run / "freeze.json")
    save(
        run / "cpu_replay.json",
        {
            "freeze_sha256": digest,
            "replayed": COUNTS["qa"],
            "gates_registered": 4,
            "training": False,
            "gpu_requests": 0,
        },
    )
    print(
        f"{digest}: replayed all 162 follow-up author-Q packets with four gates registered",
        flush=True,
    )


def report(run):
    with patch.object(WORKER.qwen3, "CAP", CAP):
        items, results, _, _, receipt = BASE.auditor.audit(
            run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW
        )
    strata = read(run / "strata.json")
    parent = {row["parent"]: row for row in strata["followup_nine"]}
    exact, rows = original.score(items, results, optional_symbol=False)
    numeric, sensitivities = original.score(items, results, optional_symbol=True)
    panels = {
        "no_elliptical": [
            item
            for item in items
            if not parent[item["parent"]]["elliptical_original_question"]
        ],
        **{
            label: [
                item
                for item in items
                if parent[item["parent"]]["low_local_ocr_stratum"] == label
            ]
            for label in READABILITY.values()
        },
    }
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(
        target,
        {
            "audit": receipt,
            "literal_percent": exact,
            "bare_percentage_sensitivity": numeric,
            "preregistered_strata": {
                name: {
                    "parents": len({row["parent"] for row in subset}),
                    "literal_percent": original.score(
                        subset, results, optional_symbol=False
                    )[0],
                    "bare_percentage_sensitivity": original.score(
                        subset, results, optional_symbol=True
                    )[0],
                }
                for name, subset in panels.items()
            },
            "strata_sha256": sha(run / "strata.json"),
            "rows": [
                {**row, "bare_percentage_classification": alternate["classification"]}
                for row, alternate in zip(rows, sensitivities, strict=True)
            ],
        },
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        with (
            patch.object(WORKER.qwen3, "CAP", CAP),
            patch.object(
                WORKER.qwen3,
                "generate",
                partial(WORKER.qwen3.generate, allow_truncated=True),
            ),
        ):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        replay = read(run / "cpu_replay.json")
        if (
            replay["freeze_sha256"] != digest
            or replay["replayed"] != COUNTS["qa"]
            or replay["gpu_requests"]
        ):
            raise ValueError("The frozen independent CPU replay is incomplete")
        execute_bound(
            run,
            digest,
            command(run, "worker"),
            command(run, "report"),
            "Nine prospective InfoVQA author percentage questions",
            post_load_seconds=SECONDS,
        )


if __name__ == "__main__":
    main()
