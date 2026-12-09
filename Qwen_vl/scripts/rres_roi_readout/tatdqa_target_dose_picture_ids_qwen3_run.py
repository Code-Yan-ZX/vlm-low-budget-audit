"""Measure whether explicit stock picture IDs change exact competing-value answers."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


RUN = dose.RUN.with_name("tatdqa_target_dose_picture_ids_qwen3_20261203_v2")
MODULE = "scripts.rres_roi_readout.tatdqa_target_dose_picture_ids_qwen3_run"
STUDY = "qwen3_target_dose_native_picture_id_readout"
DOSE_PIN = "60ea0a98a9af107bfde9ea0dd5f7a2ef278c042c6107924f4d2d1fff68e12591"
WORKER, SOURCE = dose.WORKER, dose.source
CAP, SECONDS = dose.CAP, 600
ARMS = dose.ARMS
DOSES = (2, 8)
GROUPS = {level: 44 for level in DOSES}
COUNTS = {"qa": sum(GROUPS.values()) * len(ARMS), "gate": 4}
PIXELS = tuple(
    key for key in SOURCE.original.VISUAL if key != "visual_token_positions_sha256"
)
STREAMS = SOURCE.original.STREAMS
LAYOUT = (
    "input_ids_sha256",
    "rendered_prompt_sha256",
    "cpu_mrope_position_ids_sha256",
    "visual_token_positions_sha256",
)
PROMPTS = {
    slot: f"The first image (Picture 1) is the whole page. Read the main printed numeral from Picture {slot}. "
    "Return only the numeral printed in that picture."
    for slot in (2, 3)
}
UNKNOWN = frozenset(("cap", "empty", "unparsed"))


@contextmanager
def render_picture_ids():
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    render_stock = Qwen3VLProcessor.apply_chat_template

    def tagged_render(processor, *args, **kwargs):
        result = render_stock(processor, *args, **kwargs, add_vision_id=True)
        tags = [f"Picture {slot}: <|vision_start|>" for slot in (1, 2, 3)]
        if not isinstance(result, str) or any(result.count(tag) != 1 for tag in tags):
            raise RuntimeError(
                "Stock chat template did not emit exactly one of each expected picture ID"
            )
        if [result.index(tag) for tag in tags] != sorted(
            result.index(tag) for tag in tags
        ):
            raise RuntimeError("Stock picture tags do not follow native image order")
        return result

    with patch.object(Qwen3VLProcessor, "apply_chat_template", tagged_render):
        yield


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


def source_panel(reference):
    checksum, _, items, proof, _ = dose.panel(reference)
    if checksum != DOSE_PIN:
        raise ValueError("Original target dose panel changed")
    roster = [
        item
        for item in items
        if item["actual_visual_k"] == 86 and item["dose_eighths"] in DOSES
    ]
    if (
        Counter(item["dose_eighths"] for item in roster) != GROUPS
        or len({item["parent"] for item in roster}) != 11
    ):
        raise ValueError("Expected the full primary sample at preselected 25% and 100%")
    return roster, proof


def tagged_item(original):
    return {
        **original,
        "id": original["id"] + "/picture-ids",
        "unlabeled_id": original["id"],
        "prompt": PROMPTS[original["asked_image_slot"]],
    }


def make_inputs(roster, prior):
    *cfg, runtime = WORKER.initialize(prior)
    processor, config, model_class, torch = cfg
    torch.set_num_threads(4)
    prior_witness = {row["id"]: row["arms"] for row in prior["rows"]}
    items, result = [], []
    with render_picture_ids():
        for original in roster:
            item = tagged_item(original)
            tagged = {}
            for arm, layout in item["arms"].items():
                images = [read_rgb(view) for view in layout["views"]]
                _, proof = WORKER.stock_pack_images(
                    images,
                    item["prompt"],
                    processor,
                    config,
                    model_class,
                    torch,
                    local_visual_k=SOURCE.original.LOCAL,
                )
                untagged = prior_witness[original["id"]][arm]
                if (
                    any(proof[key] != untagged[key] for key in PIXELS)
                    or proof["input_ids_sha256"] == untagged["input_ids_sha256"]
                ):
                    raise ValueError(
                        f"Picture-label intervention did not preserve the input pixels at {item['id']}/{arm}"
                    )
                tagged[arm] = proof
            if (
                len({tuple(proof[key] for key in LAYOUT) for proof in tagged.values()})
                != 1
            ):
                raise ValueError(
                    f"Position or prompt changed across raster arms at {item['id']}"
                )
            items.append(item)
            result.append({"id": item["id"], "arms": tagged})
    if torch.cuda.is_initialized() or len(result) * len(ARMS) != COUNTS["qa"]:
        raise ValueError("Invalid tag CPU receipt or unexpected CUDA use")
    return items, result, runtime, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    manifest, proof, stage = map(read, (mp, pp, sp))
    roster, _ = source_panel(Path(manifest["reference_run"]))
    items = manifest["items"]
    if (
        manifest["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or manifest["training"]
        or stage["training"]
        or manifest["reference_pin"] != DOSE_PIN
        or stage["preparation_freeze_sha256"] != DOSE_PIN
        or stage["expected_counts"] != COUNTS
        or stage["post_load_seconds"] != SECONDS
        or stage["max_new_tokens"] != CAP
        or tuple(stage["arms"]) != ARMS
        or stage["local_visual_k"] != [8, 8]
        or stage["image_slots"] != 3
        or stage["gate_fixtures"] != SOURCE.gates(items)
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
        or proof["cpu_packs"] != COUNTS["qa"]
        or proof["gpu_requests"]
        or proof["model_weights_loaded"]
        or items != [tagged_item(item) for item in roster]
        or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
    ):
        raise ValueError(
            "Frozen explicit-picture panel does not replay the whole untagged primary roster"
        )
    return digest, stage, items, proof, ()


def freeze(run):
    if run.exists():
        raise FileExistsError(run)
    basis, prior = source_panel(dose.RUN)
    items, proofs, runtime, indices = make_inputs(basis, prior)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "reference_run": str(dose.RUN),
            "reference_pin": DOSE_PIN,
            "items": items,
            "unlabeled_outcomes_read_for_admission": 0,
            "design": "Reuse all 86-token parent/field/order cells at 25% and 100%. Keep identical RGB, grid and visual budget. "
            "The stock tags intentionally add text before each slot and may move the absolute visual positions.",
            "scoring": "For each matched triplet, compare exact rival values after both controls read the target correctly. "
            "Report all groups, the shared control-correct subset, new control errors, regained controls and true-arm transitions.",
        },
    )
    save(
        pp,
        {
            "rows": proofs,
            "runtime": runtime,
            "cpu_packs": COUNTS["qa"],
            "gpu_requests": 0,
            "model_weights_loaded": False,
            "manifest_sha256": sha(mp),
            "qwen3_deepstack_visual_indexes": indices,
        },
    )
    save(
        sp,
        {
            "study_kind": STUDY,
            "training": False,
            "arms": ARMS,
            "expected_counts": COUNTS,
            "image_slots": 3,
            "local_visual_k": SOURCE.original.LOCAL,
            "gate_fixtures": SOURCE.gates(items),
            "max_new_tokens": CAP,
            "post_load_seconds": SECONDS,
            "preparation_freeze_sha256": DOSE_PIN,
            "manifest_sha256": sha(mp),
            "processor_report_sha256": sha(pp),
        },
    )
    snap = run / "snapshot"
    copytree(dose.RUN / "snapshot", snap)
    copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    dependencies = {
        row["path"]: row
        for row in read(dose.RUN / "freeze.json")["files"]
        if not Path(row["path"]).is_relative_to(dose.RUN / "snapshot")
    }
    files = (
        mp,
        pp,
        sp,
        dose.RUN / "freeze.json",
        *(file for file in snap.rglob("*") if file.is_file()),
    )
    dependencies.update({str(file): pin(file) for file in files})
    save(
        run / "freeze.json",
        {"files": [dependencies[key] for key in sorted(dependencies)]},
    )
    work = snap / "Qwen_vl"
    subprocess.run(
        command(run, "cpu-entrance"),
        cwd=work,
        env=dict(environment(work), CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    print(
        f"Frozen {COUNTS['qa']} picture ID requests and four gates: {verify_freeze(run)}",
        flush=True,
    )


def scores(records, gold, expected_index):
    expected, rival = gold[expected_index], gold[1 - expected_index]
    return {
        arm: {
            "classification": SOURCE.classify(row, expected, rival),
            "answer": row["answer"],
        }
        for arm, row in records.items()
    }


def summarize(rows):
    no_tags, tags = (
        [
            {arm: reply["classification"] for arm, reply in row[name].items()}
            for row in rows
        ]
        for name in ("unlabeled", "picture_ids")
    )
    result = {"groups": len(rows), "parents": len({row["parent"] for row in rows})}
    result.update(
        {
            name: dose.summarize(
                [
                    {"parent": row["parent"], "classification": states}
                    for row, states in zip(rows, modes, strict=True)
                ]
            )
            for name, modes in (("unlabeled", no_tags), ("picture_ids", tags))
        }
    )
    controls = (SOURCE.LOW, SOURCE.SHAM)
    paired = Counter()
    shared = Counter()
    for before, after in zip(no_tags, tags, strict=True):
        old_own, new_own = (
            all(states[arm] == "own" for arm in controls) for states in (before, after)
        )
        paired[f"controls_correct_{old_own}_to_{new_own}"] += 1
        if old_own and new_own:
            if before[SOURCE.TRUE] in UNKNOWN or after[SOURCE.TRUE] in UNKNOWN:
                shared["indeterminate_true"] += 1
            else:
                shared[f"{before[SOURCE.TRUE]}_to_{after[SOURCE.TRUE]}"] += 1
    result.update(
        control_pairs=dict(paired),
        both_modes_control_correct_true_transitions=dict(shared),
    )
    return result


def report(run):
    auditor = SOURCE.original.auditor.audit
    with patch.object(WORKER.qwen3, "CAP", CAP):
        rows, tagged, _, _, tag_audit = auditor(
            run,
            panel_loader=panel,
            require_untruncated=False,
            layout_reference_arm=SOURCE.LOW,
        )
        _, baseline, _, _, base_audit = auditor(
            Path(read(run / "manifest.json")["reference_run"]),
            panel_loader=dose.panel,
            require_untruncated=False,
            layout_reference_arm=SOURCE.LOW,
        )
    results = []
    for row in rows:
        unordered = baseline[row["unlabeled_id"]]
        labeled = tagged[row["id"]]
        for arm in ARMS:
            if any(
                unordered[arm][key] != labeled[arm][key] for key in (*PIXELS, *STREAMS)
            ):
                raise ValueError(
                    f"Picture tags changed a live raster or visual stream at {row['id']}/{arm}"
                )
        gold = [
            SOURCE.original.score.numeric(value, "")
            for value in row["ordered_printed_values"]
        ]
        fields = (
            "id",
            "unlabeled_id",
            "parent",
            "image_order",
            "dose_eighths",
            "asked_image_slot",
            "ordered_printed_values",
        )
        index = row["asked_image_slot"] - 2
        results.append(
            {
                **{key: row[key] for key in fields},
                "unlabeled": scores(unordered, gold, index),
                "picture_ids": scores(labeled, gold, index),
            }
        )
    summary = {}
    for level in DOSES:
        subset = [row for row in results if row["dose_eighths"] == level]
        summary[str(level)] = {
            "all": summarize(subset),
            "by_order": {
                order: summarize([row for row in subset if row["image_order"] == order])
                for order in SOURCE.original.source_panel.ORDERS
            },
        }
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(
        target,
        {
            "picture_id_audit": tag_audit,
            "matched_unlabeled_audit": base_audit,
            "matched_live_pixel_and_four_streams": len(results) * len(ARMS),
            "summary": summary,
            "rows": results,
        },
    )
    print("Picture ID comparison complete", sha(target), flush=True)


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
        with render_picture_ids():
            WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        with (
            render_picture_ids(),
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
        execute_bound(
            run,
            digest,
            command(run, "worker"),
            command(run, "report"),
            "Qwen3 explicit native picture IDs applied to exact target dose layouts",
            post_load_seconds=SECONDS,
        )


if __name__ == "__main__":
    main()
