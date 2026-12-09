"""Ask the author questions on the same TAT-DQA pixels as the ordinal dose study."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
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


ORDINAL = dose.source
ORIGINAL = ORDINAL.original
WORKER = dose.WORKER
ARMS = dose.ARMS
LOW, TRUE, SHAM = ARMS
PRIMARY_BUDGET = 86
LEVELS = 2, 8
COUNTS = {"qa": 264, "gate": 4}
STUDY = "tatdqa_author_question_at_matched_target_doses"
RUN = dose.RUN.with_name("tatdqa_target_dose_original_question_qwen3_20261203")
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
CAP, SECONDS = dose.CAP, dose.SECONDS
DOSE_PIN = "60ea0a98a9af107bfde9ea0dd5f7a2ef278c042c6107924f4d2d1fff68e12591"
LEDGER_PINS = {
    dose.RUN.name: "0c49084239c39fc05be8b6f2211450a064cd369bd134f03ea61911e1c7aef510",
    dose.REFERENCE.name: "45ceed19a728f903ef7eac9f7564f853b86b0ac8d8110530bc9be127f6d66aa0",
    ORIGINAL.SOURCE.name: "0354e2801fb76c5b2e11ab6b4a9608a802a7d9fc89441c6c7369ac128fb51f1f",
}


def command(run, mode):
    return [
        str(WORKER.qwen3.PYTHON),
        "-B",
        "-u",
        "-m",
        MODULE,
        "--run-dir",
        str(run),
        f"--{mode}",
    ]


def author_reference(item, author_items):
    uid = "/".join(
        item[key]
        for key in ("target_original_id", "selected_original_id", "image_order")
    )
    author = author_items[uid]
    target = item["asked_image_slot"] - 2
    expected, rival = (
        item["ordered_printed_values"][index] for index in (target, 1 - target)
    )
    suffix = ORIGINAL.source_panel.native.factorial.PROMPT_SUFFIX
    normalize = ORIGINAL.score.numeric
    if (
        author["question"] + suffix != author["prompt"]
        or author["role"] != "rival"
        or author["parent"] != item["parent"]
        or (author["printed_number"], author["other_printed"]) != (expected, rival)
        or normalize(expected, "")
        not in {normalize(alias, "") for alias in author["answers"]}
        or normalize(rival, "") in {normalize(alias, "") for alias in author["answers"]}
    ):
        raise ValueError(
            f"Original question is not aligned to the registered asked field: {uid}"
        )
    return author


def make_rows(
    ordinal_items, ordinal_proof, author_items, author_proof, zero_items, zero_proof
):
    *settings, versions = WORKER.initialize(ordinal_proof)
    cfg = tuple(settings)
    _, config, _, torch = cfg
    torch.set_num_threads(4)
    ordinal_by_id = {row["id"]: row["arms"] for row in ordinal_proof["rows"]}
    author_by_id = {row["id"]: row for row in author_items}
    author_receipts = {row["id"]: row["arms"] for row in author_proof["rows"]}
    zero_by_id = {row["id"]: row for row in zero_items}
    zero_receipts = {row["id"]: row["arms"] for row in zero_proof["rows"]}
    items, proofs = [], []
    for baseline in ordinal_items:
        if (
            baseline["actual_visual_k"] != PRIMARY_BUDGET
            or baseline["dose_eighths"] not in LEVELS
        ):
            continue
        author = author_reference(baseline, author_by_id)
        zero_id = baseline["id"].rsplit("/dose-", 1)[0]
        zero = zero_by_id[zero_id]
        if (
            zero["joint_probe_id"] != baseline["original_group_id"]
            or zero["asked_edited_slot"]
        ):
            raise ValueError(f"Wrong physical zero-dose match at {zero_id}")
        uid = f"{baseline['id']}/author-question"
        receipts = {}
        positions, target_tensors, whole_tensors = set(), set(), set()
        for arm in ARMS:
            if author["arms"][arm]["views"] != zero["arms"][arm]["views"] or any(
                author_receipts[author["id"]][arm][key]
                != zero_receipts[zero_id][arm][key]
                for key in ORIGINAL.VISUAL
            ):
                raise ValueError(
                    f"Historical zero-dose author and ordinal inputs differ at {zero_id}/{arm}"
                )
            views = baseline["arms"][arm]["views"]
            target_index = baseline["asked_image_slot"] - 1
            if [
                index
                for index, (a, b) in enumerate(
                    zip(views, zero["arms"][arm]["views"], strict=True)
                )
                if a != b
            ] != [target_index]:
                raise ValueError(
                    f"Target-dose input modified image other than the asked crop at {uid}/{arm}"
                )
            images = [read_rgb(view) for view in views]
            packet, proof = WORKER.stock_pack_images(
                images, author["prompt"], *cfg, local_visual_k=ORIGINAL.LOCAL
            )
            ordinal_packet, old = WORKER.stock_pack_images(
                images, baseline["prompt"], *cfg, local_visual_k=ORIGINAL.LOCAL
            )
            visual = ORIGINAL.visual_positions(packet, proof, cfg)
            if (
                old != ordinal_by_id[baseline["id"]][arm]
                or any(old[key] != proof[key] for key in ORIGINAL.VISUAL)
                or visual != ORIGINAL.visual_positions(ordinal_packet, old, cfg)
                or old["input_ids_sha256"] == proof["input_ids_sha256"]
            ):
                raise ValueError(
                    f"Author wording changed the raster or visual position at {uid}/{arm}"
                )
            positions.add(
                tuple(
                    proof[key]
                    for key in (
                        "input_ids_sha256",
                        "cpu_mrope_position_ids_sha256",
                        "visual_token_positions_sha256",
                    )
                )
            )
            whole_tensors.add(visual[1][0])
            target_tensors.add(visual[1][target_index])
            receipts[arm] = proof
        if len(positions) != 1 or len(target_tensors) != 1 or len(whole_tensors) != 1:
            raise ValueError(
                f"The rival arm changed the question, whole page, or target crop at {uid}"
            )
        items.append(
            {
                **baseline,
                "id": uid,
                "prompt": author["prompt"],
                "question": author["question"],
                "reference_aliases": author["answers"],
                "author_zero_id": author["id"],
                "ordinal_dose_id": baseline["id"],
                "ordinal_zero_id": zero_id,
            }
        )
        proofs.append({"id": uid, "arms": receipts})
    if torch.cuda.is_initialized() or len(items) * len(ARMS) != COUNTS["qa"]:
        raise ValueError(
            "The complete 86-token author-question panel requires CPU-only setup"
        )
    return items, proofs, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (
        manifest["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or manifest["training"]
        or stage["training"]
        or manifest["ordinal_dose_freeze_sha256"] != DOSE_PIN
        or stage["preparation_freeze_sha256"] != DOSE_PIN
        or stage["expected_counts"] != COUNTS
        or stage["max_new_tokens"] != CAP
        or stage["post_load_seconds"] != SECONDS
        or tuple(stage["arms"]) != ARMS
        or stage["local_visual_k"] != list(ORIGINAL.LOCAL)
        or stage["image_slots"] != 3
        or stage["gate_fixtures"] != ORDINAL.gates(items)
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
        or proof["cpu_packs"] != COUNTS["qa"]
        or proof["gpu_requests"]
        or proof["model_weights_loaded"]
        or Counter((item["dose_eighths"], item["actual_visual_k"]) for item in items)
        != {(2, 86): 44, (8, 86): 44}
        or len({item["parent"] for item in items}) != 11
        or set(Counter(item["parent"] for item in items).values()) != {8}
        or len({item["ordinal_dose_id"] for item in items}) != 88
        or set(Counter(item["author_zero_id"] for item in items).values()) != {2}
        or [item["id"] for item in items] != [row["id"] for row in proof["rows"]]
    ):
        raise ValueError(
            "The author-question panel, original visual packets, or preregistered count changed"
        )
    return digest, stage, items, proof, ()


def audit(run, loader, cap):
    with patch.object(WORKER.qwen3, "CAP", cap):
        return ORIGINAL.auditor.audit(
            run,
            panel_loader=loader,
            require_untruncated=False,
            layout_reference_arm=LOW,
        )


def freeze(run):
    if run.exists():
        raise FileExistsError(run)
    dose_pin, _, ordinal_items, ordinal_proof, _ = dose.panel(dose.RUN)
    _, author_items, author_proof = ORIGINAL.verified_source(ORIGINAL.SOURCE)
    zero_pin, _, zero_items, zero_proof, _ = ORDINAL.panel(dose.REFERENCE)
    if dose_pin != DOSE_PIN or zero_pin != dose.REFERENCE_PIN:
        raise ValueError("Historical dataset or target-dose panel changed")
    references = (dose.RUN, ORIGINAL.SOURCE, dose.REFERENCE)
    if any(sha(ref / "requests.jsonl") != LEDGER_PINS[ref.name] for ref in references):
        raise ValueError("A historical result ledger differs from registration")
    items, rows, versions, indexes = make_rows(
        ordinal_items, ordinal_proof, author_items, author_proof, zero_items, zero_proof
    )
    run.mkdir(exist_ok=False)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "ordinal_dose_freeze_sha256": dose_pin,
            "author_zero_freeze_sha256": ORIGINAL.SOURCE_PIN,
            "ordinal_zero_freeze_sha256": zero_pin,
            "scope": "All 11 previously exposed 86-token financial pages without outcome-based item selection. Two original "
            "questions and two image orders on each. 25% and 100% restaging on the exact ordinal-dose images.",
            "primary": "Both low-competitor and equal-residual sham controls answer the asked original question correctly; "
            "true rival restoration changes the answer to exactly the prespecified competitor numeral.",
            "controls": "All three image packets and target mRoPE positions match the ordinal dose study within each "
            "condition. Original wording and completion suffix are copied verbatim. At zero dose reuse the "
            "two finished ledgers; require all selected historical author responses finish within the new "
            "128-token cap before scoring. Treat the prompt-mode contrast as descriptive on exposed pages.",
            "selection": "No model answer used to select pages, doses, questions, or picture order.",
            "items": items,
        },
    )
    save(
        pp,
        {
            "rows": rows,
            "runtime": versions,
            "cpu_packs": COUNTS["qa"],
            "gpu_requests": 0,
            "model_weights_loaded": False,
            "manifest_sha256": sha(mp),
            "qwen3_deepstack_visual_indexes": indexes,
            "ordinal_live_cpu_replays": COUNTS["qa"],
            "original_author_zero_exact_pixel_bindings": 132,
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
            "local_visual_k": ORIGINAL.LOCAL,
            "gate_fixtures": ORDINAL.gates(items),
            "max_new_tokens": CAP,
            "post_load_seconds": SECONDS,
            "preparation_freeze_sha256": dose_pin,
            "manifest_sha256": sha(mp),
            "processor_report_sha256": sha(pp),
        },
    )
    snap = run / "snapshot"
    copytree(dose.RUN / "snapshot", snap)
    copy2(__file__, snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    dependencies = {
        row["path"]: row
        for ref in references
        for row in read(ref / "freeze.json")["files"]
        if not Path(row["path"]).is_relative_to(ref / "snapshot")
    }
    for path in (
        mp,
        pp,
        sp,
        *(path for path in snap.rglob("*") if path.is_file()),
        *(
            ref / name
            for ref in references
            for name in (
                "freeze.json",
                "requests.jsonl",
                "status.json",
                "gpu_gates.json",
                "runtime.json",
            )
        ),
    ):
        dependencies[str(path)] = pin(path)
    save(
        run / "freeze.json",
        {"files": [dependencies[key] for key in sorted(dependencies)]},
    )
    digest, *_ = panel(run)
    work = snap / "Qwen_vl"
    subprocess.run(
        command(run, "cpu-entrance"),
        cwd=work,
        env=dict(environment(work), CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    print(
        f"Frozen {COUNTS['qa']} original-question requests plus four gates: {digest}",
        flush=True,
    )


def matched_outcomes(items, native, ordinal, dose_level):
    rows = []
    for item in items:
        if item["dose_eighths"] != (dose_level or LEVELS[0]):
            continue
        author_id = item["id"] if dose_level else item["author_zero_id"]
        ordinal_id = item["ordinal_dose_id"] if dose_level else item["ordinal_zero_id"]
        target = item["asked_image_slot"] - 2
        printed = item["ordered_printed_values"]
        expected, rival = [
            ORIGINAL.score.numeric(printed[index], "") for index in (target, 1 - target)
        ]
        paired = {"author": native[author_id], "ordinal": ordinal[ordinal_id]}
        for arm in ARMS:
            a, b = paired["author"][arm], paired["ordinal"][arm]
            if any(a[key] != b[key] for key in (*ORIGINAL.VISUAL, *ORIGINAL.STREAMS)):
                raise ValueError(
                    f"GPU visual inputs differ between prompts at {author_id}/{arm}"
                )
            if not dose_level and (a["truncated"] or a["generated_tokens"] >= CAP):
                raise ValueError(
                    f"The old author response may not be recoverable at the new cap: {author_id}/{arm}"
                )
        base = {
            key: item[key]
            for key in (
                "parent",
                "image_order",
                "question",
                "reference_aliases",
                "target_original_id",
            )
        }
        base.update(
            {
                "expected": printed[target],
                "rival": printed[1 - target],
                "dose_eighths": dose_level,
            }
        )
        rows.append(
            {
                **base,
                "author_id": author_id,
                "ordinal_id": ordinal_id,
                "by_prompt": {
                    mode: {
                        "classification": {
                            arm: ORDINAL.classify(answer, expected, rival)
                            for arm, answer in answers.items()
                        },
                        "answers": {
                            arm: answer["answer"] for arm, answer in answers.items()
                        },
                        "generated_tokens": {
                            arm: answer["generated_tokens"]
                            for arm, answer in answers.items()
                        },
                    }
                    for mode, answers in paired.items()
                },
            }
        )
    return rows


def rollup(rows):
    result = {}
    for mode in ("author", "ordinal"):
        prompt_rows = [{**row, **row["by_prompt"][mode]} for row in rows]
        transitions = defaultdict(set)
        for row in prompt_rows:
            state = row["classification"]
            if state[LOW] == state[SHAM] == "own" and state[TRUE] == "other_slot":
                transitions[row["parent"], row["target_original_id"]].add(
                    row["image_order"]
                )
        result[mode] = {
            "all": dose.summarize(prompt_rows),
            "by_order": {
                order: dose.summarize(
                    [row for row in prompt_rows if row["image_order"] == order]
                )
                for order in ORIGINAL.source_panel.ORDERS
            },
            "parents_with_same_field_strict_transition_both_orders": sorted(
                {
                    parent
                    for (parent, _), orders in transitions.items()
                    if orders == set(ORIGINAL.source_panel.ORDERS)
                }
            ),
        }
    return result


def report(run):
    items, native, _, _, current = audit(run, panel, CAP)
    reference_runs = [
        run.parent / ref.name for ref in (dose.RUN, ORIGINAL.SOURCE, dose.REFERENCE)
    ]
    ordinal_run, native_zero_run, ordinal_zero_run = reference_runs
    _, sibling, _, _, control = audit(ordinal_run, dose.panel, CAP)
    native_cap = read(native_zero_run / "stage.json")["max_new_tokens"]
    _, native_zero, _, _, control_native = audit(
        native_zero_run, ORIGINAL.source_panel.panel, native_cap
    )
    _, ordinal_zero, _, _, control_ordinal = audit(
        ordinal_zero_run, ORDINAL.panel, ORDINAL.CAP
    )
    if any(
        sha(ref / "requests.jsonl") != LEDGER_PINS[ref.name] for ref in reference_runs
    ):
        raise ValueError("Historical control ledger changed during scoring")
    rows = {
        level: matched_outcomes(
            items,
            native if level else native_zero,
            sibling if level else ordinal_zero,
            level,
        )
        for level in (0, *LEVELS)
    }
    if any(len(group) != 44 for group in rows.values()):
        raise ValueError("Expected 44 role/order groups in every 86-token dose")
    output = run / "analysis/report.json"
    if output.exists():
        raise FileExistsError(output)
    save(
        output,
        {
            "audit": current,
            "ordinal_positive_audit": control,
            "author_zero_audit": control_native,
            "ordinal_zero_audit": control_ordinal,
            "summary": {str(level): rollup(group) for level, group in rows.items()},
            "rows": rows,
            "count_exact_gpu_visual_mode_matches": 396,
            "scope": "Previously exposed author original questions on the exact fixed-budget ordinal dose-sweep packets.",
        },
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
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
        execute_bound(
            run,
            digest,
            command(run, "worker"),
            command(run, "report"),
            "Qwen3 original TAT-DQA questions at matched target doses",
            post_load_seconds=SECONDS,
        )


if __name__ == "__main__":
    main()
