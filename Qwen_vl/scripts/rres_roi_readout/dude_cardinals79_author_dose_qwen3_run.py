"""Ask the two original DUDE questions on the exact positive-dose ordinal inputs."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from itertools import product
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import external_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


CARDINAL = dose.cardinal
BASE = CARDINAL.basis.original
WORKER = dose.WORKER
RUN = dose.RUN.with_name("dude_cardinals79_author_dose_qwen3_20261203")
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "dude_cardinals_original_question_matched_79k_target_dose"
DOSE_PIN = "78e46d97de3de249b877ff3abb048265bb289981843c94f6f8b1b88604695bb9"
COUNTS = {"qa": 24, "gate": 4}
LEDGERS = {
    dose.RUN.name: "c63ee4d71af2310b338741267f6e7c2d046bbff09b5a3ae95ee16217501601e3",
    CARDINAL.RUN.name: "bdaa0142ba9ef01dfe0c8f6d03b059879ffd0ed48208e09a49316e23838501c9",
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


def make_rows(positive, positive_proof, zero, zero_proof):
    *settings, versions = WORKER.initialize(positive_proof)
    _, config, _, torch = settings
    torch.set_num_threads(4)
    source_items = {item["id"]: item for item in zero}
    source_authors = {
        (item["asked_field_index"], item["selected_field_index"], item["order"]): item
        for item in zero
        if item["prompt_kind"] == "original_question"
    }
    source_cpu = {row["id"]: row for row in zero_proof["rows"]}
    ordinal_cpu = {row["id"]: row for row in positive_proof["rows"]}
    items, receipts = [], []
    for ordinal in positive:
        if ordinal["source_dataset"] != "DUDE":
            continue
        ordinal_id = ordinal["source_request_id"]
        zero_slot = source_items[ordinal_id]
        key = (
            zero_slot["asked_field_index"],
            zero_slot["selected_field_index"],
            zero_slot["order"],
        )
        author = source_authors[key]
        if (
            key[0] == key[1]
            or ordinal["actual_visual_k"] != 79
            or ordinal["parent"] != author["parent"]
            or ordinal["expected"] != author["asked_printed"]
            or ordinal["competitor"] != author["foil_printed"]
            or ordinal["image_order"] != author["order"]
            or ordinal["value_index"] != author["asked_field_index"]
        ):
            raise ValueError(
                f"Original question does not bind the asked field and the edited rival: {ordinal_id}"
            )
        proofs, locked = {}, set()
        target = ordinal["asked_image_slot"] - 1
        ref = ordinal_cpu[ordinal["id"]]
        for arm in dose.ARMS:
            views = ordinal["arms"][arm]["views"]
            prior = zero_slot["arms"][arm]["views"]
            old_author, old_ordinal = [
                source_cpu[item["id"]] for item in (author, zero_slot)
            ]
            if (
                author["arms"][arm]["views"] != prior
                or any(
                    old_author["arms"][arm][name] != old_ordinal["arms"][arm][name]
                    for name in BASE.VISUAL
                )
                or old_author["absolute_visual_mrope_sha256"][arm]
                != old_ordinal["absolute_visual_mrope_sha256"][arm]
                or [
                    i
                    for i, (a, b) in enumerate(zip(views, prior, strict=True))
                    if a != b
                ]
                != [target]
            ):
                raise ValueError(
                    f"Zero-dose pairing or target-only modification differs at {ordinal_id}/{arm}"
                )
            images = [read_rgb(view) for view in views]
            native_packet, native = WORKER.stock_pack_images(
                images, author["prompt"], *settings, local_visual_k=BASE.LOCAL
            )
            ordinal_packet, exact = WORKER.stock_pack_images(
                images, ordinal["prompt"], *settings, local_visual_k=BASE.LOCAL
            )
            positions, parts = BASE.visual_positions(native_packet, native, settings)
            if (
                exact != ref["arms"][arm]
                or any(exact[k] != native[k] for k in BASE.VISUAL)
                or exact["input_ids_sha256"] == native["input_ids_sha256"]
                or BASE.visual_positions(ordinal_packet, exact, settings)
                != (positions, parts)
                or parts != ref["native_chunks"][arm]
                or native["image_grid_thw"] != CARDINAL.GRID
            ):
                raise ValueError(
                    f"Changing wording affected the actual positive-dose ordinal visuals: {ordinal['id']}/{arm}"
                )
            locked.add(
                (
                    native["input_ids_sha256"],
                    native["cpu_mrope_position_ids_sha256"],
                    parts[0],
                    parts[target],
                )
            )
            proofs[arm] = native
        if len(locked) != 1:
            raise ValueError(
                f"The rival arms changed original prompt, whole page or target: {ordinal_id}"
            )
        uid = f"{ordinal['id']}/author-question"
        items.append(
            {
                **ordinal,
                "id": uid,
                "prompt": author["prompt"],
                "original_question_id": author["original_question_id"],
                "original_aliases": author["original_aliases"],
                "author_zero_id": author["id"],
                "ordinal_positive_id": ordinal["id"],
            }
        )
        receipts.append({"id": uid, "arms": proofs})
    if len(items) * len(dose.ARMS) != COUNTS["qa"] or torch.cuda.is_initialized():
        raise ValueError("Expected exactly 24 new stock CPU inputs and no CUDA use")
    return items, receipts, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    cells = Counter(
        (row["dose_eighths"], row["image_order"], row["value_index"]) for row in items
    )
    if (
        manifest["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or manifest["training"]
        or stage["training"]
        or manifest["original_question_freeze_sha256"] != dose.DUDE_PIN
        or stage["preparation_freeze_sha256"] != DOSE_PIN
        or stage["expected_counts"] != COUNTS
        or stage["max_new_tokens"] != dose.CAP
        or stage["post_load_seconds"] != dose.SECONDS
        or tuple(stage["arms"]) != dose.ARMS
        or stage["image_slots"] != 3
        or stage["local_visual_k"] != list(BASE.LOCAL)
        or stage["gate_fixtures"] != dose.gates(items)
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
        or proof["cpu_packs"] != COUNTS["qa"]
        or proof["model_weights_loaded"]
        or proof["gpu_requests"]
        or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
        or cells != Counter(product(dose.LEVELS, CARDINAL.ORDERS, range(2)))
        or len({row["parent"] for row in items}) != 1
        or {row["actual_visual_k"] for row in items} != {79}
        or any(
            row["source_dataset"] != "DUDE"
            or row["relative_scene_stratum"] != dose.STRATA[-1]
            for row in items
        )
    ):
        raise ValueError(
            "Original-question replay must stay in the one independently sourced 79-token DUDE parent"
        )
    return digest, stage, items, proof, ()


def freeze(run):
    if run.exists():
        raise FileExistsError(run)
    positive_pin, _, positive, positive_proof, _ = dose.panel(dose.RUN)
    old_pin, _, old, old_proof, _ = CARDINAL.panel(CARDINAL.RUN)
    references = dose.RUN, CARDINAL.RUN
    if (positive_pin, old_pin) != (DOSE_PIN, dose.DUDE_PIN) or any(
        sha(path / "requests.jsonl") != LEDGERS[path.name] for path in references
    ):
        raise ValueError(
            "The reference ledgers must bind the exact positive ordinal and original 79-token baseline runs"
        )
    items, rows, versions, indexes = make_rows(positive, positive_proof, old, old_proof)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "original_question_freeze_sha256": old_pin,
            "positive_ordinal_freeze_sha256": positive_pin,
            "scope": "One initially independently selected nonfinancial DUDE page, 79 native vision tokens. The source page "
            "is now exposed. Each original question, both crop orders and three matched arms at 25% and 100%.",
            "primary": "Both controls answer the original question correctly and only the restored competitor induces its "
            "exact prespecified number. Other outputs, caps and unknowns remain visible.",
            "reference_scope": "Reuse the exact 0% author and ordinal calls and the exact 25%/100% ordinal calls. "
            "Positive-dose author outcomes were not available before this run.",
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
            "ordinal_positive_live_cpu_replays": COUNTS["qa"],
            "matched_original_author_zero_arms": 12,
            "qwen3_deepstack_visual_indexes": indexes,
        },
    )
    save(
        sp,
        {
            "study_kind": STUDY,
            "training": False,
            "arms": dose.ARMS,
            "expected_counts": COUNTS,
            "image_slots": 3,
            "local_visual_k": BASE.LOCAL,
            "gate_fixtures": dose.gates(items),
            "max_new_tokens": dose.CAP,
            "post_load_seconds": dose.SECONDS,
            "preparation_freeze_sha256": positive_pin,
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
    history = [
        ref / name
        for ref in references
        for name in (
            "freeze.json",
            "requests.jsonl",
            "status.json",
            "runtime.json",
            "gpu_gates.json",
        )
    ]
    files = (
        mp,
        pp,
        sp,
        *history,
        *(path for path in snap.rglob("*") if path.is_file()),
    )
    dependencies.update((str(path), pin(path)) for path in files)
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
    print(f"Frozen 24 original-question requests and four gates: {digest}", flush=True)


def paired_rows(items, own, ordinal, old):
    result = {}
    for level in (0, *dose.LEVELS):
        rows = []
        for item in items:
            if item["dose_eighths"] != (level or dose.LEVELS[0]):
                continue
            author_id = item["id"] if level else item["author_zero_id"]
            ordinal_id = (
                item["ordinal_positive_id"] if level else item["source_request_id"]
            )
            a, b = (
                (own[author_id], ordinal[ordinal_id])
                if level
                else (old[author_id], old[ordinal_id])
            )
            if any(
                a[arm][key] != b[arm][key]
                for arm in dose.ARMS
                for key in (*BASE.VISUAL, *BASE.STREAMS)
            ):
                raise ValueError(
                    f"Model consumed different visual inputs for the two prompts at {author_id}"
                )
            target, rival = [
                BASE.score.numeric(item[key], "") for key in ("expected", "competitor")
            ]
            row = {
                key: item[key]
                for key in (
                    "parent",
                    "prompt",
                    "image_order",
                    "value_index",
                    "expected",
                    "competitor",
                    "original_question_id",
                    "actual_visual_k",
                )
            }
            rows.append(
                {
                    **row,
                    "dose_eighths": level,
                    "author_id": author_id,
                    "ordinal_id": ordinal_id,
                    "by_prompt": {
                        mode: {
                            "classification": {
                                arm: CARDINAL.basis.classify(family[arm], target, rival)
                                for arm in dose.ARMS
                            },
                            "answers": {
                                arm: family[arm]["answer"] for arm in dose.ARMS
                            },
                            "truncated": {
                                arm: family[arm]["truncated"] for arm in dose.ARMS
                            },
                        }
                        for mode, family in (("author", a), ("ordinal", b))
                    },
                }
            )
        if len(rows) != 4:
            raise ValueError(
                "Expected both original questions and both crop orders at every target clarity"
            )
        result[str(level)] = rows
    return result


def report(run):
    def audit(path, loader):
        return BASE.auditor.audit(
            path,
            panel_loader=loader,
            require_untruncated=False,
            layout_reference_arm=dose.LOW,
        )

    with patch.object(WORKER.qwen3, "CAP", dose.CAP):
        items, own, _, _, receipt = audit(run, panel)
        _, positive, _, _, ordinal_receipt = audit(
            run.parent / dose.RUN.name, dose.panel
        )
        _, zero, _, _, zero_receipt = audit(
            run.parent / CARDINAL.RUN.name, CARDINAL.panel
        )
    rows = paired_rows(items, own, positive, zero)
    summary = {
        level: {
            mode: dose.summarize([{**row, **row["by_prompt"][mode]} for row in group])
            for mode in ("author", "ordinal")
        }
        for level, group in rows.items()
    }
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(
        target,
        {
            "scope": "One previously exposed DUDE page only, independent from the financial and other sensitivity sources.",
            "author_audit": receipt,
            "ordinal_positive_audit": ordinal_receipt,
            "zero_audit": zero_receipt,
            "exact_cross_prompt_gpu_visual_families": 36,
            "summary": summary,
            "rows": rows,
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
            patch.object(WORKER.qwen3, "CAP", dose.CAP),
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
            "Qwen3 original DUDE questions at matched 79-token target doses",
            post_load_seconds=dose.SECONDS,
        )


if __name__ == "__main__":
    main()
