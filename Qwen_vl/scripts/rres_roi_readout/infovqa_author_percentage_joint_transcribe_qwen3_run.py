"""Read both percentages in order on the exact zero-dose original-author QA visual streams."""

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
from scripts.rres_roi_readout import (
    infovqa_followup24_author_dose_qwen3_run as followup,
)
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_author_dose_qwen3_run as author,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = author.RUN.parent
RUN = ROOT / "infovqa_author_percentage_joint_transcribe_qwen3_20261203"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "infovqa_two_percentages_readable_on_original_zero_dose_inputs"
WORKER, BASE = author.WORKER, author.BASE
ARMS, LOW, REAL, SHAM = author.ARMS, author.LOW, author.REAL, author.SHAM
CAP, SECONDS, ORDERS = author.CAP, author.SECONDS, author.ORDERS
SOURCE = (
    (
        "first_four",
        author,
        4,
        "a3ca75b15cee992b6b0ccce26d86f312342e2a7529d3ca6c0750598e33502031",
    ),
    (
        "followup_nine",
        followup,
        9,
        "a426946c729552c77fd0a816fb3884d9e48b6bf5917d63471ddd2c8e73756ad0",
    ),
)
COUNTS = {"qa": 78, "gate": 4}
VISUAL = (*BASE.VISUAL, *BASE.STREAMS)
PROMPT = (
    "Picture 1 is the whole infographic. Picture 2 is the first close-up below the whole image, and "
    "Picture 3 is the next close-up. Read the printed percentage from Picture 2 and then from Picture 3. "
    "Return only the two percentages in that order separated by a vertical bar. "
    "If a percentage is unclear, use ? for that position and keep the separator."
)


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


def validated_sources(root):
    groups = []
    for cohort, module, expected_count, pin_id in SOURCE:
        directory = root / module.RUN.name
        digest, stage, items, packed, _ = module.panel(directory)
        if (
            digest != pin_id
            or stage["training"]
            or stage["expected_counts"]["qa"] != expected_count * 18
            or stage["image_slots"] != 3
            or tuple(stage["local_visual_k"]) != BASE.LOCAL
            or tuple(stage["arms"]) != ARMS
            or stage["max_new_tokens"] != CAP
        ):
            raise ValueError(
                f"Historical author-question panel differs from the preregistered inputs: {cohort}"
            )
        groups.append((cohort, directory, items, packed))
    if groups[0][3]["runtime"] != groups[1][3]["runtime"]:
        raise ValueError(
            "Both source panels must use identical stock Qwen3 CPU processor runtime"
        )
    return groups


def exact_pairs(groups):
    *cfg, versions = WORKER.initialize(groups[0][3])
    _, config, _, torch = cfg
    torch.set_num_threads(4)
    manifest, evidence = [], []
    for cohort, _, sources, packed in groups:
        original = {row["id"]: row for row in packed["rows"]}
        for case in sources:
            if case["dose_eighths"] != 0:
                continue
            order = case["image_order"]
            target_rival = [case["expected"], case["competitor"]]
            if len({author.percent(text) for text in target_rival}) != 2 or any(
                author.percent(text) is None for text in target_rival
            ):
                raise ValueError(
                    "The two exact same-image field references must be distinct printed percentages"
                )
            expected = target_rival if order == ORDERS[0] else target_rival[::-1]
            rival_slot = 2 if order == ORDERS[0] else 1
            low_views = case["arms"][LOW]["views"]
            for arm in (REAL, SHAM):
                edits = [
                    i
                    for i, (a, b) in enumerate(
                        zip(low_views, case["arms"][arm]["views"], strict=True)
                    )
                    if a["rgb_sha256"] != b["rgb_sha256"]
                ]
                if edits != [rival_slot]:
                    raise ValueError(
                        "The declared picture order does not align with the physically edited rival"
                    )
            uid = case["id"] + "/ordered-percent-transcription"
            row = {
                "id": uid,
                "parent": case["parent"],
                "cohort": cohort,
                "ordinal_truth": expected,
                "image_order": order,
                "original_question_id": case["original_question_id"],
                "source_qa_id": case["id"],
                "prompt": PROMPT,
                "target_printed": case["expected"],
                "rival_printed": case["competitor"],
                "arms": case["arms"],
            }
            receipt = {"id": uid, "arms": {}, "per_image_cpu_match": {}}
            for arm in ARMS:
                images = [read_rgb(view) for view in case["arms"][arm]["views"]]
                anchor_packet, anchor = WORKER.stock_pack_images(
                    images, case["prompt"], *cfg, local_visual_k=BASE.LOCAL
                )
                packet, proof = WORKER.stock_pack_images(
                    images, PROMPT, *cfg, local_visual_k=BASE.LOCAL
                )
                actual = BASE.visual_positions(packet, proof, cfg)
                used = BASE.visual_positions(anchor_packet, anchor, cfg)
                actual_budgets = [t * h * w // 4 for t, h, w in proof["image_grid_thw"]]
                if (
                    anchor != original[case["id"]]["arms"][arm]
                    or actual_budgets != [70, 8, 8]
                    or any(proof[key] != anchor[key] for key in BASE.VISUAL)
                    or actual != used
                    or proof["input_ids_sha256"] == anchor["input_ids_sha256"]
                ):
                    raise ValueError(
                        f"Visual equality failed on the author's matched input: {uid}/{arm}"
                    )
                receipt["arms"][arm] = proof
                receipt["per_image_cpu_match"][arm] = {
                    "absolute_visual_mrope_sha256": actual[0],
                    "processed_bf16_sha256_by_image": actual[1],
                    "source_qa_input_ids_sha256": anchor["input_ids_sha256"],
                }
            manifest.append(row)
            evidence.append(receipt)
    if torch.cuda.is_initialized() or len(manifest) * len(ARMS) != COUNTS["qa"]:
        raise ValueError(
            "Prepare exactly 78 native matched CPU packets and zero GPU requests"
        )
    return manifest, evidence, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    m, proof, stage = map(read, (mp, pp, sp))
    items = m["items"]
    parents = {row["parent"] for row in items}
    by_parent = Counter((row["parent"], row["image_order"]) for row in items)
    if (
        m["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or m["training"]
        or stage["training"]
        or m["inputs"] != {group: pin_id for group, _, _, pin_id in SOURCE}
        or stage["expected_counts"] != COUNTS
        or stage["gate_fixtures"] != author.refs.gates(items)
        or stage["max_new_tokens"] != CAP
        or stage["post_load_seconds"] != SECONDS
        or tuple(stage["arms"]) != ARMS
        or stage["image_slots"] != 3
        or tuple(stage["local_visual_k"]) != BASE.LOCAL
        or len(parents) != 13
        or by_parent != Counter(product(parents, ORDERS))
        or Counter(row["cohort"] for row in items)
        != {"first_four": 8, "followup_nine": 18}
        or any(row["prompt"] != PROMPT for row in items)
        or proof["cpu_packs"] != COUNTS["qa"]
        or proof["gpu_requests"]
        or proof["model_weights_loaded"]
        or [row["id"] for row in items] != [row["id"] for row in proof["rows"]]
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
    ):
        raise ValueError(
            "Joint percent probe or its exact fixed-budget inherited panel changed"
        )
    return digest, stage, items, proof, ()


def freeze(run):
    if run.exists():
        raise FileExistsError(run)
    inputs = validated_sources(run.parent)
    items, rows, runtime, indexes = exact_pairs(inputs)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    pins = {group: pin_id for group, _, _, pin_id in SOURCE}
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "inputs": pins,
            "used_model_outcomes_to_select": False,
            "scope": "Every original parent and both local-crop orders. Probe 0% target dose and all three rival arms. "
            "Textual picture identifiers occur entirely after the original stock image placeholders, "
            "so adding them preserves all absolute visual positions. No inline image-header labels are enabled.",
            "primary": "Both exact percentage strings in the requested order on the true arm. Each output slot "
            "must include a percent sign. A bare-coefficient sensitivity is reported separately.",
            "items": items,
        },
    )
    save(
        pp,
        {
            "rows": rows,
            "runtime": runtime,
            "cpu_packs": COUNTS["qa"],
            "gpu_requests": 0,
            "model_weights_loaded": False,
            "qwen3_deepstack_visual_indexes": indexes,
        },
    )
    save(
        sp,
        {
            "study_kind": STUDY,
            "training": False,
            "expected_counts": COUNTS,
            "arms": ARMS,
            "gate_fixtures": author.refs.gates(items),
            "image_slots": 3,
            "local_visual_k": BASE.LOCAL,
            "max_new_tokens": CAP,
            "post_load_seconds": SECONDS,
            "manifest_sha256": sha(mp),
            "processor_report_sha256": sha(pp),
            "preparation_freeze_sha256": pins["followup_nine"],
        },
    )
    template = inputs[-1][1]
    snapshot = run / "snapshot"
    copytree(template / "snapshot", snapshot)
    copy2(__file__, snapshot / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    dependencies = {
        row["path"]: row
        for row in read(template / "freeze.json")["files"]
        if Path(row["path"]).is_relative_to(WORKER.qwen3.MODEL)
        or "/site-packages/" in row["path"]
    }
    data = {
        Path(spec["path"])
        for item in items
        for section in item["arms"].values()
        for spec in section["views"]
    }
    data.update(
        {
            parent / key
            for _, parent, _, _ in inputs
            for key in ("freeze.json", "processor.json", "manifest.json")
        }
    )
    data.update((mp, pp, sp, *(path for path in snapshot.rglob("*") if path.is_file())))
    dependencies.update((str(path), pin(path)) for path in data)
    save(
        run / "freeze.json",
        {"files": [dependencies[key] for key in sorted(dependencies)]},
    )
    digest, *_ = panel(run)
    work = snapshot / "Qwen_vl"
    subprocess.run(
        command(run, "cpu-entrance"),
        cwd=work,
        env=dict(environment(work), CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    print(
        f"{digest}: 78 visually exact CPU packets and four GPU gate replays registered",
        flush=True,
    )


def transcribe(reply, values, *, bare=False):
    if reply["truncated"]:
        return "cap"
    text = reply["answer"].strip()
    if not text:
        return "empty"
    parts = text.split("|")
    if len(parts) != 2:
        return "invalid_two_slot_format"
    decoded = [author.percent(part, optional_symbol=bare) for part in parts]
    expected = [author.percent(value) for value in values]
    if decoded == expected:
        return "both_in_order"
    if decoded == expected[::-1]:
        return "exact_reversal"
    if decoded[0] == decoded[1] and decoded[0] in expected:
        return "repeat_one_registered_value"
    if sum(v == t for v, t in zip(decoded, expected, strict=True)) == 1:
        return "only_one_in_correct_slot"
    if None in decoded:
        return "unclear_or_unparsed_slot"
    return "different_pair"


def audit(run, loader):
    with patch.object(WORKER.qwen3, "CAP", CAP):
        return BASE.auditor.audit(
            run,
            panel_loader=loader,
            require_untruncated=False,
            layout_reference_arm=LOW,
        )


def report(run):
    items, qa, _, _, receipt = audit(run, panel)
    rows = []
    for case in items:
        answers = qa[case["id"]]
        rows.append(
            {
                **{
                    key: value
                    for key, value in case.items()
                    if key not in ("arms", "prompt")
                },
                "classifications": {
                    arm: transcribe(answers[arm], case["ordinal_truth"]) for arm in ARMS
                },
                "bare_classifications": {
                    arm: transcribe(answers[arm], case["ordinal_truth"], bare=True)
                    for arm in ARMS
                },
                "answers": {arm: answers[arm]["answer"] for arm in ARMS},
            }
        )
    output = run / "analysis/report.json"
    if output.exists():
        raise FileExistsError(output)
    save(
        output,
        {
            "audit": receipt,
            "primary_true_both_in_order": sum(
                row["classifications"][REAL] == "both_in_order" for row in rows
            ),
            "class_counts_by_arm": {
                arm: dict(Counter(row["classifications"][arm] for row in rows))
                for arm in ARMS
            },
            "scope": "Independent two-slot transcription on same source packets. QA linkage is a separate terminal audit.",
            "rows": rows,
        },
    )


def link_qa(run):
    items, active, _, _, receipt = audit(run, panel)
    source = {}
    source_audits = {}
    for cohort, module, _, pin_id in SOURCE:
        folder = run.parent / module.RUN.name
        _, source[cohort], _, _, source_audits[cohort] = audit(folder, module.panel)
        if source_audits[cohort]["run_freeze_sha256"] != pin_id:
            raise ValueError(
                "Author-Q GPU ledger diverged from the pre-outcome CPU binding"
            )
    rows = []
    for case in items:
        author_qa = source[case["cohort"]][case["source_qa_id"]]
        transcriptions = active[case["id"]]
        if any(
            author_qa[arm][field] != transcriptions[arm][field]
            for arm in ARMS
            for field in VISUAL
        ):
            raise ValueError(
                "Visual tower or deployed main/DeepStack streams changed between QA and open reading"
            )
        target, rival = [
            author.percent(case[k]) for k in ("target_printed", "rival_printed")
        ]
        states = {
            arm: author.classify(author_qa[arm], target, rival, False) for arm in ARMS
        }
        transcription_state = transcribe(transcriptions[REAL], case["ordinal_truth"])
        rows.append(
            {
                "id": case["id"],
                "parent": case["parent"],
                "cohort": case["cohort"],
                "image_order": case["image_order"],
                "author_states": states,
                "true_joint_transcription": transcription_state,
                "strict_correct_to_rival": states[LOW] == states[SHAM] == "own"
                and states[REAL] == "other_slot",
                "author_answers": {arm: author_qa[arm]["answer"] for arm in ARMS},
            }
        )
    witnesses = [row for row in rows if row["strict_correct_to_rival"]]
    output = run / "analysis/matched_author_qa.json"
    if output.exists():
        raise FileExistsError(output)
    save(
        output,
        {
            "matched_live_vision_requests": len(rows) * len(ARMS),
            "true_both_in_order": sum(
                row["true_joint_transcription"] == "both_in_order" for row in rows
            ),
            "true_author_rival": sum(
                row["author_states"][REAL] == "other_slot" for row in rows
            ),
            "strict_correct_to_rival": len(witnesses),
            "strict_correct_to_rival_with_both_fields_readable": sum(
                row["true_joint_transcription"] == "both_in_order" for row in witnesses
            ),
            "author_ledger_audits": source_audits,
            "transcription_audit": receipt,
            "rows": rows,
            "meaning": "Success demonstrates access under a different question on an identical packet. It does not localize which image contributed the values or independently identify a failing visual or language layer.",
        },
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in (
        "freeze-only",
        "cpu-entrance",
        "worker",
        "report",
        "link-qa",
        "start-frozen",
    ):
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
    elif args.link_qa:
        link_qa(run)
    else:
        digest, *_ = panel(run)
        execute_bound(
            run,
            digest,
            command(run, "worker"),
            command(run, "report"),
            "InfoVQA ordered open percentage transcription on identical visual inputs",
            post_load_seconds=SECONDS,
        )


if __name__ == "__main__":
    main()
