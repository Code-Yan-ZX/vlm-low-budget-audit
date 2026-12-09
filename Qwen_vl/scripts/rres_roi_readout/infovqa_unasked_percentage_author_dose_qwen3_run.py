"""Run original InfoVQA percentage questions on fixed matched-dose three-view inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from functools import partial
from itertools import product
from pathlib import Path
from shutil import copy2, copytree
import re
import subprocess
import unicodedata
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import external_target_digit_dose_qwen3_run as refs
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


BASE = refs.cardinal.basis.original
WORKER = refs.WORKER
ARMS, LOW, REAL, SHAM = refs.ARMS, refs.LOW, refs.TRUE, refs.SHAM
LEVELS = 0, 2, 8
ORDERS = refs.cardinal.ORDERS
CAP, SECONDS = refs.CAP, refs.SECONDS
RUN = refs.ROOT / "infovqa_unasked_percentage_author_dose_qwen3_20261203"
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "independent_original_infovqa_author_percentage_matched_rival_visibility"
EXACT_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
BARE_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)")
OPTICS = "cpu_infovqa_unasked_percentage_distractor_optics86_20261203"
DOSES = "cpu_infovqa_unasked_percentage_distractor_target_dose86_20261203"
HISTORY = "cpu_infovqa_known_val_against_train_08_23_20261203"
BLIND_PIN = "339c36f1a16b9f8b85dd926386e29dd342fbb605e92b21591a19b49e65a033f0"
PINS = {
    OPTICS: "3612fb3b7a7fddc2cf798437181a2769197da56f44216e67fe3186a275acff21",
    DOSES: "1d61182522b3c6e3907872decd685004f1e654fbdd1ff93a9e83a13082084fa4",
    HISTORY: "9177190c0c9d94081f630c2175427f5bd38fe145c6f4df63cf9211c2f1549aa2",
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


def percent(text, *, optional_symbol=False):
    normalized = unicodedata.normalize("NFKC", text).strip()
    match = EXACT_PCT.fullmatch(normalized)
    if match is None and optional_symbol:
        match = BARE_PCT.fullmatch(normalized)
    if match is None:
        return None
    value = Decimal(match[1])
    return value if 0 <= value <= 100 else None


def view(path):
    from PIL import Image
    from scripts.rres_roi_readout.stroke_filter_prepare import rgb_sha

    with Image.open(path) as source:
        actual = source.convert("RGB")
    return {
        "path": str(path),
        "sha256": sha(path),
        "rgb_sha256": rgb_sha(actual),
        "wh": list(actual.size),
    }


def admission(run, blind):
    for name, pin_id in PINS.items():
        if verify_freeze(run.parent / name) != pin_id:
            raise ValueError(f"Pre-outcome dependency changed: {name}")
    blind_pin = verify_freeze(blind.parent)
    if blind_pin != BLIND_PIN:
        raise ValueError("Use the exact completed authoritative source review")
    review = read(blind)
    decisions = review["decisions"]
    blind_rows = {row["uid"]: row for row in decisions}
    prior = read(run.parent / OPTICS / "report.json")
    doses = read(run.parent / DOSES / "report.json")
    history = read(run.parent / HISTORY / "report.json")
    if (
        len(blind_rows) != 12
        or len(decisions) != 12
        or set(blind_rows) != {row["uid"] for row in prior["cases"]}
        or history["cross_split_match_count"] != 0
    ):
        raise ValueError(
            "Independent review coverage or native whole-VAL identity receipt changed"
        )
    selected = [
        row
        for row in prior["cases"]
        if row["both_gates_passed"] and blind_rows[row["uid"]]["status"] == "approve"
    ]
    if len(selected) != 4 or review["counts"]["approve"] != 4:
        raise ValueError(
            "Expected the exact four independently accepted and optically valid parents"
        )
    for row in selected:
        evidence = blind_rows[row["uid"]]
        target, rival = (
            row["fields"][role]["printed"] for role in ("target", "competitor")
        )
        if (
            percent(evidence["observed_target"]) != percent(target)
            or percent(evidence["observed_rival"]) != percent(rival)
            or evidence["question"] != row["original_question"]
        ):
            raise ValueError(
                "Blindly identified fields or author wording differ from the optical manifest"
            )
    dose_by_uid = {row["uid"]: row for row in doses["items"]}
    return [(row, dose_by_uid[row["uid"]]) for row in selected], blind_pin


def build(selected, expected):
    *cfg, versions = WORKER.initialize(expected)
    _, config, _, torch = cfg
    torch.set_num_threads(4)
    items, receipt = [], []
    for case, dose in selected:
        question = case["original_question"]
        prompt = question + BASE.source_panel.native.factorial.PROMPT_SUFFIX
        target, rival = (
            case["fields"][role]["printed"] for role in ("target", "competitor")
        )
        accepted = {
            percent(text, optional_symbol=True)
            for text in case["original_answer_aliases"]
        }
        if (
            percent(target) is None
            or percent(rival) is None
            or percent(target) == percent(rival)
            or accepted != {percent(target)}
        ):
            raise ValueError(
                "Source words and author aliases must agree on one exact target and one distinct rival"
            )
        whole = view(Path(case["original_context70"]))
        targets = {
            0: dose["target_0_optional_context"],
            2: dose["target_25"],
            8: dose["target_100"],
        }
        for level, order in product(LEVELS, ORDERS):
            entry = {
                "parent": case["parent"],
                "id": f"{case['uid']}/{order}/dose-{level}",
                "prompt": prompt,
                "question": question,
                "expected": target,
                "competitor": rival,
                "dose_eighths": level,
                "image_order": order,
                "original_question_id": case["original_question_id"],
                "original_aliases": case["original_answer_aliases"],
                "arms": {},
            }
            position = 1 if order == "as_registered" else 2
            signatures, receipts, rival_digests = set(), {}, set()
            for arm in ARMS:
                crops = [targets[level], dose["rival_variants"][arm]]
                if position == 2:
                    crops.reverse()
                views = [whole, *crops]
                packet, proof = WORKER.stock_pack_images(
                    [read_rgb(picture) for picture in views],
                    prompt,
                    *cfg,
                    local_visual_k=BASE.LOCAL,
                )
                rope, parts = BASE.visual_positions(packet, proof, cfg)
                slots = [
                    row[0] * row[1] * row[2] // 4 for row in proof["image_grid_thw"]
                ]
                if slots != [70, 8, 8] or proof["actual_visual_k"] != 86:
                    raise ValueError(
                        "All primary slots must share actual stock 70+8+8 geometry"
                    )
                signatures.add(
                    (
                        proof["input_ids_sha256"],
                        proof["cpu_mrope_position_ids_sha256"],
                        rope,
                        parts[0],
                        parts[position],
                    )
                )
                rival_digests.add(parts[3 - position])
                receipts[arm] = proof
                entry["arms"][arm] = {"views": views}
            if len(signatures) != 1 or len(rival_digests) != 3:
                raise ValueError(
                    "The contrast changed target/context or distinct rival arms did not reach BF16"
                )
            items.append(entry)
            receipt.append({"id": entry["id"], "arms": receipts})
    if torch.cuda.is_initialized():
        raise ValueError("Preflight must remain CPU-only")
    return items, receipt, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    freeze = verify_freeze(run)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    m, p, stage = (read(path) for path in (mp, pp, sp))
    items = m["items"]
    parents = {row["parent"] for row in items}
    counts = {"qa": 18 * len(parents), "gate": 4}
    roster = Counter(
        (row["parent"], row["image_order"], row["dose_eighths"]) for row in items
    )
    if (
        m["study_kind"] != STUDY
        or stage["study_kind"] != STUDY
        or m["training"]
        or stage["training"]
        or stage["expected_counts"] != counts
        or stage["gate_fixtures"] != refs.gates(items)
        or stage["max_new_tokens"] != CAP
        or stage["post_load_seconds"] != SECONDS
        or stage["image_slots"] != 3
        or tuple(stage["local_visual_k"]) != BASE.LOCAL
        or tuple(stage["arms"]) != ARMS
        or roster != Counter(product(parents, ORDERS, LEVELS))
        or not 1 <= len(parents) <= 4
        or p["cpu_packs"] != counts["qa"]
        or p["model_weights_loaded"]
        or p["gpu_requests"]
        or [row["id"] for row in items] != [row["id"] for row in p["rows"]]
        or sha(mp) != stage["manifest_sha256"]
        or sha(pp) != stage["processor_report_sha256"]
        or m["blind_freeze_sha256"] != stage["preparation_freeze_sha256"]
    ):
        raise ValueError("The prospective original-question author-Q panel changed")
    return freeze, stage, items, p, ()


def freeze(run, blind):
    if run.exists():
        raise FileExistsError(run)
    selected, review_pin = admission(run, blind)
    template = run.parent / refs.RUN.name
    template_pin, _, _, expected, _ = refs.panel(template)
    items, rows, versions, indexes = build(selected, expected)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (
        run / name for name in ("manifest.json", "processor.json", "stage.json")
    )
    counts = {"qa": len(items) * len(ARMS), "gate": 4}
    save(
        mp,
        {
            "study_kind": STUDY,
            "training": False,
            "blind_freeze_sha256": review_pin,
            "scope": "Only independent source-blind acceptance and both optical gates determine admission. "
            "Same fixed images, original verbatim question, both orders, target at 0%, 25%, 100%. "
            "Within a dose only the rival digit RGB changes across low, real and signed matched shuffle.",
            "primary": "Anchored entire answer percent numeral. Both controls equal the exact target and "
            "true rival restoration yields the prespecified rival percent coefficient.",
            "bare_percent_sensitivity": "Permit an omitted percent sign on the whole answer, never extra prose.",
            "eligible_model_outcomes_consulted": 0,
            "items": items,
        },
    )
    save(
        pp,
        {
            "rows": rows,
            "cpu_packs": counts["qa"],
            "runtime": versions,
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
            "expected_counts": counts,
            "arms": ARMS,
            "image_slots": 3,
            "local_visual_k": BASE.LOCAL,
            "gate_fixtures": refs.gates(items),
            "max_new_tokens": CAP,
            "post_load_seconds": SECONDS,
            "manifest_sha256": sha(mp),
            "processor_report_sha256": sha(pp),
            "preparation_freeze_sha256": review_pin,
            "stock_template_freeze_sha256": template_pin,
        },
    )
    snapshot = run / "snapshot"
    copytree(template / "snapshot", snapshot)
    copy2(__file__, snapshot / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name)
    pins = {
        row["path"]: row
        for row in read(template / "freeze.json")["files"]
        if Path(row["path"]).is_relative_to(WORKER.qwen3.MODEL)
        or "/site-packages/" in row["path"]
    }
    assets = {
        Path(spec["path"])
        for item in items
        for arm in ARMS
        for spec in item["arms"][arm]["views"]
    }
    history = {
        run.parent / name / document
        for name in PINS
        for document in ("freeze.json", "report.json")
    }
    dependency = {
        mp,
        pp,
        sp,
        blind,
        blind.parent / "freeze.json",
        template / "freeze.json",
        *assets,
        *history,
        *(path for path in snapshot.rglob("*") if path.is_file()),
    }
    pins.update((str(path), pin(path)) for path in dependency)
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest, *_ = panel(run)
    work = snapshot / "Qwen_vl"
    subprocess.run(
        command(run, "cpu-entrance"),
        cwd=work,
        env=dict(environment(work), CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    print(
        f"{digest}: replayed all {counts['qa']} author-Q packets plus 4 gates registered",
        flush=True,
    )


def classify(answer, target, rival, optional_symbol):
    if answer["truncated"]:
        return "cap"
    if not answer["answer"].strip():
        return "empty"
    value = percent(answer["answer"], optional_symbol=optional_symbol)
    if value is None:
        return "unparsed"
    return (
        "own"
        if value == target
        else "other_slot"
        if value == rival
        else "other_numeric"
    )


def score(items, results, optional_symbol):
    rows = []
    for item in items:
        answers = results[item["id"]]
        target, rival = [percent(item[field]) for field in ("expected", "competitor")]
        rows.append(
            {
                **{key: value for key, value in item.items() if key != "arms"},
                "answers": {arm: answers[arm]["answer"] for arm in ARMS},
                "classification": {
                    arm: classify(answers[arm], target, rival, optional_symbol)
                    for arm in ARMS
                },
            }
        )
    summary = {}
    for level in LEVELS:
        cases = [row for row in rows if row["dose_eighths"] == level]
        witnesses = defaultdict(set)
        for row in cases:
            group = row["classification"]
            if group[LOW] == group[SHAM] == "own" and group[REAL] == "other_slot":
                witnesses[row["parent"]].add(row["image_order"])
        summary[str(level)] = {
            "all_orders": refs.summarize(cases),
            "by_order": {
                order: refs.summarize(
                    [case for case in cases if case["image_order"] == order]
                )
                for order in ORDERS
            },
            "both_orders_strict_parent_ids": sorted(
                parent for parent, orders in witnesses.items() if orders == set(ORDERS)
            ),
        }
    return summary, rows


def report(run):
    with patch.object(WORKER.qwen3, "CAP", CAP):
        items, results, _, _, receipt = BASE.auditor.audit(
            run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW
        )
    exact, rows = score(items, results, optional_symbol=False)
    numeric, sensitivities = score(items, results, optional_symbol=True)
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(
        target,
        {
            "audit": receipt,
            "literal_percent": exact,
            "bare_percentage_sensitivity": numeric,
            "rows": [
                {**row, "bare_percentage_classification": other["classification"]}
                for row, other in zip(rows, sensitivities, strict=True)
            ],
        },
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    cli.add_argument("--blind-review", type=Path)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("freeze-only", "cpu-entrance", "worker", "report", "start-frozen"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.blind_review.resolve(strict=True))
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
            "Independent InfoVQA original percent questions under matched source visibility",
            post_load_seconds=SECONDS,
        )


if __name__ == "__main__":
    main()
