"""Freeze and score the two unasked author-question panels at the parent level."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import (
    infovqa_followup24_author_dose_qwen3_run as followup,
)
from scripts.rres_roi_readout import (
    infovqa_unasked_percentage_author_dose_qwen3_run as original,
)
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = original.RUN.with_name("cpu_infovqa_author_percentage_joint_score_20261203")
PANELS = (
    (
        "first_four",
        original,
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
LEVELS, ORDERS, ARMS = original.LEVELS, original.ORDERS, original.ARMS
LOW, REAL, SHAM = ARMS
SEED = 20261203
N_BOOTSTRAP = 10000


def load_inputs():
    parents = {}
    digests, runtimes = {}, []
    strata = read(followup.RUN / "strata.json")
    all_rasters = set()
    for name, module, count, expected_sha in PANELS:
        digest, stage, items, packed, _ = module.panel(module.RUN)
        if (
            digest != expected_sha
            or stage["training"]
            or stage["expected_counts"]
            != {
                "qa": count * len(LEVELS) * len(ORDERS) * len(ARMS),
                "gate": 4,
            }
        ):
            raise ValueError(f"Unregistered evaluation panel {name}")
        keys = {
            (row["parent"], row["dose_eighths"], row["image_order"]) for row in items
        }
        cohort = {row["parent"] for row in items}
        if (
            keys != set(product(cohort, LEVELS, ORDERS))
            or len(items) != len(keys)
            or len(cohort) != count
        ):
            raise ValueError("Every parent needs both orders and every frozen dose")
        strata_key = "first_four_reference" if name == "first_four" else name
        registered_strata = {row["parent"]: row for row in strata[strata_key]}
        if cohort != registered_strata.keys() or cohort & parents.keys():
            raise ValueError(
                "Both panels must use disjoint, fully registered parent pages"
            )
        by_case = {row["id"]: row["arms"] for row in packed["rows"]}
        source_hashes = defaultdict(set)
        prompts = defaultdict(set)
        for item in items:
            key = item["parent"]
            prompts[key].add(
                tuple(
                    item[field]
                    for field in (
                        "prompt",
                        "question",
                        "expected",
                        "competitor",
                        "original_question_id",
                    )
                )
            )
            for arm in ARMS:
                p = by_case[item["id"]][arm]
                if p["actual_visual_k"] != 86 or p["image_slots"] != 3:
                    raise ValueError(
                        f"Non-matching actual visual budget at {item['id']}/{arm}"
                    )
                source_hashes[key].add(p["rgb_sha256"][0])
        if any(
            len(values) != 1 for values in (*source_hashes.values(), *prompts.values())
        ):
            raise ValueError(
                "The whole-page context and original question must be fixed within parent"
            )
        rasters = set().union(*source_hashes.values())
        if len(rasters) != count or all_rasters & rasters:
            raise ValueError(
                "Whole-page pixels are duplicated across independent parents"
            )
        all_rasters |= rasters
        for key, provenance in registered_strata.items():
            parents[key] = {
                "cohort": name,
                "original_question_id": provenance["original_question_id"],
                "low_local_ocr_stratum": provenance["low_local_ocr_stratum"],
                "elliptical_original_question": provenance[
                    "elliptical_original_question"
                ],
            }
        digests[name] = digest
        runtimes.append(packed["runtime"])
    if runtimes[0] != runtimes[1]:
        raise ValueError(
            "The two panels must share the stock processor and model configuration"
        )
    return parents, digests


def register(out):
    parents, inputs = load_inputs()
    if any(
        (module.RUN / "analysis/report.json").is_file() for _, module, _, _ in PANELS
    ):
        raise RuntimeError(
            "The combined statistical protocol must be frozen before either scored output"
        )
    out.mkdir(exist_ok=False)
    protocol = out / "protocol.json"
    save(
        protocol,
        {
            "panels": inputs,
            "registered_parents": parents,
            "training": False,
            "primary": "0% target dose, literal percentage. Among orders where low and matched shuffle both answer the original question correctly, count true rival restorations whose answers equal the registered rival. Count parent events with either order and with both orders, with corresponding denominators.",
            "net_accuracy": "True minus low and true minus shuffle over every eligible original question and both registered orders, weighting each independent parent equally.",
            "secondary": "25/100% target dose, bare-numeric sensitivity, cohort, low-local OCR readability, and no-elliptical sensitivity. Retain empty/invalid/capped rows as distinct errors.",
            "uncertainty": "Descriptive percentile bootstrap by parent with both orders kept together. If no event, also show the one-sided 95% exact binomial upper rate for an exchangeable qualified parent population.",
            "bootstrap_seed": SEED,
            "bootstrap_replicates": N_BOOTSTRAP,
            "outcomes_accessed_for_protocol": False,
        },
    )
    files = [
        protocol,
        Path(copy2(__file__, out / Path(__file__).name)),
        followup.RUN / "strata.json",
    ]
    files.extend(module.RUN / "freeze.json" for _, module, _, _ in PANELS)
    save(out / "freeze.json", {"files": [pin(path) for path in files]})
    print(verify_freeze(out), flush=True)


def accuracy_delta(parents, control, rng):
    effects = np.asarray(
        [
            sum(
                (row[REAL] == "own") - (row[control] == "own")
                for row in orders.values()
            )
            / len(orders)
            for orders in parents.values()
        ]
    )
    samples = effects[
        rng.integers(0, len(effects), size=(N_BOOTSTRAP, len(effects)))
    ].mean(axis=1)
    return {
        "net_accuracy_delta_pp": 100 * float(effects.mean()),
        "parent_bootstrap_95_pp": (100 * np.quantile(samples, [0.025, 0.975])).tolist(),
    }


def reduce_cells(rows, key, rng):
    parents = defaultdict(dict)
    arm_counts = {arm: Counter() for arm in ARMS}
    for row in rows:
        result = row[key]
        previous = parents[row["parent"]]
        if row["image_order"] in previous:
            raise ValueError("Duplicate order in a parent dose summary")
        previous[row["image_order"]] = result
        for arm in ARMS:
            arm_counts[arm][result[arm]] += 1
    opportunities, witnesses = Counter(), Counter()
    per_order = {order: Counter() for order in ORDERS}
    for parent, orders in parents.items():
        if orders.keys() != set(ORDERS):
            raise ValueError("Paired statistics require both orders")
        for order, row in orders.items():
            if row[LOW] == row[SHAM] == "own":
                opportunities[parent] += 1
                per_order[order]["both_controls_correct"] += 1
                if row[REAL] == "other_slot":
                    witnesses[parent] += 1
                    per_order[order]["strict_correct_to_rival"] += 1
    both_opportunity = sorted(p for p, n in opportunities.items() if n == 2)
    both_event = sorted(p for p, n in witnesses.items() if n == 2)
    return {
        "parents": len(parents),
        "orders": len(rows),
        "arm_counts": arm_counts,
        "both_controls_correct_orders": sum(opportunities.values()),
        "strict_correct_to_rival_orders": sum(witnesses.values()),
        "opportunity_parents_any_order": sorted(opportunities),
        "strict_parents_any_order": sorted(witnesses),
        "opportunity_parents_both_orders": both_opportunity,
        "strict_parents_both_orders": both_event,
        "zero_event_binomial_upper_95_any_order": (
            1 - 0.05 ** (1 / len(opportunities))
            if opportunities and not witnesses
            else None
        ),
        "zero_event_binomial_upper_95_both_orders": (
            1 - 0.05 ** (1 / len(both_opportunity))
            if both_opportunity and not both_event
            else None
        ),
        "per_order": per_order,
        "accuracy_delta_by_control": {
            arm: accuracy_delta(parents, arm, rng) for arm in (LOW, SHAM)
        }
        if parents
        else {},
    }


def score(out):
    digest = verify_freeze(out)
    if sha(Path(__file__)) != sha(out / Path(__file__).name):
        raise ValueError("Use the identical script frozen before scoring")
    parents, inputs = load_inputs()
    protocol = read(out / "protocol.json")
    if protocol["registered_parents"] != parents or protocol["panels"] != inputs:
        raise ValueError("Frozen parent makeup or run identity has changed")
    rows, receipts, outputs = [], {}, []
    for name, module, _, _ in PANELS:
        run = module.RUN
        report = run / "analysis/report.json"
        saved = read(report)
        with patch.object(original.WORKER.qwen3, "CAP", original.CAP):
            items, qa, _, _, audit = original.BASE.auditor.audit(
                run,
                panel_loader=module.panel,
                require_untruncated=False,
                layout_reference_arm=LOW,
            )
        literal, main_rows = original.score(items, qa, optional_symbol=False)
        bare, alt_rows = original.score(items, qa, optional_symbol=True)
        combined = [
            {**row, "bare_percentage_classification": other["classification"]}
            for row, other in zip(main_rows, alt_rows, strict=True)
        ]
        if (
            saved["audit"] != audit
            or saved["literal_percent"] != literal
            or saved["bare_percentage_sensitivity"] != bare
            or saved["rows"] != combined
        ):
            raise ValueError(f"Independent terminal replay disagrees with {name}")
        receipts[name] = audit
        rows.extend({**row, **parents[row["parent"]]} for row in combined)
        outputs.extend(
            (
                report,
                run / "requests.jsonl",
                run / "status.json",
                run / "gpu_gates.json",
            )
        )
    groups = {
        "all": rows,
        "no_elliptical": [r for r in rows if not r["elliptical_original_question"]],
    }
    for cohort in sorted({row["cohort"] for row in parents.values()}):
        groups[cohort] = [row for row in rows if row["cohort"] == cohort]
    for label in sorted({row["low_local_ocr_stratum"] for row in parents.values()}):
        groups[label] = [row for row in rows if row["low_local_ocr_stratum"] == label]
    rng = np.random.default_rng(SEED)
    summary = {
        name: {
            str(level): {
                "literal_percent": reduce_cells(cases, "classification", rng),
                "bare_percentage_sensitivity": reduce_cells(
                    cases, "bare_percentage_classification", rng
                ),
            }
            for level in LEVELS
            for cases in [[row for row in selected if row["dose_eighths"] == level]]
        }
        for name, selected in groups.items()
    }
    stage = out / "scoring"
    stage.mkdir(exist_ok=False)
    path = stage / "report.json"
    save(
        path,
        {
            "protocol_freeze": digest,
            "audits": receipts,
            "summary": summary,
            "rows": rows,
        },
    )
    save(
        stage / "freeze.json",
        {"files": [pin(p) for p in (path, out / "freeze.json", *outputs)]},
    )
    print(verify_freeze(stage), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "score"))
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    (register if args.mode == "register" else score)(args.out.resolve())
