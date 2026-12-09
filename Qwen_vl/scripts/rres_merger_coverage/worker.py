"""Compare coverage operators on the same stock B donor and A receiver."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import traceback
from unittest.mock import patch

from scripts.rres_merger_coverage import operator
from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("N", "P", "U", "S")
EXPECTED = {"gate": 8, "qa": 1220}
CROSSOVER_COUNTS = {"gate": 12, "qa": 1220}
REQUESTED_ROW_TOLERANCE = 1e-5
FIXED = (*crossover.DESTINATION_FIELDS, *crossover.DONOR_FIELDS, "map_sha256",
         "donor_source_sha256", "receiver_source_sha256", "prompt_tokens")
N_REPLAY = ("answer", "token_ids", "generated_tokens", "truncated", "step_logits_sha256", "first_logits_sha256",
            "consumed_features_sha256", "mapped_features_sha256", "decode_position_ids_sha256", "final_cache_length")


def geometry_sha(geometry):
    return sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def crossover_rows(directory, items, gate_ids, inputs):
    old = read(directory / "status.json")
    qualification = read(directory / "gpu_gates.json")
    if (old["stage"] != "complete" or old["counts"] != CROSSOVER_COUNTS
            or old["max_new_tokens"] != crossover.CAP or old["completed_parents"] != len(items)
            or old["gates"] != gate_ids or qualification["passed"] is not True
            or qualification["expected_count"] != CROSSOVER_COUNTS["gate"]
            or any(old[key] != expected for key, expected in inputs.items())):
        raise ValueError("Expected the completed predecessor crossover with the same inputs and two fixtures")
    wanted = {("qa", item["id"]) for item in items} | {("gate", uid) for uid in gate_ids}
    refs = {}
    with (directory / "requests.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["arm"] != "BA":
                continue
            key = (row["kind"], row["id"])
            if (key not in wanted or key in refs or row["status"] != "complete" or row["truncated"]
                    or row["vision_calls"] != 1 or row["image_feature_calls"] != 1
                    or any(not row[field] or not all(row[field].values()) for field in
                           ("runtime_integrity", "reference_checks", "interface_checks"))):
                raise ValueError(f"Unqualified nearest-neighbor reference: {key}")
            refs[key] = row
    if refs.keys() != wanted:
        raise ValueError("Predecessor BA does not cover all planned QA and gate IDs")
    for item in items:
        row = refs["qa", item["id"]]
        if (row["parent"] != item["parent"] or row["map_sha256"] != crossover.map_sha(item["maps"]["BA"])
                or row["receiver_grid_thw"] != [item["views"]["A"]["grid"]]
                or row["donor_grid_thw"] != [item["views"]["B"]["grid"]]):
            raise ValueError(f"Predecessor BA does not match this input geometry: {item['id']}")
    return refs


def prepare_plans(items):
    shapes, plans = {}, {}
    for item in items:
        donor, receiver = (tuple(item["views"][side]["grid"]) for side in "BA")
        key = (donor, receiver)
        if key not in shapes:
            plan = operator.prepare(donor, receiver)
            shapes[key] = (plan, geometry_sha(plan.geometry))
        plan, digest = shapes[key]
        support = {index for row in plan.support_indices for index in row}
        if (list(plan.nearest) != item["maps"]["BA"] or len(set(plan.nearest)) != len(plan.nearest)
                or support != set(range(item["views"]["B"]["k"]))
                or not plan.geometry["p_u_identical_positive_support"]
                or not plan.geometry["weighted_source_coverage_complete"]):
            raise ValueError(f"Expected the frozen one-to-one carrier and complete P/U support: {item['id']}")
        plans[item["id"]] = (plan, digest)
    return plans


def check_operator(row, nearest_digest):
    diag = row["operator"]
    geometry = diag["geometry"]
    weights = (diag["applied_weights_sha256"], diag["applied_indices_sha256"])
    weights_valid = (weights == (None, None) and diag["applied_weight_shape"] is None if row["arm"] == "N" else
                     all(isinstance(digest, str) and len(digest) == 64 for digest in weights)
                     and diag["applied_weight_shape"] == [geometry["receiver_k"], geometry["positive_support_max"]])
    return {
        "correct_operation": diag["arm"] == row["arm"] and row["operator_geometry_sha256"] == geometry_sha(diag["geometry"]),
        "carrier_indices": row["map_sha256"] == nearest_digest,
        "hook_consumed_exact_output": row["operator_output_sha256"] == row["mapped_features_sha256"] == row["consumed_features_sha256"],
        "weights_audited": weights_valid,
        "finite_dose": all(math.isfinite(diag[key]) and diag[key] >= 0 for key in ("fp32_delta_rms", "actual_delta_rms")),
        "finite_output": row["operator_output_finite"],
        "nearest_zero_dose": row["arm"] != "N" or (diag["fp32_delta_rms"] == diag["actual_delta_rms"] == 0
                                                    and diag["actual_nonzero_rows"] == diag["actual_nonzero_values"] == 0),
    }


def dose_checks(diag):
    dose = diag["actual_delta_rms"]
    result = {"usable_positive_rms": dose > 0, "s_bf16_global_relative_error": None,
              "s_bf16_global_within_one_percent": None, "s_nominal_row_max_relative_error": None,
              "s_nominal_row_within_tolerance": None}
    if diag["arm"] == "S":
        area = diag["p_actual_delta_rms"]
        error = abs(dose / area - 1) if area > 0 else None
        row_error = diag["s_nominal_max_row_relative_error"]
        result.update(s_bf16_global_relative_error=error,
                      s_bf16_global_within_one_percent=(dose == 0 if error is None else error <= operator.S_DOSE_TOLERANCE),
                      s_nominal_row_max_relative_error=row_error,
                      s_nominal_row_within_tolerance=math.isfinite(row_error) and row_error <= REQUESTED_ROW_TOLERANCE)
    return result


def fixed_receipt(rows):
    nearest = rows["N"]
    p, u, s = (rows[arm]["operator"] for arm in ARMS[1:])
    receipt = {f"{arm}_fixed_interface": crossover.compare(rows[arm], nearest, FIXED) for arm in ARMS[1:]}
    receipt["operator_receipts"] = {
        "one_plan": len({row["operator_geometry_sha256"] for row in rows.values()}) == 1,
        "shift_uses_live_area_dose": s["p_actual_delta_rms"] == p["actual_delta_rms"],
        "same_live_overlap_support": p["applied_indices_sha256"] == u["applied_indices_sha256"] == s["applied_indices_sha256"],
        "same_live_area_weights": p["applied_weights_sha256"] == s["applied_weights_sha256"],
        "expected_uniform_weight_identity": (p["applied_weights_sha256"] == u["applied_weights_sha256"])
                                            == p["geometry"]["p_u_equal_weights_all_rows"],
    }
    return receipt


class Study(crossover.Study):
    def __init__(self, engine, run, refs, previous, plans, seconds):
        super().__init__(engine, run, refs, seconds)
        self.previous = previous
        self.plans = plans

    def invoke(self, item, arm, kind):
        engine, torch = self.engine, self.engine.torch
        core = engine.model.model
        original = core.get_image_features
        plan, digest = self.plans[item["id"]]
        actual = {}

        def cover(pixel_values, image_grid_thw=None):
            if actual:
                raise ValueError("Coverage operator was called a second time")
            features = original(pixel_values, image_grid_thw)
            mapped, diagnostic = operator.apply(features, plan, arm)
            indices = torch.as_tensor(plan.nearest, device=features.device, dtype=torch.long)
            if (mapped.shape != (len(plan.nearest), features.shape[1]) or mapped.dtype != features.dtype
                    or mapped.device != features.device or diagnostic["geometry"] != plan.geometry):
                raise ValueError("Coverage output differs from the frozen map or native feature contract")
            actual.update(operator=diagnostic, operator_output_sha256=tensor_sha(mapped, torch),
                          operator_output_finite=bool(torch.isfinite(mapped).all()))
            if arm == "N":
                if not torch.equal(mapped, features.index_select(0, indices)):
                    raise ValueError("Nearest coverage did not reproduce the original gather")
                return features
            # The original crossover gathers these distinct BA rows immediately.
            # Fill those carrier rows with the new K_A output without changing
            # the true B vision output, which the existing audit hook observes.
            return torch.index_copy(features, 0, indices, mapped)

        with patch.object(core, "get_image_features", new=cover):
            row = super().invoke(item, "BA", kind)
        if not actual:
            raise RuntimeError("The B donor never crossed the coverage operator")
        row.update(arm=arm, **actual, operator_geometry_sha256=digest)
        previous = self.previous[kind, item["id"]]
        fixed = (*FIXED, "map_indices") if kind == "gate" else FIXED
        anchor = crossover.compare(row, previous, fixed)
        if arm == "N":
            anchor.update(crossover.compare(row, previous, N_REPLAY))
        row["crossover_checks"] = anchor
        row["operator_checks"] = check_operator(row, crossover.map_sha(plan.nearest))
        row["dose_checks"] = dose_checks(row["operator"])
        return row

    def call(self, item, arm, kind):
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind}
        try:
            row.update(self.invoke(item, arm, kind))
            failed = [f"{key}.{name}" for key in ("reference_checks", "interface_checks", "crossover_checks", "operator_checks")
                      for name, passed in row[key].items() if not passed]
            if failed:
                raise RuntimeError(f"Coverage witness failed at {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids):
        report = {"passed": False, "expected_count": EXPECTED["gate"], "comparisons": {}, "dose_diagnostics": {}}
        for item in items:
            if item["id"] not in gate_ids:
                continue
            rows = {arm: self.call(item, arm, "gate") for arm in ARMS}
            checks = fixed_receipt(rows)
            checks["nearest_replays_prior"] = rows["N"]["crossover_checks"]
            report["comparisons"][item["id"]] = checks
            report["dose_diagnostics"][item["id"]] = {arm: rows[arm]["dose_checks"] for arm in ARMS}
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (len(report["comparisons"]) == 2 and self.counts["gate"] == EXPECTED["gate"]
                            and all(all(values.values()) for fixture in report["comparisons"].values()
                                    for values in fixture.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Coverage gates did not pass the real stock BA and matched-interface checks")


def cpu_preflight(args, run, setup, items, gate_ids, refs, plans):
    processor = crossover.load_cpu_processor(args.model, args.upstream)
    from qwen_vl_utils import process_vision_info
    import torch

    crossover.prompt_witnesses(processor, items, refs)
    fixture_packs, fixture_operators = {}, {}
    for item in items:
        uid = item["id"]
        if uid not in gate_ids:
            continue
        fixture_packs[uid] = {}
        for side, view in item["views"].items():
            batch = crossover.pack(processor, process_vision_info, view, item["prompt"])
            digest = tensor_sha(batch.pixel_values.to(dtype=torch.bfloat16), torch)
            if digest != refs[uid, side]["packed_pixels_sha256"]:
                raise ValueError(f"Fixture stock input differs from frozen A/B0: {uid}/{side}")
            fixture_packs[uid][side] = digest
        plan, digest = plans[uid]
        generator = torch.Generator(device="cpu").manual_seed(20261202)
        donor = torch.randn((item["views"]["B"]["k"], 16), generator=generator).bfloat16()
        outcomes = {}
        with torch.inference_mode():
            for arm in ARMS:
                target, receipt = operator.apply(donor, plan, arm)
                if (target.shape != (item["views"]["A"]["k"], 16) or target.dtype != donor.dtype
                        or geometry_sha(receipt["geometry"]) != digest or not torch.isfinite(target).all()):
                    raise ValueError(f"CPU shape, plan or finite check failed: {uid}/{arm}")
                if arm == "N" and not torch.equal(target, donor[list(plan.nearest)]):
                    raise ValueError(f"CPU nearest did not preserve prior carrier: {uid}")
                outcomes[arm] = {"sha256": tensor_sha(target, torch), "operator": receipt}
        fixture_operators[uid] = outcomes
    save(run / "worker_preflight.json", {**setup, "fixture_packs": fixture_packs,
                                          "fixture_operators": fixture_operators, "prompt_witnesses": len(refs),
                                          "plan_geometry_sha256": {uid: digest for uid, (_, digest) in plans.items()},
                                          "model_weights_loaded": False, "gpu_launched": False})
    print(f"Coverage CPU preflight passed for {len(items)} parents and {len(refs)} A/B tokenizations", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "reference", "crossover", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=2700)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    run = args.run_dir.resolve()
    manifest, geometry, reference, earlier = (path.resolve(strict=True) for path in
                                               (args.manifest, args.geometry, args.reference, args.crossover))
    items, gate_ids = crossover.prepare(manifest, geometry)
    inputs = {"manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry),
              "reference_requests_sha256": sha(reference / "requests.jsonl")}
    refs = crossover.read_reference(reference, inputs["manifest_sha256"], items)
    previous = crossover_rows(earlier, items, gate_ids, inputs)
    plans = prepare_plans(items)
    setup = {**inputs, "manifest": str(manifest), "geometry": str(geometry), "reference": str(reference),
             "crossover": str(earlier), "crossover_requests_sha256": sha(earlier / "requests.jsonl"),
             "operator_sha256": sha(operator.__file__), "parents": len(items), "gates": gate_ids,
             "arms": list(ARMS), "gate_arms": list(ARMS),
             "expected_counts": EXPECTED, "seconds": args.seconds, "max_new_tokens": crossover.CAP}
    run.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        cpu_preflight(args, run, setup, items, gate_ids, refs, plans)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh inference run: {run}")
    preflight = read(run / "worker_preflight.json")
    frozen_fields = (*inputs, "operator_sha256", "crossover_requests_sha256", "gates", "expected_counts")
    if (any(preflight[field] != setup[field] for field in frozen_fields)
            or preflight["plan_geometry_sha256"] != {uid: digest for uid, (_, digest) in plans.items()}):
        raise ValueError("The coverage launch inputs differ from the archived preflight")
    status(run, "loading", **setup, counts={})
    study, completed = None, 0
    try:
        engine = crossover.Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        crossover.prompt_witnesses(engine.processor, items, refs)
        study = Study(engine, run, refs, previous, plans, args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            rows = {arm: study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift]}
            if not all(all(values.values()) for values in fixed_receipt(rows).values()):
                raise RuntimeError(f"Coverage fixed-interface comparison failed: {item['id']}")
            completed += 1
            if completed % 8 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"Coverage completed {completed}/{len(items)} parents", flush=True)
        if dict(study.counts) != EXPECTED:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
