"""Control the first global vision block and read every donor on the native B layout."""

from argparse import ArgumentParser
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
import traceback

from scripts.rres_first_global import attention, cohorts
from scripts.rres_merger_crossover import worker as crossover
from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status


ARMS = ("A_local", "B_local")
GATE_ARMS = ("A_global", "B_global", *ARMS)
EXPECTED = {"gate": 8, "qa": 610}
CROSSOVER_COUNTS = {"gate": 12, "qa": 1220}
GROUPS = ("neither", "native_only", "dense_only", "both")
CROSSOVER_ARM = {"A": "AB", "B": "BB"}
WINDOW_PX = 112
DONOR_INGRESS = tuple(key for key in crossover.DONOR_FIELDS if key != "donor_features_sha256")
FIXED = (*crossover.DESTINATION_FIELDS, *DONOR_INGRESS, "map_sha256", "donor_source_sha256",
         "receiver_source_sha256", "prompt_tokens")
GLOBAL_REPLAY = ("donor_features_sha256", "consumed_features_sha256", "mapped_features_sha256", "first_logits_sha256",
                 "step_logits_sha256", "answer", "token_ids", "generated_tokens", "truncated", "final_cache_length",
                 "decode_position_ids_sha256")
ALTERED_REFERENCE_OUTCOMES = ("donor_features", "first_logits_sha256", "answer", "token_ids", "generated_tokens",
                              "final_cache_length")


def read_cohorts(manifest, path):
    stored = read(path)
    if (stored["manifest_sha256"] != sha(manifest) or stored["window_size_px"] != WINDOW_PX
            or stored["implementation_sha256"] != sha(cohorts.__file__)):
        raise ValueError("Window cohorts are not bound to the requested manifest and window size")
    rows = [{"id": item["id"], "parent": item["parent"], "stratum": item["stratum"],
             "group": cohorts.classify(item, window=WINDOW_PX)} for item in read(manifest)["items"]]
    counts = Counter(row["group"] for row in rows)
    fixtures = [next(row["id"] for row in rows if row["group"] == name) for name in ("native_only", "dense_only")]
    if (len(rows) != crossover.PARENTS or set(counts) != set(GROUPS) or rows != stored["items"]
            or dict(counts) != stored["counts"] or fixtures != stored["gates"]):
        raise ValueError("The archived cohorts do not match the fence and first discordant fixtures")
    return fixtures, dict(counts)


def old_globals(directory, items, bindings):
    terminal = read(directory / "status.json")
    gates = read(directory / "gpu_gates.json")
    if (terminal["stage"] != "complete" or terminal["counts"] != CROSSOVER_COUNTS
            or terminal["max_new_tokens"] != crossover.CAP or terminal["completed_parents"] != len(items)
            or gates["passed"] is not True or any(terminal[key] != value for key, value in bindings.items())):
        raise ValueError("Expected the complete crossover on these exact inputs")
    arms = {arm: side for side, arm in CROSSOVER_ARM.items()}
    history = {}
    with (directory / "requests.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] != "qa" or row["arm"] not in arms:
                continue
            key = row["id"], arms[row["arm"]]
            if (key in history or row["status"] != "complete" or row["truncated"] or not row["token_ids"]
                    or row["vision_calls"] != 1 or len(row["step_logits_sha256"]) != row["generated_tokens"]
                    or any(not row[field] or not all(row[field].values()) for field in
                           ("runtime_integrity", "interface_checks", "reference_checks"))):
                raise ValueError(f"Invalid predecessor global row: {key}")
            history[key] = row
    if history.keys() != {(item["id"], side) for item in items for side in "AB"}:
        raise ValueError("Predecessor AB/BB rows do not cover the full frozen roster")
    for item in items:
        views, uid = item["views"], item["id"]
        a, b = (history[uid, side] for side in "AB")
        if not all(crossover.compare(a, b, crossover.DESTINATION_FIELDS).values()):
            raise ValueError(f"Predecessor AB and BB used different B layouts: {uid}")
        for side, row in zip("AB", (a, b), strict=True):
            if (row["parent"] != item["parent"] or row["donor_grid_thw"] != [views[side]["grid"]]
                    or row["receiver_grid_thw"] != [views["B"]["grid"]]
                    or row["map_sha256"] != crossover.map_sha(item["maps"][CROSSOVER_ARM[side]])):
                raise ValueError(f"Predecessor has incorrect source or map: {uid}/{side}")
    return history


def window_offsets(grid):
    temporal, patch_h, patch_w = grid
    if temporal != 1 or patch_h % 2 or patch_w % 2:
        raise ValueError(f"Expected the stock single-image Qwen patch geometry: {grid}")
    h, w = patch_h // 2, patch_w // 2
    window = WINDOW_PX // 28
    # Qwen keeps one trailing padded window when an axis is exactly divisible.
    size_h = [max(0, min(window, h - y)) for y in range(0, h + 1, window)]
    size_w = [max(0, min(window, w - x)) for x in range(0, w + 1, window)]
    return list(accumulate((4 * dy * dx for dy in size_h for dx in size_w), initial=0))


def mask_checks(row, grid, previous, local):
    expected = window_offsets(grid)
    native = list(dict.fromkeys(expected))
    global_offsets = [0, expected[-1]]
    receipt = row["attention"]
    checks = {
        "selected_layer_and_mode": receipt["block_index"] == 7 and receipt["local"] is local,
        "one_native_window_schedule_and_attention": receipt["window_calls"] == receipt["block_calls"] == 1,
        "frozen_native_windows": receipt["native_window_offsets"] == expected and len(native) > 2,
        "stock_full_interval": receipt["stock_global_offsets"] == global_offsets,
        "intended_attention_offsets": receipt["applied_attention_offsets"] == (native if local else global_offsets),
        "donor_patch_count": receipt["window_rows"] == row["donor_k"] and expected[-1] == 4 * row["donor_k"],
        "language_consumed_exact_transported_feature": row["consumed_features_sha256"] == row["mapped_features_sha256"],
    }
    if local:
        checks.update(visual_output_changed=row["donor_features_sha256"] != previous["donor_features_sha256"],
                      consumed_visual_changed=row["consumed_features_sha256"] != previous["consumed_features_sha256"])
    return checks


class Study(crossover.Study):
    def __init__(self, engine, run, refs, history, seconds):
        super().__init__(engine, run, refs, seconds)
        self.history = history

    def invoke(self, item, arm, kind):
        side, mode = arm.split("_")
        local = mode == "local"
        previous = self.history[item["id"], side]
        old_arm = CROSSOVER_ARM[side]
        visual = self.engine.model.model.visual
        # Use identical natural decoding for gate replays and for QA. The historic
        # controls are full natural outputs, including all realized logit steps.
        with attention.first_global_window_mask(visual, local=local) as receipt:
            row = super().invoke(item, old_arm, "qa")
        row.update(arm=arm, attention=receipt)
        if kind == "gate":
            row["map_indices"] = item["maps"][old_arm]
        if local:
            row["altered_reference_outcome_checks"] = {key: row["reference_checks"].pop(key)
                                                        for key in ALTERED_REFERENCE_OUTCOMES
                                                        if key in row["reference_checks"]}
        row["crossover_checks"] = crossover.compare(row, previous, FIXED if local else (*FIXED, *GLOBAL_REPLAY))
        row["attention_checks"] = mask_checks(row, item["views"][side]["grid"], previous, local)
        return row

    def call(self, item, arm, kind):
        row = {"id": item["id"], "parent": item["parent"], "arm": arm, "kind": kind}
        try:
            row.update(self.invoke(item, arm, kind))
            failed = [f"{section}.{name}" for section in ("interface_checks", "reference_checks", "crossover_checks", "attention_checks")
                      for name, passed in row[section].items() if not passed]
            if failed:
                raise RuntimeError(f"First-global request failed at {item['id']}/{arm}: {failed}")
            row["status"] = "complete"
        except BaseException as error:
            row.update(status="failed", error=repr(error))
            append(self.run / "requests.jsonl", row)
            raise
        append(self.run / "requests.jsonl", row)
        self.counts[kind] += 1
        return row

    def gates(self, items, gate_ids):
        by_id = {item["id"]: item for item in items}
        report = {"passed": False, "expected_count": EXPECTED["gate"], "comparisons": {}}
        for uid in gate_ids:
            rows = {arm: self.call(by_id[uid], arm, "gate") for arm in GATE_ARMS}
            checks = {arm: row["crossover_checks"] | row["attention_checks"] for arm, row in rows.items()}
            checks["fixed_B_layout"] = {field: all(row[field] == rows["A_global"][field] for row in rows.values())
                                       for field in crossover.DESTINATION_FIELDS}
            report["comparisons"][uid] = checks
            save(self.run / "gpu_gates.json", report)
        report["passed"] = (len(report["comparisons"]) == 2 and self.counts["gate"] == EXPECTED["gate"]
                            and all(all(values.values()) for fixture in report["comparisons"].values()
                                    for values in fixture.values()))
        save(self.run / "gpu_gates.json", report)
        if not report["passed"]:
            raise RuntimeError("Real global replay or local-mask activity checks did not pass")


def cpu_preflight(args, run, setup, items, gate_ids, refs):
    processor = crossover.load_cpu_processor(args.model, args.upstream)
    from qwen_vl_utils import process_vision_info
    import torch

    crossover.prompt_witnesses(processor, items, refs)
    fixture_packs, cohort_offsets = {}, {}
    for item in items:
        uid = item["id"]
        for side, view in item["views"].items():
            windows = window_offsets(view["grid"])
            if windows[-1] != 4 * view["k"] or len(set(windows)) <= 2:
                raise ValueError(f"Stock grid is ineligible for a cross-window intervention: {uid}/{side}")
            if uid not in gate_ids:
                continue
            batch = crossover.pack(processor, process_vision_info, view, item["prompt"])
            digest = tensor_sha(batch.pixel_values.to(dtype=torch.bfloat16), torch)
            if digest != refs[uid, side]["packed_pixels_sha256"]:
                raise ValueError(f"Actual CPU fixture preprocessing differs from frozen A/B0: {uid}/{side}")
            fixture_packs.setdefault(uid, {})[side] = digest
            cohort_offsets.setdefault(uid, {})[side] = windows
    save(run / "worker_preflight.json", {**setup, "fixture_packs": fixture_packs, "fixture_window_offsets": cohort_offsets,
                                          "prompt_witnesses": len(refs), "model_weights_loaded": False, "gpu_launched": False})
    print(f"First-global CPU preflight passed for {len(items)} parents and {len(refs)} A/B tokenizations", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "geometry", "reference", "crossover", "cohorts", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    run = args.run_dir.resolve()
    manifest, geometry, reference, earlier, cohort_path = (path.resolve(strict=True) for path in
                                                           (args.manifest, args.geometry, args.reference, args.crossover, args.cohorts))
    items, _ = crossover.prepare(manifest, geometry)
    gate_ids, counts = read_cohorts(manifest, cohort_path)
    bindings = {"manifest_sha256": sha(manifest), "geometry_sha256": sha(geometry),
                "reference_requests_sha256": sha(reference / "requests.jsonl")}
    refs = crossover.read_reference(reference, bindings["manifest_sha256"], items)
    history = old_globals(earlier, items, bindings)
    setup = {**bindings, "manifest": str(manifest), "geometry": str(geometry), "reference": str(reference),
             "crossover": str(earlier), "crossover_requests_sha256": sha(earlier / "requests.jsonl"),
             "cohorts": str(cohort_path), "cohorts_sha256": sha(cohort_path), "attention_sha256": sha(attention.__file__),
             "parents": len(items), "gates": gate_ids, "group_counts": counts, "arms": list(ARMS),
             "gate_arms": list(GATE_ARMS), "expected_counts": EXPECTED, "max_new_tokens": crossover.CAP,
             "seconds": args.seconds}
    run.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        cpu_preflight(args, run, setup, items, gate_ids, refs)
        return
    if any((run / name).exists() for name in ("requests.jsonl", "gpu_gates.json", "status.json", "runtime.json")):
        raise FileExistsError(f"Use a fresh inference run: {run}")
    preflight = read(run / "worker_preflight.json")
    frozen_fields = (*bindings, "crossover_requests_sha256", "cohorts_sha256", "attention_sha256", "gates", "expected_counts")
    if any(preflight[field] != setup[field] for field in frozen_fields):
        raise ValueError("The requested run does not match the archived first-global CPU preflight")
    status(run, "loading", **setup, counts={})
    study, completed = None, 0
    try:
        engine = crossover.Engine(args.model, device=args.device, upstream_path=args.upstream)
        save(run / "runtime.json", engine.metadata)
        crossover.prompt_witnesses(engine.processor, items, refs)
        study = Study(engine, run, refs, history, args.seconds)
        status(run, "gates", **setup, counts={})
        study.gates(items, gate_ids)
        status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
        for item in items:
            shift = int(crossover.digest_text(item["id"]), 16) % len(ARMS)
            a, b = (study.call(item, arm, "qa") for arm in ARMS[shift:] + ARMS[:shift])
            if not all(crossover.compare(a, b, crossover.DESTINATION_FIELDS).values()):
                raise RuntimeError(f"The local A/B donors received different language layouts: {item['id']}")
            completed += 1
            if completed % 8 == 0 or completed == len(items):
                status(run, "running", **setup, counts=dict(study.counts), completed_parents=completed)
                print(f"First-global completed {completed}/{len(items)} parents", flush=True)
        if dict(study.counts) != EXPECTED:
            raise RuntimeError(f"Unexpected request counts: {dict(study.counts)}")
        status(run, "complete", **setup, counts=dict(study.counts), completed_parents=completed)
    except BaseException as error:
        status(run, "failed", **setup, counts=dict(study.counts) if study else {}, completed_parents=completed,
               error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
