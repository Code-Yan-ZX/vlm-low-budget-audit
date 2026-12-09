"""Re-render the same admitted field factorial source boxes on Qwen2.5's native grid."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE as SOURCE_ROOT, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_worker as core
from scripts.rres_roi_readout import stroke_ring_worker as ring
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.source_lowfail_worker import bound_asset
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_transfer_report import load_metric_source


ROOT = SOURCE_ROOT / "outputs/rres_roi_readout"
REFERENCE = ROOT / "source_lowfail_infovqa_budget96_20261202"
QWEN3 = ROOT / "infovqa_field_factorial_val_qwen3_20261202"
INTAKE = ROOT / "cpu_infovqa_field_boundary_val_intake_20261202"
PREP = ROOT / "cpu_infovqa_field_factorial_val_qwen25_20261202"
RUN = ROOT / "infovqa_field_factorial_val_qwen25_20261202"
STUDY = "infovqa_numeric_label_factorial_qwen25_20261202"
MODULE = "scripts.rres_roi_readout.infovqa_field_factorial_qwen25"
SCORE_PYTHON = "/home/dell/miniconda3/envs/qwen3vl_clean/bin/python"
LOW, VALUE, LABEL, BOTH, SOURCE = ("context_lowcrop", "numeric_only", "label_only", "numeric_and_label", "context_sourcecrop")
ARMS = LOW, VALUE, LABEL, BOTH, SOURCE


def prepare(qwen3, intake, out):
    from PIL import Image
    import torch
    from scripts.rres_natural_boundary.worker import load_cpu_processor
    from scripts.rres_roi_readout import infovqa_field_factorial_prepare as layout
    from scripts.rres_roi_readout.stroke_ring_grid_prepare import packed_crop

    original_pin, intake_pin = verify_freeze(qwen3), verify_freeze(intake)
    original = read(qwen3 / "manifest.json")
    source_rows = read(intake / "manifest.json")["items"]
    lookup, entries = {row["id"]: row for row in source_rows}, defaultdict(lambda: defaultdict(list))
    if original["lineage"].get(str(intake)) != intake_pin or original["training"]:
        raise ValueError("The Qwen3 questions are no longer bound to the same blind intake")
    for row in original["items"]:
        entries[row["parent"]][row["view_id"]].append(row)
    renderer = layout.frozen_renderer()
    torch.set_num_threads(4)
    processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    bodies, omissions, assets = [], [], {qwen3 / "freeze.json", qwen3 / "manifest.json", intake / "manifest.json",
                                         intake / "freeze.json"}
    out.mkdir(exist_ok=False)
    for parent, views in entries.items():
        complete = []
        for key, rows in views.items():
            previous = rows[0]["layout"]
            members = [lookup[row["original_id"]] for row in rows]
            selected = [row for row in members if row["value"]["id"] in previous["value_ids"]]
            raw = members[0]["raw"]
            geometry = layout.layout(selected, members[0]["official_ocr_words"], raw["wh"],
                                     tuple(previous["source_box"]), 112, 28, renderer)
            result = None if geometry is None else layout.render(members, geometry, 112, 28, renderer)
            if result is None or result[2]["matched_visual_k"] != previous["matched_visual_k"]:
                omissions.append({"parent": parent, "view": key, "cause": "native_qwen25_group_separation_or_dose"})
                break
            context, arrays, evidence = result
            local = {arm: Image.fromarray(array) for arm, array in arrays.items()}
            packed = {arm: packed_crop(processor, image) for arm, image in local.items()}
            for arm, factor, opposite in ((LABEL, "label", VALUE), (VALUE, "value", LABEL)):
                indices = set(evidence["patch_rows_by_factor"][factor])
                complement = [i for i in range(64) if i not in indices]
                require(torch.equal(packed[arm][complement], packed[LOW][complement])
                        and torch.equal(packed[BOTH][complement], packed[opposite][complement])
                        and not torch.equal(packed[arm], packed[LOW]), "Qwen2.5 native patch preservation failed")
            directory = out / "images" / key
            directory.mkdir(parents=True)

            def view(image, name):
                path = directory / f"{name}.png"
                assets.add(path)
                result = layout.stock.write_view(image, path, name)
                result["grid"] = [1, image.height // 14, image.width // 14]
                result["requested_pixels"] = image.width * image.height
                return result

            context_spec = view(context, "whole_context")
            arms = {arm: renderer.arm([context_spec, view(image, arm)]) for arm, image in local.items()}
            assets.add(Path(raw["path"]))
            for row in rows:
                complete.append({**row, "raw": raw, "layout": evidence, "arms": arms,
                                 "normalized_scope_matches_qwen3": True})
        else:
            bodies.extend(complete)
    if torch.cuda.is_initialized():
        raise ValueError("Qwen2.5 CPU rendering opened a GPU")
    manifest = out / "manifest.json"
    source = out / Path(__file__).name
    copy2(__file__, source)
    save(manifest, {"study_kind": STUDY, "arms": ARMS, "items": bodies, "training": False, "model_requests": 0,
                    "source_model_exposure": read(intake / "manifest.json")["source_model_exposure"],
                    "baseline_frozen_qwen3": str(qwen3), "qwen3_freeze_sha256": original_pin, "omissions": omissions})
    assets.update({manifest, source})
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(assets)]})
    print(f"{len(bodies)} Qwen2.5 aligned request scopes, {len(omissions)} exclusions. Freeze {verify_freeze(out)}", flush=True)


def load_manifest(prep):
    digest = verify_freeze(prep)
    manifest = prep / "manifest.json"
    data = read(manifest)
    specs = data["items"]
    if data["study_kind"] != STUDY or data["training"] or data["model_requests"] or not specs or tuple(data["arms"]) != ARMS:
        raise ValueError("Invalid outcome-free Qwen2.5 input cohort")
    pins = {Path(row["path"]): row["sha256"] for row in read(prep / "freeze.json")["files"]}
    items = {}
    for item in specs:
        if set(item["arms"]) != set(ARMS):
            raise ValueError("Every request must have the same five frozen arms")
        for inputs in item["arms"].values():
            if inputs["actual_visual_k"] != item["layout"]["matched_visual_k"] or inputs["image_slots"] != 2:
                raise ValueError("Invalid Qwen2.5 matched budget")
            for view in inputs["views"]:
                bound_asset(view, prep, pins)
        items[item["id"]] = {**item, "raw_path": str(bound_asset(item["raw"], prep, pins))}
    if len(items) != len(specs):
        raise ValueError("Duplicate original question/scope")
    ids = list(items)
    gates = ids[:min(2, len(ids))]
    panel = {"study_kind": STUDY, "parents": len({item["parent"] for item in items.values()}),
             "source_freeze_sha256": digest, "manifest_sha256": sha(manifest), "gate_ids": gates, "arms": list(ARMS),
             "counts": {"gate": len(gates) * len(ARMS), "qa": len(items) * len(ARMS), "timing": 0}}
    return items, panel


def verify_layout(uid, rows, item, *, live):
    ring.verify_layout(uid, rows, live=live)


def command(prep, run, action, *, python=BASE[0]):
    return [python, *BASE[1:], MODULE, "--prep-dir", str(prep), "--run-dir", str(run), action]


def freeze(prep, run):
    _, panel = load_manifest(prep)
    verify_freeze(REFERENCE)
    run.mkdir(exist_ok=False)
    subprocess.run(command(prep, run, "--preflight"), cwd=SOURCE_ROOT,
                   env=dict(environment(SOURCE_ROOT), CUDA_VISIBLE_DEVICES=""), check=True)
    core.load_inputs(prep, run, roster_loader=load_manifest, layout_audit=verify_layout)
    snapshot = run / "snapshot"
    nav = snapshot / "navigation"
    metric = snapshot / "metric"
    nav.mkdir(parents=True)
    metric.mkdir()
    docs = SOURCE_ROOT.parent / "docs"
    references = {Path(copy2(docs / name, nav / name)) for name in
                  ("rres_roi_infovqa_field_factorial_20261202.md", "RESEARCH_CURRENT.md")}
    references.update(Path(copy2(path, metric / path.name)) for path in (REFERENCE / "snapshot/metric").iterdir())
    archive_runtime = REFERENCE / "runtime.json"
    runtime = Path(copy2(archive_runtime, snapshot / "runtime_reference.json"))
    stage, panel_path, preflight = (run / name for name in ("stage.json", "panel.json", "preflight.json"))
    save(panel_path, panel)
    save(stage, {"training": False, "expected_counts": panel["counts"], "source_freeze_sha256": panel["source_freeze_sha256"],
                 "panel_sha256": sha(panel_path), "preflight_sha256": sha(preflight), "runtime_reference_sha256": sha(runtime)})
    references.update({archive_runtime, runtime, stage, panel_path, preflight, prep / "freeze.json"})
    package = SOURCE_ROOT / "scripts/rres_roi_readout"
    for path in sorted(local_sources([package / Path(__file__).name]) | {SOURCE_ROOT / "model/pruner.py"}):
        target = snapshot / "Qwen_vl" / path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        references.add(Path(copy2(path, target)))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    pins.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    pins.update({str(path): pin(path) for path in references})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(f"Qwen2.5 field factorial frozen {verify_freeze(run)}", flush=True)


def report(prep, run, report_dir=None):
    from scripts.rres_roi_readout import infovqa_field_factorial_run as score

    digest = verify_freeze(run)
    items, panel, expected = core.load_inputs(prep, run, roster_loader=load_manifest, layout_audit=verify_layout)
    terminal = read(run / "status.json")
    require(terminal["stage"] == "complete" and terminal["freeze_sha256"] == digest
            and terminal["counts"] == panel["counts"] and read(run / "gpu_gates.json")["passed"],
            "Qwen2.5 run did not complete all planned requests")
    metric = load_metric_source(run / "snapshot/metric/source.json")
    ledger = run / "requests.jsonl"
    records = load_rows(ledger)
    require(list(records) == [(kind, uid, arm, None) for kind, uid, arm in core.request_schedule(items, panel)],
            "Incomplete or reordered request ledger")
    rows, groups = [], defaultdict(list)
    for uid, item in items.items():
        family = {arm: records["qa", uid, arm, None] for arm in ARMS}
        core.audit_rows(item, family, expected[uid], "qa", layout_audit=verify_layout)
        if uid in panel["gate_ids"]:
            require(all(family[arm][field] == records["gate", uid, arm, None][field] for arm in ARMS
                        for field in (*OLD_INPUT, *OLD_METRIC)), "Gate-versus-QA full replay changed")
        groups[item["parent"], item["view_id"]].append(family)
        rows.append(score.score_item(item, family))
    for group in groups.values():
        if len(group) == 2:
            first, other = group
            require(all(first[arm][key] == other[arm][key] for arm in ARMS for key in
                        ("view_rgb_sha256", "context_patch_sha256", "crop_patch_sha256", "visual_k")),
                    "Same-source two-question live vision receipts differ")
    own = [row for row in rows if row["own_local_scope"]]
    decimals = [row for row in own if row["value_type"] == "decimal"]
    positive = [row["id"] for row in own if row["classes"][LOW] == "other_field" and row["classes"][LABEL] == "correct"]
    result = {"study_kind": STUDY, "training": False, "metric": metric,
         "audit": {"run_freeze_sha256": digest, "ledger_sha256": sha(ledger), "counts": terminal["counts"]},
         "cohorts": {"own_local": score.summary(own), "paired": score.summary([row for row in own if row["case_type"] != "single"]),
                     "own_local_decimal_only": score.summary(decimals),
                     "paired_decimal_only": score.summary([row for row in decimals if row["case_type"] != "single"])},
         "label_rival_to_correct_ids": positive, "rows": rows}
    score.save_cpu_report((report_dir or run / "analysis") / "report.json", result, run, Path(__file__).resolve())
    print(f"Qwen2.5 aligned factorial terminal, {len(rows)} requests per arm, {len(positive)} rival-to-correct", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intake-dir", type=Path, default=INTAKE)
    parser.add_argument("--qwen3-dir", type=Path, default=QWEN3)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--report-dir", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "freeze-only", "start-frozen", "preflight", "worker", "report"):
        modes.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args()
    prep, run = args.prep_dir.resolve(), args.run_dir.resolve()
    if args.prepare:
        prepare(args.qwen3_dir.resolve(strict=True), args.intake_dir.resolve(strict=True), prep)
    elif args.preflight:
        core.preflight(prep, run / "preflight.json", roster_loader=load_manifest, layout_audit=verify_layout)
    elif args.freeze_only:
        freeze(prep, run)
    elif args.start_frozen:
        execute_bound(run, verify_freeze(run), command(prep, run, "--worker"),
                      command(prep, run, "--report", python=SCORE_PYTHON), "InfographicVQA Qwen2.5 matched factorial",
                      post_load_seconds=core.SECONDS)
    elif args.worker:
        core.run(prep, run, roster_loader=load_manifest, layout_audit=verify_layout)
    else:
        report(prep, run, args.report_dir.resolve() if args.report_dir else None)
