"""Freeze or execute the prospectively enrolled native Qwen3 infographic comparison."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_qwen3_prepare as prep
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import source_lowfail_positions_report as positions
from scripts.rres_roi_readout.source_lowfail_report import exact
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.stvqa_transfer_report import anls, load_metric_source


OUT = prep.ROOT / "source_lowfail_infovqa_qwen3_20261202"
SECS = 900
MODULE = "scripts.rres_roi_readout.source_lowfail_infovqa_qwen3_run"
METRIC = prep.ROOT / "source_lowfail_positions_qwen3_20261202/snapshot/metric"
ARMS = prep.ARMS
LOW, HIGH, INSIDE, OUTSIDE = ARMS


def declared_counts(items):
    return {"gate": 8, "qa": len(items) * len(ARMS)}


def gate_fixtures(items):
    groups = {band: sorted((item["id"] for item in items if item["height_band"] == band),
                           key=lambda uid: worker.qwen3.source.crossover.digest_text(f"infovqa3-gates/{band}/{uid}"))
              for band in prep.BANDS}
    strict, other = (groups[band] for band in prep.BANDS)
    return [[strict[0], LOW], [strict[1], OUTSIDE], [other[0], HIGH], [other[1], INSIDE]]


def load_prepared(directory):
    digest = verify_freeze(directory)
    manifest_path, proof_path = (directory / name for name in ("manifest.json", "report.json"))
    manifest, proof = read(manifest_path), read(proof_path)
    items = manifest["items"]
    eligible = [row["id"] for row in proof["attempts"] if "exclusion" not in row]
    if (manifest["study_kind"] != prep.STUDY or proof["study_kind"] != prep.STUDY
            or manifest["training"] or proof["training"] or proof["gpu_requests"] or proof["weight_tensors_loaded"]
            or proof["uses_qwen2_5_answers_for_selection"] or manifest["window_freeze_sha256"] != prep.WINDOW_PIN
            or manifest["intake_freeze_sha256"] != prep.INTAKE_PIN
            or proof["manifest_sha256"] != sha(manifest_path) or tuple(manifest["arms"]) != ARMS
            or proof["cpu_packs"] != len(items) * len(ARMS) or proof["roi_visual_k"] != 16
            or proof["parents"] != len(items) or proof["blind_acceptances"] != len(proof["attempts"])
            or {row["height_band"] for row in items} != set(prep.BANDS)
            or len(items) != len({row["parent"] for row in items})
            or [row["id"] for row in items] != eligible or [row["id"] for row in proof["rows"]] != eligible
            or not all(row["complementary_roi_bf16_patch_rows_exact"] for row in proof["rows"])):
        raise ValueError("The admitted Qwen3 infographic CPU roster or position proof changed")
    return digest, items, proof


def load_panel(run):
    run_pin = verify_freeze(run)
    stage = read(run / "stage.json")
    source = Path(stage["preparation"])
    prep_pin, items, proof = load_prepared(source)
    if (stage["study_kind"] != prep.STUDY or stage["training"] or tuple(stage["arms"]) != ARMS
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECS
            or stage["preparation_freeze_sha256"] != prep_pin or stage["expected_counts"] != declared_counts(items)
            or stage["gate_fixtures"] != gate_fixtures(items) or stage["manifest_sha256"] != proof["manifest_sha256"]
            or stage["processor_report_sha256"] != sha(source / "report.json")):
        raise ValueError("The frozen execution stage does not match the outcome-unseen Qwen3 roster")
    return run_pin, stage, items, proof, ()


def command(run, mode):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), mode]


def freeze(run, directory):
    prep_pin, items, proof = load_prepared(directory)
    metric = load_metric_source(METRIC / "source.json")
    run.mkdir(exist_ok=False)
    snapshot = run / "snapshot/Qwen_vl"
    navigation, metric_dir = (snapshot.parent / label for label in ("navigation", "metric"))
    navigation.mkdir(parents=True)
    metric_dir.mkdir()
    stage = run / "stage.json"
    save(stage, {"study_kind": prep.STUDY, "training": False, "preparation": str(directory),
                 "scope": "All blinded accepted original chart questions that qualify on the native Qwen3 lattice",
                 "preparation_freeze_sha256": prep_pin, "manifest_sha256": proof["manifest_sha256"],
                 "processor_report_sha256": sha(directory / "report.json"), "checkpoint": str(worker.qwen3.MODEL),
                 "arms": ARMS, "expected_counts": declared_counts(items), "post_load_seconds": SECS,
                 "max_new_tokens": worker.qwen3.CAP, "gate_fixtures": gate_fixtures(items)})
    paths = {stage, directory / "freeze.json",
             Path(copy2(SOURCE.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md"))}
    for name in ("source.json", *metric["files_sha256"]):
        paths.add(Path(copy2(METRIC / name, metric_dir / name)))
    source_file = SOURCE / "scripts/rres_roi_readout/source_lowfail_infovqa_qwen3_run.py"
    for path in sorted(local_sources([source_file])):
        target = snapshot / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, target)))
    entries = {row["path"]: row for row in read(directory / "freeze.json")["files"]}
    entries.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [entries[path] for path in sorted(entries)]})
    digest = verify_freeze(run)
    subprocess.run(command(run, "--cpu-entrance"), cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""),
                   check=True)
    print(f"Qwen3 InfographicVQA run frozen {digest}, {len(items)} parents, zero answers generated", flush=True)


def score(items, raw):
    rows = []
    for item in items:
        uid, aliases = item["id"], item["answers"]
        answers = {arm: raw[uid][arm]["answer"] for arm in ARMS}
        rows.append({"id": uid, "parent": item["parent"], "question": item["question"], "reference_aliases": aliases,
                     "height_band": item["height_band"], "pixel_support": item["layout"], "predictions": answers,
                     "historical_fingerprint_scan_known": item["historical_fingerprint_scan_known"],
                     "anls": {arm: anls(answer, aliases) for arm, answer in answers.items()},
                     "anls_strict_boundary": {arm: anls(answer, aliases, include_half=False)
                                               for arm, answer in answers.items()},
                     "normalized_exact": {arm: exact(answer, aliases) for arm, answer in answers.items()},
                     "truncated": {arm: raw[uid][arm]["truncated"] for arm in ARMS},
                     "visual_k": {arm: raw[uid][arm]["actual_visual_k"] for arm in ARMS}})
    return rows


def report(run):
    items, raw, _, metric, proof = audit.audit(run, panel_loader=load_panel, require_untruncated=False)
    rows = score(items, raw)
    failures = [row for row in rows if not row["normalized_exact"][LOW]]
    repairs = [row["id"] for row in failures if row["normalized_exact"][HIGH]]
    outside = [row for row in failures if row["normalized_exact"][OUTSIDE]]
    canonical = [row for row in outside if row["normalized_exact"][HIGH]]
    clean = [row["id"] for row in canonical if not row["pixel_support"]["projected_neighbors"]]
    cohorts = {"all": rows, "own_low_wrong": failures, **{band: [row for row in rows if row["height_band"] == band]
               for band in prep.BANDS},
               "no_known_fingerprint_exposure": [row for row in rows if not row["historical_fingerprint_scan_known"]]}
    paths = positions.repair_paths(rows, {"eligibility": {"repair_ids_after_geometry": repairs}})
    band_stats = {name: positions.summary(cohort) for name, cohort in cohorts.items()}
    result = {"scope": "Independent InfographicVQA natural questions with known word boxes. Native Qwen3 position intervention.",
              "training": False, "qa_selection_based_on_qwen2_5_outcomes": False, "audit": proof,
              "metric": {"primary": "Cross-domain project raw-answer ANLS", "cross_domain_reference": metric,
                         "exact_correctness": "NFKC, casefold and collapse Unicode whitespace"},
              "paths": paths, "own_low_failures": [row["id"] for row in failures],
              "strict_canonical_outside_rescue_no_other_annotated_word": clean,
              "own_target_rescue_ids": [row["id"] for row in failures if row["normalized_exact"][INSIDE]],
              "own_outside_rescue_ids": [row["id"] for row in outside], "cohorts": band_stats, "rows": rows}
    target = run / "analysis/report.json"
    if target.exists() or target.with_suffix(".md").exists():
        raise FileExistsError(f"Preserving previous result at {target}")
    save(target, result)
    lines = ["# InfographicVQA 的 Qwen3 原生位置复验", "",
             f"{len(items)} 张盲审核准且通过原生物理核验的图。沿用同一词框和实际视觉 token 预算。"
             "局部画布为 128 像素，补采分区用原生 32 像素合并单元。", "",
             "| 条件 | ANLS ×100 | 精确答对 | 截断 |", "| --- | ---: | ---: | ---: |"]
    for arm, row in band_stats["all"]["by_arm"].items():
        lines.append(f"| {positions.LABELS[arm]} | {row['anls_pct']:.2f} | {row['normalized_exact_correct']}/{len(rows)} | {row['truncated']} |")
    lines.extend(["", f"按 Qwen3 自身答复确定低清错答 {len(failures)} 道。完整原图救回 {len(repairs)} 道，"
                  f"外围补采救回 {len(outside)} 道，其中 {len(canonical)} 道也在完整原图答对，"
                  f"{len(clean)} 道的外围裁框没有另一个官方标注词。 [逐题与物理证据](report.json)"])
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Qwen3 InfographicVQA complete with {len(failures)} own low failures, {len(repairs)} source repairs, "
          f"{len(outside)} outside repairs", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    parser.add_argument("--prep-dir", type=Path, default=prep.OUTPUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    for label in ("freeze-only", "start-frozen", "cpu-entrance", "worker", "report"):
        mode.add_argument(f"--{label}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.prep_dir.resolve(strict=True))
    elif args.start_frozen:
        digest, _, _, _, _ = load_panel(run)
        execute_bound(run, digest, command(run, "--worker"), command(run, "--report"), "InfographicVQA Qwen3",
                      post_load_seconds=SECS)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=load_panel)
    elif args.worker:
        worker.execute(run, panel_loader=load_panel)
    else:
        report(run)
