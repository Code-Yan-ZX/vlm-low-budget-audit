"""Freeze and run one HierText underlined-field inference stage."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


PACKAGE = "rres_budget_boundary"
OUTPUT = SOURCE / "outputs" / PACKAGE
REFERENCE = SOURCE / "outputs/rres_same_pixel_external/run_20261202"
REFERENCE_SHA = "0d050f6f8fa55e241f984ebcc93b92e15c9e94260583e28eb5bfa8cce7c6d49d"
PROTOCOL = "rres_hiertext_binding_protocol_20261202.md"
COLLISION_PROTOCOL = "rres_collision_source_protocol_20261202.md"
FOIL_PROTOCOL = "rres_collision_foil_protocol_20261202.md"
STAGES = {"pregate": (4, 420), "formal": (45, 1800), "collision": (4, 420), "foil": (4, 420)}
ROI = {"collision": ("cpu_collision_crops_20261202", "collision_crops_20261202", "collision_worker", COLLISION_PROTOCOL),
       "foil": ("cpu_collision_foil_20261202", "collision_foil_20261202", "foil_worker", FOIL_PROTOCOL)}


def freeze(run, manifest, name, cmd):
    if any((run / file).exists() for file in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving an existing run at {run}")
    if verify_freeze(REFERENCE) != REFERENCE_SHA or read(REFERENCE / "status.json")["stage"] != "complete":
        raise ValueError("Expected the pinned completed stock-model lineage")
    prepared = verify_freeze(manifest.parent)
    parents, seconds = STAGES[name]
    roster = read(manifest)["items"]
    if len(roster) != parents or len({row["parent"] for row in roster}) != parents:
        raise ValueError(f"Expected the frozen {parents}-parent {name} panel")
    counts = {"qa": 4 * parents} if name in ROI else {"gate": 4, "qa": 8 * parents}
    paths = {REFERENCE / "freeze.json", manifest.parent / "freeze.json"}
    if name == "formal":
        previous = OUTPUT / "underline_pregate_20261202"
        terminal, gates, report = (previous / p for p in ("status.json", "gpu_gates.json", "analysis/report.json"))
        if (read(terminal)["stage"] != "complete" or read(terminal)["counts"] != {"gate": 4, "qa": 32}
                or not read(gates)["passed"] or not report.is_file()):
            raise ValueError("The independent underlined-field pretest has not passed its runtime checks")
        paths.update((terminal, gates, report))
    if name == "foil":
        collision = OUTPUT / "collision_crops_20261202"
        verify_freeze(collision)
        result = collision / "analysis/report.json"
        if read(result)["low_exact_replay_parents"] != 4 or read(result)["source_both_correct_parents"] < 3:
            raise ValueError("Expected a successful construct acquisition witness before the foil")
        paths.update((collision / "freeze.json", result))
    subprocess.run([*cmd, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if receipt["manifest_sha256"] != sha(manifest) or receipt["expected_counts"] != counts:
        raise ValueError("Actual stock CPU packs did not bind the frozen panel and request counts")
    stage = run / "stage.json"
    save(stage, {"scope": name, "preparation_freeze_sha256": prepared, "counts": counts,
                 "post_load_seconds": seconds, "training": False})
    paths.update((preflight, stage))
    snapshot = run / "snapshot/Qwen_vl"
    nav = snapshot.parent / "navigation"
    nav.mkdir(parents=True)
    protocol = ROI[name][3] if name in ROI else PROTOCOL
    for file in (protocol, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / file, nav / file)))
    entries = sorted((SOURCE / "scripts" / PACKAGE).glob("*.py"))
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Expected verified stock checkpoint shards in the lineage")
    for row in read(manifest.parent / "freeze.json")["files"]:
        rows[row["path"]] = row
    rows.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA,
                               "prepared_freeze_sha256": prepared})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--run-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only", action="store_true")
    modes.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    name = args.stage
    prep_name, default_run, worker = (ROI[name][:3] if name in ROI else
                                      (f"cpu_marked_underlines_{name}_20261202", f"underline_{name}_20261202", "worker"))
    prep = OUTPUT / prep_name
    manifest = prep / "manifest.json"
    run = (args.run_dir or OUTPUT / default_run).resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use a separate execution directory in {OUTPUT}")
    request = ["--manifest", str(manifest), "--run-dir", str(run)]
    seconds = STAGES[name][1]
    cmd = [*BASE, f"scripts.{PACKAGE}.{worker}", *request, "--seconds", str(seconds)]
    digest = verify_freeze(run) if args.start_frozen else freeze(run, manifest, name, cmd)
    print(f"Frozen HierText {name} {digest}", flush=True)
    if not args.freeze_only:
        report = ([*cmd, "--report-only"] if name in ROI else [*BASE, f"scripts.{PACKAGE}.report", *request])
        label = f"ROI {name}" if name in ROI else f"HierText {name}"
        execute_bound(run, digest, cmd, report, label, post_load_seconds=seconds)


if __name__ == "__main__":
    main()
