"""Freeze and run the independent natural HierText ROI comparison."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


PACKAGE = "rres_natural_roi"
OUTPUT = SOURCE / "outputs" / PACKAGE
PREP = OUTPUT / "cpu_matched_crops_20261202"
REFERENCE = SOURCE / "outputs/rres_budget_boundary/collision_foil_20261202"
REFERENCE_SHA = "b1ebe4bad9781757be044ae6c4627567ad0ea76a598c83ce335c06b873b619e3"
PROTOCOL = "rres_natural_roi_protocol_20261202.md"
COUNTS, SECONDS = {"gate": 4, "qa": 256}, 900
MULTIGLYPH_PREP = OUTPUT / "cpu_multiglyph_crops_20261202"
MULTIGLYPH_PROTOCOL = "rres_multiglyph_synthetic_protocol_20261202.md"
MULTIGLYPH_COUNTS, MULTIGLYPH_SECONDS = {"qa": 32}, 420


def freeze(run, cmd, multiglyph=False):
    if any((run / file).exists() for file in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving {run}")
    prep = MULTIGLYPH_PREP if multiglyph else PREP
    counts, seconds = (MULTIGLYPH_COUNTS, MULTIGLYPH_SECONDS) if multiglyph else (COUNTS, SECONDS)
    prep_sha = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA or read(REFERENCE / "status.json")["stage"] != "complete":
        raise ValueError("Stock model lineage did not match the previously run frozen recipe")
    manifest = prep / "manifest.json"
    rows = read(manifest)["items"]
    if multiglyph:
        labels = Counter(tuple(row["labels"]) for row in rows)
        if labels != {("0", "8"): 2, ("3", "9"): 2, ("B", "E"): 2, ("1", "7"): 2}:
            raise ValueError("Expected the fixed eight-parent constructional inventory")
    else:
        heights = [r["native_height"] for r in rows]
        if len(rows) != 64 or [sum(a <= h < b for h in heights) for a, b in ((2, 4), (4, 6), (6, 9), (9, 14))] != [16] * 4:
            raise ValueError("Expected 64 outcomes-blind parents, balanced over four prespecified native-height intervals")
    subprocess.run([*cmd, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    cpu = read(preflight)
    if cpu["manifest_sha256"] != sha(manifest) or cpu["expected_counts"] != counts:
        raise ValueError("The real stock CPU pack does not match the scientific roster")
    paths = {prep / "freeze.json", REFERENCE / "freeze.json", preflight}
    stage = run / "stage.json"
    scope = "constructs on eight previously enrolled photographic backgrounds" if multiglyph else "64 previously unenrolled natural fields with oracle location"
    save(stage, {"scope": scope, "preparation_freeze_sha256": prep_sha, "counts": counts,
                 "post_load_seconds": seconds, "training": False})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    nav = snapshot.parent / "navigation"
    nav.mkdir(parents=True)
    protocol = MULTIGLYPH_PROTOCOL if multiglyph else PROTOCOL
    for name in (protocol, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, nav / name)))
    names = ("launch.py", "multiglyph.py") if multiglyph else ("launch.py", "prepare.py", "worker.py", "report.py")
    entries = [SOURCE / "scripts" / PACKAGE / name for name in names]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    records = {r["path"]: r for r in read(REFERENCE / "freeze.json")["files"] if Path(r["path"]).is_relative_to(MODEL)
               or Path(r["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in r["path"]}
    if not any(r.get("verified_weight_stat") for r in records.values()):
        raise ValueError("The verified stock weight lineage is missing")
    records.update({r["path"]: r for r in read(prep / "freeze.json")["files"]})
    records.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [records[path] for path in sorted(records)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--multiglyph", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    multiglyph = args.multiglyph
    default_run = "multiglyph_20261202" if multiglyph else "natural_roi_20261202"
    run = (args.run_dir or OUTPUT / default_run).resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use an independent run directory under {OUTPUT}")
    prep = MULTIGLYPH_PREP if multiglyph else PREP
    worker = "multiglyph" if multiglyph else "worker"
    seconds = MULTIGLYPH_SECONDS if multiglyph else SECONDS
    label = "Multiglyph source" if multiglyph else "Natural ROI"
    request = ["--manifest", str(prep / "manifest.json"), "--run-dir", str(run)]
    cmd = [*BASE, f"scripts.{PACKAGE}.{worker}", *request, "--seconds", str(seconds)]
    digest = verify_freeze(run) if args.start_frozen else freeze(run, cmd, multiglyph)
    print(f"Frozen {label} study {digest}", flush=True)
    if not args.freeze_only:
        report = [*cmd, "--report-only"] if multiglyph else [*BASE, f"scripts.{PACKAGE}.report", *request]
        execute_bound(run, digest, cmd, report, label, post_load_seconds=seconds)


if __name__ == "__main__":
    main()
