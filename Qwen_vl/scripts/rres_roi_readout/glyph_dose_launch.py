"""Freeze and run the within-image crop sampling diagnostic."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA


PREP = OUTPUT / "cpu_glyph_dose_20261202"
RUN = OUTPUT / "glyph_dose_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_glyph_dose_prereg_20261202.md"
COUNTS = {"gate": 8, "qa": 96}
SECONDS = 600


def freeze(run, prep, worker):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    preparation = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Frozen model reference changed")
    manifest = prep / "manifest.json"
    items = read(manifest)["items"]
    if not len(items) == len({row["id"] for row in items}) == len({row["parent"] for row in items}) == 24:
        raise ValueError("Expected 24 distinct previously exposed TextVQA photos")
    gates = sorted((item["id"] for item in items), key=lambda uid: sha256(
        f"rres-glyph-dose-20261202/gate/{uid}".encode()).hexdigest())[:2]
    panel = run / "panel.json"
    save(panel, {"manifest_sha256": sha(manifest), "counts": COUNTS, "gate_ids": gates})
    subprocess.run([*worker, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != sha(manifest)
            or receipt["panel_sha256"] != sha(panel) or receipt["gpu_requests"] != 0):
        raise ValueError("The CPU preflight does not bind the frozen glyph sampling inputs")
    stage = run / "stage.json"
    save(stage, {"scope": "within-image mechanism on previously answered TextVQA photos", "training": False,
                 "manifest_sha256": sha(manifest), "preparation_freeze_sha256": preparation,
                 "counts": COUNTS, "post_load_seconds": SECONDS})

    paths = {prep / "freeze.json", REFERENCE / "freeze.json", panel, preflight, stage}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    paths.add(Path(shutil.copy2(PROTOCOL, navigation / PROTOCOL.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"glyph_dose_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Expected checkpoint shard identities in the reference")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    args = parser.parse_args()
    run, prep = args.run_dir.resolve(), args.prep_dir.resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or prep.parent != OUTPUT or not prep.name.startswith("cpu_"):
        parser.error(f"Use separate preparation and run directories under {OUTPUT}")
    common = ["--manifest", str(prep / "manifest.json"), "--panel", str(run / "panel.json"), "--run-dir", str(run)]
    worker = [*BASE, f"scripts.{PACKAGE}.glyph_dose_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.glyph_dose_report", *common]
    digest = freeze(run, prep, worker)
    print(f"Frozen within-image glyph sampling diagnostic {digest}", flush=True)
    execute_bound(run, digest, worker, report, "Glyph sampling dose", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
