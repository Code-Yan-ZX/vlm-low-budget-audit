"""One-shot CPU-only dependency freeze. Run only after all preparation is final.

Standard library only: no model, Torch, CUDA or VLMEvalKit imports. A failed
attempt deliberately leaves its lock/partial snapshot for explicit review.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "Qwen_vl/scripts/hawk_full"
RUN = ROOT / "Qwen_vl/outputs/hawk_full/run_20261118"
OLD_RUN = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118"
OLD_FREEZE = OLD_RUN / "freeze_hawk_v2.json"
OLD_FREEZE_SHA256 = "9138c7ca42308b1fa37f096d2f3971269bf5ca5b900b0371165ae1e6a6b98ae0"
UPSTREAM = OLD_RUN / "upstream/HAWK"
UPSTREAM_COMMIT = "3af20714738cb339f687fd9d110a39b257418104"
MODEL = Path("/home/dell/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5")
KIT = Path("/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval")
OLD_ENGINE = ROOT / "Qwen_vl/scripts/cvpr2026_reproduction/hawk_engine.py"
DATASET_COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
ARMS = ("full", "hawk20", "hawk_entropy20", "hawk_facility20",
        "hawk_entropy_facility20", "eadp20", "rres20")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exclusive_json(path, value):
    body = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())


def literal_constant(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing literal constant {name}: {path}")


def command(arguments, cwd=None, timeout=120, env=None):
    return subprocess.check_output(arguments, cwd=cwd, env=env, text=True,
                                   stderr=subprocess.STDOUT, timeout=timeout).strip()


def regular_files(directory):
    return sorted(p.absolute() for p in Path(directory).rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts
                  and p.suffix not in {".pyc", ".pyo"})


def fingerprint(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/hawk_full_prereg_20261118.md")
    parser.add_argument("--pip-python", type=Path, default=Path(sys.executable),
                        help="Interpreter for pip freeze only; normally invoke this script with the HAWK environment")
    args = parser.parse_args()
    output, snapshot = RUN / "freeze_v1.json", RUN / "snapshot_v1"
    if output.exists() or snapshot.exists():
        raise FileExistsError("Refusing to overwrite freeze_v1.json or snapshot_v1")
    if not RUN.is_dir():
        raise FileNotFoundError(RUN)
    lock = RUN / ".freeze_v1.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "started_unix": time.time(), "script": str(Path(__file__).absolute())}, stream)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    started = time.time()
    protocol = args.protocol.absolute()
    if not protocol.is_file():
        raise FileNotFoundError(protocol)
    git = {"branch": command(["git", "branch", "--show-current"], ROOT),
           "head": command(["git", "rev-parse", "HEAD"], ROOT),
           "status_porcelain": command(["git", "status", "--porcelain=v1"], ROOT)}
    if command(["git", "rev-parse", "HEAD"], UPSTREAM) != UPSTREAM_COMMIT:
        raise ValueError("Official HAWK checkout commit changed")
    if command(["git", "status", "--porcelain=v1"], UPSTREAM):
        raise ValueError("Official HAWK tracked tree is not clean")
    old = json.loads(OLD_FREEZE.read_text(encoding="utf-8"))
    old_sha = sha256(OLD_FREEZE)
    if old_sha != OLD_FREEZE_SHA256:
        raise ValueError("Previously verified freeze_hawk_v2 contract bytes changed")
    records, observed, copies = {}, {}, []

    def add(path, role, expected=None, inherited=None):
        path = Path(path).absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        before = fingerprint(path)
        actual = sha256(path)
        if fingerprint(path) != before:
            raise ValueError(f"File changed while hashing: {path}")
        if expected is not None and actual != expected:
            raise ValueError(f"Previously pinned SHA changed; cannot reaccept: {path}")
        row = records.setdefault(str(path), {"path": str(path), "size": before[0], "sha256": actual, "roles": []})
        if row["sha256"] != actual:
            raise ValueError(f"Dependency changed during freeze: {path}")
        if role not in row["roles"]:
            row["roles"].append(role)
        if inherited:
            row["previous_freeze"] = str(OLD_FREEZE)
            row["previous_sha256"] = expected
        observed[path] = before
        return row

    # Freeze the two JSON contracts themselves, never their unrelated old-run
    # dependencies. The immutable v2 digest authenticates v1's known byte SHA.
    add(OLD_FREEZE, "provenance_contract", expected=OLD_FREEZE_SHA256)
    previous_by_path = {str(Path(row["path"]).absolute()): row for row in old["files"]}
    weight_contracts = {str(Path(row["byte_hash_verified_in"]).absolute())
                        for row in old["files"] if row.get("verified_weight_stat")}
    if len(weight_contracts) != 1:
        raise ValueError("Expected one original byte-hash contract for five model shards")
    for contract in weight_contracts:
        prior = previous_by_path.get(contract)
        if prior is None:
            raise ValueError("Original weight-byte contract is not authenticated by pinned v2")
        add(contract, "provenance_contract", expected=prior["sha256"])

    weights = []
    for prior in old["files"]:
        path = Path(prior["path"]).absolute()
        wanted = path.is_relative_to(MODEL) or path.is_relative_to(UPSTREAM) or path == OLD_ENGINE
        if not wanted:
            continue
        if path.suffix == ".safetensors":
            if not path.is_relative_to(MODEL) or not prior.get("verified_weight_stat") or "mtime_ns" not in prior:
                raise ValueError("Unqualified inherited weight record")
            stat = fingerprint(path)
            if stat != (prior["size"], prior["mtime_ns"]):
                raise ValueError(f"Previously byte-verified checkpoint stat changed: {path}")
            row = dict(prior, roles=["model_weight"], previous_freeze=str(OLD_FREEZE),
                       previous_freeze_sha256=old_sha,
                       verification_policy="Reuse prior byte SHA; current size and mtime_ns must match")
            records[str(path)] = row; observed[path] = stat; weights.append(path)
        else:
            add(path, "model_metadata" if path.is_relative_to(MODEL) else "author_or_reference_source",
                expected=prior["sha256"], inherited=True)
    if len(weights) != 5 or set(weights) != {p.absolute() for p in MODEL.glob("*.safetensors")}:
        raise ValueError("Expected exactly the same five qualified checkpoint shards")
    if str(OLD_ENGINE) not in records:
        raise ValueError("Old frozen reference engine missing from inherited contract")
    for critical in (UPSTREAM / "src/hawk/pruning.py", UPSTREAM / "scripts/patch_transformers.py",
                     UPSTREAM / ".runtime/python/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py",
                     UPSTREAM / ".runtime/python/transformers/generation/utils.py"):
        if str(critical) not in records:
            raise ValueError(f"Critical author source absent from previous contract: {critical}")

    source_files = sorted(p.absolute() for p in SOURCE.rglob("*.py") if "__pycache__" not in p.parts)
    if Path(__file__).absolute() not in source_files:
        raise ValueError("Freeze script must hash itself")
    data_files = regular_files(RUN / "data")
    evidence_dirs = [RUN / "setup", RUN / "audits"]
    evidence_files = sorted(set(p for directory in evidence_dirs for p in regular_files(directory)))
    manifest = json.loads((RUN / "data/manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    if Counter(x["dataset"] for x in items) != DATASET_COUNTS or len({x["id"] for x in items}) != 8265:
        raise ValueError("Full official8265-question panel mismatch")
    images = {p.absolute() for p in (RUN / "data/source_images").iterdir() if p.is_file()}
    referenced_images = {Path(x["image_path"]).absolute() for x in items}
    if len(images) != 5437 or images != referenced_images:
        raise ValueError("Expected5437 materialized source images, exactly covering the full manifest")
    for path in source_files:
        add(path, "new_source")
    add(ROOT / "Qwen_vl/model/pruner.py", "original_eadp_helpers")
    for path in data_files:
        add(path, "full_data")
    for item in items:
        if records[str(Path(item["image_path"]).absolute())]["sha256"] != item["image_sha256"]:
            raise ValueError(f"Manifest image byte hash mismatch: {item['id']}")
    for path in evidence_files:
        add(path, "prelaunch_cpu_evidence")

    analyzer = SOURCE / "analyze_full.py"
    for relative, expected in literal_constant(analyzer, "PINNED_SOURCES").items():
        add(KIT / relative, "official_metric_or_prompt_source", expected=expected)
    add(KIT.parent / "ms_vlmeval-0.0.18.dist-info/METADATA", "official_distribution_metadata",
        expected=literal_constant(analyzer, "METADATA_SHA256"))
    provenance = json.loads((RUN / "data/provenance.json").read_text(encoding="utf-8"))
    for row in provenance["prompt_builders"]:
        add(row["path"], "official_prompt_builder", expected=row["sha256"])
    geometry_source = json.loads((RUN / "data/geometry.json").read_text(encoding="utf-8"))["geometry_source"]
    add(geometry_source["path"], "cpu_geometry_source", expected=geometry_source["sha256"])

    snapshot.mkdir(exist_ok=False)
    navigation = []
    for live in (ROOT / "AGENTS.md", ROOT / "docs/RESEARCH_CURRENT.md", ROOT / "docs/project_handoff.md", protocol):
        relative = live.relative_to(ROOT)
        destination = snapshot / "navigation" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with live.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
        digest = sha256(destination)
        if digest != sha256(live):
            raise ValueError(f"Navigation changed while snapshotting: {live}")
        add(destination, "navigation_snapshot")
        navigation.append({"live_source": str(live), "snapshot": str(destination),
                           "sha256": digest, "live_is_dependency": False})
    copy_sources = source_files + [ROOT / "Qwen_vl/model/pruner.py", OLD_ENGINE,
        UPSTREAM / "src/hawk/pruning.py", UPSTREAM / "src/hawk/config.py",
        UPSTREAM / "src/hawk/integration.py", UPSTREAM / "scripts/patch_transformers.py",
        UPSTREAM / ".runtime/python/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py",
        UPSTREAM / ".runtime/python/transformers/generation/utils.py"]
    for path in sorted(set(copy_sources)):
        destination = snapshot / "sources" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
        add(destination, "review_source_snapshot", expected=records[str(path)]["sha256"])
        copies.append({"source": str(path), "snapshot": str(destination)})

    environment_dir = snapshot / "environment"
    environment_dir.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1")
    pip_command = [str(args.pip_python), "-m", "pip", "freeze", "--all"]
    pip_text = command(pip_command, ROOT, env=env) + "\n"
    pip_path = environment_dir / "pip_freeze.txt"
    with pip_path.open("x", encoding="utf-8") as stream:
        stream.write(pip_text); stream.flush(); os.fsync(stream.fileno())
    add(pip_path, "environment_metadata")
    environment = {"freeze_python": sys.executable, "python_version": sys.version,
                   "platform": platform.platform(), "pip_command": pip_command,
                   "pip_cuda_visible_devices": "", "no_torch_or_model_import": True}

    # Catch ordinary concurrent edits/additions before the final exclusive write.
    if source_files != sorted(p.absolute() for p in SOURCE.rglob("*.py") if "__pycache__" not in p.parts):
        raise ValueError("New source roster changed during freeze")
    if data_files != regular_files(RUN / "data") or evidence_files != sorted(set(p for d in evidence_dirs for p in regular_files(d))):
        raise ValueError("Data/CPU evidence roster changed during freeze")
    for path, expected_stat in observed.items():
        if fingerprint(path) != expected_stat:
            raise ValueError(f"Dependency stat changed before freeze commit: {path}")
    if sha256(OLD_FREEZE) != old_sha:
        raise ValueError("Previous freeze contract changed during preparation")
    result = {"schema": 1, "run": str(RUN), "created_unix": time.time(),
        "created_utc": datetime.now(timezone.utc).isoformat(), "preparation_seconds": time.time()-started,
        "git": git, "environment": environment,
        "previous_freeze": {"path": str(OLD_FREEZE), "sha256": old_sha},
        "weight_hash_policy": "Exactly5 prior byte-verified checkpoint shards reuse previous SHA; size/mtime_ns are rechecked. Every non-weight dependency is byte-hashed now; inherited nonweights must match their old SHA.",
        "navigation_policy": "Only copied snapshot paths are dependencies; live AGENTS/current/handoff/protocol are provenance labels only",
        "navigation": navigation, "review_source_copies": copies,
        "recipe": {"model_path": str(MODEL), "upstream": str(UPSTREAM), "upstream_commit": UPSTREAM_COMMIT,
            "protocol_snapshot": navigation[-1]["snapshot"], "arms": list(ARMS),
            "dtype": "bfloat16", "attention": "sdpa", "batch_size": 1,
            "min_pixels": 1280*784, "max_pixels": 16384*784, "natural_max_new_tokens": 2048,
            "generation_kwargs": {"top_p": .001, "top_k": 1, "temperature": .01, "repetition_penalty": 1.},
            "sampling_EOS": "Unchanged frozen checkpoint GenerationConfig; do_sample=True; fixed probes separately labelled",
            "seed": 20261118, "keep_policy": "ceil(.2N); R-res actual grid-rounded N reported",
            "dataset_counts": DATASET_COUNTS, "expected_natural_QA": 57855, "materialized_images": 5437,
            "timing": "24 questions x7 arms x2 fixed caps x3 repeats =1008 planned keys",
            "fresh_processing": "Each request independently preprocesses/encodes original image and uses fresh KV; no cross-arm feature cache",
            "variant_definitions": "Exact definitions and pre-quality numerical rules in frozen source and protocol snapshot"},
        "counts": {"files": len(records), "weights": 5, "new_source": len(source_files),
                   "data": len(data_files), "cpu_evidence": len(evidence_files)},
        "files": [records[key] for key in sorted(records)]}
    # This is the last artifact write. Never replace or append an existing freeze.
    exclusive_json(output, result)
    print(json.dumps({"freeze": str(output), "snapshot": str(snapshot), "files": len(records),
                      "weights_stat_checked": 5, "sha256": sha256(output)}))


if __name__ == "__main__":
    main()
