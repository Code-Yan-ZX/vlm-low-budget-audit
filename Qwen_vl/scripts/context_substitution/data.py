"""Prepare fresh input-selected TRAIN panels without running any model.

All historical manifest roles, including reserved confirmation and failed
attempts, enter exclusions. These fixed-shard convenience samples do not imply
uniform full-TRAIN sampling or absence from foundation-model pretraining.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image

from scripts.detail_allocation import data as detail
from scripts.paired_pruning import data as doc
from scripts.student_transfer.data import materialize_image, pixel_sha256, dhash64, sha256

QWEN = Path(__file__).resolve().parents[2]
SIZES = {"dev": 2, "screen": 100, "confirm": 100}
SIZES_BY_DATASET = {"DocVQA_TRAIN": {"dev": 2, "screen": 40, "confirm": 40},
                   "TextVQA_TRAIN": dict(SIZES), "InfoVQA_TRAIN": dict(SIZES)}
SEED = 2026111607
DATASETS = ("DocVQA_TRAIN", "TextVQA_TRAIN", "InfoVQA_TRAIN")
IMAGE_FIELDS = ("image_path", "source_image", "original_image", "edited_image", "swapped_image", "image")
PARENT_FIELDS = ("parent_id", "source_parent", "source_document_id", "ucsf_document_id")
HASH_FIELDS = ("image_sha256", "source_image_sha256", "source_sha256")
PIXEL_FIELDS = ("pixel_sha256", "source_pixel_sha256", "pixel_sha256_rgb_dimensions")


def progress(message):
    print("[context-substitution data] " + message, file=sys.stderr, flush=True)


def _json(path, value, *, frozen=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and frozen:
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Immutable data artifact changed: {path}")
        return
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def split_rows(rows, sizes=SIZES):
    if len(rows) != sum(sizes.values()) or any(type(size) is not int or size < 1 for size in sizes.values()):
        raise ValueError("Exact positive panel counts required")
    result, offset = {}, 0
    for role, count in sizes.items():
        result[role] = [dict(row, role=role, role_rank=index) for index, row in enumerate(rows[offset:offset+count])]
        offset += count
    return result


def history_rows(value):
    """Walk nested dataset/split structures without dropping fit/val/confirm."""
    if isinstance(value, dict):
        if any(key in value for key in (*IMAGE_FIELDS, *HASH_FIELDS, *PARENT_FIELDS)):
            yield value
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from history_rows(child)
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (dict, list)):
                yield from history_rows(child)


def history_paths(history_root, current_run):
    root, excluded = Path(history_root).resolve(), Path(current_run).resolve()
    return sorted(path.resolve() for path in root.rglob("*manifest*.json")
                  if not path.resolve().is_relative_to(excluded) and "research_archive" not in path.parts)


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _image_path(value, manifest_path):
    if not isinstance(value, str) or len(value) > 4096 or Path(value).suffix.lower() not in Image.registered_extensions():
        return None
    path = Path(value)
    candidates = ([path] if path.is_absolute() else
                  [Path(manifest_path).parent/path, QWEN/path,
                   Path("/media/disk2/YZX/LMUData/images/DocVQA_VAL")/path.name])
    return next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)


class Registry:
    def __init__(self):
        self.bytes, self.pixels, self.parents = set(), set(), set()
        self.refs = {}

    def add_reference(self, identity, dataset, perceptual_hash, size):
        key = (str(perceptual_hash), tuple(size))
        self.refs.setdefault(key, dict(identity=str(identity), dataset=dataset,
                                       dhash64=str(perceptual_hash), image_size=list(size)))

    def rejection(self, metadata, parent):
        if str(parent) in self.parents:
            return "historical_or_selected_parent", []
        if {metadata.get(key) for key in HASH_FIELDS} & self.bytes:
            return "historical_or_selected_source_or_saved_bytes", []
        if {metadata.get(key) for key in PIXEL_FIELDS} & self.pixels:
            return "historical_or_selected_source_or_saved_RGB", []
        near = detail._near_matches(metadata, list(self.refs.values()))
        if near:
            return "dhash_hamming_le3_and_aspect_within_3percent", near
        return None, []

    def add(self, row):
        self.parents.add(str(row["parent_id"]))
        self.bytes.update(row[key] for key in HASH_FIELDS if _digest(row.get(key)))
        self.pixels.update(row[key] for key in PIXEL_FIELDS if _digest(row.get(key)))
        self.add_reference(row["item_id"], row["dataset"], row["dhash64"], row["image_size"])
        if row.get("saved_dhash64"):
            self.add_reference(row["item_id"], row["dataset"], row["saved_dhash64"], row["image_size"])


def load_history(paths, *, cache_path=None):
    """Use historical input identities only; never read prediction tables."""
    manifest_hashes = {str(Path(path).resolve()): sha256(path) for path in paths}
    if cache_path is not None and Path(cache_path).exists():
        cached = json.loads(Path(cache_path).read_text())
        if cached.get("schema") != 1 or cached["manifest_sha256"] != manifest_hashes:
            raise ValueError("Historical exclusion registry source manifests changed")
        registry = Registry()
        registry.parents.update(cached["parents"])
        registry.bytes.update(cached["bytes"])
        registry.pixels.update(cached["pixels"])
        for ref in cached["refs"]:
            registry.add_reference(ref["identity"], ref["dataset"], ref["dhash64"], ref["image_size"])
        return registry, cached["sources"], cached["audit"]
    registry, sources, inventory, decode_jobs, covered_hashes = Registry(), {}, [], {}, set()
    for path in paths:
        path = Path(path).resolve()
        sources[str(path)] = sha256(path)
        raw = json.loads(path.read_text())
        exclusion = raw.get("exclusions", {}) if isinstance(raw, dict) else {}
        if isinstance(exclusion, dict):
            registry.parents.update(str(value) for value in exclusion.get("parent_ids", []))
            registry.bytes.update(value for value in exclusion.get("prior_image_sha256", []) if _digest(value))
            registry.pixels.update(value for value in exclusion.get("prior_pixel_sha256", []) if _digest(value))
        count = 0
        for row in history_rows(raw):
            if row.get("has_image") is False:
                continue
            count += 1
            registry.parents.update(str(row[key]) for key in PARENT_FIELDS if row.get(key) is not None)
            registry.bytes.update(row[key] for key in HASH_FIELDS if _digest(row.get(key)))
            registry.pixels.update(row[key] for key in PIXEL_FIELDS if _digest(row.get(key)))
            complete = bool(row.get("dhash64") and row.get("image_size"))
            if complete:
                registry.add_reference(row.get("item_id", row.get("page_id", "historical_input")),
                                       row.get("dataset", "historical_unknown_dataset"), row["dhash64"], row["image_size"])
                covered_hashes.update(row[key] for key in HASH_FIELDS if _digest(row.get(key)))
            for key in IMAGE_FIELDS:
                value = row.get(key)
                resolved = _image_path(value, path)
                if resolved is None:
                    continue
                expected = row.get("image_sha256") if key == "image_path" else None
                if key == "source_image":
                    expected = row.get("source_image_sha256", row.get("source_sha256"))
                # Complete historical rows already contain input-only dHash and
                # both byte/RGB identities. Edits get their own decoded ref.
                if complete and key in ("image_path", "source_image", "image"):
                    continue
                decode_jobs[str(resolved)] = dict(path=resolved, expected=expected,
                    identity=row.get("item_id", row.get("pair_id", resolved.name)), dataset=row.get("dataset", "historical_unknown_dataset"))
        inventory.append(dict(path=str(path), sha256=sources[str(path)], nested_input_records=count))
    def decode(job):
        digest = sha256(job["path"])
        if _digest(job["expected"]) and digest != job["expected"]:
            raise ValueError(f"Historical source image changed: {job['path']}")
        with Image.open(job["path"]) as image:
            return job, digest, pixel_sha256(image), f"{dhash64(image):016x}", list(image.size)
    jobs = [job for job in decode_jobs.values() if job["expected"] not in covered_hashes]
    decoded = 0
    # Bounded CPU decoding only; map yields in input order and returns metadata,
    # never a retained image corpus. It does not alter selection or exclusions.
    with ThreadPoolExecutor(max_workers=4) as workers:
        for job, digest, raster, perceptual, size in workers.map(decode, jobs):
            registry.pixels.add(raster)
            registry.add_reference(job["identity"], job["dataset"], perceptual, size)
            registry.bytes.add(digest)
            sources[str(job["path"])] = digest
            decoded += 1
            if decoded % 100 == 0:
                progress(f"decoded {decoded} additional historical source/edit images")
    audit = dict(manifests=inventory, additional_historical_images_decoded=decoded,
                 counts=dict(parents=len(registry.parents), byte_hashes=len(registry.bytes),
                             RGB_hashes=len(registry.pixels), perceptual_references=len(registry.refs)),
                 reads_model_outputs_for_selection=False,
                 coverage="All nested image roles in local historical manifests, reserved confirm and failed attempts included; paired conservative prior parent/byte/RGB unions retained")
    if cache_path is not None:
        _json(cache_path, dict(schema=1, manifest_sha256=manifest_hashes, parents=sorted(registry.parents),
                               bytes=sorted(registry.bytes), pixels=sorted(registry.pixels),
                               refs=list(registry.refs.values()), sources=sources, audit=audit), frozen=True)
    return registry, sources, audit


def _claim(raw, suffix, run, identity, parent, dataset, registry):
    with Image.open(io.BytesIO(raw)) as image:
        source = dict(source_image_sha256=hashlib.sha256(raw).hexdigest(), source_pixel_sha256=pixel_sha256(image),
                      dhash64=f"{dhash64(image):016x}", image_size=list(image.size))
    reason, near = registry.rejection(source, parent)
    if reason:
        return None, dict(identity=identity, parent_id=parent, reason=reason, near_matches=near)
    saved = materialize_image(raw, suffix, run)
    with Image.open(saved["image_path"]) as image:
        saved["saved_dhash64"] = f"{dhash64(image):016x}"
    reason, near = registry.rejection(dict(saved, dhash64=saved["saved_dhash64"]), parent)
    if reason:
        return None, dict(identity=identity, parent_id=parent, reason=reason, near_matches=near)
    metadata = dict(saved, item_id=identity, parent_id=parent, dataset=dataset)
    registry.add(metadata)
    return metadata, None


def build_doc(run, registry, sources, need, *, shards=None):
    shards = sorted(shards or (doc.TRAIN/"train_fetch_001/shards").glob("*.parquet"))
    pages, inventory = doc._annotations(shards)
    candidates = [page for page in pages.values() if page["parent_id"] not in registry.parents]
    candidates.sort(key=lambda page: (doc.stable_order(SEED, "context_doc", page["parent_id"], page["page_id"]), page["page_id"]))
    chosen, rejected = [], []
    for start in range(0, len(candidates), 64):
        for page, raw in doc._image_payloads(candidates[start:start+64]):
            if page["parent_id"] in registry.parents:
                rejected.append(dict(identity=page["page_id"], parent_id=page["parent_id"], reason="historical_or_selected_parent"))
                continue
            question = min(page["questions"], key=lambda value: doc.stable_order(SEED, "context_question", value["question_id"]))
            identity = "context_doc_"+question["question_id"]
            metadata, rejection = _claim(raw, Path(page["page_id"]).suffix.lower(), run, identity,
                                          page["parent_id"], "DocVQA_TRAIN", registry)
            if rejection:
                rejected.append(rejection)
                continue
            chosen.append(dict(metadata, question=question["question"], answers=list(question["answers"]),
                               question_id=question["question_id"], original_questions=page["questions"],
                               source_parquet=page["source"]["parquet"], source_row=page["source"]["row"],
                               source_image_path=page["page_id"], original_split="train"))
            if len(chosen) == need:
                break
        if len(chosen) == need:
            break
    if len(chosen) != need:
        raise ValueError(f"Only {len(chosen)} clean DocVQA parents available; need {need}")
    # All annotation shards influence deterministic ordering; hash them all.
    for path in shards:
        sources[str(Path(path).absolute())] = sha256(path)
    return chosen, dict(annotation_inventory=inventory, candidate_parent_pages=len(candidates),
                         rejected_candidates=rejected, source_shards=list(map(str, shards)),
                         original_split="train", scope="input-hash-selected convenience panel from cached released DocVQA TRAIN shards")


def _info_source(run, shard):
    name = f"InfographicVQA/train-{shard:05d}-of-00024.parquet"
    path = run/"data/sources"/name
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("lmms-lab/DocVQA", name, repo_type="dataset", revision=detail.INFO_REVISION,
                        local_dir=str(run/"data/sources"), cache_dir=str(run/"data/hf_cache"))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def build_sharded(run, dataset, registry, sources, need, *, paths=None):
    chosen, rejected, scope = [], [], []
    if paths is None:
        if dataset == "TextVQA_TRAIN":
            paths = [detail.DEFAULT_TEXT_SOURCE.with_name(f"train-{index:05d}-of-00020.parquet") for index in range(2, 20)]
        else:
            paths = (_info_source(run, index) for index in range(2, 24))
    for path in paths:
        path = Path(path).absolute()
        candidates, inventory = detail._source_rows(path, dataset, SEED)
        scope.append(dict(path=str(path), **inventory))
        sources[str(path)] = sha256(path)
        for start in range(0, len(candidates), 128):
            batch = candidates[start:start+128]
            payloads = detail._image_payloads(path, batch)
            for candidate in batch:
                identity = f"context_{dataset}_{candidate['question_id']}"
                parent = f"{dataset}:image:{candidate['source_image_id']}"
                metadata, rejection = _claim(payloads[candidate["source_row"]],
                    Path(candidate["source_image_path"]).suffix.lower(), run, identity, parent, dataset, registry)
                if rejection:
                    rejected.append(dict(rejection, source_parquet=str(path), source_row=candidate["source_row"]))
                    continue
                chosen.append(dict(metadata, question=candidate["question"], answers=list(candidate["answers"]),
                    question_id=candidate["question_id"], source_row=candidate["source_row"], source_parquet=str(path),
                    source_image_id=candidate["source_image_id"], source_image_path=candidate["source_image_path"],
                    source_question_count=candidate["source_question_count"], source_metadata=candidate["source_metadata"], original_split="train"))
                if len(chosen) == need:
                    break
            del payloads
            if len(chosen) == need:
                break
        progress(f"{dataset}: accepted {len(chosen)}/{need} after {path.name}")
        if len(chosen) == need:
            return chosen, dict(source_shards=scope, rejected_candidates=rejected, original_split="train",
                                repository="lmms-lab/DocVQA" if dataset == "InfoVQA_TRAIN" else "lmms-lab/TextVQA",
                                revision=detail.INFO_REVISION if dataset == "InfoVQA_TRAIN" else detail.TEXT_REVISION,
                                scope="Fixed sequential released shards starting at 00002; input-hash ordering within each shard, not complete-TRAIN random sampling")
    raise ValueError(f"Only {len(chosen)} clean {dataset} images available; need {need}")


def verify(manifest, *, verify_sources=True):
    if manifest.get("schema") != 1 or manifest.get("complete") is not True:
        raise ValueError("Incomplete context-substitution manifest")
    if manifest.get("selection_uses_model_outputs") is not False:
        raise ValueError("Selection must be input-only")
    if verify_sources:
        for path, digest in manifest["sources"].items():
            if sha256(path) != digest:
                raise ValueError(f"Frozen data source changed: {path}")
    registry, count = Registry(), 0
    for dataset, splits in manifest["datasets"].items():
        sizes = manifest.get("sizes_by_dataset", {}).get(dataset, manifest["sizes"])
        if set(splits) != set(sizes):
            raise ValueError("Unexpected panel split")
        for role, rows in splits.items():
            if len(rows) != sizes[role]:
                raise ValueError("Frozen split size mismatch")
            for rank, row in enumerate(rows):
                if (row["role"] != role or row["role_rank"] != rank or row["dataset"] != dataset
                        or row["original_split"] != "train"):
                    raise ValueError("Dataset/role/source mismatch")
                if not row.get("answers") or not all(isinstance(answer, str) for answer in row["answers"]):
                    raise ValueError("Original human answers required")
                if dataset == "TextVQA_TRAIN" and len(row["answers"]) != 10:
                    raise ValueError("TextVQA human votes were not preserved")
                if sha256(row["image_path"]) != row["image_sha256"]:
                    raise ValueError("Frozen input bytes changed")
                with Image.open(row["image_path"]) as image:
                    if pixel_sha256(image) != row["pixel_sha256"] or list(image.size) != row["image_size"]:
                        raise ValueError("Frozen input RGB or dimensions changed")
                    actual = f"{dhash64(image):016x}"
                reason, _ = registry.rejection(dict(row, dhash64=actual), row["parent_id"])
                if reason:
                    raise ValueError("Duplicate or near-duplicate between frozen panels: "+reason)
                registry.add(row)
                count += 1
    if count != sum(sum(manifest.get("sizes_by_dataset", {}).get(dataset, manifest["sizes"]).values())
                    for dataset in manifest["datasets"]):
        raise ValueError("Panel total mismatch")
    return manifest


def prepare(run_dir, *, sizes=None, sizes_by_dataset=None, exclusion_paths=None, doc_shards=None, source_paths=None):
    """Prepare and verify the immutable dev/screen/reserved-confirm data."""
    run = Path(run_dir).resolve()
    target = run/"manifest.json"
    counts = dict(SIZES if sizes is None else sizes)
    domain_counts = ({name: dict(value) for name, value in SIZES_BY_DATASET.items()}
                     if sizes is None and sizes_by_dataset is None else
                     {name: dict((sizes_by_dataset or {}).get(name, counts)) for name in DATASETS})
    if target.exists():
        raw = json.loads(target.read_text())
        if raw["sizes"] != counts or raw.get("sizes_by_dataset") != domain_counts:
            raise ValueError("Existing manifest has a different panel size")
        return verify(raw)
    run.mkdir(parents=True, exist_ok=True)
    paths = history_paths(QWEN/"outputs", run) if exclusion_paths is None else list(exclusion_paths)
    registry, sources, audit = load_history(paths, cache_path=run/"data/history_registry.json")
    progress("historical exclusion counts: "+json.dumps(audit["counts"]))
    _json(run/"data/history_audit.json", audit)
    initial_counts = dict(audit["counts"])
    datasets, scopes = {}, {}
    need = sum(domain_counts["DocVQA_TRAIN"].values())
    rows, scopes["DocVQA_TRAIN"] = build_doc(run, registry, sources, need, shards=doc_shards)
    datasets["DocVQA_TRAIN"] = split_rows(rows, domain_counts["DocVQA_TRAIN"])
    _json(run/"data/preparation_progress.json", dict(complete=False, datasets_completed=list(datasets)))
    for dataset in ("TextVQA_TRAIN", "InfoVQA_TRAIN"):
        need = sum(domain_counts[dataset].values())
        rows, scopes[dataset] = build_sharded(run, dataset, registry, sources, need,
            paths=None if source_paths is None else source_paths.get(dataset))
        datasets[dataset] = split_rows(rows, domain_counts[dataset])
        _json(run/"data/preparation_progress.json", dict(complete=False, datasets_completed=list(datasets)))
    manifest = dict(schema=1, complete=True, seed=SEED, sizes=counts, sizes_by_dataset=domain_counts, datasets=datasets,
                    sources=sources, source_scopes=scopes, history_inventory=audit["manifests"],
                    history_audit_path=str(run/"data/history_audit.json"), history_exclusion_counts=initial_counts,
                    selection_uses_model_outputs=False, selection_uses_answer_values=False,
                    confirmation_execution="reserved_frozen_not_run", confirm_used_for_selection=False,
                    data_capacity_adjustment="DocVQA reduced to 2/40/40 before any new model output: full 5272 TRAIN parents minus retained historical exclusions leaves only 87; Text/Info remain 2/100/100",
                    duplicate_policy="Ban recorded historical/current parent, source/saved bytes, source/saved RGB, or dHash Hamming<=3 with relative aspect difference<=3%",
                    scope="Project-disjoint input-selected original TRAIN convenience panel from fixed released shards; pretraining exposure and unrecorded history unknown")
    verify(manifest, verify_sources=False)
    _json(target, manifest, frozen=True)
    _json(run/"data/preparation_progress.json", dict(complete=True, datasets_completed=list(datasets),
                                                     manifest_sha256=sha256(target), total_images=sum(sum(value.values()) for value in domain_counts.values())))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    result = prepare(args.run_dir)
    print(json.dumps(dict(sizes_by_dataset=result["sizes_by_dataset"], datasets=list(result["datasets"]),
                         total=sum(sum(value.values()) for value in result["sizes_by_dataset"].values()))))
