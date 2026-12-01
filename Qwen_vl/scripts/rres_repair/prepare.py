"""CPU-only, immutable data preparation for the bounded Rres repair comparison.

Only official TRAIN annotations supply optimization and model selection.  The
official evaluation manifest, timing panel, and private targets are copied byte
for byte from the existing frozen HAWK full-run inputs. No model or CUDA import
is needed; preparation does not imply that historical inference has completed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

import pyarrow.parquet as pq
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Qwen_vl/outputs/rres_repair/run_20261119"
FULL_RUN = ROOT / "Qwen_vl/outputs/hawk_full/run_20261118"
RESERVED = ROOT / "Qwen_vl/outputs/research20/run_20261116/manifest.json"
TEXT_REVISION = "9c0699cd19768ac5ab97568f6b3cbac4c0062884"
CHART_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
TEXT_SOURCE = Path("/data/models/huggingface/hub/datasets--lmms-lab--TextVQA/snapshots") / TEXT_REVISION / "data/train-00000-of-00020.parquet"
CHART_FILENAME = "data/train-00000-of-00003.parquet"
DATASETS = ("TextVQA_TRAIN", "ChartQA_TRAIN")
ARMS = ("rres20", "qk_targeted", "qk_random", "frequency_hf", "frequency_lf")
TRAINED_ARMS = ARMS[1:]
EVAL_COUNTS = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
BYTE_KEYS = ("image_sha256", "source_image_sha256")
PIXEL_KEYS = ("pixel_sha256", "source_pixel_sha256", "qwen_rgb_pixel_sha256")
IDENTITY_KEYS = BYTE_KEYS + PIXEL_KEYS + ("image_path", "parent", "parent_id", "source_image_id")


def progress(message):
    print("[rres-repair prepare] " + message, file=sys.stderr, flush=True)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def order(seed, *parts):
    return hashlib.sha256(json.dumps([int(seed), *map(str, parts)], ensure_ascii=False).encode()).hexdigest()


def write_new(path, content):
    """Idempotent for identical bytes; never replace a previous artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"Preserving existing different artifact: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def save(path, value):
    write_new(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def pixel_sha256(image):
    rgb = image.convert("RGB")
    return hashlib.sha256(struct.pack(">II", *rgb.size) + rgb.tobytes()).hexdigest()


def image_metadata(raw):
    digest = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        pixel = pixel_sha256(image)
        if image.mode == "RGBA":
            rgb = Image.new("RGB", image.size, (255, 255, 255))
            rgb.paste(image, mask=image.split()[3])
            native_pixel = pixel_sha256(rgb)
        else:
            native_pixel = pixel
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tiff"}.get(image.format, ".img")
        return dict(image_sha256=digest, pixel_sha256=pixel,
                    qwen_rgb_pixel_sha256=native_pixel, image_size=list(image.size),
                    image_mode=image.mode, image_format=image.format,
                    encoded_bytes=len(raw), suffix=suffix)


def identity_rows(value):
    """Read identity fields only; never use historical answer/prediction values."""
    if isinstance(value, dict):
        if any(key in value for key in IDENTITY_KEYS):
            yield value
        for key, child in value.items():
            if key not in {"answers", "answer", "answer_raw", "training_answer", "targets", "predictions", "prediction", "response", "output"}:
                yield from identity_rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from identity_rows(child)


def _source_parent_keys(row):
    result = set()
    for key in ("parent", "parent_id"):
        if isinstance(row.get(key), str) and row[key]:
            result.add(row[key])
    dataset = str(row.get("dataset", ""))
    family = "TextVQA" if "textvqa" in dataset.lower() else "ChartQA" if "chartqa" in dataset.lower() else dataset
    for key in ("source_image_id", "source_image_path", "imgname"):
        value = row.get(key)
        if isinstance(value, str) and value:
            result.add(f"{family}:image:{Path(value).stem}")
    for parent in list(result):
        if ":image:" in parent:
            left, right = parent.split(":image:", 1)
            family = "TextVQA" if "textvqa" in left.lower() else "ChartQA" if "chartqa" in left.lower() else left
            result.add(f"{family}:image:{Path(right).stem}")
    return result


class Registry:
    """Exact byte/raster/source-parent exclusion, with auditable references."""
    def __init__(self):
        self.bytes = defaultdict(set)
        self.pixels = defaultdict(set)
        self.parents = defaultdict(set)
        self.unresolved_rows = 0
        self.resolved_from_image_path = 0

    def add(self, row, reference, resolve_missing=False):
        byte_values = {str(row[k]) for k in BYTE_KEYS if row.get(k)}
        pixel_values = {str(row[k]) for k in PIXEL_KEYS if row.get(k)}
        parent_values = _source_parent_keys(row)
        if resolve_missing and not pixel_values and isinstance(row.get("image_path"), str):
            path = Path(row["image_path"])
            try:
                if path.is_file():
                    info = image_metadata(path.read_bytes())
                    byte_values.add(info["image_sha256"])
                    pixel_values.update(info[k] for k in ("pixel_sha256", "qwen_rgb_pixel_sha256"))
                    self.resolved_from_image_path += 1
            except (OSError, ValueError):
                # Legacy paths may be unavailable, invalid, or annotation text.
                # Keep indexing the remaining identities in the same manifest.
                self.unresolved_rows += 1
        if not byte_values and not pixel_values and not parent_values:
            self.unresolved_rows += 1
        for value in byte_values:
            self.bytes[value].add(reference)
        for value in pixel_values:
            self.pixels[value].add(reference)
        for value in parent_values:
            self.parents[value].add(reference)

    def matches(self, row):
        references = set()
        reasons = set()
        for key in BYTE_KEYS:
            if row.get(key) in self.bytes:
                references.update(self.bytes[row[key]])
                reasons.add("encoded_bytes")
        for key in PIXEL_KEYS:
            if row.get(key) in self.pixels:
                references.update(self.pixels[row[key]])
                reasons.add("rgb_raster")
        for key in _source_parent_keys(row):
            if key in self.parents:
                references.update(self.parents[key])
                reasons.add("source_parent")
        return dict(reasons=sorted(reasons), reference_count=len(references), references=sorted(references)[:12]) if references else None

    def summary(self):
        return dict(encoded_hashes=len(self.bytes), raster_hashes=len(self.pixels),
                    parent_keys=len(self.parents), unresolved_rows=self.unresolved_rows,
                    resolved_from_image_path=self.resolved_from_image_path)


def load_history(history_root, excluded_paths):
    registry, files, cache = Registry(), [], {}
    excluded_paths = [Path(p).resolve() for p in excluded_paths]
    for path in sorted(Path(history_root).rglob("*manifest*.json")):
        resolved = path.resolve()
        if any(resolved == p or p in resolved.parents for p in excluded_paths):
            continue
        digest = sha256(path)
        record = dict(path=str(resolved), sha256=digest)
        if digest in cache:
            record.update(duplicate_bytes_of=cache[digest], identity_rows=0)
            files.append(record)
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            count = 0
            for row in identity_rows(obj):
                count += 1
                uid = str(row.get("id", row.get("item_id", row.get("page_id", "row"))))
                registry.add(row, str(resolved) + "#" + uid, resolve_missing=True)
            record["identity_rows"] = count
            cache[digest] = str(resolved)
        except (ValueError, OSError, TypeError) as error:
            record["unresolved_error"] = f"{type(error).__name__}: {error}"
        files.append(record)
    return registry, dict(files=files, unique_manifest_bytes=len(cache), registry=registry.summary(),
                         limitation="Only identities resolvable from existing manifest metadata or existing image paths are covered; unknown pretraining and unrecorded exposures remain unknown.")


def _default_sources(run_dir):
    chart = Path(run_dir) / "data/source_cache/chartqa" / CHART_FILENAME
    if not chart.is_file():
        from huggingface_hub import hf_hub_download
        progress("Downloading one author ChartQA TRAIN shard; no full-dataset download")
        chart = Path(hf_hub_download("ahmed-masry/ChartQA", CHART_FILENAME, repo_type="dataset",
                                    revision=CHART_REVISION, local_dir=Path(run_dir) / "data/source_cache/chartqa"))
    return {"TextVQA_TRAIN": [TEXT_SOURCE], "ChartQA_TRAIN": [chart]}


def source_candidates(paths, dataset, seed):
    """Choose one original human question per source parent without answer ranking."""
    groups, scope, question_ids = defaultdict(list), [], set()
    for path in paths:
        # HF snapshot TRAIN filenames are symlinks to extensionless blob names.
        # Validate and preserve the explicit split path, then hash its bytes.
        path = Path(path).absolute()
        if not path.name.startswith("train-") or path.suffix != ".parquet":
            raise ValueError(f"Only explicit original TRAIN parquet shards are allowed: {path}")
        parquet = pq.ParquetFile(path)
        if dataset == "TextVQA_TRAIN":
            columns = ["image_id", "question_id", "question", "answers", "image.path", "set_name"]
        else:
            columns = ["imgname", "query", "label", "type"]
        rows = parquet.read(columns=columns).to_pylist()
        counts = Counter()
        for position, row in enumerate(rows):
            if dataset == "TextVQA_TRAIN":
                if row["set_name"] != "train":
                    raise ValueError(f"Non-TRAIN TextVQA annotation: {path}:{position}")
                source_id = str(row["image_id"])
                source_image_path = row["image"]["path"]
                qid, question, answers = str(row["question_id"]), row["question"], row["answers"]
                if not isinstance(answers, list) or len(answers) != 10:
                    raise ValueError("TextVQA TRAIN must preserve ten human answer votes")
            else:
                if row["type"] != "human":
                    counts["excluded_" + str(row["type"])] += 1
                    continue
                source_id = Path(row["imgname"]).stem
                source_image_path = row["imgname"]
                question, answers = row["query"], [row["label"]]
                qid = "human_" + hashlib.sha256((source_id + "\0" + question).encode()).hexdigest()[:24]
            if not source_id or not source_image_path or not isinstance(question, str) or not question.strip():
                raise ValueError(f"Invalid source image/question identity: {path}:{position}")
            if not all(isinstance(answer, str) and answer.strip() for answer in answers):
                raise ValueError(f"Invalid original human answer: {path}:{position}")
            if qid in question_ids:
                # Repeated identical human ChartQA annotations are one question.
                if dataset == "ChartQA_TRAIN":
                    counts["duplicate_question_identity"] += 1
                    continue
                raise ValueError(f"Duplicate original TextVQA question ID: {qid}")
            question_ids.add(qid)
            counts["eligible_human_questions"] += 1
            groups[source_id].append(dict(dataset=dataset, source_row=position, question_id=qid,
                question=question, answers=list(answers), source_image_id=source_id,
                source_image_path=source_image_path, source_parquet=str(path), original_split="train",
                annotation_origin="official_human", source_parent_id=f"{dataset}:image:{source_id}"))
        scope.append(dict(path=str(path), sha256=sha256(path), rows=len(rows), **counts))
    candidates = []
    for source_id, questions in groups.items():
        row = min(questions, key=lambda r: (order(seed, dataset, "question", r["question_id"]), r["question_id"]))
        candidates.append(dict(row, source_question_count=len(questions)))
    candidates.sort(key=lambda r: (order(seed, dataset, "parent", r["source_image_id"]), r["source_image_id"]))
    return candidates, dict(files=scope, eligible_parent_groups=len(groups),
        repository="lmms-lab/TextVQA" if dataset == "TextVQA_TRAIN" else "ahmed-masry/ChartQA",
        revision=TEXT_REVISION if dataset == "TextVQA_TRAIN" else CHART_REVISION,
        split="train", annotation_filter="ten human votes" if dataset == "TextVQA_TRAIN" else "type == human; augmented excluded",
        pool_scope="Only the explicitly listed local TRAIN shards, not a uniform sample of complete TRAIN; no official validation/test shard is used.")


def image_payloads(candidates):
    by_path = defaultdict(list)
    for row in candidates:
        by_path[row["source_parquet"]].append(row)
    found = {}
    for path, rows in by_path.items():
        wanted = {r["source_row"] for r in rows}
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
            for position in wanted.intersection(range(offset, offset + len(batch))):
                image = batch.column(0)[position - offset].as_py()
                content = image.get("bytes") if isinstance(image, dict) else image
                if not isinstance(content, bytes) or not content:
                    raise ValueError(f"Missing original image bytes: {path}:{position}")
                found[(path, position)] = content
            offset += len(batch)
            if len(found.keys() & {(path, i) for i in wanted}) == len(wanted):
                break
    if len(found) != len(candidates):
        raise ValueError("Not all requested source image rows were found")
    return found


def choose_dataset(paths, dataset, run_dir, seed, n_fit, n_val, hard, history, used):
    candidates, scope = source_candidates(paths, dataset, seed)
    fresh, previously_seen, rejected = [], [], []
    progress(f"{dataset}: {len(candidates)} eligible original TRAIN parents")
    # Fetch bounded candidate chunks; stop as soon as enough unexposed parents exist.
    for start in range(0, len(candidates), 128):
        chunk = candidates[start:start + 128]
        payloads = image_payloads(chunk)
        for candidate in chunk:
            raw = payloads[(candidate["source_parquet"], candidate["source_row"])]
            metadata = image_metadata(raw)
            identity = dict(metadata, dataset=dataset, parent_id=candidate["source_parent_id"],
                            source_image_id=candidate["source_image_id"])
            blocked = hard.matches(identity)
            duplicate = used.matches(identity)
            if blocked or duplicate:
                rejected.append(dict(source_image_id=candidate["source_image_id"], source_row=candidate["source_row"],
                                     reason="evaluation_or_reserved_overlap" if blocked else "duplicate_train_parent",
                                     match=blocked or duplicate))
                continue
            historical = history.matches(identity)
            uid = f"{dataset}_{candidate['question_id']}"
            item = {key: value for key, value in candidate.items() if key != "answers"}
            suffix = metadata.pop("suffix")
            path = Path(run_dir) / "data/train_source_images" / (metadata["image_sha256"] + suffix)
            write_new(path, raw)  # Exact released encoded bytes; never PIL.save.
            item.update(metadata, id=uid, item_id=uid, parent="pixel_" + metadata["pixel_sha256"],
                        parent_id=candidate["source_parent_id"], image_path=str(path.resolve()),
                        prompt=candidate["question"] + PROMPT_SUFFIX,
                        historical_exposure=historical, historical_exposure_detected=bool(historical))
            votes = Counter(candidate["answers"])
            training_answer = min(votes, key=lambda answer: (-votes[answer], answer))
            private = dict(answers=candidate["answers"], training_answer=training_answer,
                           training_answer_policy="most frequent original human vote; ties lexical" if dataset == "TextVQA_TRAIN" else "original human label")
            (previously_seen if historical else fresh).append((item, private))
            used.add(item, uid)
            if len(fresh) >= n_fit + n_val:
                break
        del payloads
        if len(fresh) >= n_fit + n_val:
            break
    # Validation is always history-unseen. If necessary, only fitting may reuse
    # previously exposed official TRAIN parents, with their identity references.
    val = fresh[:n_val]
    fit_pool = fresh[n_val:] + previously_seen
    fit = fit_pool[:n_fit]
    if len(val) != n_val or len(fit) != n_fit:
        raise ValueError(f"Insufficient disjoint TRAIN data for {dataset}: fit={len(fit)}/{n_fit}, val={len(val)}/{n_val}; fresh={len(fresh)}, historical={len(previously_seen)}. No VAL/TEST substitution is allowed.")
    for role, rows in (("fit", fit), ("val", val)):
        for rank, (item, _) in enumerate(rows):
            item.update(role=role, role_rank=rank)
    return fit, val, dict(source_scope=scope, examined_parent_count=len(fresh) + len(previously_seen) + len(rejected),
        fresh_accepted=len(fresh), historical_accepted_candidates=len(previously_seen),
        fit_historical_reuse=sum(bool(x[0]["historical_exposure_detected"]) for x in fit),
        rejected_counts=dict(Counter(r["reason"] for r in rejected)), rejected=rejected)


def verify(run_dir):
    """Verify prepared input copies, isolated targets, image hashes and split guards."""
    data = Path(run_dir) / "data"
    lineage = json.loads((data / "lineage.json").read_text())
    for name, record in lineage["evaluation_files"].items():
        if sha256(data / name) != record["sha256"]:
            raise ValueError(f"Copied evaluation bytes changed: {name}")
    train = json.loads((data / "train_manifest.json").read_text())
    private = json.loads((data / "train_targets_private.json").read_text())
    seen, fit_ids = set(), set()
    for split in ("fit", "val"):
        for row in train["splits"][split]:
            if any(key in row for key in ("answers", "answer", "training_answer", "label")):
                raise ValueError("Training public manifest contains a target")
            if row["pixel_sha256"] in seen:
                raise ValueError("TRAIN fit/val parent overlap")
            seen.add(row["pixel_sha256"])
            if split == "fit":
                fit_ids.add(row["id"])
            if sha256(row["image_path"]) != row["image_sha256"]:
                raise ValueError(f"Original TRAIN image changed: {row['image_path']}")
            with Image.open(row["image_path"]) as image:
                if pixel_sha256(image) != row["pixel_sha256"]:
                    raise ValueError("Original TRAIN RGB hash changed")
            if row["id"] not in private["targets"]:
                raise ValueError("Missing private training target")
    if not {row["id"] for row in train["splits"]["calibration"]} <= fit_ids:
        raise ValueError("Calibration must be an explicitly recorded fit subset")
    for filename in lineage["prepared_files"]:
        if sha256(data / filename) != lineage["prepared_files"][filename]:
            raise ValueError(f"Prepared data/config changed: {filename}")
    return dict(complete=True, counts={k: len(v) for k, v in train["splits"].items()},
                original_train_images_verified=len(seen), eval_manifest_sha256=lineage["evaluation_files"]["manifest.json"]["sha256"])


def build(run_dir=RUN, source_paths=None, history_root=None, full_run=FULL_RUN,
          reserved_manifest=RESERVED, seed=20261119, fit_per_dataset=256,
          val_per_dataset=32, calibration_per_dataset=16, strict_eval=True):
    run_dir, full_run = Path(run_dir).resolve(), Path(full_run).resolve()
    data = run_dir / "data"
    if (data / "lineage.json").exists():
        # A completed preparation is immutable and does not re-scan a moving
        # history tree; it verifies the already frozen selection instead.
        return verify(run_dir)
    source_paths = _default_sources(run_dir) if source_paths is None else source_paths
    if set(source_paths) != set(DATASETS):
        raise ValueError(f"Exactly these TRAIN datasets are required: {DATASETS}")
    hard = Registry()
    evaluation_files = {}
    for name in ("manifest.json", "timing_manifest.json", "targets_private.json"):
        path = full_run / "data" / name
        raw = path.read_bytes()
        write_new(data / name, raw)
        evaluation_files[name] = dict(source=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), copy_policy="identical original bytes")
    evaluation = json.loads((data / "manifest.json").read_text())
    eval_counts = dict(Counter(row["dataset"] for row in evaluation["items"]))
    eval_parents = len({row["pixel_sha256"] for row in evaluation["items"]})
    if strict_eval and (eval_counts != EVAL_COUNTS or eval_parents != 5437):
        raise ValueError(f"Unexpected full-evaluation population: {eval_counts}, parents={eval_parents}")
    for row in evaluation["items"]:
        hard.add(row, "official_eval#" + row["id"])
    # Inventory supplies optional white-composited RGBA identities, absent from
    # some inference manifest versions. No evaluation answers are read here.
    inventory = full_run / "data/inventory.json"
    inventory_record = None
    if inventory.is_file():
        obj = json.loads(inventory.read_text())
        for row in identity_rows(obj):
            hard.add(row, "official_eval_inventory")
        inventory_record = dict(path=str(inventory), sha256=sha256(inventory))
    reserved_manifest = Path(reserved_manifest).resolve()
    reserved = json.loads(reserved_manifest.read_text())["confirmation_identity_only"]
    allowed = {"dataset", "image_sha256", "item_id", "parent_id", "pixel_sha256"}
    if any(set(row) - allowed for row in reserved) or (strict_eval and len(reserved) != 240):
        raise ValueError("Reserved roster must contain only the expected identity fields")
    for row in reserved:
        hard.add(row, "reserved_confirmation#" + row["item_id"])
    history_root = ROOT / "Qwen_vl/outputs" if history_root is None else Path(history_root)
    progress("Indexing historical manifest identities (no historical answers or predictions used)")
    history, history_audit = load_history(history_root, [run_dir, full_run])
    used, splits, targets, dataset_audit = Registry(), {"fit": [], "val": [], "calibration": []}, {}, {}
    for dataset in DATASETS:
        fit, val, audit = choose_dataset(source_paths[dataset], dataset, run_dir, seed,
                                         fit_per_dataset, val_per_dataset, hard, history, used)
        for role, pairs in (("fit", fit), ("val", val)):
            for item, private in pairs:
                splits[role].append(item)
                targets[item["id"]] = private
        calibration = sorted((item for item, _ in fit), key=lambda row: (order(seed, dataset, "calibration", row["parent"]), row["parent"]))[:calibration_per_dataset]
        if len(calibration) != calibration_per_dataset:
            raise ValueError("Calibration count exceeds the fitting parent count")
        splits["calibration"].extend(dict(item, role="calibration", role_rank=rank, calibration_reuses_fit=True) for rank, item in enumerate(calibration))
        dataset_audit[dataset] = audit
    for split in ("fit", "val"):
        splits[split].sort(key=lambda row: (order(seed, split, "schedule", row["id"]), row["id"]))
    train_manifest = dict(schema=1, complete=True, seed=seed, splits=splits,
        counts={key: len(value) for key, value in splits.items()},
        calibration_policy="32 parents are an explicitly identified hash-selected subset of fit, not an independent validation set",
        selection_policy="Parent and question hashes of seed and input identity only; no answers, predictions, or evaluation scores determine selection; history-unseen validation; historical TRAIN reuse permitted only in fit if fresh parents are insufficient",
        image_policy="Original embedded TRAIN bytes copied without decoding/re-encoding; RGB and white-composited Qwen raster hashes recorded",
        exclusions=dict(official_eval_qa=len(evaluation["items"]), official_eval_parents=eval_parents,
                        reserved_confirmation_parents=len(reserved), fit_eval_overlap=0, val_eval_overlap=0,
                        fit_reserved_overlap=0, val_reserved_overlap=0, fit_val_overlap=0))
    n_fit = len(splits["fit"])
    protocol = dict(schema=1, seed=seed, single_seed_exploration=True,
        arms=list(ARMS), trained_arms=list(TRAINED_ARMS), baseline="rres20",
        training=dict(epochs=3, examples_per_epoch=n_fit, updates_per_epoch=n_fit,
                      updates=3 * n_fit, effective_parent_batch_size=1,
                      fixed_schedule="random.Random(20261119); each of three epochs independently shuffles a fresh list of saved fit indices; all four arms share the resulting schedule; no early stopping",
                      schedule_file="training/schedule.json",
                      validation_every_updates=256, validation_updates=list(range(256, 3 * n_fit + 1, 256)),
                      checkpoint_selection="minimum mean validation answer-token cross entropy; tie goes to earlier update; exactly one selected checkpoint per arm",
                      target_policy="original human TRAIN labels only; majority raw vote for TextVQA; no teacher, synthetic QA, evaluation tuning, or TEST/VAL training",
                      calibration_reuses_fit=True, calibration_parent_count=len(splits["calibration"])),
        evaluation=dict(dataset_counts=eval_counts, qa_per_arm=len(evaluation["items"]),
                        total_new_qa=len(evaluation["items"]) * len(ARMS),
                        manifest="manifest.json", timing_manifest="timing_manifest.json", private_targets="targets_private.json",
                        metric_policy="real native dataset scoring, same frozen author recipe as historical full run",
                        historical_references=["Full", "HAWK"], historical_reference_rerun=False,
                        historical_reference_limitation="Historical reference uses the same recipe; different execution sessions cannot establish a paired timing advantage"),
        stop_policy="No change to candidate count, labels, selection criteria, epochs, or full-evaluation population after evaluation begins")
    save(data / "train_manifest.json", train_manifest)
    save(data / "train_targets_private.json", dict(schema=1, targets=targets))
    save(data / "protocol.json", protocol)
    save(data / "preparation_audit.json", dict(schema=1, datasets=dataset_audit, history=history_audit,
        hard_exclusion_registry=hard.summary(), reserved=dict(path=str(reserved_manifest), sha256=sha256(reserved_manifest),
        access="confirmation_identity_only; no reserved targets accessed or copied"), official_inventory=inventory_record))
    prepared_files = {name: sha256(data / name) for name in ("train_manifest.json", "train_targets_private.json", "protocol.json", "preparation_audit.json")}
    save(data / "lineage.json", dict(schema=1, complete=True, evaluation_files=evaluation_files,
         prepared_files=prepared_files, evaluation_population=dict(qa=len(evaluation["items"]), parents=eval_parents, dataset_counts=eval_counts),
         inference_dependency_policy="Prepared original image files and copied data/config are dependencies; historical manifests, source parquets, and live navigation documents are lineage only and are not runtime inference dependencies"))
    result = verify(run_dir)
    progress(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--full-run", type=Path, default=FULL_RUN)
    parser.add_argument("--reserved-manifest", type=Path, default=RESERVED)
    parser.add_argument("--history-root", type=Path, default=ROOT / "Qwen_vl/outputs")
    parser.add_argument("--text-source", type=Path, action="append")
    parser.add_argument("--chart-source", type=Path, action="append")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify(args.run_dir), ensure_ascii=False))
        return
    sources = None
    if args.text_source or args.chart_source:
        if not args.text_source or not args.chart_source:
            parser.error("Both TRAIN source types must be specified together")
        sources = {"TextVQA_TRAIN": args.text_source, "ChartQA_TRAIN": args.chart_source}
    print(json.dumps(build(args.run_dir, source_paths=sources, history_root=args.history_root,
                          full_run=args.full_run, reserved_manifest=args.reserved_manifest), ensure_ascii=False))


if __name__ == "__main__":
    main()
