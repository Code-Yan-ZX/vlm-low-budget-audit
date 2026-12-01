"""Resumable native fit/val cache with an input-only acquisition barrier.

The acquisition roster is durably written after all input features/seed scores
and before any answer-conditioned teacher. All other training arms may consume
the complete fit cache; active/random arms explicitly consume equal subsets.
No screen, confirmation or dev answer enters this module's teacher builder.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import re
import time

import torch

from . import annotations
from .student import active_selection, teacher_reliability

HERE = Path(__file__).resolve().parent
QWEN = HERE.parents[1]
PUBLIC = {"dataset", "item_id", "image_path", "image_sha256", "question"}
OPTIONAL_PUBLIC = {"options", "stem", "hint", "has_image"}
SOURCE_SEEDS = (11, 23, 37)
ACQUISITION_SEED = 2026111520


def _runtime():
    return importlib.import_module(__package__ + ".runtime")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, content):
    path = Path(path)
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def _save(path, content):
    path = Path(path)
    temporary = Path(str(path)+".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(child) for child in value)
    return value


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(child, device) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(child, device) for child in value)
    return value


def _public(item):
    return {key: item[key] for key in PUBLIC | OPTIONAL_PUBLIC if key in item}


def _embed(engine, text, device):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Nonempty public text required")
    ids = engine.tok(text, add_special_tokens=True, return_tensors="pt", truncation=False)["input_ids"]
    if not 0 < ids.shape[1] <= 4096:
        raise ValueError("Public text exceeds explicit length guard; no truncation")
    with torch.no_grad():
        return engine.model.get_input_embeddings()(ids.to(device))[0].detach().to(torch.bfloat16)


def public_roles(item):
    """Parse only explicit public options; remove option labels from embeddings.

    Embedded multiline options are recognized only with >=2 ordered labels.
    A bare option letter in an ordinary open question is never treated as MCQ.
    """
    if set(item) - (PUBLIC | OPTIONAL_PUBLIC) or not PUBLIC <= set(item):
        raise ValueError("Only public question/image/options fields are accepted")
    question = str(item["question"])
    stem = str(item.get("stem", question))
    raw = item.get("options")
    if isinstance(raw, dict):
        options = [str(value) for _, value in sorted(raw.items()) if value is not None and str(value).strip()]
    elif isinstance(raw, (list, tuple)):
        options = [str(value) for value in raw if value is not None and str(value).strip()]
    elif raw is None:
        options = []
        pattern = re.compile(r"(?m)^\s*([A-H])[.)、:]\s+(.+?)(?=\n\s*[A-H][.)、:]\s+|\Z)", re.S)
        matches = list(pattern.finditer(question))
        labels = [match.group(1) for match in matches]
        if len(matches) >= 2 and labels == list("ABCDEFGH"[:len(matches)]) and matches[0].start() > 0:
            stem = question[:matches[0].start()].strip()
            options = [match.group(2).strip() for match in matches]
    else:
        raise ValueError("Public options must be a mapping or sequence")
    if item.get("hint"):
        stem = str(item["hint"]) + "\n" + stem
    if not stem.strip():
        raise ValueError("Empty public question stem")
    return stem, options


@torch.no_grad()
def inference_inputs(engine, public_item, ctx, variant=0):
    """Return B=1 model inputs using exclusively public image/question content.

    Common keys: features, question, question_mask. Idea 15 additionally returns
    contextual_question; idea 16 adds stem/stem_mask/options/option_mask, all
    with batch axes. The contextual encoder's real execution is in this call
    and must therefore be included in end-to-end inference timing.
    """
    stem, options = public_roles(public_item)
    device = ctx["V"].device
    features = torch.stack([ctx["V"], *ctx["DS"]])[None].to(torch.bfloat16)
    question = ctx["question_embeddings"][None].to(torch.bfloat16)
    batch = dict(features=features, question=question,
                 question_mask=torch.ones(question.shape[:2], dtype=torch.bool, device=device))
    if variant in (15, "15", "contextual", "contextual_question"):
        contextual = _runtime().contextual_question(engine, ctx["question_embeddings"], depth=2)[None]
        batch["contextual_question"] = contextual.to(torch.bfloat16)
    if variant in (16, "16", "role", "role_question", "role_options"):
        embedded_stem = _embed(engine, stem, device)
        embedded_options = [_embed(engine, text, device) for text in options]
        length = max([len(option) for option in embedded_options], default=1)
        dimension = embedded_stem.shape[-1]
        padded = torch.zeros((len(options), length, dimension), device=device, dtype=torch.bfloat16)
        mask = torch.zeros((len(options), length), device=device, dtype=torch.bool)
        for index, option in enumerate(embedded_options):
            padded[index, :len(option)] = option
            mask[index, :len(option)] = True
        batch.update(stem=embedded_stem[None], stem_mask=torch.ones((1, len(embedded_stem)), device=device, dtype=torch.bool),
                     options=padded[None], option_mask=mask[None])
    return batch


def original_aliases(item, maximum=3):
    """Original aliases only; retain annotator frequencies and first-alias anchor."""
    answers = item.get("answers")
    if not answers or any(not isinstance(value, str) for value in answers):
        raise ValueError("Original human answer strings required")
    counts = Counter(value for value in answers if value.strip())
    if not counts:
        raise ValueError("No nonempty original answer")
    first = next(value for value in answers if value.strip())
    position = {value: answers.index(value) for value in counts}
    aliases = [first] + [value for value in sorted(counts, key=lambda value: (-counts[value], position[value])) if value != first]
    aliases = aliases[:maximum]
    return aliases, torch.tensor([counts[value] for value in aliases], dtype=torch.float32), dict(
        original_vote_count=len(answers), selected_vote_count=sum(counts[value] for value in aliases),
        original_alias_counts=dict(counts), selection="first_original_alias_then_frequency_no_model_likelihood",
        equivalence_human_verified=False,
        source="original_human_annotations; TextVQA votes retained rather than deduplicated weights")


def silver_negative(item):
    """Use a different existing same-page QA answer, explicitly only a silver rival."""
    aliases = {re.sub(r"\s+", " ", answer.casefold()).strip() for answer in item["answers"]}
    for other in item.get("original_questions", []):
        if str(other.get("question", "")).strip() == str(item["question"]).strip():
            continue
        for value in other.get("answers", []):
            normal = re.sub(r"\s+", " ", str(value).casefold()).strip()
            if normal and normal not in aliases:
                return str(value), dict(source="different_original_same_page_human_QA_answer",
                                        verified_wrong_for_current_question=False, silver_negative=True,
                                        other_question=other.get("question"))
    return None, dict(reason="no_distinct_existing_same_page_QA_answer", silver_negative=False)


def _model_sources(models):
    result = {}
    for seed in SOURCE_SEEDS:
        name = f"bag{seed}"
        if name not in models:
            raise ValueError("All three frozen seed models are required before active acquisition")
        model = models[name]
        path = Path(getattr(model, "checkpoint_path", QWEN/f"outputs/paired_pruning/run_20261111/checkpoints/bag_rank__seed_{seed}.pt"))
        digest = hashlib.sha256()
        for key, value in sorted(model.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        result[name] = dict(path=str(path.resolve()) if path.exists() else None,
                            checkpoint_sha256=_sha(path) if path.exists() else None,
                            loaded_state_sha256=digest.hexdigest())
    return result


def _panel(manifest):
    items, seen = [], set()
    for dataset, splits in manifest["datasets"].items():
        for role in ("fit", "val"):
            for item in splits[role]:
                if item.get("role") != role or item.get("dataset") != dataset or item.get("original_split") != "train":
                    raise ValueError("Cache labels require explicit fit/val from original TRAIN")
                if item["item_id"] in seen:
                    raise ValueError("Duplicate cache item ID")
                seen.add(item["item_id"])
                if _sha(item["image_path"]) != item["image_sha256"]:
                    raise ValueError("Frozen cache input image changed")
                items.append(item)
    return items


def _stem(item):
    return hashlib.sha256(item["item_id"].encode()).hexdigest()[:24]


def _context(row, device):
    features = row["features"].to(device)
    return dict(prep=_move(row["_prep"], device), V=features[0], DS=list(features[1:]),
                question_embeddings=row["question"].to(device), message=row["_message"],
                dataset=row["dataset"], sampling=row.get("sampling", {}),
                source_image_sha256=row["image_sha256"])


def _input_row(engine, item, models):
    runtime = _runtime()
    public = _public(item)
    # Runtime's native template accepts exactly its five public fields.
    ctx = runtime.prepare_context(engine, {key: public[key] for key in PUBLIC})
    batch = inference_inputs(engine, public, ctx, 16)
    contextual = runtime.contextual_question(engine, ctx["question_embeddings"], depth=2)
    stem, _ = public_roles(public)
    content = _embed(engine, stem, ctx["V"].device)
    augmented = _embed(engine, item["question"] + "\nProvide a short answer.", ctx["V"].device)
    scores = []
    for seed in SOURCE_SEEDS:
        output = runtime.scorer_output(models[f"bag{seed}"], ctx)
        values = output["scores"].reshape(-1).detach().float().cpu()
        if len(values) != ctx["prep"]["n_vis"] or not torch.isfinite(values).all():
            raise ValueError("Frozen seed scores do not match native visual count")
        scores.append(values)
    high_image, high_geometry = runtime.stock_image(engine, {key: public[key] for key in PUBLIC}, 1024)
    low_image, low_geometry = runtime.stock_image(engine, {key: public[key] for key in PUBLIC}, 512)
    del high_image, low_image
    grid = ctx["prep"]["gthw"].reshape(-1, 3)[0, 1:].detach().cpu().tolist()
    merged = (int(grid[0])//2, int(grid[1])//2)
    structure = annotations.build_structure_metadata(
        item, high_geometry["source_to_output"], grid=merged,
        output_size=(int(grid[1])*16, int(grid[0])*16),
        readability_affine=low_geometry["source_to_output"])
    row = dict(features=batch["features"][0], question=batch["question"][0],
               question_content=content, contextual_question=contextual, aug_question=augmented,
               option_embeddings=batch["options"][0], option_mask=batch["option_mask"][0],
               question_content_mask=batch["stem_mask"][0], group=item["dataset"],
               role=item["role"], parent_id=item.get("parent_id", item["item_id"]),
               item_id=item["item_id"], dataset=item["dataset"], image_sha256=item["image_sha256"],
               independent_labels=True, seed_scores=torch.stack(scores),
               _prep={key: ctx["prep"][key] for key in ("ids", "gthw", "img_start", "img_end", "n_vis")},
               _message=ctx["message"], sampling=ctx.get("sampling", {}), structure=structure,
               stock_source_to_output=high_geometry["source_to_output"],
               readability_source_to_output=low_geometry["source_to_output"],
               variant_inputs={"prompt_consistency": dict(aug_question=augmented, eligible=True,
                               construction="same_public_question_only_output_instruction_replaced")},
               label_stage="input_only_no_answer_teacher")
    return _cpu(row)


def _write_rosters(cache, input_rows, input_index):
    path = cache/"active_rosters.json"
    random_ids, active_ids, groups = [], [], {}
    for dataset in sorted({row["dataset"] for row in input_rows if row["role"] == "fit"}):
        rows = [row for row in input_rows if row["role"] == "fit" and row["dataset"] == dataset]
        count = max(1, len(rows)//2)
        seed = ACQUISITION_SEED + int(hashlib.sha256(dataset.encode()).hexdigest()[:8], 16)
        scores = torch.stack([row["seed_scores"] for row in rows])
        embeddings = torch.stack([row["features"][0].float().mean(0) for row in rows])
        chosen = active_selection(scores, embeddings, count, min(256, scores.shape[-1]), seed=seed).tolist()
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed+1)).tolist()
        random = order[:count]
        rotated = False
        if set(random) == set(chosen) and count < len(rows):
            # Input-only deterministic rotation ensures distinct controls, with
            # no exposure to teacher labels or held-out scores.
            random = order[1:count+1]
            rotated = True
        active_ids.extend(rows[index]["item_id"] for index in chosen)
        random_ids.extend(rows[index]["item_id"] for index in random)
        groups[dataset] = dict(candidates=len(rows), selected=count, seed=seed, random_roster_rotated=rotated)
    roster = dict(random_fit=random_ids, active_fit=active_ids,
                  val=[row["item_id"] for row in input_rows if row["role"] == "val"],
                  selection=dict(uses_answers=False, uses_teacher=False, uses_screen_or_confirmation=False,
                                 criterion="frozen_three_seed_selection_disagreement_plus_input_feature_diversity",
                                 random_fraction=.2, diversity_weight=.5, per_dataset=groups,
                                 source_input_files={entry["path"]: entry["sha256"] for entry in input_index},
                                 teacher_budget_scope="equal subset label consumption per arm; shared cache also labels remaining fit rows for other arms"))
    if path.exists():
        if json.loads(path.read_text()) != roster:
            raise ValueError("Frozen pre-teacher active roster changed")
    else:
        _json(path, roster)
    return roster


def uniform_keep(grid, k):
    """Exactly K unique spatially spread raster indices, without learned inputs."""
    rows, cols = map(int, grid)
    if not 1 <= k <= rows*cols:
        raise ValueError("Invalid uniform token budget")
    # Choose a nearly square stratification, then distribute residual samples
    # evenly across rows. This avoids a flat-raster pattern using two columns.
    bands = min(rows, k, max(1, int((k*rows/cols)**.5)))
    while (k+bands-1)//bands > cols:
        bands += 1
    allocations = [k//bands + (index < k % bands) for index in range(bands)]
    chosen = []
    for band, number in enumerate(allocations):
        row = min(rows-1, int((band+.5)*rows/bands))
        for index in range(number):
            col = min(cols-1, int((index+.5)*cols/number))
            chosen.append(row*cols+col)
    result = torch.tensor(sorted(chosen), dtype=torch.long)
    if len(result.unique()) != k:
        raise AssertionError("Uniform construction failed exact cardinality")
    return result


def _budget_targets(engine, ctx, teacher, seed_scores, answer):
    from scripts.multistream_oracle.oracle import answer_token_ids, build_gold_batch, forward_gold
    device = ctx["V"].device
    targets = answer_token_ids(engine.tok, answer, device, max_answer_tokens=128)
    grid = ctx["prep"]["gthw"].reshape(-1, 3)[0, 1:].detach().cpu().tolist()
    grid = (int(grid[0])//2, int(grid[1])//2)
    maps, audit = {}, {}
    with torch.no_grad():
        for k in (64, 128, 256):
            if k > len(teacher):
                continue
            candidates = {"magnitude_topk": teacher.argsort(descending=True, stable=True)[:k].sort().values,
                          "frozen_bag11_topk": seed_scores[0].argsort(descending=True, stable=True)[:k].sort().values,
                          "uniform": uniform_keep(grid, k)}
            losses = {}
            for name, keep in candidates.items():
                _, loss = forward_gold(engine, build_gold_batch(engine, ctx["prep"], ctx["V"], ctx["DS"], targets, keep.to(device)))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite limited-pool budget teacher loss")
                losses[name] = float(loss)
            selected = min(losses, key=lambda name: (losses[name], name))
            membership = torch.zeros_like(teacher, dtype=torch.float32)
            membership[candidates[selected]] = 1
            maps[str(k)] = membership
            audit[str(k)] = dict(candidate_losses=losses, selected=selected,
                                  selected_indices=candidates[selected].tolist(),
                                  answer_dependent=True, scope="offline_limited_three_candidate_pool_not_deployable")
    return maps, audit


def _label_row(engine, item, input_row, partial_path, barrier_path):
    if not barrier_path.is_file():
        raise AssertionError("No answer-conditioned teacher before active roster is durable")
    runtime = _runtime()
    device = next(engine.model.parameters()).device
    context = _context(input_row, device)
    record = torch.load(partial_path, map_location="cpu", weights_only=False) if partial_path.exists() else {}
    aliases, weights, aliases_audit = original_aliases(item)

    def stage(name, calculate):
        if name not in record:
            started = time.perf_counter()
            record[name] = _cpu(calculate())
            record.setdefault("_stage_timings_seconds", {})[name] = time.perf_counter()-started
            _save(partial_path, record)
        return record[name]

    maps = [stage(f"alias_{index}", lambda alias=alias: runtime.teacher_map(engine, context, alias))
            for index, alias in enumerate(aliases)]
    primary = maps[0]["scores"].float()
    visual_words = stage("visual_words", lambda: runtime.teacher_map(engine, context, aliases[0], visual_words=True))
    wrong, negative_audit = silver_negative(item)
    contrastive = (stage("contrastive", lambda: runtime.teacher_map(engine, context, aliases[0], wrong=wrong))
                   if wrong is not None else None)
    def full_qa():
        result = runtime.generate(engine, context, None, 128, False)
        return dict(prediction=result["text"], score=runtime.score_item(item, result["text"]),
                    truncated=bool(result["truncated"]), answer_free_generation=True)
    full = stage("full_qa", full_qa)
    budgets = stage("budget_teachers", lambda: _budget_targets(engine, context, primary,
                                                             input_row["seed_scores"], aliases[0]))
    alias_maps = torch.stack([value["scores"].float() for value in maps])
    reliability = teacher_reliability(alias_maps[None], torch.tensor([full["score"]]),
                                      min(256, len(primary)), minimum=0.)[0]
    readable = annotations.training_answer_readability(item, input_row["structure"], allow_validation=True)
    result = dict(input_row)
    result.update(teacher=primary, alias_maps=alias_maps, alias_weights=weights,
                  aliases=aliases, alias_audit=aliases_audit, visual_words=visual_words["scores"].float(),
                  visual_answer_weights=visual_words.get("word_weights"), reliability=reliability,
                  teacher_correctness=float(full["score"]), full_qa=full,
                  budget_teachers=budgets[0], budget_teacher_audit=budgets[1],
                  answer_readability=readable, label_stage="complete_fit_val_offline_teachers",
                  teacher_stage_seconds=record.get("_stage_timings_seconds", {}),
                  teacher_audit=dict(answer_dependent=True, deployable=False,
                                     scope="fit_or_validation_only_original_human_answers",
                                     primary_answer_alias=aliases[0], alias_nlls=[value["nll"] for value in maps],
                                     reliability_formula="full_QA_score_times_alias_top256_Jaccard_agreement",
                                     label_cost_scope="all cache labels generated; active/random arms consume only pre-frozen subsets"),
                  pending={})
    if contrastive is not None:
        result["contrastive"] = contrastive["scores"].float()
        result["contrastive_audit"] = dict(negative=wrong, **negative_audit)
    else:
        result["pending"]["contrastive"] = negative_audit["reason"]
    if readable.get("available") and type(readable.get("any_matched_occurrence_passes_silver")) is bool:
        result["readability_mask"] = readable["any_matched_occurrence_passes_silver"]
        result["readability_source"] = "original_annotation_OCR_projected_height_and_character_width_silver"
        result["readability_interpretation"] = "silver_projection_height_KD; human legibility and identifiability unverified"
    else:
        result["pending"]["readability_mask"] = readable.get("reason", "missing_independent_readability_label")
    return _cpu(result)


def build_cache(engine, run_dir, manifest, models):
    """Build real native input/teacher caches for all fit/val rows, resumably.

    index.json is marked complete only after all atomic rows have final SHA256s.
    Each label substage is saved separately, so interruption does not recompute
    all aliases, visual teachers, full QA, and budget candidates for a row.
    """
    run = Path(run_dir).resolve()
    cache = run/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "labels", "rows"):
        (cache/name).mkdir(exist_ok=True)
    items = _panel(manifest)
    provenance = dict(schema=1, model_checkpoints=_model_sources(models),
                      manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                      code_sha256={str(path): _sha(path) for path in (Path(__file__), HERE/"runtime.py", HERE/"student.py", HERE/"annotations.py")},
                      source_images={item["item_id"]: item["image_sha256"] for item in items})
    provenance_path, index_path = cache/"provenance.json", cache/"index.json"
    if provenance_path.exists():
        if json.loads(provenance_path.read_text()) != provenance:
            raise ValueError("Cache source/model/protocol changed; use an isolated run directory")
    else:
        _json(provenance_path, provenance)
    if index_path.exists():
        existing = json.loads(index_path.read_text())
        if existing.get("complete"):
            for entry in existing["rows"]:
                if _sha(entry["path"]) != entry["sha256"]:
                    raise ValueError("Completed cache row changed")
            return existing
    begun = time.perf_counter()
    input_index, input_rows = [], []
    for item in items:
        path = cache/"inputs"/(_stem(item)+".pt")
        if not path.exists():
            _save(path, _input_row(engine, item, models))
        row = torch.load(path, map_location="cpu", weights_only=False)
        if row["item_id"] != item["item_id"] or row["image_sha256"] != item["image_sha256"]:
            raise ValueError("Input cache identity changed")
        input_rows.append(row)
        input_index.append(dict(path=str(path), sha256=_sha(path), item_id=item["item_id"],
                                role=item["role"], parent_id=row["parent_id"], dataset=item["dataset"]))
        _json(index_path, dict(complete=False, stage="input_features", input_rows=input_index, rows=[],
                              input_complete=len(input_rows), expected=len(items)))
    rosters = _write_rosters(cache, input_rows, input_index)
    # Strict barrier: all input features and score-based selection are complete.
    rows = []
    for item, input_row in zip(items, input_rows):
        path = cache/"rows"/(_stem(item)+".pt")
        if not path.exists():
            partial = cache/"labels"/(_stem(item)+".pt")
            _save(path, _label_row(engine, item, input_row, partial, cache/"active_rosters.json"))
        row = torch.load(path, map_location="cpu", weights_only=False)
        if row["label_stage"] != "complete_fit_val_offline_teachers":
            raise ValueError("Incomplete row cannot enter the training cache")
        rows.append(dict(path=str(path), sha256=_sha(path), item_id=item["item_id"], role=item["role"],
                         parent_id=row["parent_id"], dataset=item["dataset"], pending=row.get("pending", {})))
        _json(index_path, dict(complete=False, stage="offline_teachers", rows=rows,
                              input_rows=input_index, labels_complete=len(rows), expected=len(items)))
    index = dict(schema=1, complete=True, stage="complete", rows=rows, input_rows=input_index,
                 expected=len(items), active_rosters=str(cache/"active_rosters.json"),
                 active_rosters_sha256=_sha(cache/"active_rosters.json"), provenance=str(provenance_path),
                 provenance_sha256=_sha(provenance_path), elapsed_seconds=time.perf_counter()-begun,
                 teacher_roles=["fit", "val"], teacher_screen_or_confirmation=False,
                 active_teacher_budget=len(rosters["active_fit"]), random_teacher_budget=len(rosters["random_fit"]),
                 actual_shared_cache_label_rows=len(rows))
    _json(index_path, index)
    return index
