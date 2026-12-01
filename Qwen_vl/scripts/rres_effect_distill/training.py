"""Train a native merger on matched, within-context character swap effects."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import random
import time

from PIL import Image, ImageChops

from scripts.rres_counterfactual_train.training import (
    Runtime as NativeRuntime, pair_labels, projection_digest, schedule, validation,
)
from scripts.rres_edit_transplant.worker import rectangle_indices
from scripts.rres_field_distill.runtime import Runtime as ProjectionRuntime, tensor_digest
from scripts.rres_repair.common import append, read, save, sha, status
from scripts.rres_repair.training import tensor_save


ORDINARY = "ordinary_ce"
SHUFFLED = "shuffled_delta"
ALIGNED = "intervention_delta"
TRAINED = (ORDINARY, SHUFFLED, ALIGNED)


class Runtime(NativeRuntime):
    """Native stock inputs in training; materialized exact 2× RGB only for teacher labels."""

    def _geometry(self, path):
        geometry = super()._geometry(path)
        if str(path.resolve()) in self.exact_rasters:
            width, height = geometry["low_size"]
            geometry["up_size"] = (2 * width, 2 * height)
        return geometry

    def prepare_teacher_high(self, item, answer, prior):
        prepared = ProjectionRuntime.prepare(self, item, view="up", answer=answer)
        audit = prepared["audit"]
        width, height = prior["wh"]
        grid = [1, 2 * height // 14, 2 * width // 14]
        if (audit["low_rgb_sha256"] != item["view"]["rgb_sha256"]
                or audit["delivered_rgb_sha256"] != prior["high_rgb"][item["id"]]
                or audit["delivered_size"] != [2 * width, 2 * height] or audit["grid"] != [grid]):
            raise ValueError(f"Teacher upsampling does not descend from the exact low raster: {item['id']}")
        return prepared


def edit_geometry(items, pairs):
    """Freeze target rows as actual changed low/high RGB support plus one native cell."""
    records = {}
    for parent, (a_id, b_id) in pairs.items():
        a, b = items[a_id], items[b_id]
        images = []
        highs = []
        record = {"id_by_side": {"a": a_id, "b": b_id}, "high_rgb": {}}
        for item in (a, b):
            with Image.open(item["image_path"]) as image:
                image = image.copy()
            images.append(image)
            high = image.resize((2 * image.width, 2 * image.height), Image.Resampling.BICUBIC)
            highs.append(high)
            record["high_rgb"][item["id"]] = hashlib.sha256(high.tobytes()).hexdigest()
        low_box = ImageChops.difference(*images).getbbox()
        high_box = ImageChops.difference(*highs).getbbox()
        if not low_box or not high_box:
            raise ValueError(f"Counterfactual images do not differ at both scales: {parent}")
        width, height = images[0].size
        cols, rows = width // 28, height // 28
        lx0, ly0, lx1, ly1 = low_box
        hx0, hy0, hx1, hy1 = high_box
        union = (min(lx0, hx0 // 2), min(ly0, hy0 // 2),
                 max(lx1, (hx1 + 1) // 2), max(ly1, (hy1 + 1) // 2))
        box = [max(0, union[0] // 28 - 1), max(0, union[1] // 28 - 1),
               min(cols, (union[2] + 27) // 28 + 1), min(rows, (union[3] + 27) // 28 + 1)]
        hi_box = [value * 2 for value in box]
        record.update(wh=[width, height], measured_low_difference_xyxy=list(low_box),
                      measured_high_difference_xyxy=list(high_box), target_low_xyxy=box,
                      target_high_xyxy=hi_box, low_indices=rectangle_indices(box, cols),
                      high_indices=rectangle_indices(hi_box, cols * 2))
        records[parent] = record
    return records


def sibling_shuffle(pairs, seed):
    """Shuffle both directed labels together, with no family mapped to itself."""
    parents = sorted(pairs)
    if len(parents) < 2:
        raise ValueError("The matched shuffle requires two or more edited parents")
    random.Random(seed + 319).shuffle(parents)
    return dict(zip(parents, parents[1:] + parents[:1]))


def gap_at(prepared, logits, contrast):
    pos = contrast["index"]
    prefix = contrast["shared_answer_prefix_ids"]
    answer_start = prepared["prompt_length"]
    seen = prepared["inputs"]["input_ids"][0, answer_start:answer_start + pos].detach().cpu().tolist()
    gold_token = int(prepared["targets"][0, pos])
    if seen != prefix or gold_token != contrast["gold"]:
        raise ValueError("Paired label scoring did not retain the receiver's common prefix")
    return logits[pos, contrast["foil"]] - logits[pos, contrast["gold"]]


def splice(torch, recipient, donor, indices):
    """Retain detached recipient context, accepting live donor rows for the selected region."""
    if recipient.ndim != 2 or recipient.shape != donor.shape or recipient.dtype != donor.dtype:
        raise ValueError("Recipient and donor must share the exact native merger interface")
    rows = torch.tensor(indices, dtype=torch.long, device=donor.device)
    return recipient.detach().index_copy(0, rows, donor.index_select(0, rows))


@contextmanager
def visual_rows(runtime, count, replace=None):
    trace = {"calls": 0}

    def hook(_module, _args, output):
        trace["calls"] += 1
        if trace["calls"] != 1 or output.ndim != 2 or output.shape[0] != count:
            raise ValueError("Expected one flat native merger output in this offline call")
        trace["raw"] = output
        if replace is None:
            trace["sent"] = output
            return None
        trace["sent"] = replace(output)
        return trace["sent"]

    with runtime.model.model.visual.register_forward_hook(hook):
        yield trace
    if trace["calls"] != 1:
        raise RuntimeError("Offline answer row did not run the Qwen visual tower once")


def scoped_logits(runtime, prepared, replace=None):
    grid = prepared["audit"]["grid"][0]
    count = grid[1] * grid[2] // 4
    with visual_rows(runtime, count, replace=replace) as trace:
        logits = runtime.answer_logits(prepared)
    return logits, trace


def mixed_inputs(receiver, donor):
    if receiver["audit"]["grid"] != donor["audit"]["grid"]:
        raise ValueError("Sibling rasters cannot share the receiver's native input positions")
    inputs = dict(receiver["inputs"])
    inputs["pixel_values"] = donor["inputs"]["pixel_values"]
    return receiver | {"inputs": inputs}


def soft_effect(runtime, predicted, effect, temperature):
    torch = runtime.torch
    scale = torch.as_tensor(effect, device=predicted.device, dtype=predicted.dtype) / temperature
    soft_target = torch.sigmoid(scale)
    student = predicted / temperature
    loss = torch.nn.functional.softplus(student) - soft_target * student
    return loss * temperature**2, soft_target


def teacher_family(runtime, panel, parent, contrasts, check):
    torch = runtime.torch
    a, b = panel.pairs[parent]
    geometry = panel.edits[parent]
    items = {uid: panel.items[uid] for uid in (a, b)}
    records = {uid: {"contrast": contrasts[uid], "scales": {}} for uid in (a, b)}
    with torch.inference_mode():
        for scale in ("low", "high"):
            clean = {}
            for uid in (a, b):
                check()
                gold = panel.fit_targets[uid]["training_answer"]
                if scale == "low":
                    prepared = runtime.prepare(items[uid], answer=gold)
                else:
                    prepared = runtime.prepare_teacher_high(items[uid], gold, geometry)
                logits, trace = scoped_logits(runtime, prepared)
                gap = float(gap_at(prepared, logits, contrasts[uid]))
                clean[uid] = {"prepared": prepared, "embedding": trace["raw"], "gap": gap,
                              "embedding_sha256": tensor_digest(trace["raw"], torch)}
                del logits, trace
            indices = geometry[f"{scale}_indices"]
            for receiver, donor in ((a, b), (b, a)):
                check()
                prepared = clean[receiver]["prepared"]
                context = clean[receiver]["embedding"]
                sibling = clean[donor]["embedding"]
                expected = splice(torch, context, sibling, indices)

                def replace(output):
                    if not torch.equal(output, context):
                        raise RuntimeError("Teacher counterfactual receiver replay changed")
                    return expected

                mixed, trace = scoped_logits(runtime, prepared, replace)
                gap_mixed = float(gap_at(prepared, mixed, contrasts[receiver]))
                delta = gap_mixed - clean[receiver]["gap"]
                if not torch.isfinite(torch.tensor([gap_mixed, delta])).all():
                    raise FloatingPointError(f"Non-finite offline teacher effect: {receiver}/{scale}")
                records[receiver]["scales"][scale] = {
                    "receiver_input": prepared["audit"], "donor_id": donor, "target_indices": indices,
                    "clean_gap": clean[receiver]["gap"], "mixed_gap": gap_mixed, "delta": delta,
                    "receiver_embedding_sha256": clean[receiver]["embedding_sha256"],
                    "donor_embedding_sha256": clean[donor]["embedding_sha256"],
                    "mixed_embedding_sha256": tensor_digest(trace["sent"], torch),
                    "clean_and_mixed_visual_calls": [1, trace["calls"]],
                }
                del mixed, trace
    return records


def teachers(runtime, run, panel, contrasts, check):
    """Publish each completed teacher family atomically, using fit data only."""
    stock = projection_digest(runtime, runtime.projection_state())
    contract = {"source_projection_sha256": stock, "replay_manifest_sha256": sha(run / "data/manifest.json"),
                "geometry_sha256": sha(run / "edit_geometry.json")}
    results = {}
    for index, parent in enumerate(sorted(panel.pairs), 1):
        name = hashlib.sha256(parent.encode()).hexdigest()
        path = run / "teacher/families" / f"{name}.json"
        if path.exists():
            saved = read(path)
            if saved["contract"] != contract or saved["parent"] != parent:
                raise ValueError("An offline teacher cache belongs to another experiment")
        else:
            rows = teacher_family(runtime, panel, parent, contrasts, check)
            saved = {"parent": parent, "contract": contract, "rows": rows}
            save(path, saved)
        results.update(saved["rows"])
        if index % 5 == 0 or index == len(panel.pairs):
            status(run, "teacher_effects", completed=index, expected=len(panel.pairs))
    path = run / "teacher/effects.json"
    save(path, {"contract": contract, "items": results,
                "counts": {"families": len(panel.pairs), "directed_edit_rows": len(results),
                           "offline_answer_logit_forwards": 8 * len(panel.pairs)}})
    return results, sha(path)


def train_group(runtime, panel, arm, group, labels, contrasts, teacher, shuffle):
    """Accumulate one parent update and retain one decoder graph at a time."""
    torch = runtime.torch
    parent = group["parent"]
    cfg = panel.train
    ids = group["example_ids"]
    divisor = len(ids)
    paired = parent in panel.pairs
    use_effect = paired and arm != ORDINARY
    frames, rows = {}, {}
    for uid in ids:
        item = panel.items[uid]
        prepared = runtime.prepare(item, answer=panel.fit_targets[uid]["training_answer"])
        if prepared["targets"].reshape(-1).detach().cpu().tolist() != labels[uid]:
            raise ValueError(f"Training answer IDs changed: {uid}")
        logits, trace = scoped_logits(runtime, prepared)
        ce = torch.nn.functional.cross_entropy(logits, prepared["targets"].reshape(-1))
        if not torch.isfinite(ce):
            raise FloatingPointError(f"Non-finite native answer CE: {uid}")
        (ce / divisor).backward()
        rows[uid] = {"id": uid, "role": item["role"], "label_ids": labels[uid], "ce": float(ce.detach()),
                     "view": prepared["audit"], "effect": None}
        if use_effect:
            frames[uid] = {"prepared": prepared, "context": trace["raw"].detach(),
                           "clean_gap": gap_at(prepared, logits.detach(), contrasts[uid])}
        del logits, trace, ce, prepared
    if not use_effect:
        return list(rows.values())
    source_parent = shuffle[parent] if arm == SHUFFLED else parent
    for side_index, uid in enumerate(ids):
        donor = ids[1 - side_index]
        receiver = frames[uid]
        prepared = mixed_inputs(receiver["prepared"], frames[donor]["prepared"])
        indices = panel.edits[parent]["low_indices"]

        def replace(output):
            # Only the donor's target rows are live. Neither the receiver's
            # clean score nor its fixed visual context can explain this gradient.
            if not torch.equal(output.detach(), frames[donor]["context"]):
                raise RuntimeError("Live donor's native merger output changed between paired forwards")
            return splice(torch, receiver["context"], output, indices)

        mixed, trace = scoped_logits(runtime, prepared, replace)
        mixed_gap = gap_at(prepared, mixed, contrasts[uid])
        predicted = mixed_gap - receiver["clean_gap"]
        teacher_uid = panel.pairs[source_parent][side_index]
        target_delta = teacher[teacher_uid]["scales"]["high"]["delta"]
        loss, probability = soft_effect(runtime, predicted, target_delta, cfg["teacher_temperature"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite effect loss: {uid}")
        (loss * cfg["effect_weight"] / divisor).backward()
        rows[uid]["effect"] = {"direction": {"receiver": uid, "donor": donor},
                                "contrast": contrasts[uid], "target_indices": indices,
                                "teacher_parent": source_parent, "teacher_id": teacher_uid,
                                "teacher_delta": target_delta, "teacher_probability": float(probability),
                                "student_clean_gap": float(receiver["clean_gap"]),
                                "student_mixed_gap": float(mixed_gap.detach()),
                                "student_delta": float(predicted.detach()), "loss": float(loss.detach()),
                                "weight": cfg["effect_weight"], "vision_calls": trace["calls"]}
        del prepared, mixed, trace, mixed_gap, predicted, loss, probability
    return list(rows.values())


def train_arm(runtime, run, panel, arm, plan, labels, contrasts, teacher, shuffle, binding, check):
    torch = runtime.torch
    cfg = panel.train
    folder = run / "training" / arm
    summary = folder / "summary.json"
    if summary.exists():
        result = read(summary)
        if result["binding"] != binding or sha(result["checkpoint"]) != result["checkpoint_sha256"]:
            raise ValueError("A completed checkpoint no longer matches the frozen supervision")
        return result
    runtime.restore_projection()
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    initial = validation(runtime, panel.dev, panel.dev_targets, check)
    initial_projection = projection_digest(runtime, runtime.projection_state())
    parameters = runtime.start_projection_training()
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=0.0)
    progress = folder / "progress.pt"
    start = 0
    if progress.exists():
        prior = torch.load(progress, map_location="cpu", weights_only=True)
        if prior["arm"] != arm or prior["binding"] != binding:
            raise ValueError("Progress checkpoint belongs to another supervision schedule")
        runtime.load_projection(prior["projection"])
        optimizer.load_state_dict(prior["optimizer"])
        start = prior["step"]
    started = time.perf_counter()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for group in plan[start:]:
                check()
                optimizer.zero_grad(set_to_none=True)
                examples = train_group(runtime, panel, arm, group, labels, contrasts, teacher, shuffle)
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                if norm <= 0:
                    raise RuntimeError("Merger update had no gradient")
                runtime.assert_frozen()
                optimizer.step()
                append(folder / "updates.jsonl", group | {"examples": examples, "gradient_norm": norm,
                                                         "resume_from_step": start,
                                                         "wall_seconds": time.perf_counter() - started})
                step = group["step"]
                if step % cfg["checkpoint_interval"] == 0 or step == len(plan):
                    tensor_save(torch, progress, {"arm": arm, "step": step, "binding": binding,
                                                  "projection": runtime.projection_state(),
                                                  "optimizer": optimizer.state_dict()})
                if step % 5 == 0 or step == len(plan):
                    status(run, "training", arm=arm, completed=step, expected=len(plan))
    finally:
        runtime.end_projection_training()
    runtime.assert_frozen()
    final = validation(runtime, panel.dev, panel.dev_targets, check)
    state = runtime.projection_state()
    digest = projection_digest(runtime, state)
    if digest == initial_projection:
        raise RuntimeError("Final BF16 checkpoint did not change from the stock merger")
    weights = folder / "projection_bf16.pt"
    tensor_save(torch, weights, state)
    exposures = Counter(panel.items[uid]["role"] for group in plan for uid in group["example_ids"])
    result = {"arm": arm, "binding": binding, "checkpoint": str(weights), "checkpoint_sha256": sha(weights),
              "initial_projection_sha256": initial_projection, "final_projection_sha256": digest,
              "optimizer_updates": len(plan), "exposures": dict(exposures),
              "auxiliary_mixed_forwards": exposures["fit_edit"] if arm != ORDINARY else 0,
              "optimizer": {"name": "AdamW", "learning_rate": cfg["learning_rate"],
                            "weight_decay": 0.0, "clip_grad_norm": 1.0},
              "effect_weight": cfg["effect_weight"] if arm != ORDINARY else 0.0,
              "teacher_temperature": cfg["teacher_temperature"], "seed": cfg["seed"],
              "trained_module": runtime.projection_metadata, "checkpoint_selection": "fixed_final_step",
              "initial_dev_ce": initial, "final_dev_ce": final, "elapsed_seconds": time.perf_counter() - started}
    save(summary, result)
    runtime.restore_projection()
    return result


def train_all(runtime, run, panel, check):
    labels, contrasts = pair_labels(runtime, panel.fit_targets, panel.fit_groups)
    cfg = panel.train
    plan = schedule(panel.fit_groups, cfg["epochs"], cfg["seed"])
    shuffle = sibling_shuffle(panel.pairs, cfg["seed"])
    path = run / "training/schedule.json"
    payload = {"seed": cfg["seed"], "epochs": cfg["epochs"], "steps": plan, "sibling_shuffle": shuffle}
    if path.exists() and read(path) != payload:
        raise ValueError("The matched schedule or shuffled assignment changed")
    save(path, payload)
    runtime.restore_projection()
    target, teacher_sha = teachers(runtime, run, panel, contrasts, check)
    binding = {"schedule_sha256": sha(path), "teacher_sha256": teacher_sha}
    results = {arm: train_arm(runtime, run, panel, arm, plan, labels, contrasts, target, shuffle, binding, check)
               for arm in TRAINED}
    save(run / "training/summary.json", {"arms": results, "binding": binding})
    return results
