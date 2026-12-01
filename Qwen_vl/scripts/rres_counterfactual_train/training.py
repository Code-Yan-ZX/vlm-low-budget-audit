"""Match ordinary answer training against an edited-answer margin at fixed exposure."""

from collections import Counter
import hashlib
import random
import time

from scripts.rres_field_distill.runtime import Runtime as ProjectionRuntime, tensor_digest
from scripts.rres_repair.common import append, read, save, sha, status
from scripts.rres_repair.training import tensor_save


ORDINARY, COUNTERFACTUAL = "ordinary_ce", "counterfactual_margin"
TRAINED = (ORDINARY, COUNTERFACTUAL)


class Runtime(ProjectionRuntime):
    """Use original-file R-res for natural images and the registered RGB for edits."""

    def __init__(self, engine, exact_rasters):
        super().__init__(engine=engine)
        self.exact_rasters = exact_rasters

    def _geometry(self, path):
        exact = self.exact_rasters.get(str(path.resolve()))
        if exact is None:
            return super()._geometry(path)
        width, height = exact["wh"]
        return {"low_pixels": width * height, "low_size": (width, height), "up_size": (width, height)}

    def prepare(self, item, *, view="native", answer=None):
        if view != "native":
            raise ValueError("All training and validation operate at native R-res")
        result = super().prepare(item, view=view, answer=answer)
        audit = result["audit"]
        if item["native_kind"] == "literal":
            exact = item["view"]
            if (audit["delivered_rgb_sha256"] != exact["rgb_sha256"]
                    or audit["delivered_size"] != exact["wh"] or audit["grid"] != [exact["grid"]]):
                raise ValueError(f"Literal native RGB was unexpectedly altered: {item['id']}")
        elif audit["grid"] != [item["geometry"]["rres20"]["grid"]]:
            raise ValueError(f"Natural R-res input grid differs from the frozen geometry: {item['id']}")
        return result


def label_ids(tokenizer, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty answer string")
    tokens = tokenizer(value, add_special_tokens=False).input_ids
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not tokens or len(tokens) > 128 or eos in tokens:
        raise ValueError("The training label must encode to 1–128 content tokens, excluding EOS")
    return tokens + [eos]


def first_divergence(true_ids, foil_ids):
    for index, (gold, foil) in enumerate(zip(true_ids, foil_ids)):
        if gold != foil:
            if true_ids[:index] != foil_ids[:index]:
                raise AssertionError("Gold and foil prefixes differ before the tested position")
            return {"index": index, "gold": gold, "foil": foil, "shared_answer_prefix_ids": true_ids[:index]}
    raise ValueError("Edited pair does not have two distinct tokenized answers including EOS")


def pair_labels(runtime, fit, groups):
    tokenizer = runtime.processor.tokenizer
    ids = {uid: label_ids(tokenizer, target["training_answer"]) for uid, target in fit.items()}
    contrasts = {}
    for group in groups.values():
        if len(group) == 2:
            a, b = group
            contrasts[a] = first_divergence(ids[a], ids[b])
            contrasts[b] = first_divergence(ids[b], ids[a])
            if contrasts[a]["index"] != contrasts[b]["index"]:
                raise AssertionError("The first divergence must be symmetric across edit directions")
    return ids, contrasts


def objective(runtime, prepared, label, contrast, margin, weight):
    torch = runtime.torch
    labels = prepared["targets"].reshape(-1)
    if labels.detach().cpu().tolist() != label:
        raise ValueError("Teacher-forced answer IDs differ from the frozen contextual contrast")
    logits = runtime.answer_logits(prepared)
    ce = torch.nn.functional.cross_entropy(logits, labels)
    gap = extra = None
    if contrast is not None:
        pos = contrast["index"]
        prefix = contrast["shared_answer_prefix_ids"]
        prompt_len = prepared["prompt_length"]
        seen = prepared["inputs"].input_ids[0, prompt_len:prompt_len + pos].detach().cpu().tolist()
        if seen != prefix or label[pos] != contrast["gold"]:
            raise ValueError("The proposed alternative is outside the common answer prefix")
        gap = logits[pos, contrast["gold"]] - logits[pos, contrast["foil"]]
        extra = torch.relu(margin - gap)
    loss = ce if extra is None or weight == 0 else ce + weight * extra
    return loss, ce, gap, extra


def choose_answer(target):
    if "training_answer" in target:
        return target["training_answer"]
    votes = Counter(target["answers"])
    return min(votes, key=lambda text: (-votes[text], text))


def validation(runtime, items, targets, check):
    torch = runtime.torch
    values = []
    with torch.no_grad():
        for item in items:
            check()
            prepared = runtime.prepare(item, answer=choose_answer(targets[item["id"]]))
            values.append(float(runtime.loss(prepared)))
    return sum(values) / len(values)


def schedule(groups, epochs, seed):
    rng = random.Random(seed)
    plan = []
    for epoch in range(1, epochs + 1):
        parents = sorted(groups)
        rng.shuffle(parents)
        for parent in parents:
            plan.append({"step": len(plan) + 1, "epoch": epoch, "parent": parent,
                         "example_ids": list(groups[parent])})
    return plan


def projection_digest(runtime, state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor_digest(tensor, runtime.torch).encode())
    return digest.hexdigest()


def train_arm(runtime, run, arm, panel, plan, labels, contrasts, check, schedule_hash):
    torch = runtime.torch
    cfg = panel.train
    folder = run / "training" / arm
    summary = folder / "summary.json"
    if summary.exists():
        result = read(summary)
        if (result["optimizer_updates"] != len(plan) or result["schedule_sha256"] != schedule_hash
                or sha(result["checkpoint"]) != result["checkpoint_sha256"]):
            raise ValueError("A completed matched checkpoint changed")
        return result
    runtime.restore_projection()
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    initial = validation(runtime, panel.dev, panel.dev_targets, check)
    initial_projection = projection_digest(runtime, runtime.projection_state())
    parameters = runtime.start_projection_training()
    opt = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=0.0)
    progress = folder / "progress.pt"
    start = 0
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["arm"] != arm or state["schedule_sha256"] != schedule_hash:
            raise ValueError("Training progress must belong to this arm and frozen schedule")
        runtime.load_projection(state["projection"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
    begun = time.perf_counter()
    weight = cfg["margin_weight"] if arm == COUNTERFACTUAL else 0.0
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for group in plan[start:]:
                check()
                opt.zero_grad(set_to_none=True)
                example_rows = []
                for uid in group["example_ids"]:
                    target = panel.fit_targets[uid]["training_answer"]
                    prepared = runtime.prepare(panel.items[uid], answer=target)
                    loss, ce, gap, extra = objective(runtime, prepared, labels[uid], contrasts.get(uid),
                                                     cfg["margin"], weight)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError(f"Non-finite training loss: {uid}")
                    (loss / len(group["example_ids"])).backward()
                    example_rows.append({"id": uid, "role": panel.items[uid]["role"], "ce": float(ce.detach()),
                                         "loss": float(loss.detach()), "label_ids": labels[uid],
                                         "contrast": contrasts.get(uid), "gap": float(gap.detach()) if gap is not None else None,
                                         "hinge": float(extra.detach()) if extra is not None else None,
                                         "extra_weight": weight if extra is not None else 0.0,
                                         "view": prepared["audit"]})
                    del prepared, loss, ce, gap, extra
                grad = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                if grad <= 0.0:
                    raise RuntimeError("Projection update had no gradient")
                runtime.assert_frozen()
                opt.step()
                row = group | {"examples": example_rows, "gradient_norm": grad,
                               "resume_from_step": start, "wall_seconds": time.perf_counter() - begun}
                append(folder / "updates.jsonl", row)
                step = group["step"]
                if step % cfg["checkpoint_interval"] == 0 or step == len(plan):
                    tensor_save(torch, progress, {"arm": arm, "step": step, "schedule_sha256": schedule_hash,
                                                  "projection": runtime.projection_state(),
                                                  "optimizer": opt.state_dict()})
                if step % 5 == 0 or step == len(plan):
                    status(run, "training", arm=arm, completed=step, expected=len(plan))
    finally:
        runtime.end_projection_training()
    runtime.assert_frozen()
    final = validation(runtime, panel.dev, panel.dev_targets, check)
    projection = runtime.projection_state()
    after = projection_digest(runtime, projection)
    if after == initial_projection:
        raise RuntimeError("Deployed BF16 projection is identical to initialization after training")
    path = folder / "projection_bf16.pt"
    tensor_save(torch, path, projection)
    examples = Counter(panel.items[uid]["role"] for group in plan for uid in group["example_ids"])
    result = {"arm": arm, "checkpoint": str(path), "checkpoint_sha256": sha(path),
              "initial_projection_sha256": initial_projection, "final_projection_sha256": after,
              "optimizer_updates": len(plan), "exposures": dict(examples), "schedule_sha256": schedule_hash,
              "seed": cfg["seed"], "checkpoint_selection": "fixed_final_step", "initial_dev_ce": initial,
              "final_dev_ce": final, "optimizer": {"name": "AdamW", "learning_rate": cfg["learning_rate"],
                                                  "weight_decay": 0.0, "clip_grad_norm": 1.0},
              "trained_module": runtime.projection_metadata, "margin": cfg["margin"], "margin_weight": weight,
              "elapsed_seconds": time.perf_counter() - begun}
    save(summary, result)
    runtime.restore_projection()
    return result


def train_all(runtime, run, panel, check):
    labels, contrasts = pair_labels(runtime, panel.fit_targets, panel.fit_groups)
    cfg = panel.train
    plan = schedule(panel.fit_groups, cfg["epochs"], cfg["seed"])
    path = run / "training/schedule.json"
    payload = {"seed": cfg["seed"], "epochs": cfg["epochs"], "steps": plan}
    if path.exists() and read(path) != payload:
        raise ValueError("The matched training schedule has changed")
    save(path, payload)
    digest = sha(path)
    results = {arm: train_arm(runtime, run, arm, panel, plan, labels, contrasts, check, digest) for arm in TRAINED}
    save(run / "training/summary.json", {"arms": results, "schedule_sha256": digest})
    return results
