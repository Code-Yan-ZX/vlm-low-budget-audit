"""Measure one-token grounding from one Qwen visual encode on exposed photos."""

import argparse
from collections import Counter
from contextlib import closing, ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import time

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_repair.common import ROOT, read, save, sha


RUN = ROOT / "Qwen_vl/outputs/rres_conditional_decode/run_20261127"
HISTORY = ROOT / "Qwen_vl/outputs/rres_counterfactual_train/run_20261127"
SALT = "rres-conditional-decode-20261127/historical-readout"
STOCK, ROUTE = "rres20", "question_uniform118"
HISTORICAL_COUNT = 128
NATURAL_CAP = 2048
REFERENCE_FIELDS = ("action", "text", "output_token_ids", "input_ids_sha256", "rgb_sha256",
                    "image_grid_thw", "actual_keep_tokens", "truncated")


@dataclass(frozen=True)
class Config:
    positions: int = 4
    margin_max: float = .75
    alpha: float = .50
    replay_tolerance: float = .125

    def __post_init__(self):
        if (not 1 <= self.positions <= 4 or not math.isfinite(self.margin_max) or self.margin_max <= 0
                or not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1
                or not math.isfinite(self.replay_tolerance) or self.replay_tolerance <= 0):
            raise ValueError("Unregistered single-token diagnostic bounds")


def parent_rank(item):
    return sha256(f"{SALT}/{item['parent']}".encode()).digest(), item["parent"]


def prepare_history(run, previous=HISTORY):
    """Persist a question-and-parent-only roster before opening previous outcomes."""
    previous = previous.resolve()
    source = previous / "data/manifest.json"
    frozen = previous / "freeze.json"
    status = previous / "status.json"
    source_hashes = {str(path): sha(path) for path in (source, frozen, status)}
    if (read(status)["stage"] != "inference_complete"
            or {entry["path"]: entry["sha256"] for entry in read(frozen)["files"]}.get(str(source)) != sha(source)):
        raise ValueError("Historical contender needs its immutable completed source roster")
    registered = read(source)["items"]
    panel = [item for item in registered if item["role"] == "test_natural"]
    eligible = [item for item in panel if question_hints(item["question"])["text_readout"]]
    if (len(panel) != 512 or len({item["parent"] for item in panel}) != 512 or len(eligible) < HISTORICAL_COUNT
            or any(item["variant"] != "base" or item["native_kind"] != "stock" for item in eligible)):
        raise ValueError("Expected unedited, distinct historical parents with a readout-question subset")
    chosen = sorted(eligible, key=parent_rank)[:HISTORICAL_COUNT]
    package = run / "data"
    manifest_path = package / "manifest.json"
    frozen_roster = {"items": chosen, "panel_role": "exposed_development_only",
                     "selection_salt": SALT, "selection_rule": "frozen question readout then salted parent order",
                     "historical_parent_count": len(panel), "readout_eligible_parent_count": len(eligible),
                     "source_sha256": source_hashes}
    if manifest_path.exists() and read(manifest_path) != frozen_roster:
        raise ValueError("A different historical roster is already committed")
    if not manifest_path.exists():
        save(manifest_path, frozen_roster)

    # Results and targets are only joined after a byte-identical roster exists.
    ids = {item["id"]: item for item in chosen}
    target_path = previous / "data/test_targets_private.json"
    score_path = previous / "analysis/scores.json"
    raw_path = previous / "requests.sqlite"
    targets = read(target_path)["targets"]
    scores = {(row["id"], row["arm"]): row for row in read(score_path)
              if row["id"] in ids and row["arm"] in (STOCK, ROUTE)}
    refs = {uid: {} for uid in ids}
    db = raw_path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as connection:
        if json.loads(connection.execute("SELECT value FROM metadata WHERE key='freeze_sha256'").fetchone()[0]) != sha(frozen):
            raise ValueError("Earlier same-question raw answers do not match their experiment freeze")
        for uid, arm, record_id, body in connection.execute(
            "SELECT id,arm,record_id,payload_json FROM records WHERE kind='qa' AND arm IN (?,?)", (STOCK, ROUTE)
        ):
            if uid not in ids:
                continue
            item = ids[uid]
            row = json.loads(body)
            scored = scores[uid, arm]
            expected = "uniform118" if arm == ROUTE else STOCK
            if (arm in refs[uid] or row["action"] != expected or row["text"] != scored["text"]
                    or record_id != scored["record_id"] or row["image_path"] != item["image_path"]
                    or row["parent"] != item["parent"] or row["prompt"] != item["prompt"]
                    or row["vision_calls"] != 1 or row["image_grid_thw"] != [item["geometry"][expected]["grid"]]
                    or row["actual_keep_tokens"] != item["geometry"][expected]["tokens"]):
                raise ValueError(f"Historical score and raw stock/strong question result differ: {uid}/{arm}")
            refs[uid][arm] = {name: row[name] for name in REFERENCE_FIELDS} | {
                "record_id": record_id, "score": scored["score"],
            }
    if (not all(ref.keys() == {STOCK, ROUTE} for ref in refs.values())
            or not all(len(targets[uid]["answers"]) == 10 for uid in ids)):
        raise ValueError("Incomplete actual paired answers or official ten-vote labels")
    save(package / "references_exposed.json", {"items": refs, "roster_sha256": sha(manifest_path),
                                               "source_sha256": {str(path): sha(path) for path in (
                                                   raw_path, score_path, target_path)}})
    save(package / "targets_private.json", {"targets": {uid: targets[uid] for uid in ids}})
    return {"manifest_sha256": sha(manifest_path), "selected": len(ids), "eligible": len(eligible),
            "paired_references": 2 * len(ids), "scope": "exposed_development_only"}


def tensor_digest(tensor, torch):
    return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def first_eligible(steps, special_ids, maximum):
    for position, observation in enumerate(steps):
        ids, values = observation
        if all(token not in special_ids for token in ids) and 0 < values[0] - values[1] <= maximum:
            return position
    return None


def calibrated_margin(original, neutral, alpha):
    """Original margin plus the contrastive difference from a neutral branch."""
    return original + alpha * (original - neutral)


class NativeTrace:
    def __init__(self, engine, positions):
        self.engine = engine
        self.positions = positions
        self.core = engine.model.model
        self.language = self.core.language_model
        self.head = engine.model.lm_head
        self.received = []
        self.top = []
        self.source_ids = None
        self.grid = None
        self.visual = None
        self.raster = None
        self.vision_calls = 0

    def tower(self, _module, _args, output):
        self.vision_calls += 1
        if self.vision_calls != 1 or output.ndim != 2:
            raise RuntimeError("Expected exactly one flat image embedding cache")
        self.visual = output.detach()

    def model_input(self, _module, _args, kwargs):
        if self.source_ids is None:
            ids, grid = kwargs.get("input_ids"), kwargs.get("image_grid_thw")
            if ids is None or grid is None or tuple(grid.shape) != (1, 3) or ids.shape[0] != 1:
                raise RuntimeError("Expected the native one-image, single-batch prompt")
            self.source_ids, self.grid = ids.detach(), grid.detach()

    def language_input(self, _module, _args, kwargs):
        if len(self.received) >= self.positions:
            return
        if len(self.received) != len(self.top):
            raise RuntimeError("A native language step must produce one next-token logits row")
        embeds, positions = kwargs.get("inputs_embeds"), kwargs.get("position_ids")
        cache_position, attention_mask = kwargs.get("cache_position"), kwargs.get("attention_mask")
        if (embeds is None or positions is None or cache_position is None
                or tuple(positions.shape) != (3, 1, embeds.shape[1]) or embeds.shape[0] != 1
                or tuple(cache_position.shape) != (embeds.shape[1],)
                or (self.received and embeds.shape[1] != 1)):
            raise RuntimeError("The raw native decode positions or sequence layout changed")
        if attention_mask is not None and (attention_mask.ndim != 2 or attention_mask.shape[0] != 1):
            raise RuntimeError("The probed one-image request uses an unsupported attention mask")
        self.received.append((embeds.detach(), positions.detach(), cache_position.detach(),
                              attention_mask.detach() if attention_mask is not None else None))

    def logits(self, _module, _args, output):
        if len(self.top) >= self.positions:
            return
        if len(self.received) != len(self.top) + 1 or output.ndim != 3 or output.shape[0] != 1:
            raise RuntimeError("Captured logits are not from the expected native decode step")
        values, ids = self.engine.torch.topk(output[0, -1], 2)
        self.top.append((ids.detach(), values.detach()))

    def add_language_hooks(self, hooks):
        hooks.callback(self.core.register_forward_pre_hook(self.model_input, with_kwargs=True).remove)
        hooks.callback(self.language.register_forward_pre_hook(self.language_input, with_kwargs=True).remove)
        hooks.callback(self.head.register_forward_hook(self.logits).remove)

    def capture_rgb(self, process):
        def intercept(batch):
            images, videos = process(batch)
            if self.raster is not None or images is None or len(images) != 1 or videos:
                raise RuntimeError("Native routed request must deliver precisely one RGB image")
            self.raster = images[0]
            return images, videos
        return intercept

    def prefix(self, position, actual_answer):
        torch = self.engine.torch
        blocks = self.received[:position + 1]
        if len(blocks) != position + 1 or self.visual is None or self.source_ids is None:
            raise RuntimeError("No physically witnessed native visual embedding or visited answer prefix")
        embeds = torch.cat([row[0] for row in blocks], dim=1)
        position_ids = torch.cat([row[1] for row in blocks], dim=-1)
        cache_position = torch.cat([row[2] for row in blocks], dim=0)
        attention_mask = blocks[-1][3]
        count = int(self.source_ids.shape[1])
        if (embeds.shape[1] != count + position
                or not torch.equal(cache_position, torch.arange(embeds.shape[1], device=cache_position.device))
                or (attention_mask is not None
                    and (tuple(attention_mask.shape) != (1, embeds.shape[1]) or not torch.all(attention_mask == 1)))):
            raise RuntimeError("The exact same original consumed positions could not be reconstructed")
        observed_prefix = actual_answer[:position]
        if observed_prefix:
            ids = torch.tensor([observed_prefix], dtype=self.source_ids.dtype, device=self.source_ids.device)
            encoded = self.engine.model.get_input_embeddings()(ids).to(embeds.dtype)
            if not torch.equal(embeds[:, count:], encoded):
                raise RuntimeError("Replay includes a token not actually visited in stock generation")
        mask = self.source_ids[0].eq(self.engine.model.config.image_token_id)
        mask = torch.cat([mask, torch.zeros(position, dtype=torch.bool, device=mask.device)])
        if not torch.equal(embeds[0, mask], self.visual.to(embeds.dtype)):
            raise RuntimeError("The one retained visual cache is not the actual native LLM image input")
        return embeds, position_ids, cache_position, attention_mask, mask, observed_prefix


class Diagnostic:
    """A native complete answer plus cache-only, matched single-step logit probes."""

    def __init__(self, engine, config=None):
        self.engine = engine
        self.config = config or Config()
        self.special_ids = set(engine.processor.tokenizer.all_special_ids)

    def score_prefix(self, trace, embeds, positions, slots, mask):
        engine = self.engine
        engine._sync()
        before = time.perf_counter()
        # Direct call bypasses observation hooks and the outer multimodal model.
        # No projected visual features, model K/V caches, or prompts are mutated.
        output = trace.language.forward(inputs_embeds=embeds, position_ids=positions,
                                        cache_position=slots, attention_mask=mask, use_cache=False,
                                        output_attentions=False, output_hidden_states=False, return_dict=True)
        logits = trace.head.forward(output.last_hidden_state[:, -1:])[0, -1]
        engine._sync()
        return logits, (time.perf_counter() - before)*1000

    def branches(self, trace, position, native, observed_ids, deadline):
        engine, torch = self.engine, self.engine.torch
        embeds, rope, slots, attention, visual_mask, actual_prefix = trace.prefix(position, observed_ids)
        ids, values = trace.top[position]
        candidates, source_values = native[position]
        if candidates[0] != observed_ids[position] or not source_values[0] > source_values[1]:
            raise RuntimeError("Native generation did not take the unique top-ranked candidate at the probe position")
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("Decoder replay exceeded its bounded request deadline")
        clean, clean_ms = self.score_prefix(trace, embeds, rope, slots, attention)
        neutral_started = time.perf_counter()
        neutral_embeds = embeds.clone()
        replacement = trace.visual.float().mean(dim=0).to(embeds.dtype)
        neutral_embeds[0, visual_mask] = replacement
        engine._sync()
        neutral_construction_ms = (time.perf_counter()-neutral_started)*1000
        null, null_ms = self.score_prefix(trace, neutral_embeds, rope, slots, attention)
        if (not torch.equal(embeds[0, ~visual_mask], neutral_embeds[0, ~visual_mask])
                or not torch.equal(embeds[0, visual_mask], trace.visual.to(embeds.dtype))
                or not torch.isfinite(null).all() or not torch.isfinite(clean).all()):
            raise RuntimeError("Matched neutral replay changed language input or produced non-finite logits")
        stock_pair = clean.index_select(0, ids)
        control = stock_pair.float().cpu().tolist()
        null_values = null.index_select(0, ids).float().cpu().tolist()
        native_margin = source_values[0] - source_values[1]
        control_margin = control[0] - control[1]
        neutral_margin = null_values[0] - null_values[1]
        tolerance = self.config.replay_tolerance
        control_top = int(clean.argmax())
        max_error = max(abs(source-control_value)
                        for source,control_value in zip(source_values,control,strict=True))
        faithful = control_top == candidates[0] and max_error <= tolerance
        changed = not torch.equal(embeds[0,visual_mask], neutral_embeds[0,visual_mask])
        feasible = faithful and changed
        adjusted = calibrated_margin(native_margin, neutral_margin, self.config.alpha)
        alternative = candidates[int(adjusted < 0)] if feasible else candidates[0]
        answer = {"position": position, "visited_prefix_ids": actual_prefix, "top2_ids": candidates,
                  "history_next_token_id": observed_ids[position], "native_top2_logits": source_values,
                  "stock_decoder_replay_top2_logits": control, "mean_embedding_top2_logits": null_values,
                  "native_logit_margin": native_margin, "stock_replay_logit_margin": control_margin,
                  "stock_replay_global_top1_id": control_top, "stock_replay_top2_absolute_error_max": max_error,
                  "native_top2_bf16_sha256": tensor_digest(values,torch),
                  "stock_replay_top2_bf16_sha256": tensor_digest(stock_pair,torch),
                  "mean_embedding_logit_margin": neutral_margin, "calibrated_logit_margin": adjusted,
                  "calibrated_next_token_id": alternative, "same_context_zero_alpha_next_token_id": candidates[0],
                  "changed_token": alternative != candidates[0], "qualified_stock_decoder_replay": bool(faithful),
                  "mean_embedding_changes_visual_rows": changed,
                  "input_position_ids_sha256": tensor_digest(rope, torch),
                  "original_decoder_input_sha256": tensor_digest(embeds, torch),
                  "neutral_decoder_input_sha256": tensor_digest(neutral_embeds, torch),
                  "cache_slot_ids_sha256": tensor_digest(slots, torch),
                  "non_visual_input_sha256": tensor_digest(embeds[0,~visual_mask], torch),
                  "stock_replay_ms": clean_ms, "neutral_embedding_construction_ms": neutral_construction_ms,
                  "mean_decoder_replay_ms": null_ms, "further_visual_encodes": 0,
                  "deployment_proxy_added_ms": neutral_construction_ms+null_ms}
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("Completed decoder-only probe exceeded bounded request deadline")
        return answer

    def probe(self, item, *, deadline=None, max_new_tokens=NATURAL_CAP, force_length=False,
              historical_reference=None, identity_probe=False):
        engine, torch = self.engine, self.engine.torch
        start = time.perf_counter()
        question = question_hints(item["question"])["text_readout"]
        action = "uniform118" if question else STOCK
        geometry = item["geometry"][action]
        args = ({"variant": "full", "min_pixels": geometry["pixels"], "max_pixels": geometry["pixels"]}
                if question else {"variant": STOCK})
        trace = NativeTrace(engine, self.config.positions)
        with torch.inference_mode(), ExitStack() as vision:
            vision.callback(trace.core.visual.register_forward_hook(trace.tower).remove)
            with ExitStack() as capture:
                trace.add_language_hooks(capture)
                process = engine.process_vision_info
                capture.callback(setattr, engine, "process_vision_info", process)
                engine.process_vision_info = trace.capture_rgb(process)
                native = engine.answer(item["image_path"], item["prompt"], **args, deadline=deadline,
                                       max_new_tokens=max_new_tokens, force_length=force_length)
            native["vision_calls"] = trace.vision_calls
            native["rgb_sha256"] = sha256(trace.raster.tobytes()).hexdigest() if trace.raster is not None else None
            if (native["status"] != "complete" or native["deadline_exceeded_on_return"]
                    or native["image_grid_thw"] != [geometry["grid"]]
                    or native["actual_keep_tokens"] != geometry["tokens"]
                    or native["rgb_sha256"] is None or list(trace.raster.size) != [14*geometry["grid"][2], 14*geometry["grid"][1]]
                    or not all(native["runtime_integrity"].values())
                    or trace.vision_calls != 1 or trace.grid.tolist() != native["image_grid_thw"]):
                raise RuntimeError("The physically captured baseline did not use the exact frozen question geometry")
            if historical_reference is not None:
                retained = set(REFERENCE_FIELDS) - {"action"}
                if any(native[key] != historical_reference[key] for key in retained) or action != historical_reference["action"]:
                    raise RuntimeError(f"Historical natural comparator failed exact token/geometry replay: {item['id']}")
            probes = [(ids.cpu().tolist(), values.float().cpu().tolist()) for ids,values in trace.top]
            if (len(probes) != min(len(native["output_token_ids"]), self.config.positions)
                    or any(not math.isfinite(value) for _,values in probes for value in values)):
                raise RuntimeError("Native top-two trace missing one or more actually generated positions")
            position = first_eligible(probes, self.special_ids, self.config.margin_max) if question else None
            policy_eligible = position is not None
            if identity_probe and position is None:
                position = first_eligible(probes, self.special_ids, math.inf)
            trace_elapsed_ms = (time.perf_counter() - start)*1000
            outcome = (self.branches(trace, position, probes, native["output_token_ids"], deadline)
                       if position is not None else None)
            if outcome is not None:
                outcome["position_eligible_for_frozen_policy"] = policy_eligible
            if trace.vision_calls != 1:
                raise RuntimeError("The explicit decoder replay used unexpected further vision encoding")
        return {"id": item["id"], "parent": item["parent"], "scope": "visited_prefix_next_token_only",
                "question_policy_action": action, "vision_calls_total": trace.vision_calls,
                "visual_cache_sha256": tensor_digest(trace.visual, torch), "estimated_native_with_probe_trace_ms": trace_elapsed_ms,
                "diagnostic_request_wall_ms_including_replay_and_audits": (time.perf_counter() - start)*1000,
                "native": native, "config": asdict(self.config),
                "native_steps": [{"position": index, "top2_ids": ids, "logits": values}
                                 for index,(ids,values) in enumerate(probes)], "one_token": outcome}


def exact_literal_gold(tokenizer, answers, prefix, position, minimum=8):
    """Private ten-vote prefix comparison for reporting, outside inference."""
    if len(answers) != 10 or any(not isinstance(answer,str) for answer in answers) or len(prefix) != position:
        raise ValueError("Expected the original ten literal votes and exact visited prefix")
    canonical = [" ".join(value.split()) for value in answers]
    tokens = [tokenizer(value, add_special_tokens=False).input_ids for value in canonical if value]
    same_context = [row[position] for row in tokens if len(row) > position and row[:position] == prefix]
    counts = Counter(same_context)
    rank = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    gold, support = rank[0] if rank else (None, 0)
    return {"gold_next_token_id": gold if support >= minimum else None, "votes_matching_prefix": len(same_context),
            "top_literal_token_support": support, "minimum_exact_support": minimum}


def score_probe(tokenizer, probe, target):
    branch = probe["one_token"]
    if branch is None:
        return {"eligible": False, "reason": "no_low_margin_literal_pair"}
    gold = exact_literal_gold(tokenizer, target["answers"], branch["visited_prefix_ids"], branch["position"])
    token = gold["gold_next_token_id"]
    return gold | {"eligible": token is not None and branch["qualified_stock_decoder_replay"]
                   and branch["position_eligible_for_frozen_policy"],
                   "gold_was_in_top2": bool(token in branch["top2_ids"]),
                   "native_next_token_matches_gold": token is not None and token == branch["history_next_token_id"],
                   "calibrated_next_token_matches_gold": token is not None and token == branch["calibrated_next_token_id"]}


def summarize_history(tokenizer, probes, references, targets, *, expected_count=HISTORICAL_COUNT):
    """Summarize a sealed exposed panel without treating a token flip as an answer."""
    import numpy as np

    by_id = {row["id"]: row for row in probes}
    if (len(probes) != len(by_id) or len(by_id) != expected_count or by_id.keys() != references.keys()
            or by_id.keys() != targets.keys() or len({row["parent"] for row in probes}) != len(probes)
            or any(row["vision_calls_total"] != 1 for row in probes)
            or len({tuple(sorted(row["config"].items())) for row in probes}) != 1):
        raise ValueError("Missing or mixed historical probe identities in the registered same-encode panel")
    scores = {}
    groups = Counter()
    proxy, neutral = [], []
    for uid,row in by_id.items():
        reference = references[uid]
        history_route = reference[ROUTE]
        if row["question_policy_action"] != history_route["action"] or any(
            row["native"][key] != history_route[key] for key in REFERENCE_FIELDS if key != "action"
        ):
            raise ValueError(f"Native capture did not replay the actual registered question-route answer: {uid}")
        shift = history_route["score"] - reference[STOCK]["score"]
        groups["old_question_gain" if shift > 0 else "old_question_loss" if shift < 0 else "old_question_tie"] += 1
        groups["old_question_not_full_credit"] += history_route["score"] < 1
        score = score_probe(tokenizer, row, targets[uid])
        scores[uid] = score
        change = row["one_token"]
        addon = 0.0
        if change is not None and change["position_eligible_for_frozen_policy"]:
            addon = change["deployment_proxy_added_ms"]
            neutral.append(addon)
            groups["activated"] += 1
            groups["faithful_stock_replays"] += change["qualified_stock_decoder_replay"]
            groups["changed_token_choices"] += change["changed_token"]
            groups["unique_literal_consensus_on_visited_prefix"] += score["eligible"]
            groups["literal_gold_in_top_two"] += score["eligible"] and score["gold_was_in_top2"]
            if score["eligible"]:
                before = score["native_next_token_matches_gold"]
                after = score["calibrated_next_token_matches_gold"]
                groups["literal_token_wins"] += after and not before
                groups["literal_token_losses"] += before and not after
                groups["literal_token_ties"] += before == after
        proxy.append(addon)
    return {"scope": "exposed_visited_prefix_token_diagnostic", "n": len(probes), "counts": dict(groups),
            "one_vision_encode_each": len(probes), "per_question_exact_token_support": scores,
            "neutral_single_stage_ms": {"n": len(neutral),
                                         "mean": float(np.mean(neutral)) if neutral else None,
                                         "p95": float(np.quantile(neutral,.95)) if neutral else None},
            "mean_added_decoder_ms_pooled_proxy": float(np.mean(proxy)),
            "measurement_limit": ("The neutral branch cost excludes the audit-only identity branch. "
                                  "No altered continuation was generated. Real deployed latency and QA are unmeasured.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True,
                        help="Measure no model results. Commit an exposed question-only panel then attach the prior two routes.")
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--previous", type=Path, default=HISTORY)
    options = parser.parse_args()
    print(json.dumps(prepare_history(options.run_dir.resolve(), options.previous)), flush=True)


if __name__ == "__main__":
    main()
