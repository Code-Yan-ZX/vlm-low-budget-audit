"""One durable GPU owner for the thirty-candidate research queue.

Discovery promotion uses complete, paired panels and every registered seed.
An executed mechanism diagnostic is not promoted to a deployed method result.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import time
import traceback

from scripts.paired_pruning.artifacts import atomic_json, sha256
from .storage import Store, freeze_phase, verify_phase, now


SEEDS = (11, 23, 37)
P1 = ("trainfullbag", "soft_boundary", "alias_consensus", "contrastive_teacher",
      "prompt_consistency", "role_options", "balanced_groups", "equivariant")
P2 = ("reliable_teacher", "visual_words", "contextual_question", "budget_conditioned",
      "active_teacher", "irrelevant_edit")


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def wait_bootstrap(run, progress):
    """Wait for our separate bootstrap, checking its durable failure state."""
    while True:
        state = read_json(run / "bootstrap_status.json", {})
        if state.get("status") == "complete":
            return
        if state.get("status") == "failed":
            raise RuntimeError("Bootstrap failed: " + state.get("error", "see bootstrap.log"))
        progress(stage="waiting_bootstrap", bootstrap_phase=state.get("phase"))
        time.sleep(15)


def _series_arms(series):
    if series == "old_bag":
        return [f"bag{s}" for s in SEEDS]
    if series.startswith("medium") and series.endswith("_bag"):
        return [f"{series}{s}" for s in SEEDS]
    if series in {"once_bicubic", "once_lanczos", "rectangular256", "rres512",
                  "monotone256", "uniform_bilinear256", "b1", "full"}:
        return [series]
    return [f"{series}__seed_{s}" for s in SEEDS]


def compare_discovery(calls, manifest, candidate, control):
    """Missing seeds, outputs or timings cannot silently satisfy promotion."""
    ca, co = _series_arms(candidate), _series_arms(control)
    qa = {(r["item"], r["arm"]): r for r in calls if r["phase"] == "screen" and r["cap"] == 128}
    result = dict(candidate=candidate, control=control, promote=False, datasets={})
    for dataset, splits in manifest["datasets"].items():
        differences = []
        for item in splits["screen"]:
            identity = item["item_id"]
            if any((identity, arm) not in qa for arm in ca + co):
                return dict(result, reason="incomplete_discovery_or_seeds")
            a = [qa[identity, arm] for arm in ca]
            b = [qa[identity, arm] for arm in co]
            # A failed inference remains zero in the denominator, never absent.
            score_a = sum(0. if r.get("error") else float(r["score"]) for r in a) / len(a)
            score_b = sum(0. if r.get("error") else float(r["score"]) for r in b) / len(b)
            differences.append(100 * (score_a - score_b))
        if not differences:
            return dict(result, reason="empty_discovery_panel")
        result["datasets"][dataset] = sum(differences) / len(differences)
    result["delta_pp"] = sum(result["datasets"].values()) / len(result["datasets"])
    result["worst_dataset_pp"] = min(result["datasets"].values())

    def cost(arms):
        # Frozen original bag seeds share architecture and encoder; its P0
        # timing was measured on seed11. Structural cost also measured seed11.
        timed_arms = arms
        if arms == _series_arms("old_bag"):
            timed_arms = ["bag11"]
        elif arms[0].startswith("structure_"):
            timed_arms = [arms[0]]
        out = {}
        for cap in (1, 16):
            grouped = {(r["item"], r["arm"], r["block"]): r for r in calls
                if r["phase"].endswith("timing") and r["cap"] == cap and r["arm"] in timed_arms}
            required = [(item["item_id"], arm, block) for splits in manifest["datasets"].values()
                        for item in splits["dev"] for arm in timed_arms for block in range(3)]
            if any(key not in grouped for key in required):
                return None
            samples = [grouped[key].get("elapsed_ms", 0) for key in required]
            if any(not isinstance(x, (int, float)) or x <= 0 for x in samples):
                return None
            out[str(cap)] = median(samples)
        return out

    ct, bt = cost(ca), cost(co)
    result.update(candidate_cost_ms=ct, control_cost_ms=bt,
        timing_scope="fresh dev; includes input SHA verification; old-bag/structure timing uses seed11")
    if ct is None or bt is None:
        return dict(result, reason="incomplete_fresh_timing")
    # Both fixed generation lengths must be useful. This is an exploratory
    # scheduling rule, not an equivalence test or a statistical claim.
    no_slower = all(ct[c] <= bt[c] * 1.05 for c in ("1", "16"))
    engineering = (result["delta_pp"] >= 0 and result["worst_dataset_pp"] >= -2
                   and ct["1"] <= .85 * bt["1"] and ct["16"] <= bt["16"])
    accuracy = result["delta_pp"] >= 2 and result["worst_dataset_pp"] >= -2 and no_slower
    return dict(result, promote=bool(accuracy or engineering),
        reason="accuracy_and_cost" if accuracy else "engineering_screen" if engineering else "below_discovery_rule",
        scope="exploratory_all_seed_screen_not_confirmed_effect")


def promotion_plan(run, store, manifest, name, pairs):
    path = run / f"promotion_{name}.json"
    if path.exists():
        return read_json(path)
    calls = store.rows()
    comparisons = [compare_discovery(calls, manifest, a, b) for a, b in pairs]
    # All required controls for one candidate must pass; visibility KD, for
    # instance, must beat both its same-subset ordinary and random-mask arms.
    candidates = sorted({a for a, _ in pairs})
    pending=[a for a in candidates if any(c['reason'].startswith(('incomplete_','empty_'))
        for c in comparisons if c['candidate']==a)]
    promoted=[]
    for candidate in candidates:
        if candidate in pending:continue
        candidate_path=run/f'promotion_{name}'/(candidate+'.json')
        arms=set(_series_arms(candidate))|{arm for a,b in pairs if a==candidate for arm in _series_arms(b)}
        evidence=__import__('hashlib').sha256(json.dumps([r for r in calls if r['arm'] in arms
            and (r['phase']=='screen' or r['phase'].endswith('timing'))],sort_keys=True).encode()).hexdigest()
        individual=[c for c in comparisons if c['candidate']==candidate]
        if candidate_path.exists():
            decision=read_json(candidate_path)
            if decision['discovery_rows_sha256']!=evidence:
                raise ValueError('Previously frozen candidate evidence changed')
        else:
            decision=dict(candidate=candidate,promote=all(c['promote'] for c in individual),
                comparisons=individual,discovery_rows_sha256=evidence,created=now())
            atomic_json(candidate_path,decision,frozen=True)
        if decision['promote']:promoted.append(candidate)
    value = dict(status='partial' if pending and len(pending)<len(candidates) else 'pending_input' if pending else 'complete',
        pending_candidates=pending,created=now(),comparisons=comparisons,promoted=promoted,
        pairs=[list(p) for p in pairs], discovery_rows_sha256=__import__("hashlib").sha256(
            json.dumps([r for r in calls if r["phase"] == "screen"], sort_keys=True).encode()).hexdigest(),
        rule="mean gain >=2pp, no dataset <-2pp, both latencies <=105%; or mean >=0, no dataset <-2pp, TTFT <=85%, fixed16 <=100%")
    if pending:
        value['reason']='Some candidates still need complete discovery and fresh timing; complete candidates have separate frozen plans'
        atomic_json(run/f'promotion_{name}_pending.json',value)
    else:atomic_json(path,value,frozen=True)
    return value


def confirmation_result(plan,result=None):
    pending=bool(plan.get('pending_candidates')) or plan.get('status')=='pending_input'
    if not plan.get('promoted'):
        return dict(status='pending_input' if pending else 'not_promoted',
                    pending_candidates=plan.get('pending_candidates',[]))
    result=dict(result or {},promoted=plan['promoted'],pending_candidates=plan.get('pending_candidates',[]))
    if pending:result['status']='partial'
    return result


def supplemental_timing(engine, manifest, models, store, progress):
    from . import screen,runtime
    for splits in manifest["datasets"].values():
        for item in splits["dev"]:
            for arm in ("once_lanczos", "uniform_bilinear256"):
                for cap in (1, 16):
                    if all(store.has("additional_timing", item["item_id"], arm, cap, b) for b in range(3)):
                        continue
                    for _ in range(2):
                        screen.infer(engine, item, arm, models, cap=cap, fixed=True)
                    for block in range(3):
                        if store.has("additional_timing", item["item_id"], arm, cap, block):
                            continue
                        runtime.sync();start=time.perf_counter()
                        result, _ = screen.infer(engine, item, arm, models, cap=cap, fixed=True)
                        elapsed=1000*(result.pop('generation_ready_perf_counter')-start)
                        if len(result['token_ids'])!=cap or elapsed<=0:
                            raise ValueError('Invalid supplemental fixed-token timing')
                        store.put("additional_timing", item["item_id"], arm,
                            dict(result,elapsed_ms=elapsed,dataset=item["dataset"],parent_id=item["parent_id"]),cap,block)
                    progress(arm=arm, timing_cap=cap, item=item["item_id"])


def confirm_baselines(engine, run, manifest, models, store, progress):
    from .screen import qa
    qa(engine, manifest, models, store, progress, role="confirm",
       arms=("full", "b1", "rres512", "bag11", "bag23", "bag37"))


def confirm_sampling(engine, run, manifest, models, store, plan, progress):
    from .screen import qa
    from .sampling_extra import run_extra
    if not plan["promoted"]:
        return confirmation_result(plan)
    confirm_baselines(engine, run, manifest, models, store, progress)
    for candidate in plan["promoted"]:
        controls = [p[1] for p in plan["pairs"] if p[0] == candidate]
        for series in [candidate, *controls]:
            if series.startswith("medium"):
                run_extra(engine, manifest, models, store, progress, role="confirm",
                          sides=(int(series[6:9]),), seeds=SEEDS)
            elif series != "old_bag":
                qa(engine, manifest, models, store, progress, role="confirm", arms=(series,))
    return confirmation_result(plan,dict(status='complete'))


def confirm_students(engine, run, manifest, models, store, plan, progress):
    from .train_queue import evaluate_trained
    if not plan["promoted"]:
        return confirmation_result(plan)
    confirm_baselines(engine, run, manifest, models, store, progress)
    series = set(plan["promoted"]) | {b for a, b in plan["pairs"] if a in plan["promoted"]}
    keys = sorted(arm for value in series for arm in _series_arms(value))
    result=evaluate_trained(engine,run,manifest,roles=('confirm',),job_keys=keys,progress=progress,timing=False)
    return confirmation_result(plan,result)


def confirm_structures(engine, run, manifest, models, store, plan, progress):
    from .structure_screens import infer_structure, score
    if not plan["promoted"]:
        return confirmation_result(plan)
    confirm_baselines(engine, run, manifest, models, store, progress)
    series = set(plan["promoted"]) | {b for a, b in plan["pairs"] if a in plan["promoted"]}
    for name in sorted(series - {"old_bag"}):
        kind = name.removeprefix("structure_")
        for seed in SEEDS:
            arm = f"{name}__seed_{seed}"
            for splits in manifest["datasets"].values():
                for item in splits["confirm"]:
                    if store.has("confirm", item["item_id"], arm):
                        continue
                    result = infer_structure(engine, item, models[f"bag{seed}"], kind)
                    store.put("confirm", item["item_id"], arm, dict(result,
                        score=score(item, result["text"]), dataset=item["dataset"], parent_id=item["parent_id"]))
                    progress(phase="structure_confirm", item=item["item_id"], arm=arm)
    return confirmation_result(plan,dict(status='complete'))


def run_queue(run_dir, student_steps=900, input_steps=300):
    run = Path(run_dir).resolve()
    state = read_json(run / "status.json", {"stages": {}})
    state["stages"] = state.get("stages", {})

    def progress(**kwargs):
        # Worker status is an event, never the overall queue's final status.
        if "status" in kwargs:
            kwargs["event_status"] = kwargs.pop("status")
        state.update(kwargs, updated=now(), pid=os.getpid(), status="running")
        atomic_json(run / "status.json", state)

    lock = None
    store = None
    try:
        for phase in ("p0", "bootstrap"):
            frozen = read_json(run / f"freeze_{phase}.json")
            if frozen:
                verify_phase(frozen)
        wait_bootstrap(run, progress)
        for phase in ('p0','bootstrap'):
            verify_phase(read_json(run / f'freeze_{phase}.json'))
        from . import (runtime, screen, sampling_extra, augment_cache, train_queue,
                       systems_queue, structure_screens, input_queue, routing, report)
        from scripts.paired_pruning import runtime as native
        from scripts.detail_allocation.run import wait_for_gpu
        from scripts.m13 import m13_common
        manifest = read_json(run / "manifest.json")
        side = structure_screens.build_side_manifest(run)
        protocol = dict(student_steps=student_steps, input_pilot_steps=input_steps, seeds=list(SEEDS),
            student_batch_size=4, input_batch_size=1, created_scope="all30_native_discovery_and_conditional_confirmation",
            timing_scope="includes current implementation input SHA verification; no diagnostic hash exclusion claimed",
            active_scope="label-count-matched acquisition diagnostic; actual teacher seconds reported separately",
            maximum_generation=128, confirmation_role="never used for labels, gradients, checkpoints or thresholds")
        atomic_json(run / "queue_protocol.json", protocol, frozen=True)
        paths = [p for p in Path(__file__).parent.glob("*.py") if not p.name.startswith("test_")]
        paths += native.source_paths() + [Path(m13_common.__file__),
            screen.QWEN / "model/retinagate.py", run / "manifest.json", run / "side_manifest.json",
            run / "queue_protocol.json", screen.SOURCE / "protocol.json"]
        paths += list((screen.QWEN / "scripts/student_broad").glob("*.py"))
        paths += [screen.SOURCE / f"checkpoints/bag_rank__seed_{s}.pt" for s in SEEDS]
        prereg = screen.QWEN.parent / "docs/idea_sweep_30_prereg.md"
        paths += [prereg]
        cpu_checks=read_json(run/'cpu_checks.json',{})
        if cpu_checks.get('status')!='PASS':raise RuntimeError('Full CPU check artifact is not PASS')
        if not cpu_checks.get('sources'):raise RuntimeError('CPU check source hashes missing')
        verify_phase(dict(files=cpu_checks['sources']))
        paths += [run/'cpu_checks.json']
        frozen = freeze_phase(run, "queue", paths, dict(protocol=protocol))
        snapshot = run / "source_snapshot"
        for path in paths:
            path = Path(path).resolve()
            if path.suffix in (".py", ".md"):
                destination = snapshot / path.relative_to(screen.QWEN.parent)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.write_bytes(path.read_bytes())
                elif sha256(destination) != sha256(path):
                    raise ValueError("Existing source snapshot differs")
        wait_for_gpu(progress)
        lock = (run / "gpu.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = Store(run / "results.sqlite")
        progress(stage="model_load")
        original_protocol = read_json(screen.SOURCE / "protocol.json")
        engine = runtime.load_engine(original_protocol["model_path"])
        models = screen.load_models(engine)
        verify_phase(frozen)
        if read_json(run / "gates_p0.json", {}).get("status") != "PASS":
            raise RuntimeError("Native identity gates are not PASS")

        def stage(name, function):
            verify_phase(frozen)
            if state["stages"].get(name, {}).get("state") == "executed":
                return read_json(run / "stage_results" / (name + ".json"))
            state["stages"][name] = dict(state="running", started=now())
            progress(stage=name)
            try:
                result = function()
                result = result if isinstance(result, (dict, list)) else dict(returned=str(result))
                atomic_json(run / "stage_results" / (name + ".json"), result)
                marker=result.get('status') if isinstance(result,dict) else None
                pending=marker in ('partial','pending_training','pending_input','pending','running') or (
                    isinstance(result,dict) and result.get('complete') is False)
                state["stages"][name].update(state='failed' if marker=='failed' else 'partial' if pending else 'executed',completed=now())
            except Exception:
                result = dict(status="failed", error=traceback.format_exc())
                atomic_json(run / "stage_results" / (name + ".json"), result)
                state["stages"][name].update(state="failed", completed=now(), error=result["error"])
                engine.model.zero_grad(set_to_none=True)
                __import__("torch").cuda.empty_cache()
            verify_phase(frozen)
            progress(stage=name)
            report.build_report(run)
            return result

        stage("sampling_timing", lambda: supplemental_timing(engine, manifest, models, store, progress))
        p0pairs = [(a, "rres512") for a in ("once_bicubic", "once_lanczos", "rectangular256")]
        p0pairs += [("monotone256", "uniform_bilinear256"), ("monotone256", "rres512")]
        p0pairs += [(f"medium{s}_bag", "old_bag") for s in (768, 896)]
        p0plan = stage("sampling_promotion", lambda: promotion_plan(run, store, manifest, "sampling", p0pairs))
        stage("sampling_confirmation", lambda: confirm_sampling(engine, run, manifest, models, store, p0plan, progress))

        def systems_stage(ids):
            result=systems_queue.run_system_screens(engine,run,manifest,models,store,progress,idea_ids=ids)
            for identity in ids:
                info=result['ideas'][str(identity)]
                report.record_experiment(run,identity,'failed' if info.get('errors') else 'diagnostic_completed',
                    run/'systems_summary.json',reason=info.get('status') if info.get('errors') else None,
                    answer_dependent=identity in (26,27),scope=info.get('declared_status'))
            return result

        stage("cache_and_crop_screens", lambda: systems_stage((29,25)))
        augmented = stage("augmentations", lambda: augment_cache.build_augmentations(engine, run, manifest, progress))
        if augmented.get("complete"):
            entries = read_json(run / "cache/index.json")["rows"]
            freeze_phase(run, "augmented_cache", [run / "cache/index.json", run / "cache/augmentation_audit.json"] +
                [Path(entry["path"]) for entry in entries], dict(scope="actual train/val inputs and labels before fitting"))

        def students(variants, prefix):
            if not augmented.get('complete'):
                raise RuntimeError('Actual intervention cache is incomplete; dependent training must wait')
            trained = stage(prefix + "_training", lambda: train_queue.train_all(run,
                steps=student_steps, variants=variants, progress=progress))
            specs = trained.get("jobs", {})
            selected = [key for key, job in specs.items() if job["variant"] in variants or
                        any(job["variant"] == other.get("matched_control") for other in specs.values()
                            if other["variant"] in variants)]
            stage(prefix + "_qa", lambda: train_queue.evaluate_trained(
                engine, run, manifest, job_keys=selected, progress=progress))
            pairs = sorted({(j["variant"], j["matched_control"]) for j in specs.values()
                if j["variant"] in variants and j.get("matched_control") and j["variant"] != j["matched_control"]})
            plan = stage(prefix + "_promotion", lambda: promotion_plan(run, store, manifest, prefix, pairs))
            stage(prefix + "_confirmation", lambda: confirm_students(engine, run, manifest, models, store, plan, progress))
            return dict(status='complete' if all(state['stages'][prefix+suffix]['state']=='executed'
                for suffix in ('_training','_qa','_promotion','_confirmation')) else 'partial')

        stage('priority1_students_pipeline',lambda:students(P1, "priority1_students"))
        stage("native_role_options", lambda: structure_screens.evaluate_role_side(
            engine, run, store=store, progress=progress))
        stage('priority2_students_pipeline',lambda:students(P2, "priority2_students"))
        stage("structure_screens", lambda: structure_screens.run_structure_screens(
            engine, run, manifest, models, store, progress))
        structure_pairs = [("structure_atomic", "structure_random_atomic"),
            ("structure_atomic", "old_bag"), ("structure_field", "old_bag"),
            ("structure_paths", "old_bag"), ("structure_negative", "old_bag")]
        plan = stage("structure_promotion", lambda: promotion_plan(run, store, manifest, "structure", structure_pairs))
        stage("structure_confirmation", lambda: confirm_structures(engine, run, manifest, models, store, plan, progress))
        stage("routing_training", lambda: routing.train_routers(engine, run, manifest, models, store, progress))
        stage("routing_qa", lambda: routing.evaluate_routers(engine, run, manifest, models, store, progress))
        router_pairs = [("failure_detail", "failure_base"), ("failure_detail", "failure_edge"),
                        ("repair_break", "rres512"), ("repair_break", "failure_base")]
        plan = stage("routing_promotion", lambda: promotion_plan(run, store, manifest, "routing", router_pairs))

        def confirm_routing():
            if not plan["promoted"]:
                return confirmation_result(plan)
            confirm_baselines(engine, run, manifest, models, store, progress)
            series = set(plan["promoted"]) | {b for a, b in router_pairs if a in plan["promoted"]}
            result=routing.evaluate_routers(engine,run,manifest,models,store,progress,
                role='confirm',job_keys=[arm for s in series-{'rres512'} for arm in _series_arms(s)])
            return confirmation_result(plan,result)
        stage("routing_confirmation", confirm_routing)
        stage("systems_mechanisms", lambda: systems_stage((26,27,28)))
        stage("input_training", lambda: input_queue.train_inputs(engine, run, manifest,
            progress, steps=input_steps))
        stage("input_qa", lambda: input_queue.evaluate_inputs(engine, run, manifest, store, progress))
        input_pairs = [("discriminative_resizer", "ordinary_resizer"),
            ("discriminative_resizer", "once_bicubic"), ("visibilityKD", "ordinaryKD"),
            ("visibilityKD", "randommaskKD")]
        plan = stage("input_promotion", lambda: promotion_plan(run, store, manifest, "input", input_pairs))

        def confirm_inputs():
            if not plan["promoted"]:
                return confirmation_result(plan)
            confirm_baselines(engine, run, manifest, models, store, progress)
            series = set(plan["promoted"]) | {b for a, b in input_pairs if a in plan["promoted"]}
            if "once_bicubic" in series:
                screen.qa(engine, manifest, models, store, progress, role="confirm", arms=("once_bicubic",))
            result=input_queue.evaluate_inputs(engine,run,manifest,store,progress,
                role='confirm',job_keys=[arm for s in series-{'once_bicubic'} for arm in _series_arms(s)])
            return confirmation_result(plan,result)
        stage("input_confirmation", confirm_inputs)
        verify_phase(frozen)
        systems = read_json(run / "systems_summary.json", {})
        for identity, info in systems.get("ideas", {}).items():
            report.record_experiment(run, int(identity),
                "failed" if info.get("errors") else "diagnostic_completed", run / "systems_summary.json",
                reason=info.get("status") if info.get("errors") else None,
                answer_dependent=int(identity) in (26, 27),
                scope=info.get("declared_status", "small mechanism diagnostic; not independent confirmation"))
        incomplete={name:value['state'] for name,value in state['stages'].items() if value['state']!='executed'}
        state.update(status='partial' if incomplete else 'queue_executed',updated=now(),incomplete_stages=incomplete,
            scope="All stages attempted; inspect per-idea statuses, failures and HOLDs before claiming completion")
        atomic_json(run / "status.json", state)
        report.build_report(run)
    except Exception:
        state.update(status="failed", updated=now(), error=traceback.format_exc())
        atomic_json(run / "status.json", state)
        raise
    finally:
        if store is not None:
            store.close()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--student-steps", type=int, default=900)
    parser.add_argument("--input-steps", type=int, default=300)
    args = parser.parse_args()
    run_queue(args.run_dir, args.student_steps, args.input_steps)
