"""Replay byte-capped prefix choices across interleaved real-document question orders."""

from collections import OrderedDict, defaultdict
from pathlib import Path
from random import Random
from shutil import copy2

from scripts.rres_budget_replay.prefix_cache_replay import HIGH, MIB, NATIVE, OUT as ONE_SESSION, ROOT, WORKLOAD
from scripts.rres_repair.common import read, save, sha, verify_freeze


OUT = ROOT / "cpu_prefix_session_interleave_20261203"
WIDTHS = (1, 4, 8, 16)
BUDGETS = (32, 64, 128, 256)
SEED = 20261203
REPEATS = 64


def trace(groups, width, seed):
    rng = Random(seed)
    parents = sorted(groups)
    rng.shuffle(parents)
    scheduled = [(parent, rng.choice(groups[parent])) for parent in parents]
    active = [list(row) for row in scheduled[:width]]
    for row in active:
        row.append(0)
    pending = iter(scheduled[width:])
    turns = []
    while active:
        ix = rng.randrange(len(active))
        parent, actions, idx = active[ix]
        turns.append((parent, actions[idx]))
        if idx + 1 == len(actions):
            replacement = next(pending, None)
            if replacement is None:
                active.pop(ix)
            else:
                active[ix] = [*replacement, 0]
        else:
            active[ix][2] += 1
    return turns


def replay(turns, costs, budget, substitute):
    cache = OrderedDict()
    retained, peak, misses, reused, encoded, consumed = 0, 0, 0, 0, 0, 0
    for parent, desired in turns:
        key = parent, desired
        peer = parent, HIGH
        if substitute and desired == NATIVE and key not in cache and peer in cache:
            key = peer
            reused += 1
        size, k = costs[key]
        consumed += k
        if key in cache:
            cache.move_to_end(key)
            continue
        misses += 1
        encoded += k
        if size <= budget:
            while cache and retained + size > budget:
                _, evicted = cache.popitem(last=False)
                retained -= evicted
            cache[key] = size
            retained += size
            peak = max(peak, retained)
    return {"misses": misses, "substituted": reused, "encoded_k": encoded, "consumed_k": consumed, "peak_bytes": peak}


def run():
    verify_freeze(ONE_SESSION)
    verify_freeze(WORKLOAD)
    first = read(ONE_SESSION / "report.json")
    groups, costs = defaultdict(list), {}
    for item in read(WORKLOAD / "manifest.json")["items"].values():
        parent = item["parent"]
        actions = []
        for event in item["events"]:
            path = WORKLOAD / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError("Frozen arrival metadata changed")
            actions.append(read(path)["stock_action"])
        groups[parent].append(actions)
        for arm in (NATIVE, HIGH):
            k = item["geometry"][arm]["tokens"]
            size = (k + first["common_non_image_prefix_tokens"]) * first["kv_bytes_per_token"]
            if costs.setdefault((parent, arm), (size, k)) != (size, k):
                raise ValueError("A repeat question order changed the actual grid")
    if len(groups) != 24 or any(len(actions) != 6 for choices in groups.values() for actions in choices):
        raise ValueError("Expected the twenty-four pilot pages, not the holdout")
    output = {}
    for width in WIDTHS:
        streams = [trace(groups, width, seed) for seed in range(SEED, SEED + REPEATS)]
        for b in BUDGETS:
            pairs = [(replay(order, costs, b * MIB, False), replay(order, costs, b * MIB, True)) for order in streams]
            differences = [base["misses"] - candidate["misses"] for base, candidate in pairs]
            output[f"{width}/{b}"] = {"active_sessions": width, "total_capacity_mib": b,
                    "mean_baseline_misses": sum(base["misses"] for base, _ in pairs) / REPEATS,
                    "mean_reuse_misses": sum(candidate["misses"] for _, candidate in pairs) / REPEATS,
                    "mean_fewer_misses": sum(differences) / REPEATS,
                    "min_max_fewer_misses": [min(differences), max(differences)],
                    "mean_added_decoder_visual_tokens": sum(candidate["consumed_k"] - base["consumed_k"]
                                                           for base, candidate in pairs) / REPEATS}
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(report, {"scope": "Synthetic interleaving across 24 genuine TAT-DQA pilot pages. Each draw uses one "
                           "registered order per page. One byte-capped LRU shared among active pages. Both keep any existing "
                           "exact grid; high-grid substitution is allowed only when the native grid misses. No real arrival, latency, "
                           "cache placement, allocator or answer measurements.",
                  "traces_per_setting": REPEATS, "questions_per_trace": 24 * 6, "seed": SEED, "results": output})
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    paths = (report, code, WORKLOAD / "freeze.json", ONE_SESSION / "freeze.json", ONE_SESSION / "report.json")
    save(OUT / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    run()
