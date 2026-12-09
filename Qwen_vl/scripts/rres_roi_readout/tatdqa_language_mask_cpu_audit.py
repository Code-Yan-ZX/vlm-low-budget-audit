"""Audit the causal paths and exact sequence indices of the existing TAT-DQA slot probes."""

from argparse import ArgumentParser
from collections import Counter
from math import prod
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as source
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = source.original.ROOT / 'cpu_tatdqa_language_mask_layout_20261203'
SOURCE_PIN = '580102bcd17635c3685d2b5526922fbfc2ca4aa8edbfa2fff6cf5ba92f9ce777'
STAGES = ('none', 'prefix', 'readout', 'joint', 'visual_prefix', 'text_prefix', 'decode_only')


def groups(packet, processor, config):
    tokens = packet.input_ids[0].tolist()
    starts = [i for i, token in enumerate(tokens) if token == config.vision_start_token_id]
    stops = [i for i, token in enumerate(tokens) if token == config.vision_end_token_id]
    slots = [tuple(range(lo + 1, hi)) for lo, hi in zip(starts, stops, strict=True)]
    expected = [prod(grid) // 4 for grid in packet.image_grid_thw.tolist()]
    if (len(slots) != 3 or [len(keys) for keys in slots] != expected or expected[1:] != [8, 8]
            or any(tokens[i] != processor.image_token_id for keys in slots for i in keys)
            or sum(token == processor.image_token_id for token in tokens) != sum(expected)
            or not max(stops) < len(tokens) - 1 or not bool(packet.attention_mask.all())):
        raise ValueError('The real prompt no longer has three contiguous images preceding the final readout token')
    return slots, starts, stops, len(tokens) - 1


def query_rows(stage, first, rival, other_visual, key_length):
    start = rival[-1] + 1
    earlier = list(range(start, first))
    if stage == 'visual_prefix':
        return [i for i in earlier if i in other_visual]
    if stage == 'text_prefix':
        return [i for i in earlier if i not in other_visual]
    if stage == 'prefix':
        return earlier
    if stage == 'readout':
        return list(range(first, key_length))
    if stage == 'decode_only':
        return list(range(first + 1, key_length))
    if stage == 'joint':
        return list(range(start, key_length))
    return []


def forbidden_pairs(stage, first, rival, other_visual, key_length, control_keys=None):
    keys = rival if control_keys is None else control_keys
    rows = query_rows(stage, first, rival, other_visual, key_length)
    if any(key > row or key == row for row in rows for key in keys):
        raise ValueError('A proposed intervention reached a pre-existing causal block or a self key')
    return [(row, key) for row in rows for key in keys]


def earliest_influence(n, rival, edges):
    """First reachable attention depth under residual connections and a causal prefix."""
    allowed = np.tri(n, dtype=bool)
    if edges:
        q, k = zip(*edges, strict=True)
        allowed[q, k] = False
    depth = np.full(n, -1, dtype=int)
    depth[list(rival)] = 0
    for step in range(1, n):
        reached = np.any(allowed[:, depth >= 0], axis=1) & (depth < 0)
        if not np.any(reached):
            break
        depth[reached] = step
    return depth.tolist()


def layout(item, packet, proc, config):
    slots, starts, stops, first = groups(packet, proc, config)
    rival_slot = item['selected_image_slot'] - 1
    asked_slot = item['asked_image_slot'] - 1
    rival = slots[rival_slot]
    unedited_slot = 3 - rival_slot
    other = set(slots[0] + slots[unedited_slot])
    key_count = first + 3  # Full prefill plus first and second cached decode inputs.
    # Illustrative geometry-only placebo. Runner still selects context keys outside target evidence.
    dummy_keys = slots[0][:8]
    edges = {stage: forbidden_pairs(stage, first, rival, other, key_count) for stage in STAGES}
    profiles = {}
    for name, blocked in edges.items():
        sham = forbidden_pairs(name, first, rival, other, key_count, dummy_keys)
        depth = earliest_influence(key_count, rival, blocked)
        if len(sham) != len(blocked) or [q for q, _ in sham] != [q for q, _ in blocked]:
            raise ValueError('An equal-cardinality context control would modify different query rows')
        profiles[name] = {'prefix_edges': sum(q < first for q, _ in blocked),
                          'first_token_edges': sum(q == first for q, _ in blocked),
                          'subsequent_decode_edges_per_step': [sum(q == f for q, _ in blocked) for f in (first + 1, first + 2)],
                          'earliest_rival_influence_depth_readout_rows': depth[first:first + 3],
                          'earliest_rival_influence_depth_unedited_visual': [depth[i] for i in slots[unedited_slot]],
                          'query_positions_prefill': list(dict.fromkeys(q for q, _ in blocked if q <= first))}
    if (profiles['joint']['earliest_rival_influence_depth_readout_rows'] != [-1, -1, -1]
            or profiles['readout']['earliest_rival_influence_depth_readout_rows'][0] != 2
            or profiles['decode_only']['earliest_rival_influence_depth_readout_rows'][0] != 1
            or profiles['visual_prefix']['prefix_edges'] != (64 if rival_slot == 1 else 0)
            or set(edges['prefix']) & set(edges['readout']) or set(edges['joint']) != set(edges['prefix'] + edges['readout'])
            or set(edges['prefix']) != set(edges['visual_prefix'] + edges['text_prefix'])):
        raise ValueError('A declared intervention does not implement its intended causal path partition')
    return {'id': item['id'], 'parent': item['parent'], 'image_order': item['image_order'],
            'asked_image_slot': asked_slot + 1, 'rival_image_slot': rival_slot + 1, 'actual_visual_k': item['actual_visual_k'],
            'visual_positions_by_slot': slots, 'visual_start_positions': starts, 'visual_end_positions': stops,
            'first_token_predictor_absolute_position': first, 'next_two_decode_query_positions': [first + 1, first + 2],
            'structural_only_context_keys': dummy_keys, 'phases': profiles}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--run', type=Path, default=source.RUN)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    digest, _, items, proof, _ = source.panel(run)
    if digest != SOURCE_PIN or out.exists():
        raise ValueError('Requires the exact existing 12-page slot census and an unused output directory')
    p, config, cls, torch, _ = source.WORKER.initialize(proof)
    torch.set_num_threads(4)
    witnesses = {row['id']: row['arms'][source.TRUE] for row in proof['rows']}
    results = []
    for item in items:
        images = [read_rgb(view) for view in item['arms'][source.TRUE]['views']]
        packet, recorded = source.WORKER.stock_pack_images(images, item['prompt'], p, config, cls, torch, local_visual_k=(8, 8))
        if recorded != witnesses[item['id']]:
            raise ValueError(f'Existing stock CPU receipt changed: {item["id"]}')
        results.append(layout(item, packet, p, config))
    if torch.cuda.is_initialized():
        raise ValueError('Expected CPU-only mask geometry and graph audit')
    out.mkdir(exist_ok=False)
    code = Path(copy2(__file__, out / Path(__file__).name))
    report = out / 'report.json'
    save(report, {'scope': 'Executable mask edge geometry and causal reachability, not a model-weight intervention. No VLM weights or answer outcomes read.',
                  'source_pin': digest, 'cpu_stock_packs': len(results), 'gpu_requests': 0,
                  'image_order_counts': dict(Counter(row['image_order'] for row in results)),
                  'first_token_query_positions': dict(Counter(row['first_token_predictor_absolute_position'] for row in results)),
                  'prefix_visual_legal_counts': dict(Counter(row['phases']['visual_prefix']['prefix_edges'] for row in results)),
                  'readout_rival_paths_when_direct_masked': dict(Counter(row['phases']['readout']['earliest_rival_influence_depth_readout_rows'][0] for row in results)),
                  'design_notes': ['Query-key direction is stated as q<-k. Prefix includes post-visual separator and prompt text rows.',
                                   'The (0,0) no-op must share an explicit attention backend with experimental arms and independently replay stock.',
                                   'Equal-cardinality context controls must reuse exact effective query rows. The listed placeholder context keys are only a geometry example.',
                                   'If only the rival visual rows differ, joint isolation predicts no effect of source/low/sham on any non-rival readout state. Verify cross-arm first logits and output under joint isolation.',
                                   'Readout-only can bring rival information through previously computed prefix text in two attention layers. Its q* KV may change, while the earlier prefix cache stays native.'],
                  'rows': results})
    dos = (code, report, run / 'freeze.json', run / 'manifest.json', run / 'processor.json')
    save(out / 'freeze.json', {'files': [pin(path) for path in dos]})
    print(verify_freeze(out), report, flush=True)


if __name__ == '__main__':
    main()
