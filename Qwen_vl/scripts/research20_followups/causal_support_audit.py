"""Geometry-only causal-support audit; synthetic outputs are not VQA results.

This studies an approximation boundary, not a deployable causal merge method.
Prefix mass with whole-cluster payload can still mix future source contents.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from scripts.research20 import representations as reps


def inspect(labels, anchors, *, synthetic_dimensions=5):
    n = labels.numel(); k = anchors.numel()
    source = torch.arange(n)
    members = F.one_hot(labels, k).to(torch.float64)
    size = members.sum(0)
    visible = source[None] <= anchors[:, None]
    mass = visible.to(torch.float64) @ members
    physical_visible = anchors[None] <= anchors[:, None]
    global_mass = physical_visible.to(torch.float64) * size[None]
    # Geometry metrics count original source rows, never attention probabilities.
    missing = (mass-global_mass).clamp_min(0).sum(1)
    future = (global_mass-mass).clamp_min(0).sum(1)
    prefix_sources = visible.sum(1)
    whole_mean = members.T @ torch.sin(
        source[:, None].to(torch.float64)*torch.arange(1, synthetic_dimensions+1)[None]*0.137
    ) / size[:, None]
    values = torch.sin(source[:, None].to(torch.float64)*torch.arange(1, synthetic_dimensions+1)[None]*0.137)
    # QK=0, one common text-prefix key with value zero. Every original visible
    # visual key has unit unnormalized mass. No RoPE, real features or answers.
    truth = visible.to(torch.float64) @ values / (prefix_sources[:, None]+1)
    def output(weights):
        return weights @ whole_mean / (weights.sum(1, keepdim=True)+1)
    outputs = dict(unit_physical=output(physical_visible.to(torch.float64)),
                   global_count=output(global_mass),
                   prefix_count_whole_payload=output(mass))
    # Query-specific visible-member payload is an oracle decomposition only.
    # It changes both the payload and mass and is not a single compact KV bank.
    oracle_numerator = torch.einsum('qn,nk,nd->qkd', visible.to(torch.float64), members, values).sum(1)
    oracle = oracle_numerator / (mass.sum(1, keepdim=True)+1)
    oracle_error = (oracle-truth).abs().max().item()
    if oracle_error > 1e-12: raise AssertionError('Visible-prefix decomposition failed')
    return dict(source_rows=n, representatives=k, cluster_sizes=size.long().tolist(),
        anchors=anchors.tolist(),
        query_rows_with_visibility_mismatch=int(((missing+future)>0).sum()),
        query_count=k, mean_missing_source_rows=float(missing.mean()),
        max_missing_source_rows=float(missing.max()),
        mean_future_source_rows=float(future.mean()), max_future_source_rows=float(future.max()),
        mean_absolute_count_error_over_visible_sources=float(((missing+future)/prefix_sources).mean()),
        total_mismatch_over_total_visible_sources=float((missing+future).sum()/prefix_sources.sum()),
        count_error_per_query=(global_mass.sum(1)-mass.sum(1)).tolist(),
        missing_per_query=missing.tolist(), future_per_query=future.tolist(),
        synthetic_zero_logits_MSE={name:float((x-truth).square().mean()) for name,x in outputs.items()},
        synthetic_oracle_max_abs_error=oracle_error,
        exact_visible_mass_conservation=bool(torch.equal(mass.sum(1),prefix_sources)),
        note='Prefix counts with whole payload are not causally exact; synthetic MSE is not a model proxy or downstream score.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();torch.set_num_threads(1);rows=[]
    for budget in (64,128,256,512,1024):
        n=1024;anchors=reps.uniform_anchors(n,budget,(32,32),torch.device('cpu'))
        labels=reps._spatial_assignment(n,anchors,(32,32))
        row=inspect(labels,anchors);row.update(layout='frozen_uniform_spatial_assignment',grid=[32,32])
        rows.append(row)
        # Contiguous blocks ending at their last member are a normal exact
        # mask/count control at retained query locations, irrespective of V.
        contiguous=torch.div(torch.arange(n)*budget,n,rounding_mode='floor')
        ends=torch.stack([(contiguous==j).nonzero().flatten()[-1] for j in range(budget)])
        control=inspect(contiguous,ends);control.update(layout='contiguous_end_receiver_control',grid=None)
        if control['query_rows_with_visibility_mismatch'] != 0:
            raise AssertionError('Contiguous ending groups must preserve visibility counts')
        rows.append(control)
        if budget==n and any(v>1e-24 for v in row['synthetic_zero_logits_MSE'].values()):
            raise AssertionError('Full-budget identity failed')
    result=dict(utc=datetime.now(timezone.utc).isoformat(),state='complete_geometry_diagnostic',
        original_experiment_modified=False,model_calls=0,images_read=0,answers_read=0,
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__),Path(reps.__file__))},
        elapsed_cpu_wall_seconds=time.perf_counter()-started,rows=rows,
        scope='Geometry and synthetic identity controls only. No native feature/attention, training, VQA or novelty conclusion.',
        next_gate='A real fixed-QKV decomposition must separately vary mass/mask and visible-prefix payload; it must charge any query-dependent representation cost.')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    compact=[{k:r[k] for k in ('layout','representatives','query_rows_with_visibility_mismatch',
        'mean_missing_source_rows','mean_future_source_rows','total_mismatch_over_total_visible_sources',
        'synthetic_zero_logits_MSE')} for r in rows]
    print(json.dumps(compact))


if __name__=='__main__':main()
