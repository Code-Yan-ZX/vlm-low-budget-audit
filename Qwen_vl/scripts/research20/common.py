"""Native four-stream packets and answer-free generation, including batching.

The stock transformer is always called. Timings exclude result serialization,
metric evaluation, and audit copies, but include all executed model operations.
"""
from __future__ import annotations

import hashlib
import time
import torch

from scripts.idea_sweep import runtime as old
from scripts.paired_pruning import runtime as native

PUBLIC = old.PUBLIC
sync = native.sync


def public_item(item):
    result = old.public_item(item)
    # Side-task prompts are rendered from public options/hints at data freeze.
    result['question'] = item.get('inference_question', item['question'])
    return result


def message_for(public):
    if public['dataset'] in ('AI2D_TEST', 'ChartQA_TEST', 'POPE'):
        return [{'type':'image','value':public['image_path']},
                {'type':'text','value':public['question']}]
    return old.message_for(public)


@torch.no_grad()
def prepare(engine, public, side=1024, *, image=None, visionzip=False):
    if set(public) != PUBLIC:
        raise ValueError('Only public inference fields are allowed')
    sync(); start = time.perf_counter()
    if native.sha256(public['image_path']) != public['image_sha256']:
        raise ValueError('Source image changed')
    message = message_for(public)
    if image is None:
        with native.low_resolution(engine, side):
            prep = engine.prepare(message, old.dataset_name(public['dataset']))
    else:
        with old.image_processor_override(engine, [image]):
            prep = engine.prepare(message, old.dataset_name(public['dataset']))
    sync(); pixels_ready = time.perf_counter()
    extra = {}
    if visionzip:
        from model.baselines.visionzip import visual_forward_with_visionzip
        V, DS, attn, key = visual_forward_with_visionzip(engine.inner.visual, prep['pv'], prep['gthw'])
        extra['vz'] = (attn, key)
    else:
        V, DS = engine.encode(prep)
    sync(); encoded = time.perf_counter()
    ids = engine.tok(message[-1]['value'], add_special_tokens=True, return_tensors='pt', truncation=False)['input_ids']
    if not 0 < ids.shape[1] <= 4096:
        raise ValueError('Question exceeds explicit guard; never silently truncated')
    q = engine.model.get_input_embeddings()(ids.to(V.device))[0].detach()
    sync(); ready = time.perf_counter()
    if len(DS) != 3 or any(x.shape != V.shape for x in DS):
        raise ValueError('Four native streams required')
    return dict(prep=prep, V=V, DS=DS, message=message, question_embeddings=q,
                question_token_ids=ids[0].cpu(), source_image_sha256=public['image_sha256'],
                public=public, dataset=public['dataset'], engine=engine,
                stages_ms=dict(preprocess=(pixels_ready-start)*1000,
                               vision=(encoded-pixels_ready)*1000,
                               query_embedding=(ready-encoded)*1000), **extra)


def packet(ctx, keep=None, *, V=None, DS=None, positions=None, metadata=None):
    keep = torch.arange(len(ctx['V']), device=ctx['V'].device) if keep is None else keep
    if keep.ndim != 1 or keep.dtype != torch.long or len(keep) == 0:
        raise ValueError('Nonempty long representative indices required')
    if not bool(torch.all(keep[1:] > keep[:-1])) or int(keep[0]) < 0 or int(keep[-1]) >= len(ctx['V']):
        raise ValueError('Representatives must be unique sorted source positions')
    V = ctx['V'][keep] if V is None else V
    DS = [x[keep] for x in ctx['DS']] if DS is None else DS
    if V.shape != (len(keep), ctx['V'].shape[-1]) or len(DS) != 3 or any(x.shape != V.shape for x in DS):
        raise ValueError('Packet visual features / streams / positions disagree')
    if not all(bool(torch.isfinite(x).all()) for x in [V, *DS]):
        raise ValueError('Nonfinite compressed features')
    return dict(keep=keep, V=V, DS=DS, positions=positions, metadata=metadata or {})


def compact(engine, ctx, p):
    prep, keep = ctx['prep'], p['keep']
    seq = engine.keep_sequence(prep, keep)
    emb = engine.inner.get_input_embeddings()(prep['ids'])[0][seq].clone()
    mask = (seq >= prep['img_start']) & (seq < prep['img_end'])
    emb[mask] = p['V'].to(emb.dtype)
    full_pos = engine.positions_full(prep)[0]
    pos = full_pos[:, :, seq] if p.get('positions') is None else p['positions']
    if pos.shape != (3, 1, len(seq)):
        raise ValueError('Packet positions must include the complete compacted text sequence')
    # Preserve original decode origin unless the packet explicitly supplies one.
    origin = int(p.get('decode_origin', int(full_pos.max())+1))
    return emb[None], pos, mask[None], [d.to(emb.dtype) for d in p['DS']], seq, origin


@torch.inference_mode()
def generate_many(engine, contexts, packets, cap=128, fixed=False):
    if len(contexts) != len(packets) or not packets:
        raise ValueError('One context per packet required')
    sync(); start = time.perf_counter()
    rows = [compact(engine, c, p) for c, p in zip(contexts, packets)]
    if len({r[0].shape[1] for r in rows}) != 1 or len({len(p['keep']) for p in packets}) != 1:
        raise ValueError('Batch requires matching compacted lengths and visual budgets')
    emb = torch.cat([r[0] for r in rows]); pos = torch.cat([r[1] for r in rows], 1)
    masks = torch.cat([r[2] for r in rows]); ds = [torch.cat([r[3][i] for r in rows]) for i in range(3)]
    device = emb.device; batch, length = emb.shape[:2]
    output = engine.text(inputs_embeds=emb, position_ids=pos,
        attention_mask=torch.ones((batch,length),dtype=torch.long,device=device),
        visual_pos_masks=masks, deepstack_visual_embeds=ds, use_cache=True, return_dict=True)
    logits = engine.model.lm_head(output.last_hidden_state[:, -1:])[:, 0]
    cache = output.past_key_values
    sync(); prefilled = time.perf_counter()
    tokens = [[] for _ in rows]; done = [False]*batch
    for step in range(cap):
        picked = logits.argmax(-1).tolist()
        for i,tok in enumerate(picked):
            if done[i]: continue
            if not fixed and tok in engine.eos_ids: done[i] = True
            else: tokens[i].append(int(tok))
        if all(done) or step+1 == cap: break
        feed = [min(engine.eos_ids) if done[i] else tok for i,tok in enumerate(picked)]
        positions = torch.tensor([r[5]+step for r in rows],device=device).reshape(1,batch,1).expand(3,-1,-1)
        output = engine.text(input_ids=torch.tensor(feed,device=device).reshape(batch,1),
            position_ids=positions, past_key_values=cache,
            cache_position=torch.tensor([length+step],device=device),
            attention_mask=torch.ones((batch,length+step+1),dtype=torch.long,device=device),
            use_cache=True, return_dict=True)
        logits = engine.model.lm_head(output.last_hidden_state[:, -1:])[:,0]
        cache = output.past_key_values
    sync(); ready=time.perf_counter()
    out=[]
    for i,(ctx,p) in enumerate(zip(contexts,packets)):
        out.append(dict(text=engine.tok.decode(tokens[i],skip_special_tokens=True,clean_up_tokenization_spaces=False),
            token_ids=tokens[i], truncated=len(tokens[i])>=cap, actual_visual_count=len(p['keep']),
            source_visual_count=len(ctx['V']), ds_lengths=[len(d) for d in p['DS']],
            keep_idx=p['keep'].cpu().tolist(), native_positions=p.get('positions') is None,
            positions_sha256=hashlib.sha256(rows[i][1].cpu().numpy().tobytes()).hexdigest(),
            answer_in_selection=False, fresh_kv=True, fixed_generation_length=fixed,
            cached_generation_ms=(ready-start)*1000, generation_ready_perf_counter=ready,
            stages_ms=dict(prefill=(prefilled-start)*1000,decode=(ready-prefilled)*1000),
            execution_batch_size=batch, elapsed_scope='shared batch; do not sum rows' if batch>1 else 'single request',
            metadata=p.get('metadata',{})))
    return out


def generate_packet(engine, ctx, p, cap=128, fixed=False):
    return generate_many(engine,[ctx],[p],cap,fixed)[0]
