"""Native Qwen3-VL image-before-query branches, including all three DeepStacks.

No current-question text KV is ever transplanted into a compressed branch.
The caller supplies public page pixels, question IDs and native grid metadata;
this module neither accepts reference answers nor reads annotations.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import time
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache, QuantizedCache, DynamicLayer, QuantizedLayer


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def tensor_bytes(value):
    """Count unique storage, including Quanto packed data, scales and residuals.

    This is persistent tensor storage, not allocator reservation or temporary
    dequantization workspace (the runner records peak CUDA memory separately).
    """
    seen_objects, seen_storage = set(), set()
    totals = {'cpu': 0, 'cuda': 0}

    def visit(x):
        if id(x) in seen_objects:
            return
        seen_objects.add(id(x))
        if isinstance(x, torch.Tensor):
            # Quanto wrapper tensors have no own storage; traverse real data.
            attrs = vars(x)
            if attrs and any(k in attrs for k in ('_data', '_scale', '_shift')):
                for v in attrs.values():
                    visit(v)
                return
            storage = x.untyped_storage()
            key = (str(x.device), storage.data_ptr(), storage.nbytes())
            if key not in seen_storage:
                seen_storage.add(key)
                totals[x.device.type] = totals.get(x.device.type, 0) + storage.nbytes()
        elif isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        elif hasattr(x, '__dict__') and not isinstance(x, torch.nn.Module):
            visit(vars(x))

    visit(value)
    return totals


def backend_audit(config=None):
    import transformers
    report = dict(transformers=transformers.__version__, supported=False,
                  backend='quanto', nbits=4, q_group_size=64, residual_length=128,
                  fused_low_bit_attention=False,
                  attention_arithmetic='dequantize full KV then native SDPA',
                  ideal_fused_low_bit_reference_unmeasured=True)
    try:
        available = importlib.util.find_spec('optimum.quanto') is not None
    except ModuleNotFoundError:
        available = False
    if not available:
        report['reason'] = 'optimum-quanto not installed in this execution environment'
        return report
    try:
        from importlib.metadata import version
        report['optimum_quanto'] = version('optimum-quanto')
        if config is not None:
            QuantizedCache('quanto', config, nbits=4, q_group_size=64, residual_length=128)
        report['supported'] = True
    except Exception as exc:
        report['reason'] = f'{type(exc).__name__}: {exc}'
    return report


def make_cache(config, quantized=False, q_group_size=64):
    if quantized:
        return QuantizedCache('quanto', config, nbits=4, axis_key=0, axis_value=0,
                              q_group_size=q_group_size, residual_length=128)
    return DynamicCache(config=config)


@dataclass
class Packet:
    ids: torch.Tensor
    positions: torch.Tensor
    visual_mask: torch.Tensor
    V: torch.Tensor
    DS: list[torch.Tensor]
    boundary: int
    source_visual_count: int
    keep: torch.Tensor
    source_identity: str

    def signature(self):
        digest = hashlib.sha256()
        # Positions are part of prefix identity; equal token strings are not enough.
        for x in (self.ids[:, :self.boundary], self.positions[:, :, :self.boundary]):
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        digest.update(str(len(self.keep)).encode())
        digest.update(self.source_identity.encode())
        return digest.hexdigest()


def spatial_keep(grid_thw, merge_size=2, stride=2, device='cpu'):
    """Deterministic per-page grid subsampling, with no question/answer access."""
    offset, chunks = 0, []
    for temporal, height, width in grid_thw.tolist():
        h, w = height // merge_size, width // merge_size
        if temporal != 1 or h <= 0 or w <= 0:
            raise ValueError('Still-image positive native grids required')
        yy = torch.arange(stride // 2, h, stride, device=device)
        xx = torch.arange(stride // 2, w, stride, device=device)
        if not len(yy):
            yy = torch.tensor([h // 2], device=device)
        if not len(xx):
            xx = torch.tensor([w // 2], device=device)
        chunks.append((offset + yy[:, None] * w + xx[None, :]).reshape(-1))
        offset += h * w
    return torch.cat(chunks).long()


def spatial_mean(engine, inputs, V, DS, merge_size=2):
    """Pool each merged-grid 2x2 block; preserve top-left source mRoPE.

    Before reshaping, verify the installed native 3D position enumeration is
    row-major within every page. Incomplete boundary blocks use actual counts.
    """
    ids = inputs['input_ids']
    mask = ids.eq(engine.model.config.image_token_id)[0]
    positions = engine.inner.get_rope_index(ids, inputs['image_grid_thw'], None,
                                            attention_mask=torch.ones_like(ids))[0][:, 0, mask]
    keeps, streams, offset = [], [[] for _ in range(4)], 0
    for temporal, raw_h, raw_w in inputs['image_grid_thw'].tolist():
        h, w = raw_h//merge_size, raw_w//merge_size
        if temporal != 1:
            raise ValueError('This qualification is for still-image pages')
        page_pos = positions[:, offset:offset+h*w]
        yy = torch.arange(h, device=V.device)[:, None].expand(h, w).reshape(-1)
        xx = torch.arange(w, device=V.device)[None, :].expand(h, w).reshape(-1)
        if not (torch.equal(page_pos[1]-page_pos[1, 0], yy) and
                torch.equal(page_pos[2]-page_pos[2, 0], xx)):
            raise ValueError('Native merged vision rows are not verified row-major')
        hy, wx = (h+1)//2, (w+1)//2
        counts = V.new_zeros((hy*2, wx*2, 1))
        counts[:h, :w] = 1
        counts = counts.reshape(hy, 2, wx, 2, 1).sum((1, 3))
        for target, source in zip(streams, [V, *DS]):
            padded = source.new_zeros((hy*2, wx*2, source.shape[-1]))
            padded[:h, :w] = source[offset:offset+h*w].reshape(h, w, -1)
            pooled = padded.reshape(hy, 2, wx, 2, -1).sum((1, 3)) / counts
            target.append(pooled.reshape(-1, source.shape[-1]))
        anchors = (torch.arange(0, h, 2, device=V.device)[:, None]*w +
                   torch.arange(0, w, 2, device=V.device)[None, :]).reshape(-1)
        keeps.append(offset+anchors)
        offset += h*w
    if offset != len(V):
        raise ValueError('Native page grids do not cover the source visual streams')
    results = [torch.cat(x) for x in streams]
    return torch.cat(keeps).long(), results[0], results[1:]


def packet_from_inputs(engine, inputs, V, DS, keep=None, selected_streams=None):
    ids = inputs['input_ids']
    image_id = engine.model.config.image_token_id
    visual = ids.eq(image_id)
    source_count = int(visual.sum())
    if ids.shape[0] != 1 or source_count != len(V) or len(DS) != 3:
        raise ValueError('Single document with aligned V and three DeepStack streams required')
    if any(d.shape != V.shape for d in DS):
        raise ValueError('Native visual streams disagree')
    source_positions = visual[0].nonzero(as_tuple=True)[0]
    # All images precede every current query. Prefix ends at last image token,
    # so no query token or answer can enter a reusable bank.
    original_boundary = int(source_positions[-1]) + 1
    vision_end_id = getattr(engine.model.config, 'vision_end_token_id', None)
    if vision_end_id is not None:
        if int(ids[0, original_boundary]) != vision_end_id:
            raise ValueError('Expected final native vision_end immediately after image tokens')
        original_boundary += 1
    pos = engine.inner.get_rope_index(ids, inputs['image_grid_thw'], None,
                                      attention_mask=torch.ones_like(ids))[0]
    identity_keep = keep is None
    if identity_keep:
        keep = torch.arange(source_count, device=ids.device)
    keep = keep.to(ids.device).long()
    if not len(keep) or not bool((keep[1:] > keep[:-1]).all()) or int(keep[0]) < 0 or int(keep[-1]) >= source_count:
        raise ValueError('Sorted unique in-range visual representative indices required')
    retain = ~visual[0]
    retain[source_positions[keep]] = True
    seq = retain.nonzero(as_tuple=True)[0]
    boundary = int((seq < original_boundary).sum())
    # Production runner supplies a frozen PDF/page hash identity. A tiny CPU
    # fixture may fall back to exact features, never to shape alone.
    identity = inputs.get('_source_identity')
    if identity is None:
        identity = hashlib.sha256(V.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
    if selected_streams is not None:
        chosen_v, chosen_ds = selected_streams
        if len(chosen_v) != len(keep) or len(chosen_ds) != 3 or any(x.shape != chosen_v.shape for x in chosen_ds):
            raise ValueError('Selected feature streams disagree with source representatives')
    elif identity_keep:
        chosen_v, chosen_ds = V, DS
    else:
        chosen_v, chosen_ds = V[keep], [d[keep] for d in DS]
    return Packet(ids[:, seq], pos[:, :, seq], visual[:, seq], chosen_v,
                  chosen_ds, boundary, source_count, keep, identity)


def _embed(engine, packet, lo, hi):
    embeddings = engine.inner.get_input_embeddings()(packet.ids[:, lo:hi]).clone()
    mask = packet.visual_mask[:, lo:hi]
    if bool(mask.any()):
        # Prefix/fresh calls contain all retained visual slots; suffix none.
        if int(mask.sum()) != len(packet.V):
            raise ValueError('Do not split or independently concatenate page KV banks')
        embeddings[mask] = packet.V.to(embeddings.dtype)
    return embeddings, mask


@torch.inference_mode()
def forward_span(engine, packet, lo=0, hi=None, cache=None):
    hi = packet.ids.shape[1] if hi is None else hi
    cache = make_cache(engine.text.config) if cache is None else cache
    emb, mask = _embed(engine, packet, lo, hi)
    result = engine.text(inputs_embeds=emb, position_ids=packet.positions[:, :, lo:hi],
                        attention_mask=torch.ones(1, hi, dtype=torch.long, device=emb.device),
                        cache_position=torch.arange(lo, hi, device=emb.device),
                        past_key_values=cache, use_cache=True,
                        visual_pos_masks=mask,
                        deepstack_visual_embeds=packet.DS if bool(mask.any()) else None,
                        return_dict=True)
    logits = engine.model.lm_head(result.last_hidden_state[:, -1:])
    return result.past_key_values, logits


@dataclass
class PrefixBank:
    cache: object
    signature: str
    boundary: int


def branch_cache(cache):
    """Branch native append-by-reassignment caches without copying read-only KV.

    Only installed stock DynamicLayer and QuantizedLayer are accepted. Their
    update allocates cat/quantized tensors and reassigns each branch's fields;
    no backing KV is edited. This also avoids unsupported deepcopy of Quanto
    wrapper tensors. All arms receive this same sharing opportunity.
    """
    if any(not isinstance(layer, (DynamicLayer, QuantizedLayer)) for layer in cache.layers):
        raise TypeError('Only audited stock append-by-reassignment caches can branch')
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


@torch.inference_mode()
def quantized_backend_tensor_gate(config, device):
    """Real device pack, dequant, append and repack; no language-model QA."""
    generator = torch.Generator(device=device).manual_seed(58411)
    source = torch.randn(1, 8, 64, 128, generator=generator, device=device, dtype=torch.bfloat16)
    cache = make_cache(config, quantized=True)
    cache.update(source, source, 0)
    layer = cache.layers[0]
    layer.residual_length = 4
    before_key = layer._quantized_keys._data._data.clone()
    before_value = layer._quantized_values._data._data.clone()
    branch = branch_cache(cache)
    branch.update(source[:, :, :5], source[:, :, :5], 0)
    keys, values = branch.update(source[:, :, :1], source[:, :, :1], 0)
    packed_bytes = tensor_bytes(cache)
    passed = (cache.get_seq_length() == 64 and branch.get_seq_length() == 70 and
              torch.equal(before_key, layer._quantized_keys._data._data) and
              torch.equal(before_value, layer._quantized_values._data._data) and
              bool(torch.isfinite(keys).all()) and bool(torch.isfinite(values).all()) and
              branch.layers[0].keys.numel() == 0 and
              sum(packed_bytes.values()) < source.numel()*source.element_size()*2)
    if not passed:
        raise AssertionError('Real quantized backend tensor gate failed')
    return dict(pass_gate=True, device=str(device), nbits=4, q_group_size=64,
                pack_dequant_append_repack=True, original_bank_unchanged=True,
                bank_bytes=packed_bytes, fused_low_bit_attention=False,
                packed_bytes_less_than_full_BF16=True)


@torch.inference_mode()
def build_prefix(engine, packet, quantized=False, q_group_size=64):
    cache = make_cache(engine.text.config, quantized, q_group_size)
    cache, _ = forward_span(engine, packet, hi=packet.boundary, cache=cache)
    if cache.get_seq_length() != packet.boundary:
        raise AssertionError('Prefix contains an unexpected number of tokens')
    return PrefixBank(cache, packet.signature(), packet.boundary)


@torch.inference_mode()
def query_prefill(engine, packet, bank=None, validated_signature=None):
    if bank is None:
        return forward_span(engine, packet), dict(branch_copy_ms=0., query_prefill_ms=None)
    signature = packet.signature() if validated_signature is None else validated_signature
    if signature != bank.signature or bank.boundary != packet.boundary:
        raise ValueError('Prefix IDs / mRoPE / shape changed; refuse stale bank reuse')
    device = packet.ids.device
    sync(device)
    start = time.perf_counter()
    cache = branch_cache(bank.cache)
    sync(device)
    copied = time.perf_counter()
    result = forward_span(engine, packet, lo=bank.boundary, cache=cache)
    sync(device)
    end = time.perf_counter()
    if bank.cache.get_seq_length() != bank.boundary:
        raise AssertionError('Branch mutated persistent prefix')
    return result, dict(branch_copy_ms=(copied-start)*1000,
                        query_prefill_ms=(end-copied)*1000)


@torch.inference_mode()
def decode(engine, packet, cache, logits, cap=128, fixed=False, deadline=None, trace=None):
    ids = []
    if trace is not None:
        trace.update(stopped_on_eos=False, eos_token_id=None, cap_reached=False)
    origin = int(packet.positions.max()) + 1
    for step in range(cap):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError('Post-load GPU wall budget exceeded')
        token = int(logits.argmax(-1).item())
        if not fixed and token in engine.eos_ids:
            if trace is not None:
                trace.update(stopped_on_eos=True, eos_token_id=token)
            break
        ids.append(token)
        if step + 1 == cap:
            break
        cp = cache.get_seq_length()
        result = engine.text(input_ids=torch.tensor([[token]], device=packet.ids.device),
            position_ids=torch.full((3, 1, 1), origin+step, dtype=torch.long, device=packet.ids.device),
            attention_mask=torch.ones(1, cp+1, dtype=torch.long, device=packet.ids.device),
            past_key_values=cache, cache_position=torch.tensor([cp], device=packet.ids.device),
            use_cache=True, return_dict=True)
        logits = engine.model.lm_head(result.last_hidden_state[:, -1:])
    if trace is not None:
        trace['cap_reached'] = len(ids) == cap
    return ids
