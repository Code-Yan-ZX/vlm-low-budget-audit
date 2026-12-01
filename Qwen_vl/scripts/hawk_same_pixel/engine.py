"""Matched raster and prefill controls over the frozen HAWK runtime."""

from contextlib import contextmanager
import hashlib
import math

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.variants import ACTIVE
from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, UPSTREAM


PRUNED_ARMS = ('hawk_hd', 'hawk_up', 'uniform_hd', 'uniform_up')
UP_ARMS = ('hawk_up', 'uniform_up', 'dense_up')
UNIFORM_ARMS = ('uniform_hd', 'uniform_up')
ARMS = (*PRUNED_ARMS, 'dense_hd', 'dense_up', 'rres106', 'scaled')
PATCH = 14
MERGED_PATCH = 28
TOKEN_PIXELS = MERGED_PATCH**2
KEEP_RATIO = 0.2


def grid_wh(grid):
    return grid[2] * PATCH, grid[1] * PATCH


def grid_tokens(grid):
    return grid[0] * grid[1] * grid[2] // 4


def input_grid(smart_resize, source_wh, min_pixels, max_pixels):
    width, height = source_wh
    height, width = smart_resize(height, width, factor=MERGED_PATCH,
                                  min_pixels=min_pixels, max_pixels=max_pixels)
    return [1, height // PATCH, width // PATCH]


def image_geometry(smart_resize, item, *, requested_tokens=None):
    source_wh = item['source_wh']
    high = input_grid(smart_resize, source_wh, MIN_PIXELS, MAX_PIXELS)
    keep = math.ceil(KEEP_RATIO * grid_tokens(high))
    low_pixels = math.ceil(1.06 * keep) * TOKEN_PIXELS
    low = input_grid(smart_resize, source_wh, low_pixels, low_pixels)
    geometry = {'A_grid': low, 'C_grid': high, 'A_pixels': low_pixels, 'keep': keep}
    for field in ('A_grid', 'C_grid', 'A_pixels'):
        if field in item and item[field] != geometry[field]:
            raise ValueError(f"Frozen {field} differs from native resize: {item['id']}")
    if requested_tokens is not None:
        if type(requested_tokens) is not int or requested_tokens < 1:
            raise ValueError('Expected a positive integer requested_tokens')
        pixels = requested_tokens * TOKEN_PIXELS
        geometry['scaled_pixels'] = pixels
        geometry['scaled_grid'] = input_grid(smart_resize, source_wh, pixels, pixels)
    return geometry


def prepare_view(native_process, batch, arm, geometry, bicubic):
    """Use the exact historical fixed +6% RGB as the source of enlarged views."""
    if arm in UP_ARMS:
        message, = batch[0]
        image, question = message['content']
        low_budget = {'min_pixels': geometry['A_pixels'], 'max_pixels': geometry['A_pixels']}
        batch = [[message | {'content': [image | low_budget, question]}]]
    images, videos = native_process(batch)
    if images is None or len(images) != 1 or videos:
        raise ValueError('Expected one image and no videos')
    source = images[0]
    source_key = {'rres106': 'A_grid', 'scaled': 'scaled_grid'}.get(arm, 'C_grid')
    if arm in UP_ARMS:
        source_key = 'A_grid'
    if source.mode != 'RGB' or source.size != grid_wh(geometry[source_key]):
        raise ValueError(f'Unexpected {arm} raster {source.mode} {source.size}')
    delivered = source.resize(grid_wh(geometry['C_grid']), resample=bicubic) if arm in UP_ARMS else source
    low = source if arm in (*UP_ARMS, 'rres106') else None
    return ([delivered], videos), {'low': low, 'delivered': delivered}


def spatial_uniform_indices(rows, columns, keep):
    """Place exactly K tokens at the centers of nearly square spatial strata."""
    if min(rows, columns) < 1 or not 1 <= keep <= rows * columns:
        raise ValueError('Invalid spatial uniform dimensions or K')
    bands = min(rows, keep, max(1, math.isqrt(keep * rows // columns)))
    while (keep + bands - 1) // bands > columns:
        bands += 1
    indices = []
    for band in range(bands):
        count = (band + 1) * keep // bands - band * keep // bands
        row = (2 * band + 1) * rows // (2 * bands)
        for slot in range(count):
            column = (2 * slot + 1) * columns // (2 * count)
            indices.append(row * columns + column)
    return indices


def uniform_prefill(hawk, torch, grid, model, inputs_embeds, input_ids, attention_mask, position_ids,
                    cache_position, config):
    """Match the author compaction and bookkeeping with a geometry-only index set."""
    if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError('Uniform control expects one multimodal prefill sequence')
    if grid[0] != 1 or grid[1] % 2 or grid[2] % 2:
        raise ValueError('Uniform control expects one native image on an even patch grid')
    row = input_ids[0]
    visual_mask = row == model.config.image_token_id
    if attention_mask is not None:
        visual_mask &= attention_mask[0].bool()
    visual_indices = torch.where(visual_mask)[0].long()
    visual_count = visual_indices.numel()
    if visual_count != grid_tokens(grid):
        raise ValueError('Uniform visual placeholders do not match the image grid')
    keep_count = min(visual_count, max(config.min_visual_tokens, math.ceil(visual_count * config.keep_ratio)))
    relative = torch.tensor(spatial_uniform_indices(grid[1] // 2, grid[2] // 2, keep_count),
                            device=visual_indices.device, dtype=visual_indices.dtype)
    selected = visual_indices.index_select(0, relative)
    keep_mask = ~visual_mask
    keep_mask[selected] = True
    keep = torch.where(keep_mask)[0].long()
    stats = hawk.PruningStats(
        applied=keep_count < visual_count,
        original_total_tokens=row.numel(),
        kept_total_tokens=keep.numel(),
        original_visual_tokens=visual_count,
        kept_visual_tokens=keep_count,
        removed_visual_tokens=visual_count - keep_count,
        keep_ratio_requested=config.keep_ratio,
        keep_ratio_actual=keep_count / visual_count,
        query_tokens=0,
        score_normalization='spatial_uniform',
    )
    hawk._store_state(model, keep, stats)
    return hawk.PrunedPrefill(
        inputs_embeds.index_select(1, keep),
        attention_mask.index_select(1, keep) if attention_mask is not None else None,
        position_ids.index_select(2, keep) if position_ids is not None else None,
        cache_position[:keep.numel()] if cache_position is not None else None,
        keep,
        stats,
    )


class SamePixelEngine(Engine):
    def __init__(self, model_path=MODEL, upstream_path=UPSTREAM, device='cuda:0'):
        super().__init__(model_path, device=device, upstream_path=upstream_path)
        import hawk.pruning

        self.hawk_pruning = hawk.pruning
        self.metadata['same_pixel'] = {
            'low_reference': 'frozen native R-res +6% requested area; actual RGB and rounded grid audited',
            'high_raster': 'author native RGB at author Full grid',
            'up_raster': 'Pillow RGB bicubic of the actual +6% low raster to the Full grid',
            'uniform': 'fixed rectangular strata; native HAWK prefill compaction without Q/K scoring',
            'keep': 'ceil(0.2 * full_grid_visual_tokens)',
            'timing_scope': self.metadata['timing_scope'],
        }

    @contextmanager
    def observe(self, arm, geometry, *, gate):
        initial_process = self.process_vision_info
        original_prune = self.hawk_pruning.prune_qwen_prefill
        view = {'vision_calls': 0}

        def process(batch):
            packet, raster = prepare_view(initial_process, batch, arm, geometry, self.Image.Resampling.BICUBIC)
            view.update(raster)
            return packet

        def visual_hook(_module, args):
            view['vision_calls'] += 1
            if gate:
                view['visual_input'] = args[0].detach()

        def prune(**arguments):
            request = ACTIVE.get()
            if request is None:
                return original_prune(**arguments)
            with request.timer.stage('pruning_total'):
                result = uniform_prefill(self.hawk_pruning, self.torch, geometry['C_grid'], **arguments)
            request.check_deadline()
            return result

        hook = self.model.model.visual.register_forward_pre_hook(visual_hook)
        self.process_vision_info = process
        if arm in UNIFORM_ARMS:
            self.hawk_pruning.prune_qwen_prefill = prune
        try:
            yield view
        finally:
            self.process_vision_info = initial_process
            self.hawk_pruning.prune_qwen_prefill = original_prune
            hook.remove()

    def answer(self, item, arm, *, cap=2048, forced=False, gate=False, deadline=None, requested_tokens=None):
        if arm not in ARMS or (arm == 'scaled') != (requested_tokens is not None):
            raise ValueError(f'Invalid arm or scaled token request: {arm}, {requested_tokens}')
        if 'source_wh' not in item:
            with self.Image.open(item['image_path']) as image:
                item = item | {'source_wh': list(image.size)}
        geometry = image_geometry(self.smart_resize, item, requested_tokens=requested_tokens)
        if arm == 'rres106':
            min_pixels = max_pixels = geometry['A_pixels']
            expected_grid = geometry['A_grid']
        elif arm == 'scaled':
            min_pixels = max_pixels = geometry['scaled_pixels']
            expected_grid = geometry['scaled_grid']
        else:
            min_pixels, max_pixels = MIN_PIXELS, MAX_PIXELS
            expected_grid = geometry['C_grid']
        pruned = arm in PRUNED_ARMS
        with self.observe(arm, geometry, gate=gate) as observed:
            answer = super().answer(
                item['image_path'], item['prompt'], variant='hawk20' if pruned else 'full',
                keep_ratio=KEEP_RATIO if pruned else 1.0,
                min_pixels=min_pixels, max_pixels=max_pixels, max_new_tokens=cap,
                force_length=forced, gate_mode=gate, return_first_logits=gate, deadline=deadline,
            )

        expected_keep = geometry['keep'] if pruned else grid_tokens(expected_grid)
        visual_input = observed.get('visual_input')
        low, delivered = observed.get('low'), observed.get('delivered')
        view = {'vision_calls': observed['vision_calls'],
                'requested_pixels': min_pixels if min_pixels == max_pixels else None,
                'expected_grid': expected_grid, 'expected_keep_tokens': expected_keep}
        for name, image in (('low', low), ('delivered', delivered)):
            view[f'{name}_size'] = list(image.size) if image is not None else None
            view[f'{name}_rgb_sha256'] = hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None
        if gate:
            view['visual_input_sha256'] = (hashlib.sha256(visual_input.contiguous().view(self.torch.uint8).cpu()
                                                         .numpy().tobytes()).hexdigest()
                                           if visual_input is not None else None)
        answer['same_pixel_view'] = view
        answer['runtime_integrity'].update(
            expected_grid=answer['image_grid_thw'] == [expected_grid],
            expected_keep=answer['actual_keep_tokens'] == expected_keep,
            one_visual_encode=view['vision_calls'] == 1,
            source_size=answer['source_image_size'] == list(item['source_wh']),
            delivered_size=view['delivered_size'] == list(grid_wh(expected_grid)),
        )
        return answer
