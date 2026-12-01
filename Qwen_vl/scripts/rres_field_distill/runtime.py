"""Native Qwen2.5-VL views, answer logits, and projection-only training."""

from contextlib import contextmanager, nullcontext
import hashlib
import math
from pathlib import Path

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, UPSTREAM


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(tensor, torch):
    return digest(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())


def stock_geometry(smart_resize, width, height):
    high_height, high_width = smart_resize(
        height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    high_tokens = high_height * high_width // 28**2
    low_pixels = max(1, math.ceil(.2 * high_tokens)) * 28**2
    low_height, low_width = smart_resize(
        height, width, factor=28, min_pixels=low_pixels, max_pixels=low_pixels,
    )
    return {
        'low_pixels': low_pixels, 'low_size': (low_width, low_height),
        'up_size': (high_width, high_height),
    }


def capture_rgb(native_process, batch, view, geometry, bicubic):
    """Use the stock low-resolution entry for both views before any enlargement."""
    if view == 'up':
        message, = batch[0]
        image, question = message['content']
        pixels = geometry['low_pixels']
        image = image | {'min_pixels': pixels, 'max_pixels': pixels}
        batch = [[message | {'content': [image, question]}]]
    images, videos = native_process(batch)
    if images is None or len(images) != 1 or videos:
        raise ValueError('Expected exactly one native image and no video')
    low = images[0]
    if low.mode != 'RGB' or (geometry is not None and low.size != geometry['low_size']):
        raise ValueError('Stock low RGB did not match the native geometry')
    delivered = low.resize(geometry['up_size'], resample=bicubic) if view == 'up' else low
    return ([delivered], videos), {'low': low, 'delivered': delivered}


def view_audit(pixels, view):
    low, delivered = pixels['low'], pixels['delivered']
    return {
        'view': view, 'low_size': list(low.size), 'delivered_size': list(delivered.size),
        'low_rgb_sha256': digest(low.tobytes()), 'delivered_rgb_sha256': digest(delivered.tobytes()),
        'pixel_ancestry': 'stock_rres20_rgb_bicubic' if view == 'up' else 'stock_rres20_rgb',
    }


class Runtime:
    """Keep the teacher frozen and deploy a standard BF16 PatchMerger."""

    def __init__(self, engine=None):
        if engine is None:
            from scripts.hawk_full.engine import Engine

            engine = Engine(MODEL, upstream_path=UPSTREAM)
        self.base = engine
        self.model = self.base.model
        self.processor = self.base.processor
        self.torch = self.base.torch
        self.projection = self.model.model.visual.merger
        self._projection_training = False
        self._base_projection = self.projection_state()
        self._projection_ids = {id(weight) for weight in self.projection.parameters()}
        self._frozen_versions = {
            name: weight._version for name, weight in self.model.named_parameters()
            if id(weight) not in self._projection_ids
        }
        self.projection_metadata = {
            'module': 'model.visual.merger', 'class': type(self.projection).__name__,
            'parameters': sum(weight.numel() for weight in self.projection.parameters()),
            'tensors': [f'model.visual.merger.{name}' for name, _ in self.projection.named_parameters()],
            'train_dtype': 'float32', 'train_autocast': 'bfloat16', 'deployment_dtype': 'bfloat16',
        }
        if not self._projection_ids or any(
            weight.dtype != self.torch.bfloat16 for weight in self.projection.parameters()
        ):
            raise ValueError('Expected an existing nonempty BF16 native projection module')

    def _geometry(self, path):
        with self.base.Image.open(path) as source:
            return stock_geometry(self.base.smart_resize, *source.size)

    def prepare(self, item, *, view='native', answer=None):
        """Assemble the original prompt; append explicit offline answer IDs when given."""
        if view not in ('native', 'up'):
            raise ValueError(f'Unknown view: {view}')
        path = Path(item['image_path']).resolve()
        geometry = self._geometry(path)
        min_pixels, max_pixels = (geometry['low_pixels'],) * 2 if view == 'native' else (MIN_PIXELS, MAX_PIXELS)
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': 'file://' + str(path),
             'min_pixels': min_pixels, 'max_pixels': max_pixels},
            {'type': 'text', 'text': item['prompt']},
        ]}]
        rendered = self.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        (images, videos), captured = capture_rgb(
            self.base.process_vision_info, [messages], view, geometry, self.base.Image.Resampling.BICUBIC,
        )
        inputs = self.processor(text=rendered, images=images, videos=videos, padding=True, return_tensors='pt')
        prompt_length = int(inputs.input_ids.shape[1])
        width, height = captured['delivered'].size
        grid = [[1, height // 14, width // 14]]
        if inputs.image_grid_thw.tolist() != grid or inputs.pixel_values.shape[0] != grid[0][1] * grid[0][2]:
            raise ValueError(f'Processor changed image geometry: {item.get("id")}/{view}')
        audit = view_audit(captured, view) | {
            'grid': grid, 'input_ids_sha256': tensor_digest(inputs.input_ids, self.torch),
        }
        targets = None
        if answer is not None:
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('Offline training needs a nonempty original answer')
            answer_ids = self.processor.tokenizer(answer, add_special_tokens=False).input_ids
            if not answer_ids or len(answer_ids) > 128:
                raise ValueError('Training answer length outside pilot contract')
            eos = self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
            targets = self.torch.tensor([answer_ids + [eos]], dtype=self.torch.long)
            inputs['input_ids'] = self.torch.cat([inputs.input_ids, targets], dim=1)
            inputs['attention_mask'] = self.torch.ones_like(inputs.input_ids)
            targets = targets.to(self.base.device)
        return {'inputs': inputs.to(self.base.device), 'targets': targets,
                'prompt_length': prompt_length, 'audit': audit}

    def reset_hawk(self):
        self.base.configure_model(self.model, self.base.HawkConfig(keep_ratio=1.0, enabled=False))
        self.model.model.rope_deltas = None

    def answer_logits(self, prepared):
        """Native next-token logits for precisely the explicit answer positions."""
        targets = prepared['targets']
        if targets is None:
            raise ValueError('Offline answer logits require explicit target IDs')
        if self._projection_training and prepared['audit']['view'] != 'native':
            raise ValueError('The training model must encode only the native small image')
        device_type = self.torch.device(self.base.device).type
        autocast = self.torch.autocast(device_type, dtype=self.torch.bfloat16) if self._projection_training else nullcontext()
        self.reset_hawk()
        with autocast:
            outputs = self.model.model(**prepared['inputs'], use_cache=False, return_dict=True)
            start = prepared['prompt_length'] - 1
            hidden = outputs.last_hidden_state[:, start:start + targets.shape[1]]
            return self.model.lm_head(hidden)[0].float()

    def loss(self, prepared):
        return self.torch.nn.functional.cross_entropy(self.answer_logits(prepared), prepared['targets'][0])

    @contextmanager
    def _capture_answer(self, view, geometry):
        native_process = self.base.process_vision_info
        captures = {}
        encode_count = 0

        def prepare(batch):
            packet, pixels = capture_rgb(
                native_process, batch, view, geometry, self.base.Image.Resampling.BICUBIC,
            )
            captures.update(pixels)
            return packet

        def observe(_module, _args):
            nonlocal encode_count
            encode_count += 1

        hook = self.model.model.visual.register_forward_pre_hook(observe)
        self.base.process_vision_info = prepare
        try:
            yield captures
        finally:
            self.base.process_vision_info = native_process
            hook.remove()
            captures['encode_count'] = encode_count

    def answer(self, item, *, view='native', cap=32, forced=False, gate=False, first=False, deadline=None):
        """Time original stock generation, without including audit hashing."""
        if view not in ('native', 'up'):
            raise ValueError(f'Unknown view: {view}')
        if self._projection_training or self.model.training:
            raise RuntimeError('Generation requires deployed BF16 eval weights')
        # Ordinary deployment computes the geometry only inside Engine's request clock.
        geometry = self._geometry(item['image_path']) if view == 'up' else None
        with self._capture_answer(view, geometry) as captures:
            result = self.base.answer(
                item['image_path'], item['prompt'], variant='rres20' if view == 'native' else 'full',
                max_new_tokens=cap, force_length=forced, gate_mode=gate,
                return_first_logits=first, deadline=deadline,
            )
        result['vision_encode_count'] = captures['encode_count']
        result['view_audit'] = view_audit(captures, view) if 'low' in captures else None
        if result['status'] == 'complete':
            audit = result['view_audit']
            width, height = audit['delivered_size']
            geometry_ok = result['image_grid_thw'] == [[1, height // 14, width // 14]]
            result['runtime_integrity'].update({
                'exactly_one_vision_encoder_call': result['vision_encode_count'] == 1,
                'rgb_grid_matches_processor': geometry_ok,
            })
        return result

    def audit_gate(self, item, answer, *, deadline=None):
        """Verify stock generation, same-input enlargement, and offline-label alignment."""
        torch = self.torch
        self.restore_projection()
        native = self.answer(item, cap=16, forced=True, gate=True, first=True, deadline=deadline)
        reference = self.base.answer(item['image_path'], item['prompt'], variant='rres20', max_new_tokens=16,
                                     force_length=True, gate_mode=True, return_first_logits=True, deadline=deadline)
        up = self.answer(item, view='up', cap=16, forced=True, gate=True, first=True, deadline=deadline)
        prepared = self.prepare(item, view='native', answer=answer)
        enlarged = self.prepare(item, view='up', answer=answer)
        with torch.no_grad():
            selected_ce = self.loss(prepared)
            labels = torch.full_like(prepared['inputs'].input_ids, -100)
            labels[:, prepared['prompt_length']:] = prepared['targets']
            self.reset_hawk()
            stock_ce = self.model(**prepared['inputs'], labels=labels, use_cache=False).loss
        self.start_projection_training()
        try:
            self.assert_frozen()
        finally:
            self.end_projection_training()
        roundtrip = self.answer(item, cap=16, forced=True, gate=True, first=True, deadline=deadline)
        prediction_fields = ('output_token_ids', 'input_ids_sha256', 'image_grid_thw', 'runtime')
        checks = {
            'stock_prediction_identity': all(native[key] == reference[key] for key in prediction_fields),
            'stock_logits_identity': torch.equal(native['first_logits_cpu'], reference['first_logits_cpu']),
            'projection_roundtrip_identity': (
                all(native[key] == roundtrip[key] for key in prediction_fields)
                and torch.equal(native['first_logits_cpu'], roundtrip['first_logits_cpu'])
            ),
            'native_RGB_is_up_ancestor': native['view_audit']['delivered_rgb_sha256'] == up['view_audit']['low_rgb_sha256'],
            'native_input_matches_offline': native['input_ids_sha256'] == prepared['audit']['input_ids_sha256']
                and native['image_grid_thw'] == prepared['audit']['grid']
                and native['view_audit']['delivered_rgb_sha256'] == prepared['audit']['delivered_rgb_sha256'],
            'up_input_matches_offline': up['input_ids_sha256'] == enlarged['audit']['input_ids_sha256']
                and up['image_grid_thw'] == enlarged['audit']['grid']
                and up['view_audit']['delivered_rgb_sha256'] == enlarged['audit']['delivered_rgb_sha256'],
            'native_answer_ce_identity': bool(torch.allclose(selected_ce, stock_ce, rtol=1e-6, atol=1e-6)),
            'single_vision_encode_and_native_cache': all(all(r['runtime_integrity'].values()) for r in (native, up, roundtrip)),
        }
        return {
            'id': item['id'], 'checks': checks, 'passed': all(checks.values()),
            'native': native['view_audit'], 'up': up['view_audit'],
            'native_visual_tokens': native['initial_visual_tokens'], 'up_visual_tokens': up['initial_visual_tokens'],
            'native_first_logits_sha256': tensor_digest(native['first_logits_cpu'], torch),
            'selected_answer_ce': float(selected_ce), 'stock_answer_ce': float(stock_ce),
        }

    def projection_state(self):
        return {name: weight.detach().cpu().clone() for name, weight in self.projection.state_dict().items()}

    def load_projection(self, state):
        self.projection.load_state_dict(state, strict=True)

    def restore_projection(self):
        if self._projection_training:
            raise RuntimeError('Finish projection training before resetting weights')
        self.load_projection(self._base_projection)

    def start_projection_training(self):
        if self._projection_training:
            raise RuntimeError('Projection training is already active')
        self.projection.float().requires_grad_(True)
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.train()
        self.model.model.visual.eval()
        self._projection_training = True
        self.assert_frozen()
        return list(self.projection.parameters())

    def end_projection_training(self):
        if not self._projection_training:
            return
        self.projection.zero_grad(set_to_none=True)
        self.projection.to(dtype=self.torch.bfloat16).requires_grad_(False)
        self.model.gradient_checkpointing_disable()
        self.model.eval()
        self._projection_training = False
        self.assert_frozen()

    def assert_frozen(self):
        for name, weight in self.model.named_parameters():
            if name in self._frozen_versions:
                if weight.requires_grad or weight.grad is not None or weight._version != self._frozen_versions[name]:
                    raise AssertionError(f'Frozen parameter changed or received gradient: {name}')
            elif id(weight) not in self._projection_ids or weight.requires_grad != self._projection_training:
                raise AssertionError(f'Unexpected trainable parameter: {name}')

