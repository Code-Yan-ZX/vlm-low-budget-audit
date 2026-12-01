"""One native Qwen2.5 model; forward-only deployment, separate offline training."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
from pathlib import Path
import random

from .common import MODEL, UPSTREAM, MIN_PIXELS, MAX_PIXELS, SEED


class Runtime:
    def __init__(self):
        # The frozen official engine establishes its local Transformers runtime.
        from scripts.hawk_full.engine import Engine
        self.base = Engine(MODEL, upstream_path=UPSTREAM)
        self.model, self.processor = self.base.model, self.base.processor
        self.torch = self.base.torch
        from .frequency_adapter import ProcessorConfig
        self.frequency_config = ProcessorConfig.from_processor(self.processor.image_processor)
        self.bank = self.frequency = self.frequency_hook = None
        self._training_controls = False
        self.active_arm = 'rres20'
        self.model.eval().requires_grad_(False)

    def reset_hawk(self):
        self.base.configure_model(self.model, self.base.HawkConfig(keep_ratio=1.0, enabled=False))
        self.model.model.rope_deltas = None

    def prepare(self, item, answer=None, *, high=False):
        """Gold is an explicit offline-only argument; evaluation calls answer()."""
        torch = self.torch
        path = Path(item['image_path']).resolve()
        with self.base.Image.open(path) as image:
            width, height = image.size
        h, w = self.base.smart_resize(height, width, factor=28,
                    min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        native_n = h * w // 784
        min_pixels, max_pixels = MIN_PIXELS, MAX_PIXELS
        if not high:
            min_pixels = max_pixels = max(1, math.ceil(.2 * native_n)) * 784
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': 'file://' + str(path),
             'min_pixels': min_pixels, 'max_pixels': max_pixels},
            {'type': 'text', 'text': item['prompt']},
        ]}]
        rendered = self.processor.apply_chat_template([messages], tokenize=False,
                                                       add_generation_prompt=True)
        images, videos = self.base.process_vision_info([messages])
        inputs = self.processor(text=rendered, images=images, videos=videos,
                                padding=True, return_tensors='pt').to(self.base.device)
        prompt_length = int(inputs.input_ids.shape[1])
        targets = None
        if answer is not None:
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('Offline training needs a nonempty original answer')
            ids = self.processor.tokenizer(answer, add_special_tokens=False).input_ids
            if not ids or len(ids) > 128:
                raise ValueError('Training answer length outside frozen contract')
            eos = self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
            targets = torch.tensor([ids + [eos]], device=self.base.device)
            inputs['input_ids'] = torch.cat([inputs.input_ids, targets], dim=1)
            inputs['attention_mask'] = torch.ones_like(inputs.input_ids)
        return {'inputs': inputs, 'prompt_length': prompt_length, 'targets': targets,
                'native_visual_tokens': native_n, 'item': item}

    def loss(self, prepared):
        """Exact answer-token CE, projecting only answer prediction positions."""
        torch = self.torch
        self.reset_hawk()
        inputs = prepared['inputs']
        targets = prepared['targets']
        if targets is None:
            raise ValueError('loss is restricted to explicit offline answer prefixes')
        outputs = self.model.model(**inputs, use_cache=False, return_dict=True)
        start = prepared['prompt_length'] - 1
        hidden = outputs.last_hidden_state[:, start:start + targets.shape[1]]
        logits = self.model.lm_head(hidden)
        return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                  targets.reshape(-1))

    def clear_adapter(self):
        if self.bank is not None:
            if self.bank.merged:
                self.bank.unmerge()
            self.bank.close()
            self.bank = None
        if self.frequency_hook is not None:
            self.frequency_hook.remove()
            self.frequency_hook = self.frequency = None
        self.model.eval().requires_grad_(False)
        self.active_arm = 'rres20'

    def install_arm(self, arm, checkpoint=None, units=None):
        self.clear_adapter()
        self.active_arm = arm
        if arm.startswith('qk_'):
            from .qk_adapter import install
            self.bank = install(self.model, units, rank=8)
            if checkpoint is not None:
                self.bank.load_adapter_state_dict(checkpoint['adapter'])
            return list(self.bank.parameters())
        if arm.startswith('frequency_'):
            from .frequency_adapter import FrequencyAdapter, attach_frequency_adapter
            visual = self.model.model.visual
            dim = int(visual.patch_embed.embed_dim)
            patch_width = int(visual.patch_embed.proj.weight[0].numel())
            self.frequency = FrequencyAdapter(input_dim=3 * patch_width,
                                              hidden_dim=dim, rank=16).to(self.base.device)
            if checkpoint is not None:
                self.frequency.load_state_dict(checkpoint['adapter'], strict=True)
            self.frequency_hook = attach_frequency_adapter(visual, self.frequency)
            return list(self.frequency.parameters())
        if arm != 'rres20':
            raise ValueError('Unregistered arm: ' + arm)
        return []

    def adapter_state(self):
        if self.bank is not None:
            return self.bank.adapter_state_dict()
        if self.frequency is not None:
            return {k: v.detach().cpu() for k, v in self.frequency.state_dict().items()}
        return {}

    @contextmanager
    def context(self, item, prepared=None):
        if self.frequency_hook is None:
            yield None
            return
        mode = 'haar' if self.active_arm == 'frequency_hf' else 'lowpass'
        if prepared is None:
            grid = None  # Captured from the native visual forward, inside its clock.
        else:
            grid = prepared['inputs'].image_grid_thw.detach().cpu().tolist()[0]
        with self.frequency_hook.activate(item['image_path'], grid, self.frequency_config, mode=mode) as diagnostics:
            yield diagnostics

    def low_grid(self, item):
        with self.base.Image.open(item['image_path']) as image:
            width, height = image.size
        h, w = self.base.smart_resize(height, width, factor=28,
                    min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        k = max(1, math.ceil(.2 * (h * w // 784)))
        return self.base.smart_resize(height, width, factor=28, min_pixels=k * 784, max_pixels=k * 784)

    def answer(self, item, cap=2048, forced=False, *, gate=False, first=False, deadline=None):
        # Geometry bookkeeping is repeated inside the measured original engine.
        # Frequency preprocessing itself runs from patch_embed's measured hook.
        with self.context(item) as diagnostics:
            result = self.base.answer(item['image_path'], item['prompt'], variant='rres20',
                       max_new_tokens=cap, force_length=forced, seed=20261118,
                       gate_mode=gate, return_first_logits=first, deadline=deadline)
        result['repair_arm'] = self.active_arm
        if diagnostics is not None:
            result['frequency_input'] = diagnostics
        return result

    def training_mode(self, enabled=True):
        if enabled:
            if not self._training_controls:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                self.model.enable_input_require_grads()
                self._training_controls = True
            self.model.train()
        else:
            self.model.eval()
            if self._training_controls:
                self.model.gradient_checkpointing_disable()
                self.model.disable_input_require_grads()
                self._training_controls = False


def seed_everything(torch, seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
