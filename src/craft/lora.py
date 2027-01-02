"""Minimal LoRA for the Qwen3-VL language model (no external dependency; vision tower and merger stay frozen).

Adapters on every q/k/v/o and gate/up/down projection of the 36 text decoder layers. Parameters are kept in fp32 and
cast to the activation dtype (bf16) in the forward pass; inference uses the same unmerged modules in eval mode
(dropout off), so training and inference compute the same function.
"""
import contextlib
import math
import re

import torch
import torch.nn as nn

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
PATTERN = re.compile(r'^model\.(?:language_model\.)?layers\.\d+\.(self_attn|mlp)\.(%s)$' % '|'.join(TARGETS))


class LoRALinear(nn.Module):
    enabled = True  # class-wide switch: False computes the frozen base model (used for the base type probe)

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base; self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        y = self.base(x)
        if not LoRALinear.enabled:
            return y
        return y + (self.drop(x) @ self.lora_A.to(x.dtype).t() @ self.lora_B.to(x.dtype).t()) * self.scale


def inject(model, r=16, alpha=32, dropout=0.05):
    """Freeze every base parameter and wrap the target projections; returns the wrapped module names."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and PATTERN.match(n)]
    for n in names:
        parent, attr = n.rsplit('.', 1); par = model.get_submodule(parent)
        setattr(par, attr, LoRALinear(getattr(par, attr), r, alpha, dropout))
    return names


def trainable(model):
    return [p for n, p in model.named_parameters() if 'lora_' in n]


def save(model, path, config):
    state = {n: p.detach().float().cpu() for n, p in model.named_parameters() if 'lora_' in n}
    torch.save({'config': config, 'state': state}, path)


def load(model, path, merge=None):
    """Load saved LoRA weights; merges into base Linear weights by default for zero-overhead inference."""
    import os
    if merge is None:
        merge = (os.environ.get('CRAFT_LORA_UNMERGED', os.environ.get('HX_LORA_UNMERGED', '0')) != '1')
    ck = torch.load(path, map_location='cpu', weights_only=True); cfg = ck['config']
    if not merge:
        names = inject(model, cfg['r'], cfg['alpha'], 0.0)
        missing = [n for n in names if n + '.lora_A' not in ck['state']]
        if missing or len(ck['state']) != 2 * len(names):
            raise ValueError(f'adapter mismatch: {len(missing)} missing, {len(ck["state"])} tensors for {len(names)} modules')
        with torch.no_grad():
            for n, p in model.named_parameters():
                if 'lora_' in n:
                    p.copy_(ck['state'][n].to(p.device))
        return cfg
    scale = float(cfg['alpha']) / float(cfg['r'])
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and PATTERN.match(n)]
    missing = [n for n in names if n + '.lora_A' not in ck['state']]
    if missing or len(ck['state']) != 2 * len(names):
        raise ValueError(f'adapter mismatch: {len(missing)} missing, {len(ck["state"])} tensors for {len(names)} modules')
    with torch.no_grad():
        for n in names:
            lin = model.get_submodule(n)
            dev, dt = lin.weight.device, lin.weight.dtype
            A = ck['state'][n + '.lora_A'].to(device=dev, dtype=torch.float32)
            B = ck['state'][n + '.lora_B'].to(device=dev, dtype=torch.float32)
            lin.weight.copy_((lin.weight.float() + (B @ A) * scale).to(dt))
    return cfg


def _clone_nested(x, detach=False):
    if torch.is_tensor(x):
        return x.detach().clone() if detach else x.clone()
    if isinstance(x, tuple):
        return tuple(_clone_nested(v, detach=detach) for v in x)
    if isinstance(x, list):
        return [_clone_nested(v, detach=detach) for v in x]
    return x


def freeze_vision_eval(model):
    """Keep frozen vision tower in eval() mode and wrap get_image_features/get_video_features in torch.no_grad()."""
    inner = getattr(model, 'model', model)
    if hasattr(inner, 'visual'):
        inner.visual.eval()
    for fn_name in ('get_image_features', 'get_video_features'):
        if hasattr(inner, fn_name) and not getattr(getattr(inner, fn_name), '_no_grad_wrapped', False):
            orig = getattr(inner, fn_name)

            def _wrap(*args, _orig=orig, **kwargs):
                if hasattr(inner, 'visual') and inner.visual.training:
                    inner.visual.eval()
                with torch.no_grad():
                    return _orig(*args, **kwargs)

            _wrap._no_grad_wrapped = True
            setattr(inner, fn_name, _wrap)


@contextlib.contextmanager
def reuse_video_features(model):
    """Cache frozen get_video_features within one clip (supports both sequential B=1 and identical-video B>1 batches)."""
    inner = getattr(model, 'model', model)
    if not hasattr(inner, 'get_video_features'):
        yield
        return
    orig = inner.get_video_features
    cache = {}

    def _expand_batch(res0, b: int):
        if b == 1:
            return _clone_nested(res0, detach=False)
        if isinstance(res0, tuple) and len(res0) == 2 and isinstance(res0[0], (tuple, list)) and isinstance(res0[1], list):
            ve_b = tuple(t.clone() for _ in range(b) for t in res0[0])
            ds_b = [d.repeat(b, *([1] * (d.ndim - 1))) for d in res0[1]]
            return ve_b, ds_b
        if isinstance(res0, tuple):
            return tuple(t.clone() for _ in range(b) for t in res0)
        return _clone_nested(res0, detach=False)

    def _cached(pixel_values_videos, video_grid_thw=None, *args, **kwargs):
        b_rep = 1
        pv_one = pixel_values_videos
        thw_one = video_grid_thw
        if (torch.is_tensor(video_grid_thw) and video_grid_thw.ndim == 2 and video_grid_thw.shape[0] > 1
                and pixel_values_videos.shape[0] % int(video_grid_thw.shape[0]) == 0
                and bool((video_grid_thw == video_grid_thw[0:1]).all().item())):
            b_cand = int(video_grid_thw.shape[0])
            p1 = pixel_values_videos.shape[0] // b_cand
            c0 = pixel_values_videos[:p1]
            c_last = pixel_values_videos[p1 * (b_cand - 1):]
            if c0.numel() and bool(torch.equal(c0[0], c_last[0]) and torch.equal(c0[-1], c_last[-1])):
                b_rep = b_cand
                pv_one = c0
                thw_one = video_grid_thw[0:1]

        thw_k = tuple(thw_one.detach().cpu().reshape(-1).tolist()) if torch.is_tensor(thw_one) else str(thw_one)
        flat = pv_one.reshape(-1)
        sig = (
            tuple(pv_one.shape),
            thw_k,
            round(float(flat[0].item()), 5) if flat.numel() else 0.0,
            round(float(flat[-1].item()), 5) if flat.numel() else 0.0,
        )
        if sig not in cache:
            if hasattr(inner, 'visual') and inner.visual.training:
                inner.visual.eval()
            with torch.no_grad():
                cache[sig] = _clone_nested(orig(pv_one, thw_one, *args, **kwargs), detach=True)
        return _expand_batch(cache[sig], b_rep)

    inner.get_video_features = _cached
    try:
        yield
    finally:
        inner.get_video_features = orig
        cache.clear()
