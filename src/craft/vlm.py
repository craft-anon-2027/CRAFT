"""Qwen3-VL wrapper for CRAFT: native-time video prompts, greedy JSON answers, option probabilities.

Frames are pre-sampled from the clip at native indices; the processor gets the true fps and indices, so the
timestamp tokens it inserts ("<x.x seconds>", averaged over each temporal pair) are real clip seconds.
The per-video pixel cap is raised so every frame keeps the requested resolution (default cap would shrink
60 frames to ~150x90 px each).
"""
from __future__ import annotations

import json
import re

import numpy as np
import torch

LETTERS = 'ABCDEFGHIJKLMNOP'


def read_frames(path, indices, long_side=640):
    """Decode the clip sequentially and keep `indices` (sorted, unique); resize to long side, multiples of 32."""
    import cv2
    want = sorted(set(int(i) for i in indices if int(i) >= 0))
    if not want:
        return np.zeros((0, 224, 224, 3), np.uint8), [], (0, 0)
    cap = cv2.VideoCapture(str(path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if W <= 0 or H <= 0:
        cap.release()
        return np.zeros((0, 224, 224, 3), np.uint8), [], (0, 0)
    s = long_side / max(W, H)
    w = max(32, int(round(W * s / 32)) * 32); h = max(32, int(round(H * s / 32)) * 32)
    out, fi, k = {}, 0, 0
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[k]:
            out[fi] = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
            k += 1
        fi += 1
    cap.release()
    got = [i for i in want if i in out]
    return np.stack([out[i] for i in got]) if got else np.zeros((0, h, w, 3), np.uint8), got, (W, H)


class QwenVL:
    def __init__(self, path, device='cuda:0'):
        from transformers import AutoConfig, AutoProcessor
        import os
        self.proc = AutoProcessor.from_pretrained(path)
        cfg = AutoConfig.from_pretrained(path)
        self.model_type = getattr(cfg, 'model_type', 'qwen3_vl')
        if self.model_type == 'qwen2_5_vl':
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        else:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        if os.environ.get('HX_DEVICE_MAP') == 'auto':  # shard the model over all visible GPUs
            gibs = [x.strip() for x in os.environ.get('HX_MAX_GIB', '21').split(',') if x.strip()]
            mm = {i: f'{gibs[min(i, len(gibs) - 1)]}GiB' for i in range(torch.cuda.device_count())}
            kw = {}
            raw = cfg.quantization_config if isinstance(getattr(cfg, 'quantization_config', None), dict) else {}
            if raw.get('quant_method') == 'fp8' and raw.get('ignored_layers'):
                qc = dict(raw); qc['modules_to_not_convert'] = list(raw['ignored_layers']); cfg.quantization_config = qc
                kw['config'] = cfg
            self.model = ModelCls.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation='sdpa', device_map='auto', max_memory=mm, **kw).eval()
            device = 'cuda:0'
        else:
            self.model = ModelCls.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
        lora_path = os.environ.get('CRAFT_LORA') or os.environ.get('HX_LORA')
        if lora_path:
            try:
                from .lora import load as load_lora
            except ImportError:
                from lora import load as load_lora  # type: ignore[no-redef]
            self.lora_config = load_lora(self.model, lora_path); self.model.eval()
        self.device = device
        tok = self.proc.tokenizer
        self.letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
        self.yes_id = tok.encode('Yes', add_special_tokens=False)[0]
        self.no_id = tok.encode('No', add_special_tokens=False)[0]

    def _inputs(self, frames, indices, fps, prompt, total_frames):
        from transformers.video_utils import VideoMetadata
        frames = np.asarray(frames); indices = list(indices)
        if len(frames) % 2:  # temporal patch of 2
            frames = np.concatenate([frames, frames[-1:]]); indices = indices + [indices[-1]]
        T, H, W, _ = frames.shape
        msgs = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        md = VideoMetadata(total_num_frames=int(total_frames), fps=float(fps), frames_indices=indices)
        if self.model_type == 'qwen2_5_vl':
            eff_fps = float(len(indices) / max(0.1, (indices[-1] - indices[0] + 1) / max(fps, 1.0)))
            try:
                inp = self.proc(text=[text], videos=[frames], video_metadata=[md], do_sample_frames=False,
                                min_pixels=4096, max_pixels=H * W + 1024, return_tensors='pt')
            except TypeError:
                inp = self.proc(text=[text], videos=[frames], fps=eff_fps,
                                min_pixels=4096, max_pixels=H * W + 1024, return_tensors='pt')
        else:
            inp = self.proc(text=[text], videos=[frames], video_metadata=[md], do_sample_frames=False,
                            size={'shortest_edge': 4096, 'longest_edge': T * H * W + 1}, return_tensors='pt')
        return inp.to(self.device)

    @torch.inference_mode()
    def generate(self, frames, indices, fps, prompt, total_frames, max_new_tokens=160):
        inp = self._inputs(frames, indices, fps, prompt, total_frames)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, logits_to_keep=1)
        ans = self.proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        return ans, int(inp['input_ids'].shape[1])

    def _inputs_interleaved(self, parts):
        """parts: list of str or HxWx3 uint8 images, in order (each image is its own visual block)."""
        from PIL import Image
        content, imgs = [], []
        for p in parts:
            if isinstance(p, str):
                content.append({'type': 'text', 'text': p})
            else:
                content.append({'type': 'image'}); imgs.append(Image.fromarray(np.asarray(p)))
        msgs = [{'role': 'user', 'content': content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        H, W = np.asarray(imgs[0]).shape[:2] if imgs else (0, 0)
        if self.model_type == 'qwen2_5_vl':
            kw = {'min_pixels': 4096, 'max_pixels': H * W + 1024} if imgs else {}
        else:
            kw = {'size': {'shortest_edge': 4096, 'longest_edge': H * W + 1}} if imgs else {}
        return self.proc(text=[text], images=imgs or None, return_tensors='pt', **kw).to(self.device)

    @torch.inference_mode()
    def generate_interleaved(self, parts, max_new_tokens=160):
        inp = self._inputs_interleaved(parts)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, logits_to_keep=1)
        return self.proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0], int(inp['input_ids'].shape[1])

    @torch.inference_mode()
    def next_token_probs_interleaved(self, parts, token_ids):
        inp = self._inputs_interleaved(parts)
        logits = self.model(**inp, logits_to_keep=1).logits[0, -1].float()
        return torch.softmax(logits[token_ids], 0).cpu().numpy(), int(inp['input_ids'].shape[1])

    @torch.inference_mode()
    def next_token_probs(self, frames, indices, fps, prompt, total_frames, token_ids):
        inp = self._inputs(frames, indices, fps, prompt, total_frames)
        logits = self.model(**inp, logits_to_keep=1).logits[0, -1].float()
        p = torch.softmax(logits[token_ids], 0).cpu().numpy()
        return p, int(inp['input_ids'].shape[1])

    def _inputs_batch(self, items):
        """items: list of (frames, indices, fps, prompt, total_frames); one left-padded batch of video prompts."""
        from transformers.video_utils import VideoMetadata
        texts, vids, mds = [], [], []
        for frames, indices, fps, prompt, total in items:
            frames = np.asarray(frames); indices = list(indices)
            if len(frames) % 2:
                frames = np.concatenate([frames, frames[-1:]]); indices = indices + [indices[-1]]
            msgs = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': prompt}]}]
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            vids.append(frames); mds.append(VideoMetadata(total_num_frames=int(total), fps=float(fps), frames_indices=indices))
        tok = self.proc.tokenizer; side = tok.padding_side; tok.padding_side = 'left'
        try:
            if self.model_type == 'qwen2_5_vl':
                H_v, W_v = vids[0].shape[1:3]
                inp = self.proc(text=texts, videos=vids, video_metadata=mds, do_sample_frames=False, padding=True,
                                min_pixels=4096, max_pixels=H_v * W_v + 1024, return_tensors='pt')
            else:
                cap = max(int(np.prod(v.shape[:3])) for v in vids) + 1
                inp = self.proc(text=texts, videos=vids, video_metadata=mds, do_sample_frames=False, padding=True,
                                size={'shortest_edge': 4096, 'longest_edge': cap}, return_tensors='pt')
        finally:
            tok.padding_side = side
        return inp.to(self.device)

    @torch.inference_mode()
    def next_token_probs_batch(self, items, token_ids, batch=8):
        """Option probabilities for many video prompts (left padding, last position); returns (n x k, tokens)."""
        try:
            from .lora import reuse_video_features
        except ImportError:
            from lora import reuse_video_features  # type: ignore[no-redef]
        if self.model_type == 'qwen2_5_vl' or batch == 1:
            out, ntok = [], 0
            with reuse_video_features(self.model):
                for frames, indices, fps, prompt, total in items:
                    p, nt = self.next_token_probs(frames, indices, fps, prompt, total, token_ids)
                    out.append(p); ntok += nt
            return np.stack(out) if out else np.zeros((0, len(token_ids))), ntok
        out, ntok = [], 0
        for i in range(0, len(items), batch):
            inp = None
            try:
                inp = self._inputs_batch(items[i:i + batch])
                logits = self.model(**inp, logits_to_keep=1).logits[:, -1].float()
                out.append(torch.softmax(logits[:, token_ids], 1).cpu().numpy())
                ntok += int(inp['attention_mask'].sum())
                del inp, logits
            except (torch.cuda.OutOfMemoryError, RuntimeError, TypeError):
                del inp
                torch.cuda.empty_cache()
                with reuse_video_features(self.model):
                    for frames, indices, fps, prompt, total in items[i:i + batch]:
                        p, nt = self.next_token_probs(frames, indices, fps, prompt, total, token_ids)
                        out.append(p[None, :]); ntok += nt
        return np.concatenate(out), ntok


def parse_json(ans):
    ms = re.findall(r'\{[^{}]*\}', ans, re.S)
    if not ms:
        return None
    s = ms[-1]
    try:
        return json.loads(s)
    except Exception:
        try:
            return json.loads(re.sub(r',\s*}', '}', s.replace("'", '"')))
        except Exception:
            return None
