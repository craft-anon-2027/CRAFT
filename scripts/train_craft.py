"""Unified single-loss LoRA training of CRAFT on ACCIDENT (IID, OOD, label-fraction scaling, and task-removal ablations).

Optimizes ONE task-balanced token-level cross-entropy objective across the active CRAFT components:
  L_CRAFT(theta) = (1 / |T_active|) * sum_{m in T_active} l_CE^(m)(theta)
where:
  c1 : hierarchical clock-stamped global scan + asymmetric pre-impact 4fps lens + sub-second 8fps zoom
  c2 : factorized collision-kinematics probes (vehicles, heading, contact) + operational-definition type probe
  c3 : 3-frame motion-conditioned colliding road-user union box + contact-interface point
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import craft as C  # noqa: E402
import hxlib as H  # noqa: E402
import lora as L  # noqa: E402
import taxonomy as TX  # noqa: E402
from vlm import QwenVL  # noqa: E402


def decode_map(path: Path, want_set: set[int]) -> dict[int, np.ndarray]:
    want = sorted(i for i in want_set if i >= 0)
    cap = cv2.VideoCapture(str(path))
    out: dict[int, np.ndarray] = {}
    fi, k = 0, 0
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[k]:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if max(h, w) > C.GR_SIDE:
                sc = C.GR_SIDE / float(max(h, w))
                rgb = cv2.resize(rgb, (max(32, int(round(w * sc))), max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
            out[fi] = rgb
            k += 1
        fi += 1
    cap.release()
    return out


class CraftClips(torch.utils.data.Dataset):
    def __init__(self, items, meta, physics: dict | None):
        self.items = items
        self.meta = meta
        self.physics = physics

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        c, seed = self.items[i]
        d = self.meta[c]
        rng = np.random.default_rng(seed)
        path = H.DATA_ROOT / 'accident-v9' / d['path']
        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        dur = max(0.1, nf / max(fps, 1e-3))
        t = float(np.clip(d['accident_time'], 0.0, max(0.0, dur - 1e-3)))

        # 1. Global stamped sequence (exact inference frame rate, cap, and resolution parity!)
        gwins = C.global_windows(dur)
        g_lo, g_hi = next(((lo, hi) for lo, hi in gwins if lo <= t <= hi), gwins[0])
        g_ix = C.window_frame_indices(g_lo, g_hi, fps, nf, C.GL_FPS, C.GL_MAX_FRAMES)

        # 2. Lens 1 & Lens 2 jittered around GT onset t
        t_j1 = float(np.clip(t + rng.uniform(-1.8, 1.8), 0.0, dur))
        l1_ix = C.lens1_indices(t_j1, dur, fps, nf)
        t_j2 = float(np.clip(t + rng.uniform(-0.8, 0.8), 0.0, dur))
        l2_ix = C.lens2_indices(t_j2, dur, fps, nf)

        # 3. Contact window for C2
        tc = float(np.clip(t + rng.uniform(-0.5, 0.5), 0.0, dur))
        cw_lo, cw_hi = C.contact_window(tc, dur)
        cw_ix = C.window_frame_indices(cw_lo, cw_hi, fps, nf, C.CW_FPS)

        # 4. Motion-contact 3-frame strip for C3
        tg = float(np.clip(t + rng.normal(0.0, 0.15), 0.0, dur))
        gr_ix = [int(np.clip(round((tg + off) * fps), 0, max(0, nf - 1))) for off in C.GR_OFFSETS]

        all_need = set(map(int, g_ix)) | set(map(int, l1_ix)) | set(map(int, l2_ix)) | set(map(int, cw_ix)) | set(gr_ix)
        raw = decode_map(path, all_need)

        gl_got = [int(j) for j in g_ix if int(j) in raw]
        gl_vid = C.stamp_pair_video([raw[j] for j in gl_got], gl_got, fps, C.GL_SIDE, max_patches=26624) if len(gl_got) >= 2 else (None, [])
        l1_got = [int(j) for j in l1_ix if int(j) in raw]
        l1_vid = C.stamp_pair_video([raw[j] for j in l1_got], l1_got, fps, C.L1_SIDE) if len(l1_got) >= 2 else (None, [])
        l2_got = [int(j) for j in l2_ix if int(j) in raw]
        l2_vid = C.stamp_pair_video([raw[j] for j in l2_got], l2_got, fps, C.L2_SIDE) if len(l2_got) >= 2 else (None, [])

        cw_got = [int(j) for j in cw_ix if int(j) in raw]
        cw_arr = C.resize_video_capped([raw[j] for j in cw_got], C.CW_SIDE, max_patches=12288) if len(cw_got) >= 2 else None

        gr_imgs = [C.resize_mult32(raw[j], C.GR_SIDE) for j in gr_ix if j in raw]
        while 0 < len(gr_imgs) < 3:
            gr_imgs.append(gr_imgs[-1])

        ft = C.factor_targets(d['type'])
        if self.physics and c in self.physics:
            pf = self.physics[c]
            if pf.get('heading') in TX.F2:
                ft['heading'] = TX.F2.index(pf['heading'])
            if pf.get('contact') in TX.F3:
                ft['contact'] = TX.F3.index(pf['contact'])

        return {
            'clip': c, 'fps': fps, 'nf': nf, 'dur': dur, 'is_split': len(gwins) > 1,
            'gl': (*gl_vid, g_lo, g_hi), 'l1': l1_vid, 'l2': l2_vid,
            'cw': (cw_arr, cw_got), 'gr': gr_imgs if len(gr_imgs) >= 2 else None, 'ft': ft,
        }


def token_ce(vl: QwenVL, inp: dict, target_ids: list[int]) -> torch.Tensor:
    tgt = torch.tensor([target_ids], device=vl.device, dtype=torch.long)
    inp['input_ids'] = torch.cat([inp['input_ids'], tgt], dim=1)
    inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(tgt)], dim=1)
    out = vl.model(**inp, logits_to_keep=len(target_ids) + 1, use_cache=False)
    logits = out.logits[0, :-1].float()
    return F.cross_entropy(logits, tgt[0].to(logits.device))


def stratified_subsample(ids: list[str], meta: dict, frac: float, seed: int) -> list[str]:
    if frac >= 0.999:
        return list(ids)
    rng = np.random.default_rng(seed)
    kept: list[str] = []
    for t in C.TYPES:
        sub = [c for c in ids if meta[c]['type'] == t]
        sub = [sub[i] for i in rng.permutation(len(sub))]
        n_keep = max(1, int(round(len(sub) * frac))) if sub else 0
        kept.extend(sub[:n_keep])
    return sorted(kept)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=('iid', 'ood', 'synth'), required=True)
    ap.add_argument('--fold', type=int, default=-1)
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=16)
    ap.add_argument('--alpha', type=float, default=32.0)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--clips_per_step', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max_clips', type=int, default=0)
    ap.add_argument('--no_tasks', default='', help='comma-separated modules to drop: c1,c2,c3')
    a = ap.parse_args()

    if os.environ.get('HX_LORA'):
        sys.exit('HX_LORA must be unset during training')
    drop = {x.strip().lower() for x in a.no_tasks.split(',') if x.strip()}

    if a.protocol == 'synth':
        meta = H.load_meta_synth()
        ids = sorted(c for c in meta if (H.DATA_ROOT / 'accident-v9' / meta[c]['path']).exists() and meta[c]['type'] in C.TYPES)
    else:
        meta = H.load_meta()
        ids = H.split_ids(meta, a.protocol, 'train')
        if a.fold >= 0:
            fo = H.dev_folds(meta)
            ids = [c for c in ids if fo[c] != a.fold]
    ids = stratified_subsample(ids, meta, a.frac, a.seed)
    if a.max_clips:
        ids = ids[:a.max_clips]

    physics = None
    phys_path = H.DATA_ROOT / 'hx/synth_physics.jsonl'
    if a.protocol == 'synth' and phys_path.exists():
        physics = {}
        for l in phys_path.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l); f = r.get('factors') or {}
            if f and 'error' not in f:
                physics[r['clip']] = f

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    items = []
    for _ in range(a.epochs):
        order = [ids[i] for i in rng.permutation(len(ids))]
        items.extend((c, int(rng.integers(2 ** 31 - 1))) for c in order)

    vl = QwenVL(a.model)
    model = vl.model
    names = L.inject(model, a.r, a.alpha, a.dropout)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()
    L.freeze_vision_eval(model)
    params = L.trainable(model)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_steps = max(1, math.ceil(len(items) / a.clips_per_step))
    warm = max(1, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )
    tok = vl.proc.tokenizer
    im_end = tok.convert_tokens_to_ids('<|im_end|>')

    loader = torch.utils.data.DataLoader(
        CraftClips(items, meta, physics),
        batch_size=None, collate_fn=lambda x: x,
        num_workers=a.workers, prefetch_factor=2 if a.workers else None,
    )
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    logf = open(out.with_suffix('.log.jsonl'), 'w', encoding='utf-8')
    win = {'c1': [], 'c2': [], 'c3': []}
    skipped, n_steps, clips_in_step = [], 0, 0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    print(f'CRAFT train: clips={len(ids)} frac={a.frac} items={len(items)} steps={total_steps} '
          f'lora_modules={len(names)} trainable={sum(p.numel() for p in params)/1e6:.1f}M drop={sorted(drop)}', flush=True)

    for k, s in enumerate(loader):
        c, fps, nf, dur = s['clip'], s['fps'], s['nf'], s['dur']
        d = meta[c]
        groups: dict[str, list[tuple]] = {}

        if 'c1' not in drop:
            c1_list = []
            gl_arr, gl_got, g_lo, g_hi = s['gl']
            if gl_arr is not None:
                pr_gl = (C.GLOBAL_HEAD.format(t_lo=g_lo, t_hi=g_hi, dur=dur) +
                         (C.GLOBAL_SPLIT_TAIL.format(t_lo=g_lo, t_hi=g_hi) if s['is_split'] else C.GLOBAL_TAIL)).strip()
                tgt_gl = tok.encode(C.global_target_json(d), add_special_tokens=False) + [im_end]
                c1_list.append((lambda gl_arr=gl_arr, gl_got=gl_got, fps=fps, pr_gl=pr_gl, nf=nf: vl._inputs(gl_arr, gl_got, fps, pr_gl, nf), tgt_gl))
            tgt_time = tok.encode(C.time_only_target_json(d), add_special_tokens=False) + [im_end]
            l1_arr, l1_got = s['l1']
            if l1_arr is not None:
                c1_list.append((lambda l1_arr=l1_arr, l1_got=l1_got, fps=fps, nf=nf: vl._inputs(l1_arr, l1_got, fps, C.LENS1_PROMPT, nf), tgt_time))
            l2_arr, l2_got = s['l2']
            if l2_arr is not None:
                c1_list.append((lambda l2_arr=l2_arr, l2_got=l2_got, fps=fps, nf=nf: vl._inputs(l2_arr, l2_got, fps, C.LENS2_PROMPT, nf), tgt_time))
            if c1_list:
                groups['c1'] = c1_list

        if 'c2' not in drop:
            cw_arr, cw_got = s['cw']
            if cw_arr is not None:
                c2_list = []
                for fk, ftgt in s['ft'].items():
                    if ftgt is not None:
                        c2_list.append((lambda fk=fk, cw_arr=cw_arr, cw_got=cw_got, fps=fps, nf=nf: vl._inputs(cw_arr, cw_got, fps, C.FACTOR_Q[fk], nf),
                                        [vl.letter_ids[ftgt], im_end]))
                t_idx = C.TYPES.index(d['type'])
                c2_list.append((lambda cw_arr=cw_arr, cw_got=cw_got, fps=fps, nf=nf: vl._inputs(cw_arr, cw_got, fps, C.TYPE_DEF_Q, nf),
                                [vl.letter_ids[t_idx], im_end]))
                groups['c2'] = c2_list

        if 'c3' not in drop:
            c3_list = []
            if s['gr'] is not None and len(s['gr']) >= 3:
                g_pre, g_on, g_post = s['gr'][0], s['gr'][1], s['gr'][2]
                parts_pre = [C.GROUND_PRE_HEAD, g_pre, g_on, C.GROUND_PRE_TAIL]
                tgt_pre = tok.encode(C.box_target_json(d), add_special_tokens=False) + [im_end]
                c3_list.append((lambda parts_pre=parts_pre: vl._inputs_interleaved(parts_pre), tgt_pre))

                parts_post = [C.GROUND_POST_HEAD, g_on, g_post, C.GROUND_POST_TAIL]
                tgt_post = tok.encode(C.box_point_target_json(d), add_special_tokens=False) + [im_end]
                c3_list.append((lambda parts_post=parts_post: vl._inputs_interleaved(parts_post), tgt_post))
            if c3_list:
                groups['c3'] = c3_list

        n_active = max(1, len(groups))
        for gname, glist in groups.items():
            w_sample = 1.0 / (n_active * len(glist) * a.clips_per_step)
            g_vals = []
            with L.reuse_video_features(model):
                for build_fn, tgt_ids in glist:
                    oom = False
                    inp_cur = None
                    loss = None
                    try:
                        inp_cur = build_fn()
                        loss = token_ce(vl, inp_cur, tgt_ids)
                        (loss * w_sample).backward()
                        g_vals.append(float(loss.item()))
                    except torch.cuda.OutOfMemoryError:
                        oom = True
                    finally:
                        del inp_cur, loss
                    if oom:
                        skipped.append((c, gname, 'oom'))
                        torch.cuda.empty_cache()
            if g_vals:
                win[gname].append(float(np.mean(g_vals)))

        clips_in_step += 1
        if clips_in_step == a.clips_per_step or k + 1 == len(items):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            n_steps += 1; clips_in_step = 0

        if (k + 1) % 10 == 0 or k + 1 == len(items):
            rec = {
                'clip_i': k + 1, 'of': len(items), 'step': n_steps, 'lr': sched.get_last_lr()[0],
                **{m: round(float(np.mean(v)), 4) for m, v in win.items() if v},
                'skipped': len(skipped), 's_per_clip': round((time.time() - t0) / (k + 1), 2),
                'max_mem_gb': [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())],
            }
            logf.write(json.dumps(rec) + '\n'); logf.flush(); print(json.dumps(rec), flush=True)
            win = {m: [] for m in win}

    cfg = {
        'framework': 'CRAFT', 'r': a.r, 'alpha': a.alpha, 'dropout': a.dropout,
        'targets': list(L.TARGETS), 'protocol': a.protocol, 'fold': a.fold, 'frac': a.frac,
        'epochs': a.epochs, 'lr': a.lr, 'clips_per_step': a.clips_per_step,
        'seed': a.seed, 'n_clips': len(ids), 'no_tasks': sorted(drop),
        'optimizer_steps': n_steps, 'skipped': skipped, 'seconds': round(time.time() - t0, 1),
    }
    L.save(model, out, cfg)
    logf.close()
    print('SAVED', out, json.dumps({k: v for k, v in cfg.items() if k != 'skipped'}), flush=True)


if __name__ == '__main__':
    main()
