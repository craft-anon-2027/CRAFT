"""LoRA on HWID12 (12 highway-incident classes) for CRAFT's typing read-out: the definition-grounded multiple-
choice question of hwid.py ('defs'), single-token cross-entropy on the class letter, same frames as inference
(<= 32 frames uniformly over the clip, 640 px). Train split of hwid.py (class-stratified 70/30, seed 0).
Usage: train_hwid.py --out adapter.pt [--epochs 2 --seed 0]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hwid as W  # noqa: E402
import hxlib as H  # noqa: E402
import lora as L  # noqa: E402
from vlm import QwenVL  # noqa: E402


class Clips(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]; fr, got, fps, nf = W.frames(it['path'])
        return {'clip': it['clip'], 'label': it['label'], 'fr': fr, 'got': got, 'fps': fps, 'nf': nf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--train', default=str(H.R / 'configs/splits/hwid12_train_valid.txt'))
    ap.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--alpha', type=float, default=32)
    ap.add_argument('--accum', type=int, default=8); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--mode', default='craft', choices=('names', 'defs', 'craft'))
    a = ap.parse_args()
    if os.environ.get('HX_LORA'):
        sys.exit('HX_LORA must be unset for training')
    allit = {it['clip']: it for it in W.load_items(present_only=True)}
    ids = [x.strip() for x in open(a.train) if x.strip() and x.strip() in allit]
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    items = []
    for _ in range(a.epochs):
        items += [allit[ids[i]] for i in rng.permutation(len(ids))]
    vl = QwenVL(a.model); model = vl.model
    names = L.inject(model, a.r, a.alpha, 0.05)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False; model.train(); L.freeze_vision_eval(model); params = L.trainable(model)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(items) / a.accum); warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    tok = vl.proc.tokenizer; im_end = tok.convert_tokens_to_ids('<|im_end|>')
    q_main = W.prompt('defs' if a.mode == 'craft' else a.mode)
    q_lex = W.prompt('names')
    let_ids = vl.letter_ids[:12]
    loader = torch.utils.data.DataLoader(Clips(items), batch_size=None, collate_fn=lambda x: x, num_workers=a.workers,
                                         prefetch_factor=2)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); logf = open(out.with_suffix('.log.jsonl'), 'w')
    t0 = time.time(); losses = []; n_ok = 0; steps = 0; skipped = 0
    for k, s in enumerate(loader):
        if len(s['got']) < 2:
            skipped += 1; continue
        lbl = s['label']
        tasks = [(q_main, let_ids[lbl], 0.35 if a.mode == 'craft' else 1.0)]
        if a.mode == 'craft':
            tasks.append((q_lex, let_ids[lbl], 0.45))
            tasks.append((W.HWID_FACTORS_Q['family'], let_ids[W.FAM_OF_CLASS[lbl]], 0.10))
            tasks.append((W.HWID_FACTORS_Q['kinematics'], let_ids[W.KIN_OF_CLASS[lbl]], 0.10))
        clip_ls = []
        with L.reuse_video_features(model):
            for idx_t, (qq, tid, wt) in enumerate(tasks):
                inp = None; logits = None; ls = None
                try:
                    inp = vl._inputs(s['fr'], s['got'], s['fps'], qq, s['nf'])
                    tgt = torch.tensor([[tid, im_end]], device=vl.device)
                    inp['input_ids'] = torch.cat([inp['input_ids'], tgt], 1)
                    inp['attention_mask'] = torch.cat([inp['attention_mask'], torch.ones_like(tgt)], 1)
                    logits = model(**inp, logits_to_keep=3, use_cache=False).logits[0, :-1].float()
                    ls = F.cross_entropy(logits, tgt[0].to(logits.device))
                    (ls * (wt / a.accum)).backward()
                    if idx_t == 0:
                        clip_ls.append(float(ls.item()))
                except torch.cuda.OutOfMemoryError:
                    del inp, logits, ls
                    torch.cuda.empty_cache()
                else:
                    del inp, logits, ls
        if not clip_ls:
            skipped += 1; continue
        losses.append(float(np.mean(clip_ls))); n_ok += 1
        if n_ok % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); steps += 1
        if (k + 1) % 50 == 0 or k + 1 == len(items):
            rec = {'i': k + 1, 'of': len(items), 'step': steps, 'loss': round(float(np.mean(losses[-50:])), 4),
                   's_per_clip': round((time.time() - t0) / (k + 1), 2)}
            logf.write(json.dumps(rec) + '\n'); logf.flush(); print(json.dumps(rec), flush=True)
    if n_ok % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); steps += 1
    L.save(model, out, {'r': a.r, 'alpha': a.alpha, 'dropout': 0.05, 'targets': list(L.TARGETS), 'protocol': 'hwid12-train',
                        'epochs': a.epochs, 'lr': a.lr, 'accum': a.accum, 'seed': a.seed, 'n_clips': len(ids), 'mode': a.mode,
                        'optimizer_steps': steps, 'skipped': skipped, 'seconds': round(time.time() - t0, 1)})
    print('SAVED', out, flush=True)


if __name__ == '__main__':
    main()
