"""External trained baseline: VadCLIP (Wu et al., AAAI 2024; official code nwpu-zxr/VadCLIP) adapted to ACCIDENT.

Supervised protocols only (IID: train on IID-train 507; OOD: train on geo-train 454). Adaptation (declared):
  features: our CLIP ViT-B/16 frame embeddings at 5 fps (VadCLIP's native feature type, one crop);
  training videos: every training clip as an anomalous video labelled with its collision type, plus its pre-impact
  part (t < impact - 0.5 s, >= 5 frames) as a normal video; classes = normal + 5 collision types (text prompts);
  recipe: official model/losses/lr (1e-5, AdamW), small-data schedule reused from this project's UBnormal adaptation
  (batch 16, 60 epochs, milestones [25, 50]); fixed final epoch, no test-time selection.
Outputs per test clip: impact time = argmax of the 1-s rise of the 0.5-s-smoothed branch-1 frame score, evaluated only
where both 1-s windows are complete (hxlib.decode_rise_full; v1 also used partial edge windows); type = argmax over the 5 collision classes of the top-k-mean alignment logits
(k = len/16 + 1, official MIL aggregation); location = image centre (VadCLIP has no spatial output).
Usage: baseline_vadclip_acc.py --protocol iid|ood --seed 17 --out runs/hx/test/vadclip_iid_s17
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
REPO = R / 'work/external/VadCLIP'
FEAT = DATA_ROOT / 'hx/vadclip_feats'
LABEL = {'head-on': 'HO', 'rear-end': 'RE', 'sideswipe': 'SS', 'single': 'SV', 't-bone': 'TB'}
LABEL_MAP = {'A': 'normal', 'HO': 'head-on collision', 'RE': 'rear-end collision', 'SS': 'sideswipe collision',
             'SV': 'single-vehicle crash', 'TB': 't-bone collision'}
INV = {v: k for k, v in LABEL.items()}


def write_feats(meta, clips, with_pre):
    FEAT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in clips:
        z = np.load(DATA_ROOT / 'hx/clip5' / f'{c}.npz'); e = z['emb'].astype(np.float32); t = z['t']
        p = FEAT / f'{c}.npy'
        if not p.exists():
            np.save(p, e)
        if with_pre:
            rows.append({'path': str(p), 'label': LABEL[meta[c]['type']]})
            pre = e[t < meta[c]['accident_time'] - 0.5]
            if len(pre) >= 5:
                pp = FEAT / f'{c}__pre.npy'
                if not pp.exists():
                    np.save(pp, pre)
                rows.append({'path': str(pp), 'label': 'A'})
        else:
            rows.append({'path': str(p), 'label': 'A'})  # label unused at test
    return rows


@torch.no_grad()
def predict(model, path, pt, maxlen, device, get_batch_mask, process_split):
    feat = np.load(path); length = len(feat)
    v, _ = process_split(feat, maxlen); v = torch.tensor(v)
    if length < maxlen:
        v = v.unsqueeze(0)
    v = v.to(device)
    n = int(length / maxlen) + 1; lengths = []
    rem = length
    for j in range(n):
        lengths.append(min(rem, maxlen) if rem > 0 else 0); rem -= maxlen
    lengths = torch.tensor([max(1, x) for x in lengths]).to(int)
    mask = get_batch_mask(lengths, maxlen).to(device)
    _, l1, l2 = model(v, mask, pt, lengths)
    l1 = torch.sigmoid(l1.reshape(-1, l1.shape[2])[:length].squeeze(-1)).cpu().numpy()
    l2 = l2.reshape(-1, l2.shape[2])[:length].cpu().numpy()
    return l1, l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=['iid', 'ood'], required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--dev_fold', type=int, default=-1)
    a = ap.parse_args()
    import hxlib as H
    meta = H.load_meta()
    tr_clips = H.split_ids(meta, a.protocol, 'train'); te_clips = H.split_ids(meta, a.protocol, 'test')
    if a.dev_fold >= 0:  # decoder selection on development data: train on 4 folds of IID-train, score the 5th
        fo_ = H.dev_folds(meta); tr_clips = sorted(c for c, k in fo_.items() if k != a.dev_fold)
        te_clips = sorted(c for c, k in fo_.items() if k == a.dev_fold)
    out = Path(a.out) if Path(a.out).is_absolute() else R / a.out
    out.mkdir(parents=True, exist_ok=False); (out / 'model').mkdir()
    for name, rows in (('train', write_feats(meta, tr_clips, True)), ('test', write_feats(meta, te_clips, False))):
        with open(out / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['path', 'label']); w.writeheader(); w.writerows(rows)
    os.environ['VADCLIP_RUN_DIR'] = str(out); os.environ['VADCLIP_CLIP_PATH'] = str(DATA_ROOT / 'external-vadclip/ViT-B-16.pt')
    sys.path.insert(0, str(REPO / 'src')); os.chdir(out); t0 = time.time(); device = 'cuda'
    from utils.tools import get_prompt_text, get_batch_label, get_batch_mask, process_split
    from model import CLIPVAD
    from torch.utils.data import DataLoader
    from torch.optim.lr_scheduler import MultiStepLR
    sys.argv = ['xd_train.py', '--train-list', str(out / 'train.csv'), '--test-list', str(out / 'test.csv'), '--seed', str(a.seed),
                '--classes-num', '6', '--batch-size', '16', '--max-epoch', '60']
    import xd_option
    import xd_train as T
    from utils.dataset import XDDataset as DS
    args = xd_option.parser.parse_args(); args.scheduler_milestones = [25, 50]; T.setup_seed(args.seed)
    loader = DataLoader(DS(args.visual_length, args.train_list, False, LABEL_MAP), batch_size=args.batch_size, shuffle=True)
    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers,
                    args.attn_window, args.prompt_prefix, args.prompt_postfix, device).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr); sch = MultiStepLR(opt, args.scheduler_milestones, args.scheduler_rate)
    pt = get_prompt_text(LABEL_MAP); updates = 0
    for e in range(args.max_epoch):  # official xd_train loss composition, no test during training
        model.train()
        for vf, tl, fl in loader:
            vf, fl = vf.to(device), fl.to(device); tl = get_batch_label(tl, pt, LABEL_MAP).to(device)
            tf, l1, l2 = model(vf, None, pt, fl)
            loss3 = torch.zeros(1).to(device); tn = tf[0] / tf[0].norm(dim=-1, keepdim=True)
            for j in range(1, tf.shape[0]):
                loss3 += torch.abs(tn @ (tf[j] / tf[j].norm(dim=-1, keepdim=True)))
            loss = T.CLAS2(l1, tl, fl, device) + T.CLASM(l2, tl, fl, device) + loss3 / 6 * 1e-4
            opt.zero_grad(); loss.backward(); opt.step(); updates += 1
        sch.step()
    torch.save(model.state_dict(), out / 'model/final.pth'); model.eval()
    preds, scores = {}, {}
    for c in te_clips:
        z = np.load(DATA_ROOT / 'hx/clip5' / f'{c}.npz'); t = z['t']
        s, l2 = predict(model, FEAT / f'{c}.npy', pt, args.visual_length, device, get_batch_mask, process_split)
        scores[c] = s.astype(np.float32)
        kk = max(1, int(len(l2) / 16 + 1)); agg = np.sort(l2, 0)[-kk:].mean(0)  # MIL aggregation per class
        cls = 1 + int(np.argmax(agg[1:]))
        preds[c] = {'accident_time': H.decode_rise_full(s, t), 'center_x': 0.5, 'center_y': 0.5,
                    'type': INV[list(LABEL_MAP)[cls]]}
    with open(out / 'predictions.jsonl', 'w') as f:
        for c, p in preds.items():
            f.write(json.dumps({'clip': c, 'pred': p}) + '\n')
    np.savez_compressed(out / 'frame_scores.npz', **scores)
    (out / 'model/final.pth').unlink()  # keep disk free; predictions and frame scores are the artefacts
    res = {'baseline': 'VadCLIP (adapted)', 'protocol': a.protocol, 'seed': a.seed, 'train_videos': len(loader.dataset),
           'updates': updates, 'test_clips': len(te_clips), 'seconds': round(time.time() - t0, 1)}
    (out / 'result.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
