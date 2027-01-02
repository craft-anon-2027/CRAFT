"""External trained baseline: BN-WVAD (Zhou et al., CVPR 2024; official code) adapted to ACCIDENT.

Supervised protocols only (IID: IID-train 507; OOD: geo-train 454). Adaptation (declared): CLIP ViT-B/16 5-fps frame
embeddings as snippet features; normal videos = pre-impact parts (t < impact - 0.5 s, >= 5 frames) of training clips,
anomalous videos = full training clips; official WSAD head + LossComputer + train step, the recipe used throughout
this project (1000 iterations, Adam lr 1e-4, wd 5e-5, batch 64 normal + 64 anomalous, 200-snippet pooling), fixed
final iteration. Output: impact time by the 1-s rise of the 0.5-s-smoothed snippet score, evaluated only where both
1-s windows are complete (hxlib.decode_rise_full; v1 used partial edge windows and every prediction fell on BN-WVAD's
start-of-clip transient); BN-WVAD has no type or location output -> official naive values (type 'single', image centre).
Usage: baseline_bnwvad_acc.py --protocol iid|ood --seed 17 --out runs/hx/test/bnwvad_iid_s17
"""
import argparse
import json
import os
import sys
import time
import types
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


def bnw_pool(f, n=200):
    out = np.zeros((n, f.shape[1]), np.float32); idx = np.linspace(0, f.shape[0], n + 1, dtype=np.int64)
    for i in range(n):
        out[i] = f[idx[i]] if idx[i] >= idx[i + 1] else f[idx[i]:idx[i + 1]].astype(np.float32).mean(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=['iid', 'ood'], required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--dev_fold', type=int, default=-1)
    a = ap.parse_args()
    import hxlib as H
    meta = H.load_meta()
    tr = H.split_ids(meta, a.protocol, 'train'); te = H.split_ids(meta, a.protocol, 'test')
    if a.dev_fold >= 0:  # decoder selection on development data: train on 4 folds of IID-train, score the 5th
        fo_ = H.dev_folds(meta); tr = sorted(c for c, k in fo_.items() if k != a.dev_fold); te = sorted(c for c, k in fo_.items() if k == a.dev_fold)
    out = Path(a.out) if Path(a.out).is_absolute() else R / a.out; out.mkdir(parents=True, exist_ok=False)
    F = lambda c: np.load(DATA_ROOT / 'hx/clip5' / f'{c}.npz')  # noqa: E731
    normal, anom = [], []
    for c in tr:
        z = F(c); e = z['emb'].astype(np.float32); t = z['t']
        anom.append(bnw_pool(e)); pre = e[t < meta[c]['accident_time'] - 0.5]
        if len(pre) >= 5:
            normal.append(bnw_pool(pre))
    repo = R / 'work/external/BN-WVAD'; os.chdir(repo); sys.path.insert(0, str(repo))
    sys.modules.setdefault('ipdb', types.ModuleType('ipdb')); sys.modules.setdefault('wandb', types.ModuleType('wandb'))
    from models import WSAD
    from losses import LossComputer
    import train as bnw_train
    import options as bnw_opt
    torch.manual_seed(a.seed); np.random.seed(a.seed); import random; random.seed(a.seed)
    sys.argv = [sys.argv[0], '--len_feature', '512']; args = bnw_opt.parse_args(); dev = 'cuda'; t0 = time.time()
    net = WSAD(512, flag='Train', args=args).to(dev)
    mk = lambda X, lab: torch.utils.data.DataLoader(  # noqa: E731
        torch.utils.data.TensorDataset(torch.from_numpy(np.stack(X)), torch.full((len(X),), float(lab))),
        batch_size=64, shuffle=True, drop_last=True)
    nl, al = mk(normal, 0), mk(anom, 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=5e-5); crit = LossComputer()
    for it in range(1, 1001):
        if (it - 1) % len(nl) == 0: ni = iter(nl)  # noqa: E701
        if (it - 1) % len(al) == 0: ai = iter(al)  # noqa: E701
        bnw_train.train(net, ni, ai, opt, crit)
    net.eval(); net.flag = 'Test'; scores = {}
    with open(out / 'predictions.jsonl', 'w') as fo, torch.no_grad():
        for c in te:
            z = F(c); e = z['emb'].astype(np.float32); t = z['t']
            s = net(torch.from_numpy(e)[None].to(dev)).reshape(-1).cpu().numpy()[:len(t)]
            scores[c] = s.astype(np.float32)
            fo.write(json.dumps({'clip': c, 'pred': {'accident_time': H.decode_rise_full(s, t), 'center_x': 0.5,
                                                     'center_y': 0.5, 'type': 'single'}}) + '\n')
    np.savez_compressed(out / 'frame_scores.npz', **scores)
    res = {'baseline': 'BN-WVAD (adapted)', 'protocol': a.protocol, 'seed': a.seed, 'normal_train': len(normal),
           'anomalous_train': len(anom), 'iterations': 1000, 'test_clips': len(te), 'seconds': round(time.time() - t0, 1)}
    (out / 'result.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
