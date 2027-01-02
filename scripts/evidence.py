"""CRAFT C1 diagnostic: scene-referenced normality evidence (training-free, causal reference).

For a fixed camera the normal reference is the camera's own past: every 5-fps CLIP frame embedding (global)
and 7x7 patch embedding is compared with the same camera's frames at least LAG seconds earlier; novelty =
1 - max cosine similarity to that past. Impact candidates are the largest 'rises' (mean novelty over the next
1 s minus the previous 1 s, after 0.5 s Gaussian smoothing), at least 2 s apart; each carries the patch
cell whose novelty rose most.
data/hx/evidence/<clip>.npz: t, nov (global), pnov (n,49), cand_t, cand_score, cand_cell
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
CLIP5 = DATA_ROOT / 'hx/clip5'
EVD = DATA_ROOT / 'hx/evidence'
LAG = 2.0
SMOOTH = 0.5
WIN = 1.0
SEP = 2.0
NCAND = 8


def novelty(emb, grid, t):
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
    lag = int(round(LAG / dt))
    n = len(t)
    nov = np.zeros(n); pn = np.zeros((n, grid.shape[1] * grid.shape[2]))
    g = grid.reshape(n, -1, grid.shape[-1])
    sim = emb @ emb.T
    for i in range(lag + 1, n):
        nov[i] = 1 - sim[i, :i - lag].max()
        pn[i] = 1 - np.einsum('cd,jcd->jc', g[i], g[:i - lag]).max(0)
    return nov, pn, dt


def rise_curve(x, dt):
    c = gaussian_filter1d(x.astype(float), max(SMOOTH / dt, 0.5))
    w = max(1, int(round(WIN / dt))); n = len(c)
    cs = np.concatenate([[0.], np.cumsum(c)])
    r = np.full(n, -np.inf)
    for k in range(1, n - 1):
        a0, b1 = max(0, k - w), min(n, k + w + 1)
        r[k] = (cs[b1] - cs[k + 1]) / (b1 - k - 1) - (cs[k] - cs[a0]) / (k - a0)
    return r


def candidates(nov, pn, t, dt):
    r = rise_curve(nov, dt)
    order = np.argsort(-r); picks = []
    for k in order:
        if not np.isfinite(r[k]):
            break
        if all(abs(t[k] - t[q]) >= SEP for q in picks):
            picks.append(int(k))
        if len(picks) == NCAND:
            break
    w = max(1, int(round(WIN / dt))); cells = []
    for k in picks:
        lo, hi = max(0, k - w), min(len(t), k + w + 1)
        cells.append(int(np.argmax(pn[k:hi].mean(0) - pn[lo:k + 1].mean(0))))
    return np.array(picks, int), r, np.array(cells, int)


def compute(clip):
    z = np.load(CLIP5 / f'{clip}.npz')
    emb = z['emb'].astype(np.float32); grid = z['grid'].astype(np.float32); t = z['t']
    nov, pn, dt = novelty(emb, grid, t)
    picks, r, cells = candidates(nov, pn, t, dt)
    return {'t': t, 'idx': z['idx'], 'fps': float(z['fps']), 'nov': nov, 'pnov': pn.astype(np.float32), 'rise': r,
            'cand_k': picks, 'cand_t': t[picks] if len(picks) else np.zeros(0), 'cand_score': r[picks] if len(picks) else np.zeros(0),
            'cand_cell': cells}


def main(ids_file):
    EVD.mkdir(parents=True, exist_ok=True)
    for rel in [x.strip() for x in open(ids_file) if x.strip()]:
        clip = Path(rel).stem; out = EVD / f'{clip}.npz'
        if out.exists() or not (CLIP5 / f'{clip}.npz').exists():
            continue
        d = compute(clip); tmp = out.with_suffix('.tmp.npz'); np.savez_compressed(tmp, **d); os.replace(tmp, out)
    print('DONE')


if __name__ == '__main__':
    main(sys.argv[1])
