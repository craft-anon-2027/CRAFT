"""Paired bootstrap for ACCIDENT predictions (CRAFT).

Resamples source-video groups (B=2000, seed 0); per resample computes dataset-mean T (sigma_t = 1), S (sigma_x/y
fixed from the full evaluated set), C and ACCS for both methods; reports delta, 95% percentile CI and two-sided
p = 2 * min(P(delta<=0), P(delta>=0)). Holm correction over the provided comparison family.
Usage (library): compare(predA, predB, meta, ids) -> dict; holm(list_of_p) -> list
"""
from pathlib import Path
import sys
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402


def _components(P, meta, ids, sx, sy):
    return H.per_video(P, meta, ids, sx, sy)  # (n, 3): T, S, C per clip


def _accs(m):
    T, S, C = m
    return 0.0 if min(T, S, C) <= 0 else 3 / (1 / T + 1 / S + 1 / C)


def compare(PA, PB, meta, ids, B=2000, seed=0):
    ids = list(ids)
    sx = float(np.mean([meta[c]['x2'] - meta[c]['x1'] for c in ids])); sy = float(np.mean([meta[c]['y2'] - meta[c]['y1'] for c in ids]))
    A = _components(PA, meta, ids, sx, sy); Bm = _components(PB, meta, ids, sx, sy)
    groups = np.array([meta[c]['group'] for c in ids]); ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(seed)
    full = {'dACCS': _accs(A.mean(0)) - _accs(Bm.mean(0)), 'dT': A[:, 0].mean() - Bm[:, 0].mean(),
            'dS': A[:, 1].mean() - Bm[:, 1].mean(), 'dC': A[:, 2].mean() - Bm[:, 2].mean()}
    draws = {k: [] for k in full}
    for _ in range(B):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        a, b = A[idx].mean(0), Bm[idx].mean(0)
        draws['dACCS'].append(_accs(a) - _accs(b)); draws['dT'].append(a[0] - b[0]); draws['dS'].append(a[1] - b[1]); draws['dC'].append(a[2] - b[2])
    out = {}
    for k, v in draws.items():
        v = np.array(v)
        out[k] = {'delta': float(full[k]), 'ci95': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                  'p': float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))}
    out['n'] = len(ids); out['groups'] = len(ug)
    return out


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()
