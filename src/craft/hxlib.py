"""CRAFT shared library: ACCIDENT metadata/splits, official metric, track kinematics, normal memory.

Official metric (accidentbench/ACCIDENT 38b2297, baselines/heuristic/metrics.py):
  T = mean exp(-(t_pred - t_true)^2 / (2 sigma_t^2)), main sigma_t = 1 s (ACCS), also 0.5 / 2;
  S = mean exp(-(dx^2 / 2 sx^2 + dy^2 / 2 sy^2)), sx / sy = mean GT box width / height of the evaluated set;
  C = top-1 accuracy over {head-on, rear-end, sideswipe, single, t-bone}; ACCS = 3 / (1/T + 1/S + 1/C).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

R = Path(os.environ.get('CRAFT_ROOT', os.environ.get('HX_ROOT', Path(__file__).resolve().parents[2])))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
META = DATA_ROOT / 'accident-v9/metadata-real.csv'
TRACKS = DATA_ROOT / 'hx/tracks'
TYPES = ('head-on', 'rear-end', 'sideswipe', 'single', 't-bone')
VEH = (1, 2, 3, 5, 7)  # bicycle, car, motorcycle, bus, truck


def clip_id(path):
    return Path(path).stem


def group_id(path):
    return Path(path).stem.rsplit('_', 1)[0]


def load_meta():
    rows = list(csv.DictReader(open(META, encoding='utf-8')))
    out = {}
    for r in rows:
        d = dict(r)
        for k in ('accident_time', 'center_x', 'center_y', 'x1', 'y1', 'x2', 'y2', 'duration'):
            d[k] = float(d[k])
        d['no_frames'] = int(d['no_frames']); d['accident_frame'] = int(d['accident_frame'])
        d['clip'] = clip_id(d['path']); d['group'] = group_id(d['path'])
        out[d['clip']] = d
    return out


META_SYN = DATA_ROOT / 'accident-v9/metadata-synthetic.csv'


def load_meta_synth():
    """ACCIDENT synthetic (CARLA) clips: same fields as the real metadata ('rgb_path' as 'path'); no real labels."""
    out = {}
    for r in csv.DictReader(open(META_SYN, encoding='utf-8')):
        d = dict(r); d['path'] = r['rgb_path']
        for k in ('accident_time', 'center_x', 'center_y', 'x1', 'y1', 'x2', 'y2', 'duration'):
            d[k] = float(d[k])
        d['type'] = d['type'].strip().lower()
        d['no_frames'] = int(d['no_frames']); d['accident_frame'] = int(d['accident_frame'])
        d['clip'] = clip_id(d['path']); d['group'] = d['clip']
        out[d['clip']] = d
    return out


def split_ids(meta, protocol, part):
    col = {'iid': 'split_in_distribution', 'ood': 'split_geo_aware'}[protocol]
    return sorted(c for c, d in meta.items() if d[col] == part)


# ---------------------------------------------------------------- official metric
def official(preds, meta, ids, sigmas=(0.5, 1.0, 2.0)):
    """preds: clip -> dict(accident_time, center_x, center_y, type). Missing clip -> error."""
    ids = list(ids)
    missing = [c for c in ids if c not in preds]
    if missing:
        raise ValueError(f'{len(missing)} clips without prediction')
    tt = np.array([meta[c]['accident_time'] for c in ids]); tp = np.array([preds[c]['accident_time'] for c in ids])
    sx = float(np.mean([meta[c]['x2'] - meta[c]['x1'] for c in ids]))
    sy = float(np.mean([meta[c]['y2'] - meta[c]['y1'] for c in ids]))
    gx = np.array([meta[c]['center_x'] for c in ids]); gy = np.array([meta[c]['center_y'] for c in ids])
    px = np.array([preds[c]['center_x'] for c in ids]); py = np.array([preds[c]['center_y'] for c in ids])
    out = {f'T@{s:g}': float(np.mean(np.exp(-(tp - tt) ** 2 / (2 * s * s)))) for s in sigmas}
    s_i = np.exp(-((px - gx) ** 2 / (2 * sx * sx) + (py - gy) ** 2 / (2 * sy * sy)))
    c_i = np.array([str(preds[c].get('type', '')).strip().lower() == meta[c]['type'] for c in ids], float)
    T, S, C = out['T@1'], float(s_i.mean()), float(c_i.mean())
    out.update(T=T, S=S, C=C, ACCS=0.0 if min(T, S, C) <= 0 else 3 / (1 / T + 1 / S + 1 / C), n=len(ids), sigma_x=sx, sigma_y=sy)
    return out


def per_video(preds, meta, ids, sx, sy):
    """Per-clip components (sigma_t = 1) for paired bootstrap; sx, sy fixed from the full evaluated set."""
    rows = []
    for c in ids:
        p, g = preds[c], meta[c]
        rows.append((np.exp(-(p['accident_time'] - g['accident_time']) ** 2 / 2),
                     np.exp(-((p['center_x'] - g['center_x']) ** 2 / (2 * sx * sx) + (p['center_y'] - g['center_y']) ** 2 / (2 * sy * sy))),
                     float(str(p.get('type', '')).strip().lower() == g['type'])))
    return np.array(rows)


def dev_folds(meta, k_folds=5):
    """Deterministic grouped folds of the IID-train (development) clips by source video."""
    ids = split_ids(meta, 'iid', 'train')
    groups = sorted({meta[c]['group'] for c in ids})
    rng = np.random.default_rng(0); order = rng.permutation(len(groups))
    fold_of = {groups[g]: i % k_folds for i, g in enumerate(order)}
    return {c: fold_of[meta[c]['group']] for c in ids}


def decode_scores(scores, t, rule, smooth_s=0.5, win_s=1.0):
    """Label-free decoders of an impact time from a frame-score curve (selected per baseline on development data)."""
    from scipy.ndimage import gaussian_filter1d
    s = np.asarray(scores, float); t = np.asarray(t, float); n = len(s)
    if rule == 'rise_full':
        return decode_rise_full(s, t, smooth_s, win_s)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.2
    c = gaussian_filter1d(s, max(smooth_s / dt, 0.5))
    if rule == 'argmax':
        return float(t[int(np.argmax(c))])
    if rule == 'midcross':
        thr = 0.5 * (c.min() + c.max()); k = int(np.argmax(c >= thr)); return float(t[k])
    if rule == 'rise_trim2':
        m = (t >= t[0] + 2.0) & (t <= t[-1] - 2.0)
        if m.sum() < 3:
            return decode_rise_full(s, t, smooth_s, win_s)
        idx = np.where(m)[0]; w = max(1, int(round(win_s / dt))); cs = np.concatenate([[0.], np.cumsum(c)])
        k = idx[(idx >= w) & (idx < n - w)]
        if len(k) == 0:
            return decode_rise_full(s, t, smooth_s, win_s)
        r = (cs[k + 1 + w] - cs[k + 1]) / w - (cs[k] - cs[k - w]) / w
        return float(t[int(k[int(np.argmax(r))])])
    raise ValueError(rule)


DECODERS = ('rise_full', 'argmax', 'midcross', 'rise_trim2')


def decode_rise_full(scores, t, smooth_s=0.5, win_s=1.0):
    """Impact time from a frame-score curve: argmax of mean(next win) - mean(previous win) after Gaussian smoothing,
    evaluated only where both windows are complete (avoids boundary transients of temporal models)."""
    from scipy.ndimage import gaussian_filter1d
    s = np.asarray(scores, float); t = np.asarray(t, float); n = len(s)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.2
    c = gaussian_filter1d(s, max(smooth_s / dt, 0.5)); w = max(1, int(round(win_s / dt)))
    if n < 2 * w + 2:
        return float(t[int(np.argmax(c))])
    cs = np.concatenate([[0.], np.cumsum(c)])
    k = np.arange(w, n - w)
    r = (cs[k + 1 + w] - cs[k + 1]) / w - (cs[k] - cs[k - w]) / w
    return float(t[int(k[int(np.argmax(r))])])


# ---------------------------------------------------------------- tracks and kinematics
def _movavg(x, w):
    if w <= 1 or len(x) < 3:
        return x
    k = np.ones(w) / w
    pad = w // 2
    xp = np.pad(x, (pad, w - 1 - pad), mode='edge')
    return np.convolve(xp, k, mode='valid')


def load_tracks(clip, min_len=3, max_gap=5):
    """Returns fps, n_frames, list of tracks; each track = dict(tid, cls, f[int frames], cx, cy, w, h, conf) gap-filled."""
    z = np.load(TRACKS / f'{clip}.npz')
    det = z['det']; fps = float(z['fps']); nf = int(z['n_frames'])
    tracks = []
    if len(det) == 0:
        return fps, nf, tracks
    det = det[np.isin(det[:, 2].astype(int), VEH) & (det[:, 1] >= 0)]
    for tid in np.unique(det[:, 1]).astype(int):
        d = det[det[:, 1] == tid]
        d = d[np.argsort(d[:, 0])]
        _, first = np.unique(d[:, 0], return_index=True); d = d[first]
        if len(d) < min_len:
            continue
        f = d[:, 0].astype(int)
        cx = (d[:, 4] + d[:, 6]) / 2; cy = (d[:, 5] + d[:, 7]) / 2; w = d[:, 6] - d[:, 4]; h = d[:, 7] - d[:, 5]
        # split at long gaps, interpolate short ones
        cuts = np.where(np.diff(f) > max_gap)[0] + 1
        for seg in np.split(np.arange(len(f)), cuts):
            if len(seg) < min_len:
                continue
            ff = np.arange(f[seg[0]], f[seg[-1]] + 1)
            tr = {'tid': int(tid) * 1000 + len(tracks), 'cls': int(np.bincount(d[seg, 2].astype(int)).argmax()), 'f': ff}
            for k, v in (('cx', cx), ('cy', cy), ('w', w), ('h', h), ('conf', d[:, 3])):
                tr[k] = np.interp(ff, f[seg], v[seg])
            tracks.append(tr)
    return fps, nf, tracks


def kinematics(tr, fps, smooth_s=0.2, deriv_s=0.2):
    """Per-frame descriptor of one track, scale-normalised by box height (perspective)."""
    ws = max(1, int(round(smooth_s * fps)) | 1)
    cx, cy, w, h = (_movavg(tr[k], ws) for k in ('cx', 'cy', 'w', 'h'))
    hh = np.maximum(h, 1e-3)
    dk = max(1, int(round(deriv_s * fps / 2)))
    n = len(cx)
    idx = np.arange(n); lo = np.clip(idx - dk, 0, n - 1); hi = np.clip(idx + dk, 0, n - 1)
    dt = np.maximum(hi - lo, 1) / fps
    vx = (cx[hi] - cx[lo]) / dt / hh; vy = (cy[hi] - cy[lo]) / dt / hh  # box heights per second
    sp = np.hypot(vx, vy)
    ax = (vx[hi] - vx[lo]) / dt; ay = (vy[hi] - vy[lo]) / dt
    acc = np.hypot(ax, ay)
    dsp = (sp[hi] - sp[lo]) / dt  # signed speed change (deceleration < 0)
    head = np.arctan2(vy, vx)
    dh = np.angle(np.exp(1j * (head[hi] - head[lo]))) / dt
    wgt = sp / (sp + 0.5)  # heading is unreliable for near-static boxes
    asp = np.log(np.maximum(w, 1e-3) / hh)
    dasp = (asp[hi] - asp[lo]) / dt
    area = np.log(np.maximum(w * h, 1e-6))
    darea = (area[hi] - area[lo]) / dt
    feat = np.stack([np.log1p(sp), np.log1p(acc), np.sign(dsp) * np.log1p(np.abs(dsp)), np.abs(dh) * wgt,
                     np.abs(dasp), np.abs(darea)], 1)
    return {'feat': feat, 'vx': vx, 'vy': vy, 'sp': sp, 'cx': cx, 'cy': cy, 'w': w, 'h': h}


FEAT_NAMES = ('log_speed', 'log_acc', 'signed_dspeed', 'heading_rate_w', 'abs_daspect', 'abs_darea')


def window_change(tr, fps, win_s=0.5, smooth_s=0.2):
    """Two-window kinematic change at every frame of a track (robust to per-frame jitter).

    Velocity in box heights / s averaged over [f-W, f) and (f, f+W]; frames without both windows fully
    inside the track get valid=False. Features: log1p speed before / after, log1p |dv|, heading change
    weighted by the smaller speed, |log aspect after/before|, |log area after/before|.
    """
    ws = max(1, int(round(smooth_s * fps)) | 1)
    cx, cy, w, h = (_movavg(tr[k], ws) for k in ('cx', 'cy', 'w', 'h'))
    n = len(cx); W = max(2, int(round(win_s * fps)))
    hh = np.maximum(h, 1e-3)
    vx = np.gradient(cx) * fps / hh; vy = np.gradient(cy) * fps / hh
    cs = lambda x: np.concatenate([[0.], np.cumsum(x)])  # noqa: E731
    Cvx, Cvy = cs(vx), cs(vy)
    asp = np.log(np.maximum(w, 1e-3) / hh); area = np.log(np.maximum(w * h, 1e-6))
    Ca, Car = cs(asp), cs(area)
    idx = np.arange(n)
    valid = (idx - W >= 0) & (idx + W < n)
    i0 = np.clip(idx - W, 0, n); i1 = np.clip(idx + 1, 0, n); i2 = np.clip(idx + W + 1, 0, n)
    nb = np.maximum(idx - i0, 1); na = np.maximum(i2 - i1, 1)
    bx = (Cvx[idx] - Cvx[i0]) / nb; by = (Cvy[idx] - Cvy[i0]) / nb
    axv = (Cvx[i2] - Cvx[i1]) / na; ayv = (Cvy[i2] - Cvy[i1]) / na
    sb = np.hypot(bx, by); sa = np.hypot(axv, ayv); dv = np.hypot(axv - bx, ayv - by)
    ang = np.abs(np.angle(np.exp(1j * (np.arctan2(ayv, axv) - np.arctan2(by, bx)))))
    angw = ang * np.minimum(sb, sa) / (np.minimum(sb, sa) + 0.5)
    dasp = np.abs((Ca[i2] - Ca[i1]) / na - (Ca[idx] - Ca[i0]) / nb)
    darea = np.abs((Car[i2] - Car[i1]) / na - (Car[idx] - Car[i0]) / nb)
    feat = np.stack([np.log1p(sb), np.log1p(sa), np.log1p(dv), angw, dasp, darea], 1)
    return {'feat': feat, 'valid': valid, 'cx': cx, 'cy': cy, 'w': w, 'h': h, 'vbx': bx, 'vby': by, 'vax': axv, 'vay': ayv,
            'sb': sb, 'sa': sa, 'dv': dv}


WFEAT_NAMES = ('log_speed_before', 'log_speed_after', 'log_dv', 'heading_change_w', 'd_log_aspect', 'd_log_area')


# ---------------------------------------------------------------- normal memory (kNN with group exclusion)
class GroupMemory:
    """kNN normal memory; queries ignore entries of the same source group (self-video exclusion)."""

    def __init__(self, X, groups, k=1, device='cuda'):
        import torch
        self.torch = torch
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        self.X = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=device)
        self.g = torch.as_tensor(groups, dtype=torch.int64, device=device)
        self.k = k; self.device = device

    def dist(self, Q, qgroup, chunk=2048):
        torch = self.torch
        Qt = torch.as_tensor((Q - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        out = []
        for i in range(0, len(Qt), chunk):
            d = torch.cdist(Qt[i:i + chunk], self.X)
            d[:, self.g == qgroup] = float('inf')
            out.append(d.topk(self.k, largest=False).values.mean(1))
        return torch.cat(out).cpu().numpy() if out else np.zeros(0)
