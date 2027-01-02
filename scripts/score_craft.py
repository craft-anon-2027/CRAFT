"""Fail-closed evaluation, ablations, sensitivity sweeps, and paired bootstrap statistics for CRAFT JSONL runs."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import craft as C  # noqa: E402
import hxlib as H  # noqa: E402
from stats_accident import compare, holm  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(patterns: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for pat in patterns:
        files = sorted(glob.glob(pat)) or ([pat] if Path(pat).exists() else [])
        for f in files:
            for line in Path(f).read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rows[H.clip_id(r['clip'])] = r
    return rows


def decode_variant(
    rows: dict[str, dict],
    time_mode: str = 'mbr',
    sigma: float | None = None,
    type_mode: str = 'poe',
    beta: float = C.POE_BETA,
    point_mode: str = 'mbr_spatial',
    sigma_s: float = C.SPATIAL_SIGMA,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c, r in rows.items():
        dur = float(r['dur'])
        gp = r['global_pred']
        t0 = float(r.get('t0', gp['accident_time']))
        t1 = r.get('t1')
        t2 = r.get('t2')
        t_hat = C.decode_gmm_mbr(t0, t1, t2, dur, mode=time_mode, sigma=sigma)

        p_def = np.array([r['type_def'][t] for t in C.TYPES], dtype=float)
        p_nodef = np.array([r['type_nodef'][t] for t in C.TYPES], dtype=float)
        p_comp = np.array([r['type_comp'][t] for t in C.TYPES], dtype=float)
        if type_mode == 'poe':
            c_hat = C.TYPES[int(np.argmax(C.poe_type(p_def, p_comp, beta=beta)))]
        elif type_mode == 'comp':
            c_hat = C.TYPES[int(np.argmax(p_comp))]
        elif type_mode == 'def':
            c_hat = C.TYPES[int(np.argmax(p_def))]
        elif type_mode == 'nodef':
            c_hat = C.TYPES[int(np.argmax(p_nodef))]
        elif type_mode == 'global':
            c_hat = str(gp['type'])
        else:
            raise ValueError(f'Unknown type_mode: {type_mode}')

        p_pre = r.get('pt_pre') or r.get('pt_traj')
        p_post = r.get('pt_post') or r.get('pt_box')
        pd = r.get('pt_direct')
        g_pt = [gp['center_x'], gp['center_y']]
        if point_mode == 'mbr_spatial':
            pt = list(C.decode_spatial_mbr(p_pre, p_post, g_pt, pt_direct=pd, sigma_s=sigma_s))
        elif point_mode == 'pre_post_only':
            pt = list(C.decode_spatial_mbr(p_pre, p_post, g_pt, pt_direct=None, sigma_s=sigma_s))
        elif point_mode == 'box':
            pt = p_pre or p_post or g_pt
        elif point_mode == 'direct':
            pt = pd or g_pt
        elif point_mode == 'global':
            pt = g_pt
        elif point_mode == 'center':
            pt = [0.5, 0.5]
        else:
            raise ValueError(f'Unknown point_mode: {point_mode}')

        out[c] = {
            'accident_time': float(np.clip(t_hat, 0.0, dur)),
            'center_x': float(np.clip(pt[0], 0.0, 1.0)),
            'center_y': float(np.clip(pt[1], 0.0, 1.0)),
            'type': c_hat,
        }
    return out


def diagnostics(preds: dict[str, dict], meta: dict, ids: list[str]) -> dict:
    m = H.official(preds, meta, ids)
    err = np.array([preds[c]['accident_time'] - meta[c]['accident_time'] for c in ids], dtype=float)
    in_box = np.array([
        meta[c]['x1'] <= preds[c]['center_x'] <= meta[c]['x2'] and meta[c]['y1'] <= preds[c]['center_y'] <= meta[c]['y2']
        for c in ids
    ], dtype=float)
    rec, f1s = {}, []
    for t in C.TYPES:
        gt_t = np.array([meta[c]['type'] == t for c in ids])
        pr_t = np.array([preds[c]['type'] == t for c in ids])
        tp = int((gt_t & pr_t).sum()); fp = int((~gt_t & pr_t).sum()); fn = int((gt_t & ~pr_t).sum())
        rec[t] = float(tp / max(1, tp + fn))
        f1s.append(2.0 * tp / max(1, 2 * tp + fp + fn))
    m.update({
        'bias_s': float(err.mean()),
        'median_abs_err_s': float(np.median(np.abs(err))),
        'within_0.5s': float(np.mean(np.abs(err) <= 0.5)),
        'within_1.0s': float(np.mean(np.abs(err) <= 1.0)),
        'gt_2.0s_err': float(np.mean(np.abs(err) > 2.0)),
        'point_in_box': float(in_box.mean()),
        'macro_f1': float(np.mean(f1s)),
        'per_class_recall': rec,
    })
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ids', required=True)
    ap.add_argument('--strict', action='store_true', default=True)
    ap.add_argument('--ablations', action='store_true')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    meta = H.load_meta()
    ids = [H.clip_id(x.strip()) for x in Path(a.ids).read_text().splitlines() if x.strip()]
    rows = load_rows(a.runs)
    missing = sorted(set(ids) - set(rows))
    if missing:
        if a.strict:
            raise ValueError(f'Closed-set check failed: {len(missing)} clips missing (e.g., {missing[:5]})')
        ids = [c for c in ids if c in rows]

    full_p = decode_variant(rows)
    res = {
        'n': len(ids),
        'full': diagnostics(full_p, meta, ids),
        'cost': {
            'seconds': float(np.mean([rows[c]['seconds'] for c in ids])),
            'calls': float(np.mean([rows[c]['calls'] for c in ids])),
            'tokens': float(np.mean([rows[c]['tokens'] for c in ids])),
        },
    }

    if a.ablations:
        variants = {
            'CRAFT (full)': decode_variant(rows),
            'w/o C1 hierarchy (global scan only)': decode_variant(rows, time_mode='global'),
            'C1 replace: Lens-1 4fps only (no 8fps/MBR)': decode_variant(rows, time_mode='lens1_only'),
            'C1 replace: raw 8fps readout (no GMM-MBR)': decode_variant(rows, time_mode='lens2_raw'),
            'C1 replace: posterior mode (no Bayes risk)': decode_variant(rows, time_mode='argmax'),
            'w/o C2 factorization (direct global type)': decode_variant(rows, type_mode='global'),
            'C2 replace: class names only (no defs)': decode_variant(rows, type_mode='nodef'),
            'C2 replace: operational defs only (no factors)': decode_variant(rows, type_mode='def'),
            'C2 replace: factor program only (no PoE)': decode_variant(rows, type_mode='comp'),
            'w/o C3 spatial grounding (global 2D point)': decode_variant(rows, point_mode='global'),
            'C3 replace: dual-pair box centroid (no interface pt)': decode_variant(rows, point_mode='pre_post_only'),
            'C3 replace: single-pair box centroid only': decode_variant(rows, point_mode='box'),
            'C3 replace: frame center prior': decode_variant(rows, point_mode='center'),
        }

        abl, pvals, keys = {}, [], []
        for k, vp in variants.items():
            d = diagnostics(vp, meta, ids)
            if k != 'CRAFT (full)':
                st = compare(full_p, vp, meta, ids, B=5000, seed=0)
                d['vs_full'] = st['dACCS']
                pvals.append(st['dACCS']['p']); keys.append(k)
            abl[k] = d
        for k, ph in zip(keys, holm(pvals) if pvals else []):
            abl[k]['vs_full']['p_holm'] = float(ph)
        res['ablations'] = abl

    for k_lbl, d in ([('CRAFT (full)', res['full'])] if not a.ablations else res['ablations'].items()):
        print(f"{k_lbl:46s} | T={d['T']:.4f} S={d['S']:.4f} C={d['C']:.4f} ACCS={d['ACCS']:.4f} "
              f"| T@.5={d['T@0.5']:.4f} med|e|={d['median_abs_err_s']:.2f}s inBox={d['point_in_box']:.3f} mF1={d['macro_f1']:.3f}")

    if a.out:
        outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
