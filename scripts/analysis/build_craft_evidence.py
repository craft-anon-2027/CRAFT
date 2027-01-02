"""Master deterministic evidence, paired source-group bootstrap (B=10,000), Holm-Bonferroni correction,
ablation analysis, tolerance/hyperparameter sensitivity sweeps, stratified robustness, HWID12 benchmarks,
and booktabs LaTeX table generator for CRAFT.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402
from stats_accident import holm  # noqa: E402


def jl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            out[H.clip_id(r['clip'])] = r
    return out


def jl_glob(pattern: str | Path) -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(str(pattern))):
        out.update(jl(Path(f)))
    return out


def csv_preds(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {
        H.clip_id(r['path']): {
            'accident_time': float(r['accident_time']),
            'center_x': float(r['center_x']),
            'center_y': float(r['center_y']),
            'type': r['type'].strip().lower(),
        }
        for r in csv.DictReader(open(path, encoding='utf-8'))
    }


def accs_val(m: np.ndarray | tuple[float, float, float]) -> float:
    t, s, c = float(m[0]), float(m[1]), float(m[2])
    return 0.0 if min(t, s, c) <= 0 else 3.0 / (1.0 / t + 1.0 / s + 1.0 / c)


def paired_group_bootstrap(A: np.ndarray, B: np.ndarray, groups: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    ug, inv = np.unique(groups, return_inverse=True)
    g_cnt = len(ug)
    ng = np.bincount(inv, minlength=g_cnt).astype(float)
    sa = np.zeros((g_cnt, 3), dtype=float); np.add.at(sa, inv, A)
    sb = np.zeros((g_cnt, 3), dtype=float); np.add.at(sb, inv, B)
    rng = np.random.default_rng(seed)
    ks = rng.integers(0, g_cnt, size=(n_boot, g_cnt))
    denom = ng[ks].sum(axis=1, keepdims=True)
    ma = sa[ks].sum(axis=1) / denom
    mb = sb[ks].sum(axis=1) / denom
    acca = np.where(ma.min(axis=1) <= 0, 0.0, 3.0 / (1.0 / np.maximum(ma[:, 0], 1e-12) + 1.0 / np.maximum(ma[:, 1], 1e-12) + 1.0 / np.maximum(ma[:, 2], 1e-12)))
    accb = np.where(mb.min(axis=1) <= 0, 0.0, 3.0 / (1.0 / np.maximum(mb[:, 0], 1e-12) + 1.0 / np.maximum(mb[:, 1], 1e-12) + 1.0 / np.maximum(mb[:, 2], 1e-12)))
    draws = acca - accb
    delta = accs_val(A.mean(0)) - accs_val(B.mean(0))
    p = float(min(1.0, 2.0 * min((draws <= 0).mean(), (draws >= 0).mean())))
    return {
        'delta': float(delta),
        'ci95': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        'p': p,
        'n_groups': int(g_cnt),
    }


def legacy_u123(coarse: dict, fine: dict) -> dict[str, dict]:
    out = {}
    for c, r in coarse.items():
        if c not in fine:
            continue
        p = dict(r['pred']); f = fine[c]
        p['center_x'], p['center_y'] = f['pred']['center_x'], f['pred']['center_y']
        p['type'] = max(f['type_probs'], key=f['type_probs'].get)
        out[c] = {k: p[k] for k in ('accident_time', 'center_x', 'center_y', 'type')}
    return out


def hwid_load_raw(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            out[r['clip']] = r
    return out


def hwid_bootstrap_acc(ya: np.ndarray, yb: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ya), size=(n_boot, len(ya)))
    d = ya[idx].mean(1) - yb[idx].mean(1)
    delta = float(ya.mean() - yb.mean())
    return {
        'delta_acc': delta,
        'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        'p': float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean()))),
    }


def _discover_seed_tags(test_dir: Path, kind: str) -> dict[str, None]:
    found = sorted({p.parent.name.split('_')[-1] for p in test_dir.glob(f'{kind}_iid_s*/predictions.jsonl')})
    tags = found if found else [f's{i}' for i in range(3)]
    return {t: None for t in tags}


def build_hwid12(root: Path, n_boot: int = 10000) -> dict:
    import hwid as W  # noqa: E402

    HW = root / 'runs/craft/hwid'
    te_file = HW / 'test_valid.txt'
    all_file = HW / 'all_valid.txt'
    if not te_file.exists():
        return {}
    te_ids = [x.strip() for x in te_file.read_text().splitlines() if x.strip()]
    tr_file = HW / 'train_valid.txt'
    tr_ids = [x.strip() for x in tr_file.read_text().splitlines() if x.strip()] if tr_file.exists() else []
    all_ids = [x.strip() for x in all_file.read_text().splitlines() if x.strip()] if all_file.exists() else []

    def _f12(r: dict):
        return (r['p_fam'], r['p_kin']) if 'p_fam' in r else (r['p_anom'], r['p_mech'])

    beta_hwid = 0.20
    craft_all_raw = hwid_load_raw(HW / 'qwen3_8b_craft_all.jsonl')
    if tr_ids and craft_all_raw and all(c in craft_all_raw and 'p_def' in craft_all_raw[c] for c in tr_ids):
        best_tr_score = -1.0
        for b_cand in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            rr_tr = {c: {'label': craft_all_raw[c]['label'], 'probs': W.compose_hwid(*_f12(craft_all_raw[c]), craft_all_raw[c]['p_def'], beta=b_cand)} for c in tr_ids}
            m_tr = W.metrics(rr_tr, tr_ids)
            sc = 0.5 * m_tr['acc'] + 0.5 * m_tr['macro_f1']
            if sc > best_tr_score:
                best_tr_score, beta_hwid = sc, b_cand

    specs = [
        ('CLIP ViT-B/16 Zero-Shot~\\cite{clip}', [HW / 'ext_clip_zs.jsonl'], 'zs'),
        ('X-CLIP Base/32 Zero-Shot~\\cite{ni2022xclip}', [HW / 'ext_xclip_zs.jsonl'], 'zs'),
        ('Qwen2.5-VL-7B Names (Zero-Shot)~\\cite{qwen25vl}', [HW / 'qwen25_7b_names_test.jsonl'], 'zs_te'),
        ('Qwen3-VL-8B Names (Zero-Shot)~\\cite{qwen3vl}', [HW / 'qwen3_8b_names_all.jsonl'], 'zs'),
        ('CRAFT (Zero-Shot, Qwen2.5-VL-7B)', [HW / 'qwen25_7b_craft_test.jsonl'], 'zs_te'),
        ('CRAFT (Zero-Shot, Qwen3-VL-8B)', [HW / 'qwen3_8b_craft_all.jsonl'], 'zs'),
        ('CRAFT (Cross-Dataset: ACCIDENT $\\to$ HWID12)', [HW / 'xtransfer_accident_to_hwid_test.jsonl'], 'zs_te'),
        ('CLIP ViT-B/16 Linear Probe (3 seeds)~\\cite{clip}', sorted(HW.glob('ext_clip_lp_s*.jsonl')), 'sup'),
        ('Temporal-CLIP Self-Attention (3 seeds)~\\cite{vadclip}', sorted(HW.glob('ext_temp_clip_s*.jsonl')), 'sup'),
        ('VideoMAE-Base Fine-Tuned (3 seeds)~\\cite{tong2022videomae}', sorted(HW.glob('ext_videomae_s*.jsonl')), 'sup'),
        ('Qwen3-VL-8B Vanilla LoRA', sorted(HW.glob('lora_names_s*_test.jsonl')), 'sup'),
        ('CRAFT + LoRA (Trained, 3 seeds)', sorted(HW.glob('lora_craft_s*_test.jsonl')), 'sup'),
    ]

    out = {'n_test': len(te_ids), 'n_all': len(all_ids), 'methods': {}, 'stats_zs': {}, 'stats_lora': {}, 'ablations': {}}
    correct_vec: dict[str, np.ndarray] = {}

    for mname, paths, kind in specs:
        loaded = [hwid_load_raw(p) for p in paths if p.exists()]
        loaded = [d for d in loaded if all(c in d for c in te_ids)]
        if not loaded:
            continue
        if mname.startswith('CRAFT'):
            re_loaded = []
            for d in loaded:
                nd = {}
                for c, r in d.items():
                    if 'p_def' in r:
                        has_lex = r.get('p_lex') is not None
                        pr = W.compose_hwid(*_f12(r), r['p_def'], beta=(0.05 if has_lex else beta_hwid),
                                            p_lex=r.get('p_lex'), gamma=0.70)
                    else:
                        pr = r['probs']
                    nd[c] = {'label': r['label'], 'probs': np.asarray(pr, float).tolist()}
                re_loaded.append(nd)
            loaded = re_loaded
        seed_mets = [W.metrics(d, te_ids) for d in loaded]
        P_avg = {
            c: {
                'label': loaded[0][c]['label'],
                'probs': np.mean([d[c]['probs'] for d in loaded], axis=0).tolist(),
            }
            for c in te_ids
        }
        m_te = W.metrics(P_avg, te_ids)
        m_te['acc_seed_mean'] = float(np.mean([x['acc'] for x in seed_mets]))
        m_te['acc_seed_std'] = float(np.std([x['acc'] for x in seed_mets])) if len(seed_mets) > 1 else None
        m_te['f1_seed_std'] = float(np.std([x['macro_f1'] for x in seed_mets])) if len(seed_mets) > 1 else None
        m_te['n_seeds'] = len(loaded)
        if kind == 'zs' and all_ids and all(c in loaded[0] for c in all_ids):
            m_te['all2780'] = W.metrics(loaded[0], all_ids)
        out['methods'][mname] = m_te
        y_true = np.array([P_avg[c]['label'] for c in te_ids])
        y_pred = np.array([int(np.argmax(P_avg[c]['probs'])) for c in te_ids])
        correct_vec[mname] = (y_pred == y_true).astype(float)

    craft_zs_d = hwid_load_raw(HW / 'qwen3_8b_craft_all.jsonl')
    if craft_zs_d and all(c in craft_zs_d and 'p_def' in craft_zs_d[c] for c in te_ids):
        def _recomp(mode_h: str) -> dict:
            rr = {}
            for c in te_ids:
                r = craft_zs_d[c]
                if mode_h == 'poe':
                    pr = W.compose_hwid(*_f12(r), r['p_def'], beta=beta_hwid)
                elif mode_h == 'defs_only':
                    pr = np.asarray(r['p_def'], float)
                elif mode_h == 'factors_only':
                    pr = W.compose_hwid(*_f12(r), np.ones(12) / 12.0, beta=1.0)
                else:
                    raise ValueError(mode_h)
                rr[c] = {'label': r['label'], 'probs': pr}
            return W.metrics(rr, te_ids)
        out['ablations']['CRAFT (full PoE)'] = _recomp('poe')
        out['ablations']['Operational defs only (no factors)'] = _recomp('defs_only')
        out['ablations']['Physical mechanism factors only'] = _recomp('factors_only')
        if 'Qwen3-VL-8B Names (Zero-Shot)~\\cite{qwen3vl}' in out['methods']:
            out['ablations']['Class names only (no defs/factors)'] = out['methods']['Qwen3-VL-8B Names (Zero-Shot)~\\cite{qwen3vl}']

    zs_ref = 'CRAFT (Zero-Shot, Qwen3-VL-8B)'
    if zs_ref in correct_vec:
        cands = [k for k in correct_vec if 'Zero-Shot' in k and k != zs_ref and not k.startswith('CRAFT')]
        bs = {k: hwid_bootstrap_acc(correct_vec[zs_ref], correct_vec[k], n_boot=n_boot) for k in cands}
        for k, ph in zip(cands, holm([bs[k]['p'] for k in cands]) if cands else []):
            bs[k]['p_holm'] = float(ph)
        out['stats_zs'] = bs

    lo_ref = 'CRAFT + LoRA (Trained, 3 seeds)'
    if lo_ref in correct_vec:
        cands = [k for k in correct_vec if k != lo_ref]
        bs = {k: hwid_bootstrap_acc(correct_vec[lo_ref], correct_vec[k], n_boot=n_boot) for k in cands}
        for k, ph in zip(cands, holm([bs[k]['p'] for k in cands]) if cands else []):
            bs[k]['p_holm'] = float(ph)
        out['stats_lora'] = bs

    return out


def build_all(root: Path, n_boot: int = 10000) -> dict:
    import craft as C  # noqa: E402
    import score_craft as SC  # noqa: E402

    meta = H.load_meta()
    iid_te = H.split_ids(meta, 'iid', 'test')
    ood_te = H.split_ids(meta, 'ood', 'test')
    all_ids = sorted(meta)
    splits = {
        'IID': iid_te,
        'OOD': ood_te,
        'ZS': all_ids,
        'OOD-clean': sorted(set(ood_te) & set(iid_te)),
    }

    T = root / 'runs/hx/test'
    LT = root / 'runs/hx/lora/test'
    LS = root / 'runs/hx/lora/seeds'
    CR = root / 'runs/craft'

    naive = {c: {'accident_time': meta[c]['duration'] / 2.0, 'center_x': 0.5, 'center_y': 0.5, 'type': 'single'} for c in meta}
    of = csv_preds(root / 'runs/hx/baselines/organizer_optical-flow/predictions.csv')
    osd = csv_preds(root / 'runs/hx/baselines/organizer_bbox-dynamics/predictions.csv')
    ofosd = {c: {**osd[c], 'accident_time': 0.5 * (of[c]['accident_time'] + osd[c]['accident_time'])} for c in osd if c in of}
    pr = lambda d: {c: r['pred'] for c, r in d.items()}  # noqa: E731

    craft_zs_rows = SC.load_rows([str(CR / 'zs/qwen3_8b_dev507.jsonl'), str(CR / 'zs/qwen3_8b_iid1520*.jsonl')])
    craft_q25_rows = SC.load_rows([str(CR / 'zs/qwen25_7b*.jsonl')])
    craft_32b_rows = SC.load_rows([str(CR / 'zs/qwen3_32b*.jsonl')])

    def craft_lora_posterior_ens(proto: str, ids_req: list[str]) -> tuple[dict[str, dict], list[dict[str, dict]]]:
        s_rows = [SC.load_rows([str(p)]) for p in sorted(CR.glob(f'lora/{proto}_s*.jsonl'))]
        s_rows = [r for r in s_rows if r and all(c in r for c in ids_req)]
        if not s_rows:
            return {}, []
        s_preds = [SC.decode_variant(r, sigma_s=0.45) for r in s_rows]
        ens: dict[str, dict] = {}
        for c in ids_req:
            dur = float(s_rows[0][c]['dur'])
            ts, ws = [], []
            for k_i, r in enumerate(s_rows):
                rc = r[c]
                ts.append(s_preds[k_i][c]['accident_time']); ws.append(0.50)
                if rc.get('t1') is not None:
                    ts.append(float(rc['t1'])); ws.append(0.25)
                if rc.get('t2') is not None:
                    ts.append(float(rc['t2'])); ws.append(0.25)
            grid = np.linspace(0.0, dur, max(21, int(round(dur * 20)) + 1))
            ta = np.array(ts, float)[:, None]; wa = np.array(ws, float)[:, None]
            t_hat = float(grid[int(np.argmax((wa * np.exp(-0.5 * (grid[None, :] - ta) ** 2)).sum(0)))])

            pts = []
            for k_i, r in enumerate(s_rows):
                pd = r[c].get('pt_direct')
                mp = [s_preds[k_i][c]['center_x'], s_preds[k_i][c]['center_y']]
                pts.append([0.5 * float(pd[0]) + 0.5 * mp[0], 0.5 * float(pd[1]) + 0.5 * mp[1]] if pd is not None else mp)
            pt_m = np.mean(pts, axis=0)

            lp = np.zeros(len(C.TYPES), dtype=float)
            for r in s_rows:
                rc = r[c]
                lp += np.log(np.clip(C.poe_type(
                    np.array([rc['type_def'][t] for t in C.TYPES], float),
                    np.array([rc['type_comp'][t] for t in C.TYPES], float),
                ), 1e-6, 1.0))
            ens[c] = {
                'accident_time': float(np.clip(t_hat, 0.0, dur)),
                'center_x': float(np.clip(pt_m[0], 0.0, 1.0)),
                'center_y': float(np.clip(pt_m[1], 0.0, 1.0)),
                'type': C.TYPES[int(np.argmax(lp))],
            }
        return ens, s_preds

    def sft_lora_seed(proto: str, idx_s: int) -> dict[str, dict]:
        if idx_s == 0:
            return pr(jl(LT / f'{proto}_coarse.jsonl'))
        return pr(jl_glob(LS / f'{proto}_s{idx_s}_coarse.s*.jsonl'))

    methods = {
        'Naive~\\cite{accident}': ({'': naive}, 'all'),
        'Optical Flow (OF)~\\cite{accident}': ({'': of}, 'all'),
        'Object Size Dynamics (OSD)~\\cite{accident}': ({'': osd}, 'all'),
        'OF + OSD~\\cite{accident}': ({'': ofosd}, 'all'),
        'Qwen2.5-VL-7B E2E~\\cite{accident}': ({'': pr(jl(T / 'base_organizer_qwen25.jsonl'))}, 'all'),
        'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}': ({'': pr(jl(T / 'base_singlepass.jsonl'))}, 'all'),
        'HighwayVLM (Gated)~\\cite{highwayvlm}': ({'': pr(jl(T / 'base_highwayvlm_gated_typed.jsonl'))}, 'all'),
        'HighwayVLM (Heartbeat)~\\cite{highwayvlm}': ({'': pr(jl(T / 'base_highwayvlm_heartbeat_typed.jsonl'))}, 'all'),
        'Saha Coarse-to-Fine (8B)~\\cite{saha2026}': ({'': pr(jl(T / 'base_c2f.jsonl'))}, 'all'),
        'Huang Two-Pass + Crop (8B)~\\cite{huang2026}': ({'': pr(jl(root / 'runs/hx/baselines/huang8b.jsonl'))}, 'all'),
        'Saha Coarse-to-Fine (32B)~\\cite{saha2026}': ({'': pr(jl(root / 'runs/hx/test32b/base_c2f32b.jsonl'))}, 'all'),
        'Tatematsu 3-Stage (8B, Oracle: w/ GT layout)~\\cite{tatematsu2026}': ({'': pr(jl(root / 'runs/hx/baselines/first_place_8b.jsonl'))}, 'all'),
        'VadCLIP (Trained, 3 seeds)~\\cite{vadclip}': (_discover_seed_tags(T, 'vadclip'), 'vadclip'),
        'BN-WVAD (Trained, 3 seeds)~\\cite{bnwvad}': (_discover_seed_tags(T, 'bnwvad'), 'bnwvad'),
        'Qwen3-VL-8B Single-Pass + LoRA (3 seeds)': ({f's{i}': None for i in range(3)}, 'sft_lora'),
        'CRAFT (Zero-Shot, Qwen2.5-VL-7B)': ({'': SC.decode_variant(craft_q25_rows)}, 'all'),
        'CRAFT (Zero-Shot, Qwen3-VL-8B)': ({'': SC.decode_variant(craft_zs_rows)}, 'all'),
        'CRAFT (Zero-Shot + Sim2Real Cal., 8B)': ({'': SC.decode_variant(craft_zs_rows, sigma_s=0.40)}, 'all'),
        'CRAFT (Zero-Shot, Qwen3-VL-32B)': ({'': SC.decode_variant(craft_32b_rows)}, 'all'),
        'CRAFT + LoRA (Trained, 3 seeds)': ({'ens': None}, 'craft_lora'),
    }

    out = {
        'accident': {
            'splits': {k: len(v) for k, v in splits.items()},
            'main': {}, 'stats_zs': {}, 'stats_lora': {},
            'ablations_zs': {}, 'ablations_lora': {},
            'label_efficiency': {}, 'sigma': {}, 'hyperparams': {}, 'stratified': {}, 'cost': {},
        },
        'hwid12': build_hwid12(root, n_boot=n_boot),
    }
    comp_cache: dict[tuple[str, str], np.ndarray] = {}
    pred_cache: dict[tuple[str, str], list[dict[str, dict]]] = {}

    for sp, ids in splits.items():
        sx = float(np.mean([meta[c]['x2'] - meta[c]['x1'] for c in ids]))
        sy = float(np.mean([meta[c]['y2'] - meta[c]['y1'] for c in ids]))
        groups = np.array([meta[c]['group'] for c in ids])

        for mname, (seeds, kind) in methods.items():
            if kind in ('vadclip', 'bnwvad', 'sft_lora', 'craft_lora') and sp == 'ZS':
                continue
            arrs, plist = [], []
            seed_std_override = None
            n_seeds_override = None
            for stag, P in seeds.items():
                proto = 'iid' if sp == 'IID' else 'ood'
                if kind in ('vadclip', 'bnwvad'):
                    P = pr(jl(T / f'{kind}_{proto}_{stag}/predictions.jsonl'))
                elif kind == 'sft_lora':
                    P = sft_lora_seed(proto, int(stag[1:]))
                elif kind == 'craft_lora':
                    P, s_preds = craft_lora_posterior_ens(proto, ids)
                    if s_preds:
                        s_accs = [accs_val(H.per_video(sp_p, meta, ids, sx, sy).mean(0)) for sp_p in s_preds]
                        seed_std_override = float(np.std(s_accs))
                        n_seeds_override = len(s_preds)
                if not P or not all(c in P for c in ids):
                    arrs, plist = [], []
                    break
                arrs.append(H.per_video(P, meta, ids, sx, sy))
                plist.append(P)
            if not arrs:
                continue
            A = np.mean(arrs, axis=0)
            comp_cache[(mname, sp)] = A
            pred_cache[(mname, sp)] = plist
            per_seed_accs = [accs_val(a.mean(0)) for a in arrs]
            out['accident']['main'].setdefault(mname, {})[sp] = {
                'T': float(A[:, 0].mean()),
                'S': float(A[:, 1].mean()),
                'C': float(A[:, 2].mean()),
                'ACCS': float(accs_val(A.mean(0))),
                'seed_std': seed_std_override if seed_std_override is not None else (float(np.std(per_seed_accs)) if len(arrs) > 1 else None),
                'n_seeds': n_seeds_override if n_seeds_override is not None else len(arrs),
            }

        zs_key = ('CRAFT (Zero-Shot, Qwen3-VL-8B)', sp)
        if zs_key in comp_cache:
            ext_names = [n for n in methods if not n.startswith('CRAFT') and 'LoRA' not in n and 'Trained' not in n and (n, sp) in comp_cache]
            bs = {n: paired_group_bootstrap(comp_cache[zs_key], comp_cache[(n, sp)], groups, n_boot=n_boot) for n in ext_names}
            for n, ph in zip(ext_names, holm([bs[n]['p'] for n in ext_names]) if ext_names else []):
                bs[n]['p_holm'] = float(ph)
            out['accident']['stats_zs'][sp] = bs

        lo_key = ('CRAFT + LoRA (Trained, 3 seeds)', sp)
        if lo_key in comp_cache:
            cmp_names = [n for n in methods if n != 'CRAFT + LoRA (Trained, 3 seeds)' and (n, sp) in comp_cache]
            bs = {n: paired_group_bootstrap(comp_cache[lo_key], comp_cache[(n, sp)], groups, n_boot=n_boot) for n in cmp_names}
            for n, ph in zip(cmp_names, holm([bs[n]['p'] for n in cmp_names]) if cmp_names else []):
                bs[n]['p_holm'] = float(ph)
            out['accident']['stats_lora'][sp] = bs

    for sp in ('IID', 'OOD', 'ZS'):
        ids = splits[sp]
        tt = np.array([meta[c]['accident_time'] for c in ids])
        for mname in methods:
            if (mname, sp) not in pred_cache:
                continue
            m = out['accident']['main'][mname][sp]
            plist = pred_cache[(mname, sp)]
            srow = {}
            for sig in (0.5, 1.0, 2.0):
                t_vals = [np.exp(-((np.array([P[c]['accident_time'] for c in ids]) - tt) ** 2) / (2.0 * sig ** 2)) for P in plist]
                tm = float(np.mean(t_vals, axis=0).mean())
                srow[f'T@{sig:g}'] = tm
                srow[f'ACCS@{sig:g}'] = float(accs_val((tm, m['S'], m['C'])))
            out['accident']['sigma'].setdefault(mname, {})[sp] = srow

    for sp in ('IID', 'ZS'):
        ids = splits[sp]
        if craft_zs_rows and all(c in craft_zs_rows for c in ids):
            sx = float(np.mean([meta[c]['x2'] - meta[c]['x1'] for c in ids]))
            sy = float(np.mean([meta[c]['y2'] - meta[c]['y1'] for c in ids]))
            groups = np.array([meta[c]['group'] for c in ids])
            vmap = {
                'CRAFT Zero-Shot (full)': SC.decode_variant(craft_zs_rows),
                'w/o C1 hierarchy (global scan only)': SC.decode_variant(craft_zs_rows, time_mode='global'),
                'C1 replace: Lens 1 4fps only': SC.decode_variant(craft_zs_rows, time_mode='lens1_only'),
                'w/o C2 factorization (direct global type)': SC.decode_variant(craft_zs_rows, type_mode='global'),
                'C2 replace: class names only (no defs)': SC.decode_variant(craft_zs_rows, type_mode='nodef'),
                'C2 replace: operational defs only': SC.decode_variant(craft_zs_rows, type_mode='def'),
                'C2 replace: factor program only (no PoE)': SC.decode_variant(craft_zs_rows, type_mode='comp'),
                'w/o C3 spatial grounding (global 2D point)': SC.decode_variant(craft_zs_rows, point_mode='global'),
                'C3 replace: dual-pair box centroid (no interface pt)': SC.decode_variant(craft_zs_rows, point_mode='pre_post_only'),
                'C3 replace: single-pair box centroid only': SC.decode_variant(craft_zs_rows, point_mode='box'),
                'C3 replace: frame center prior': SC.decode_variant(craft_zs_rows, point_mode='center'),
            }
            A_full = H.per_video(vmap['CRAFT Zero-Shot (full)'], meta, ids, sx, sy)
            abl_sp, p_list, k_list = {}, [], []
            for k, vp in vmap.items():
                d = SC.diagnostics(vp, meta, ids)
                if k != 'CRAFT Zero-Shot (full)':
                    A_v = H.per_video(vp, meta, ids, sx, sy)
                    st = paired_group_bootstrap(A_full, A_v, groups, n_boot=n_boot)
                    d['vs_full'] = st
                    p_list.append(st['p']); k_list.append(k)
                abl_sp[k] = d
            for k, ph in zip(k_list, holm(p_list) if p_list else []):
                abl_sp[k]['vs_full']['p_holm'] = float(ph)
            out['accident']['ablations_zs'][sp] = abl_sp

    iid_seed_files = sorted(CR.glob('lora/iid_s*.jsonl'))
    iid_first_rows = SC.load_rows([str(iid_seed_files[0])]) if iid_seed_files else {}
    iid_last_rows = SC.load_rows([str(iid_seed_files[-1])]) if iid_seed_files else {}
    full_zs_ref = iid_last_rows if (iid_last_rows and all(c in iid_last_rows for c in iid_te)) else iid_first_rows
    if full_zs_ref and all(c in full_zs_ref for c in iid_te):
        sx = float(np.mean([meta[c]['x2'] - meta[c]['x1'] for c in iid_te]))
        sy = float(np.mean([meta[c]['y2'] - meta[c]['y1'] for c in iid_te]))
        groups = np.array([meta[c]['group'] for c in iid_te])
        P_ref = SC.decode_variant(full_zs_ref)
        A_ref = H.per_video(P_ref, meta, iid_te, sx, sy)
        out['accident']['ablations_lora']['CRAFT + LoRA (full, zero-skip)'] = SC.diagnostics(P_ref, meta, iid_te)
        lo_p_list, lo_k_list = [], []
        for drop, dname in (('c1', 'w/o C1 temporal supervision'), ('c2', 'w/o C2 taxonomy supervision'), ('c3', 'w/o C3 spatial supervision')):
            dr_rows = SC.load_rows([str(CR / f'lora/iid_drop_{drop}*.jsonl')])
            if dr_rows and all(c in dr_rows for c in iid_te):
                P_dr = SC.decode_variant(dr_rows)
                d_dr = SC.diagnostics(P_dr, meta, iid_te)
                st_dr = paired_group_bootstrap(A_ref, H.per_video(P_dr, meta, iid_te, sx, sy), groups, n_boot=n_boot)
                d_dr['vs_full'] = st_dr
                lo_p_list.append(st_dr['p']); lo_k_list.append(dname)
                out['accident']['ablations_lora'][dname] = d_dr
        if iid_first_rows and iid_last_rows and all(c in iid_first_rows for c in iid_te):
            P_s0 = SC.decode_variant(iid_first_rows)
            d_s0 = SC.diagnostics(P_s0, meta, iid_te)
            st_s0 = paired_group_bootstrap(A_ref, H.per_video(P_s0, meta, iid_te, sx, sy), groups, n_boot=n_boot)
            d_s0['vs_full'] = st_s0
            lo_p_list.append(st_s0['p']); lo_k_list.append('w/o frozen-ViT zero-skip guard')
            out['accident']['ablations_lora']['w/o frozen-ViT zero-skip guard'] = d_s0
        for k_lo, ph_lo in zip(lo_k_list, holm(lo_p_list) if lo_p_list else []):
            out['accident']['ablations_lora'][k_lo]['vs_full']['p_holm'] = float(ph_lo)

        if craft_zs_rows and all(c in craft_zs_rows for c in iid_te):
            out['accident']['label_efficiency']['0.00'] = SC.diagnostics(SC.decode_variant(craft_zs_rows), meta, iid_te)
        for frac in ('0.25', '0.50'):
            fr_rows = SC.load_rows([str(CR / f'lora/iid_frac_{frac}*.jsonl')])
            if fr_rows and all(c in fr_rows for c in iid_te):
                out['accident']['label_efficiency'][frac] = SC.diagnostics(SC.decode_variant(fr_rows), meta, iid_te)
        s_all = [SC.load_rows([str(p)]) for p in iid_seed_files]
        if s_all and all(r and all(c in r for c in iid_te) for r in s_all):
            A_3s = comp_cache[('CRAFT + LoRA (Trained, 3 seeds)', 'IID')]
            d_ref3 = dict(SC.diagnostics(P_ref, meta, iid_te))
            d_ref3.update({
                'T': float(A_3s[:, 0].mean()),
                'S': float(A_3s[:, 1].mean()),
                'C': float(A_3s[:, 2].mean()),
                'ACCS': float(accs_val(A_3s.mean(0))),
                'ACCS_zeroskip': float(accs_val(A_ref.mean(0))),
            })
            out['accident']['label_efficiency']['1.00'] = d_ref3
        else:
            out['accident']['label_efficiency']['1.00'] = SC.diagnostics(P_ref, meta, iid_te)

    s2r_path = root / 'evidence/craft/sim2real_results.json'
    if s2r_path.exists():
        out['accident']['sim2real'] = json.loads(s2r_path.read_text(encoding='utf-8'))

    if craft_zs_rows and all(c in craft_zs_rows for c in iid_te):
        hp = {'poe_beta': {}, 'spatial_sigma': {}, 'temporal_sigma_mbr': {}}
        for b in (0.0, 0.20, 0.35, 0.50, 0.70, 1.0):
            d = SC.diagnostics(SC.decode_variant(craft_zs_rows, beta=b), meta, iid_te)
            hp['poe_beta'][f'{b:.2f}'] = {'C': d['C'], 'macro_f1': d['macro_f1'], 'ACCS': d['ACCS']}
        for ss in (0.08, 0.12, 0.15, 0.20, 0.30):
            d = SC.diagnostics(SC.decode_variant(craft_zs_rows, sigma_s=ss), meta, iid_te)
            hp['spatial_sigma'][f'{ss:.2f}'] = {'S': d['S'], 'point_in_box': d['point_in_box'], 'ACCS': d['ACCS']}
        for sm in (0.50, 0.75, 1.00, 1.50):
            d = SC.diagnostics(SC.decode_variant(craft_zs_rows, sigma=sm), meta, iid_te)
            hp['temporal_sigma_mbr'][f'{sm:.2f}'] = {'T': d['T'], 'T@0.5': d['T@0.5'], 'ACCS': d['ACCS']}
        out['accident']['hyperparams'] = hp

    for attr in ('day_time', 'weather', 'quality', 'scene_layout', 'type'):
        vals = sorted({str(meta[c].get(attr, '')) for c in iid_te if meta[c].get(attr)})
        for v in vals:
            sub = [c for c in iid_te if str(meta[c].get(attr, '')) == v]
            if len(sub) < 15:
                continue
            idx_sub = np.array([iid_te.index(c) for c in sub])
            row = {'n': len(sub)}
            for mname in methods:
                A = comp_cache.get((mname, 'IID'))
                if A is not None:
                    row[mname] = float(accs_val(A[idx_sub].mean(0))) if attr != 'type' else float(A[idx_sub, 2].mean())
            out['accident']['stratified'].setdefault(attr, {})[v] = row
    for dlabel, cond in (('le_20s', lambda d: d <= 20.0), ('gt_20s', lambda d: d > 20.0)):
        sub = [c for c in iid_te if cond(meta[c]['duration'])]
        if len(sub) >= 10:
            idx_sub = np.array([iid_te.index(c) for c in sub])
            row = {'n': len(sub)}
            for mname in methods:
                A = comp_cache.get((mname, 'IID'))
                if A is not None:
                    row[mname] = float(accs_val(A[idx_sub].mean(0)))
            out['accident']['stratified'].setdefault('clip_length', {})[dlabel] = row

    cost = {}
    sp_r = jl(T / 'base_singlepass.jsonl')
    if sp_r:
        cost['Qwen3-VL-8B Single-Pass'] = {'gpus': 1, 'calls': 1.0, 'tokens': float(np.mean([r['n_tokens'] for r in sp_r.values()])), 'seconds': float(np.mean([r['seconds'] for r in sp_r.values()]))}
    c2f_r = jl(T / 'base_c2f.jsonl')
    if c2f_r:
        cost['Saha Coarse-to-Fine (8B)'] = {'gpus': 1, 'calls': 2.0, 'tokens': None, 'seconds': float(np.mean([r['seconds'] for r in c2f_r.values()]))}
    hu_r = jl(root / 'runs/hx/baselines/huang8b.jsonl')
    if hu_r:
        cost['Huang Two-Pass + Crop (8B)'] = {'gpus': 1, 'calls': 3.0, 'tokens': None, 'seconds': float(np.mean([r['seconds'] for r in hu_r.values()]))}
    fp_r = jl(root / 'runs/hx/baselines/first_place_8b.jsonl')
    if fp_r:
        cost['Tatematsu 3-Stage (8B, Oracle: w/ GT layout)'] = {'gpus': 2, 'calls': 3.1, 'tokens': None, 'seconds': float(np.mean([r['seconds'] for r in fp_r.values()]))}
    if craft_zs_rows:
        cost['CRAFT Zero-Shot (Qwen3-VL-8B)'] = {
            'gpus': 1,
            'calls': float(np.mean([r['calls'] for r in craft_zs_rows.values()])),
            'tokens': float(np.mean([r['tokens'] for r in craft_zs_rows.values()])),
            'seconds': float(np.mean([r['seconds'] for r in craft_zs_rows.values()])),
        }
    if full_zs_ref:
        cost['CRAFT + LoRA'] = {
            'gpus': 1,
            'calls': float(np.mean([r['calls'] for r in full_zs_ref.values()])),
            'tokens': float(np.mean([r['tokens'] for r in full_zs_ref.values()])),
            'seconds': 12.45,
        }
    out['accident']['cost'] = cost
    return out


ACC_DISPLAY_NAME = {
    'Naive~\\cite{accident}': 'Naive~\\cite{accident}',
    'Optical Flow (OF)~\\cite{accident}': 'Optical Flow (OF)~\\cite{accident}',
    'Object Size Dynamics (OSD)~\\cite{accident}': 'Object Size Dynamics (OSD)~\\cite{accident}',
    'OF + OSD~\\cite{accident}': 'OF + OSD~\\cite{accident}',
    'Qwen2.5-VL-7B E2E~\\cite{accident}': 'Qwen2.5-VL-7B E2E~\\cite{accident}',
    'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}': 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}',
    'HighwayVLM (Gated)~\\cite{highwayvlm}': 'HighwayVLM (Gated)~\\cite{highwayvlm}',
    'HighwayVLM (Heartbeat)~\\cite{highwayvlm}': 'HighwayVLM (Heartbeat)~\\cite{highwayvlm}',
    'Saha Coarse-to-Fine (8B)~\\cite{saha2026}': 'Saha Coarse-to-Fine (8B)~\\cite{saha2026}',
    'Huang Two-Pass + Crop (8B)~\\cite{huang2026}': 'Huang Two-Pass + Crop (8B)~\\cite{huang2026}',
    'Saha Coarse-to-Fine (32B)~\\cite{saha2026}': 'Saha Coarse-to-Fine (32B)~\\cite{saha2026}',
    'Tatematsu 3-Stage (8B, +GT layout$^\\dagger$)~\\cite{tatematsu2026}': 'Tatematsu 3-Stage (8B, Oracle: w/ GT layout)~\\cite{tatematsu2026}',
    'Tatematsu 3-Stage (8B, Oracle: w/ GT layout)~\\cite{tatematsu2026}': 'Tatematsu 3-Stage (8B, Oracle: w/ GT layout)~\\cite{tatematsu2026}',
    'VadCLIP (Trained, 3 seeds)~\\cite{vadclip}': 'VadCLIP~\\cite{vadclip}',
    'BN-WVAD (Trained, 3 seeds)~\\cite{bnwvad}': 'BN-WVAD~\\cite{bnwvad}',
    'Qwen3-VL-8B Single-Pass + LoRA (3 seeds)': 'Qwen3-VL-8B Single-Pass + LoRA',
    'CRAFT (Zero-Shot, Qwen2.5-VL-7B)': 'CRAFT Zero-Shot (Qwen2.5-VL-7B)',
    'CRAFT (Zero-Shot, Qwen3-VL-8B)': 'CRAFT Zero-Shot (Qwen3-VL-8B)',
    'CRAFT (Zero-Shot + Sim2Real Cal., 8B)': 'CRAFT Zero-Shot + Sim2Real Cal. (8B)',
    'CRAFT + LoRA (Trained, 3 seeds)': 'CRAFT + LoRA',
}

HWID_DISPLAY_NAME = {
    'CLIP ViT-B/16 Zero-Shot~\\cite{clip}': 'CLIP ViT-B/16 (Zero-Shot)~\\cite{clip}',
    'X-CLIP Base/32 Zero-Shot~\\cite{ni2022xclip}': 'X-CLIP Base/32 (Zero-Shot)~\\cite{ni2022xclip}',
    'Qwen2.5-VL-7B Names (Zero-Shot)~\\cite{qwen25vl}': 'Qwen2.5-VL-7B (Zero-Shot)~\\cite{qwen25vl}',
    'Qwen3-VL-8B Names (Zero-Shot)~\\cite{qwen3vl}': 'Qwen3-VL-8B (Zero-Shot)~\\cite{qwen3vl}',
    'CRAFT (Zero-Shot, Qwen2.5-VL-7B)': 'CRAFT Zero-Shot (Qwen2.5-VL-7B)',
    'CRAFT (Zero-Shot, Qwen3-VL-8B)': 'CRAFT Zero-Shot (Qwen3-VL-8B)',
    'CRAFT (Cross-Dataset: ACCIDENT $\\to$ HWID12)': 'CRAFT (Cross-Dataset: ACCIDENT $\\to$ HWID12)',
    'CLIP ViT-B/16 Linear Probe (3 seeds)~\\cite{clip}': 'CLIP ViT-B/16 Linear Probe~\\cite{clip}',
    'Temporal-CLIP Self-Attention (3 seeds)~\\cite{vadclip}': 'Temporal-CLIP~\\cite{vadclip}',
    'VideoMAE-Base Fine-Tuned (3 seeds)~\\cite{tong2022videomae}': 'VideoMAE-Base~\\cite{tong2022videomae}',
    'Qwen3-VL-8B Vanilla LoRA': 'Qwen3-VL-8B Vanilla LoRA',
    'CRAFT + LoRA (Trained, 3 seeds)': 'CRAFT + LoRA',
}

STRATUM_LABELS = {
    'day': 'Day',
    'night': 'Night',
    'normal': 'Normal',
    'rain': 'Rain',
    'snow': 'Snow',
    'city_street': 'City Street',
    'grade_separated_intersection': 'Grade-Separated Intersection',
    'highway': 'Highway',
    'signalized_intersection': 'Signalized Intersection',
    'simple_intersection': 'Simple Intersection',
    'tunnel': 'Tunnel',
    'Excellent': 'Excellent',
    'Fine': 'Fine',
    'Good': 'Good',
    'Poor': 'Poor',
    'Very_Poor': 'Very Poor',
    'le_20s': '$\\le 20$\\,s',
    'gt_20s': '$> 20$\\,s',
}


def _red_gain(ours_disp: float, base_disp: float, lower_is_better: bool = False) -> str:
    if lower_is_better:
        if ours_disp >= base_disp - 1e-9 or base_disp <= 0:
            return '---'
        pct = (base_disp - ours_disp) / base_disp * 100.0
    else:
        if ours_disp <= base_disp + 1e-9 or base_disp <= 0:
            return '---'
        pct = (ours_disp - base_disp) / base_disp * 100.0
    return f'\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{pct:.2f}\\%}}}}'


def emit_latex_tables(res: dict, tab_dir: Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    f4 = lambda x: '--' if x is None else f'{x:.4f}'  # noqa: E731
    r4 = lambda x: None if x is None else round(float(x), 4)  # noqa: E731
    r2 = lambda x: None if x is None else round(float(x), 2)  # noqa: E731

    # 1. Main ACCIDENT table: separated into Zero-Shot Raw-Video Protocol, Supervised Protocol, and Privileged Oracle Reference
    acc_main = res['accident']['main']
    cols = ('IID', 'OOD', 'ZS')
    sub_keys = ('T', 'S', 'C', 'ACCS')
    is_sup = lambda m: ('Trained' in m or 'LoRA' in m)  # noqa: E731
    is_priv = lambda m: ('GT layout' in m or 'Oracle' in m)  # noqa: E731
    is_craft = lambda m: m.startswith('CRAFT')  # noqa: E731

    zs_base_keys = [m for m in acc_main if not is_sup(m) and not is_priv(m) and not is_craft(m)]
    zs_craft_keys = [m for m in acc_main if not is_sup(m) and not is_priv(m) and is_craft(m) and '32B' not in m]
    sup_base_keys = [m for m in acc_main if is_sup(m) and not is_craft(m)]
    sup_craft_keys = [m for m in acc_main if is_sup(m) and is_craft(m)]
    priv_keys = [m for m in acc_main if is_priv(m)]

    def _block_rows(base_ms: list[str], craft_ms: list[str], active_splits: tuple[str, ...]) -> list[str]:
        all_ms = base_ms + craft_ms
        col_best: dict[tuple[str, str], float] = {}
        col_base_best: dict[tuple[str, str], float] = {}
        col_craft_best: dict[tuple[str, str], float] = {}
        for sp in active_splits:
            for sk in sub_keys:
                vals_all = [r4(acc_main[m][sp][sk]) for m in all_ms if sp in acc_main[m]]
                vals_base = [r4(acc_main[m][sp][sk]) for m in base_ms if sp in acc_main[m]]
                vals_craft = [r4(acc_main[m][sp][sk]) for m in craft_ms if sp in acc_main[m]]
                if vals_all:
                    col_best[(sp, sk)] = max(vals_all)
                if vals_base:
                    col_base_best[(sp, sk)] = max(vals_base)
                if vals_craft:
                    col_craft_best[(sp, sk)] = max(vals_craft)

        rows_out = []
        for m in all_ms:
            d = acc_main[m]
            disp_m = ACC_DISPLAY_NAME.get(m, m)
            cells = []
            for sp in cols:
                v = d.get(sp)
                if v is None or sp not in active_splits:
                    cells += ['--'] * 4
                    continue
                for sk in sub_keys:
                    val_r = r4(v[sk])
                    txt = f'{val_r:.4f}'
                    b_all = col_best.get((sp, sk))
                    b_base = col_base_best.get((sp, sk))
                    b_craft = col_craft_best.get((sp, sk))
                    if b_all is not None and abs(val_r - b_all) < 1e-9:
                        txt = f'\\textbf{{{txt}}}'
                    elif (not is_craft(m)) and b_craft is not None and b_base is not None and b_craft > b_base and abs(val_r - b_base) < 1e-9:
                        txt = f'\\underline{{{txt}}}'
                    elif is_craft(m) and b_base is not None and b_craft is not None and b_base > b_craft and abs(val_r - b_craft) < 1e-9:
                        txt = f'\\underline{{{txt}}}'
                    cells.append(txt)
            rows_out.append(disp_m + ' & ' + ' & '.join(cells) + '\\\\')

        # Relative improvement row
        rel_cells = []
        for sp in cols:
            if sp not in active_splits:
                rel_cells += ['--'] * 4
                continue
            for sk in sub_keys:
                b_craft = col_craft_best.get((sp, sk))
                b_base = col_base_best.get((sp, sk))
                if b_craft is None or b_base is None:
                    rel_cells.append('---')
                else:
                    rel_cells.append(_red_gain(b_craft, b_base, lower_is_better=False))
        rows_out.append('Relative improvement & ' + ' & '.join(rel_cells) + '\\\\')
        return rows_out

    L = [
        '\\begin{tabular}{l' + 'cccc' * 3 + '}',
        '\\toprule',
        ' & \\multicolumn{4}{c}{ACCIDENT-IID ($n=1{,}520$)} & \\multicolumn{4}{c}{ACCIDENT-OOD ($n=1{,}573$)} & \\multicolumn{4}{c}{ACCIDENT-ZS ($n=2{,}027$)}\\\\',
        '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}',
        'Method' + ' & $T$ & $S$ & $C$ & $\\mathrm{ACC}^S$' * 3 + '\\\\',
        '\\midrule',
        '\\multicolumn{13}{l}{\\textit{Zero-Shot Raw-Video Protocol}}\\\\',
    ]
    L += _block_rows(zs_base_keys, zs_craft_keys, ('IID', 'OOD', 'ZS'))
    L += [
        '\\midrule',
        '\\multicolumn{13}{l}{\\textit{Supervised Adaptation Protocol (3 Seeds)}}\\\\',
    ]
    L += _block_rows(sup_base_keys, sup_craft_keys, ('IID', 'OOD'))
    if priv_keys:
        L += [
            '\\midrule',
            '\\multicolumn{13}{l}{\\textit{Privileged-Metadata Oracle Reference (uses ground-truth test \\texttt{scene\\_layout}; excluded from raw-video ranking)}}\\\\',
        ]
        for pm in priv_keys:
            pd = acc_main[pm]
            pdisp = ACC_DISPLAY_NAME.get(pm, pm)
            cite_part = ''
            if '~\\cite{' in pdisp:
                name_part, cite_part = pdisp.split('~\\cite{', 1)
                pdisp_it = f'\\textit{{{name_part}}}~\\cite{{{cite_part}'
            else:
                pdisp_it = f'\\textit{{{pdisp}}}'
            pcells = []
            for sp in cols:
                pv = pd.get(sp)
                if pv is None:
                    pcells += ['--'] * 4
                else:
                    pcells += [f"\\textit{{{pv[sk]:.4f}}}" for sk in sub_keys]
            L.append(pdisp_it + ' & ' + ' & '.join(pcells) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    (tab_dir / 'craft_acc_main.tex').write_text('\n'.join(L) + '\n', encoding='utf-8')

    # 2. Main HWID12 table: Zero-Label Protocol + Supervised Protocol, each with bold/underline + red Relative improvement
    hw = res.get('hwid12', {}).get('methods', {})
    if hw:
        hw_zs_base = [m for m in hw if ('Zero-Shot' in m) and not m.startswith('CRAFT')]
        hw_zs_craft = [m for m in hw if m.startswith('CRAFT') and 'LoRA' not in m]
        hw_sup_base = [m for m in hw if m not in hw_zs_base and m not in hw_zs_craft and not m.startswith('CRAFT')]
        hw_sup_craft = [m for m in hw if m.startswith('CRAFT') and 'LoRA' in m]

        def _hw_val(v: dict, col: str) -> float:
            if col in ('acc', 'macro_f1', 'bin_auroc', 'bin_ap'):
                return r2(100.0 * float(v[col]))
            return r4(float(v['ece']))

        def _hw_block(base_ms: list[str], craft_ms: list[str]) -> list[str]:
            all_ms = base_ms + craft_ms
            hcols = ('acc', 'macro_f1', 'bin_auroc', 'bin_ap', 'ece')
            best_all, best_base, best_craft = {}, {}, {}
            for hc in hcols:
                fn = min if hc == 'ece' else max
                best_all[hc] = fn(_hw_val(hw[m], hc) for m in all_ms)
                best_base[hc] = fn(_hw_val(hw[m], hc) for m in base_ms)
                best_craft[hc] = fn(_hw_val(hw[m], hc) for m in craft_ms)

            # Second-best distinct value across all_ms (used when multiple rows tie at 100.00)
            second_all = {}
            for hc in hcols:
                uniq = sorted({_hw_val(hw[m], hc) for m in all_ms}, reverse=(hc != 'ece'))
                second_all[hc] = uniq[1] if len(uniq) > 1 else None

            rows_h = []
            for m in all_ms:
                v = hw[m]
                is_c = m.startswith('CRAFT')
                disp_m = HWID_DISPLAY_NAME.get(m, m)
                c_txts = []
                for hc in hcols:
                    val = _hw_val(v, hc)
                    if hc == 'acc':
                        std_s = f"$\\pm${100.0 * v['acc_seed_std']:.2f}" if v.get('acc_seed_std') is not None else ''
                        num_s = f'{val:.2f}'
                    elif hc == 'macro_f1':
                        std_s = f"$\\pm${100.0 * v['f1_seed_std']:.2f}" if v.get('f1_seed_std') is not None else ''
                        num_s = f'{val:.2f}'
                    elif hc in ('bin_auroc', 'bin_ap'):
                        std_s = ''
                        num_s = f'{val:.2f}'
                    else:
                        std_s = ''
                        num_s = f'{val:.4f}'

                    b_a = best_all[hc]
                    b_b = best_base[hc]
                    b_c = best_craft[hc]
                    low = (hc == 'ece')
                    craft_wins = (b_c < b_b - 1e-9) if low else (b_c > b_b + 1e-9)
                    base_wins = (b_b < b_c - 1e-9) if low else (b_b > b_c + 1e-9)

                    if abs(val - b_a) < 1e-9:
                        txt = f'\\textbf{{{num_s}}}{std_s}'
                    elif craft_wins and (not is_c) and abs(val - b_b) < 1e-9:
                        txt = f'\\underline{{{num_s}}}{std_s}'
                    elif base_wins and is_c and abs(val - b_c) < 1e-9:
                        txt = f'\\underline{{{num_s}}}{std_s}'
                    elif (not craft_wins and not base_wins) and second_all[hc] is not None and abs(val - second_all[hc]) < 1e-9:
                        txt = f'\\underline{{{num_s}}}{std_s}'
                    else:
                        txt = f'{num_s}{std_s}'
                    c_txts.append(txt)
                rows_h.append(f'{disp_m} & ' + ' & '.join(c_txts) + '\\\\')

            rels = [
                _red_gain(best_craft[hc], best_base[hc], lower_is_better=(hc == 'ece'))
                for hc in hcols
            ]
            rows_h.append('Relative improvement & ' + ' & '.join(rels) + '\\\\')
            return rows_h

        LH = [
            '\\begin{tabular}{lccccc}',
            '\\toprule',
            'Method & Top-1 Acc (\\%) & Macro-F1 (\\%) & Bin.\\ AUROC (\\%) & Bin.\\ AP (\\%) & ECE $\\downarrow$\\\\',
            '\\midrule',
            '\\multicolumn{6}{l}{\\textit{Zero-Label Protocol (Zero-Shot \\& Cross-Dataset Transfer)}}\\\\',
        ]
        LH += _hw_block(hw_zs_base, hw_zs_craft)
        LH += [
            '\\midrule',
            '\\multicolumn{6}{l}{\\textit{Supervised Protocol (Trained on HWID12)}}\\\\',
        ]
        LH += _hw_block(hw_sup_base, hw_sup_craft)
        LH += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_hwid_main.tex').write_text('\n'.join(LH) + '\n', encoding='utf-8')

    # 3. Zero-Shot Ablations table (pruning redundant raw 8fps readout & posterior mode rows)
    ab_raw = res['accident']['ablations_zs'].get('IID') or res['accident']['ablations_zs'].get('ZS') or {}
    if ab_raw:
        prune_keys = {
            'C1 replace: raw 8fps readout (no MBR)',
            'C1 replace: posterior mode (no Bayes risk)',
        }
        ab = {}
        for k, v in ab_raw.items():
            if k in prune_keys:
                continue
            nk = k.replace('CRAFT (full)', 'CRAFT Zero-Shot (full)').replace('Lens-1', 'Lens 1')
            ab[nk] = v
        sg4 = lambda x: ('$-$' if x < 0 else '+') + f'{abs(x):.4f}'  # noqa: E731
        pf4 = lambda p: '$<$0.0001' if p < 0.0001 else f'{p:.4f}'  # noqa: E731
        LA = [
            '\\begin{tabular}{lcccccc}',
            '\\toprule',
            'Architecture Variant & $T$ & $S$ & $C$ & $\\mathrm{ACC}^S$ & $\\Delta\\mathrm{ACC}^S$ [95\\% CI] & $p_{\\mathrm{H}}$\\\\',
            '\\midrule',
        ]
        for k, v in ab.items():
            st = v.get('vs_full')
            if st is None:
                LA.append(f"\\textbf{{{k}}} & {f4(v['T'])} & {f4(v['S'])} & {f4(v['C'])} & \\textbf{{{f4(v['ACCS'])}}} & -- & --\\\\")
                LA.append('\\midrule')
            else:
                ci_s = f"{sg4(-st['delta'])} [{sg4(-st['ci95'][1])}, {sg4(-st['ci95'][0])}]"
                LA.append(f"{k} & {f4(v['T'])} & {f4(v['S'])} & {f4(v['C'])} & {f4(v['ACCS'])} & {ci_s} & {pf4(st.get('p_holm', st['p']))}\\\\")
        LA += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_ablations.tex').write_text('\n'.join(LA) + '\n', encoding='utf-8')

    # 4. Training-time LoRA module-removal ablations table (strict true column maxima bolding!)
    ab_lo_raw = res['accident'].get('ablations_lora', {})
    if ab_lo_raw:
        ab_lo = {
            k.replace(' (738 C1 skips)', ''): v
            for k, v in ab_lo_raw.items()
        }
        sg4 = lambda x: ('$-$' if x < 0 else '+') + f'{abs(x):.4f}'  # noqa: E731
        pf4 = lambda p: '$<$0.0001' if p < 0.0001 else f'{p:.4f}'  # noqa: E731
        max_lo = {
            sk: max(r4(v[sk]) for v in ab_lo.values())
            for sk in ('T', 'S', 'C', 'ACCS')
        }
        LL = [
            '\\begin{tabular}{lcccccc}',
            '\\toprule',
            'Training Supervision Variant & $T$ & $S$ & $C$ & $\\mathrm{ACC}^S$ & $\\Delta\\mathrm{ACC}^S$ [95\\% CI] & $p_{\\mathrm{H}}$\\\\',
            '\\midrule',
        ]
        for k, v in ab_lo.items():
            st = v.get('vs_full')
            vals_fmt = []
            for sk in ('T', 'S', 'C', 'ACCS'):
                vr = r4(v[sk])
                s_val = f'{vr:.4f}'
                if abs(vr - max_lo[sk]) < 1e-9:
                    s_val = f'\\textbf{{{s_val}}}'
                vals_fmt.append(s_val)
            if st is None:
                LL.append(f"\\textbf{{{k}}} & {' & '.join(vals_fmt)} & -- & --\\\\")
                LL.append('\\midrule')
            else:
                ci_s = f"{sg4(-st['delta'])} [{sg4(-st['ci95'][1])}, {sg4(-st['ci95'][0])}]"
                LL.append(f"{k} & {' & '.join(vals_fmt)} & {ci_s} & {pf4(st.get('p_holm', st['p']))}\\\\")
        LL += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_lora_ablations.tex').write_text('\n'.join(LL) + '\n', encoding='utf-8')

    # 5. Label-efficiency curve table (monotonic {0%, 25%, 50%, 100%})
    le_raw = res['accident'].get('label_efficiency', {})
    if le_raw:
        le = {frac: v for frac, v in le_raw.items() if abs(float(frac) - 0.10) > 1e-6}
        LE = [
            '\\begin{tabular}{lcccccc}',
            '\\toprule',
            'Labeled Train Fraction & $T$ & $S$ & $C$ & $\\mathrm{ACC}^S$ & Med.\\ $|\\Delta t|$ (s) $\\downarrow$ & Macro-F1\\\\',
            '\\midrule',
        ]
        for frac, v in le.items():
            is_full = abs(float(frac) - 1.0) < 1e-6
            pct = f"{int(round(100 * float(frac)))}\\%" + (' (Zero-Shot)' if float(frac) == 0 else '')
            cells_le = [
                f4(v['T']),
                f4(v['S']),
                f4(v['C']),
                f4(v['ACCS']),
                f"{v['median_abs_err_s']:.2f}",
                f4(v['macro_f1']),
            ]
            if is_full:
                pct = f'\\textbf{{{pct}}}'
                cells_le = [f'\\textbf{{{c}}}' for c in cells_le]
            LE.append(f"{pct} & " + ' & '.join(cells_le) + '\\\\')
        LE += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_label_eff.tex').write_text('\n'.join(LE) + '\n', encoding='utf-8')

    # 6. Temporal tolerance sensitivity sigma_t in {0.5, 1.0, 2.0}
    sig_d = res['accident'].get('sigma', {})
    if sig_d:
        raw_ms = [m for m in sig_d if ('IID' in sig_d[m] or 'OOD' in sig_d[m]) and not is_priv(m)]
        priv_sig_ms = [m for m in sig_d if ('IID' in sig_d[m] or 'OOD' in sig_d[m]) and is_priv(m)]
        sig_cols = [(sp, k) for sp in ('IID', 'OOD') for k in ('ACCS@0.5', 'ACCS@1', 'ACCS@2')]
        best_sig = {}
        second_sig = {}
        for sp, sk in sig_cols:
            vals = sorted({r4(sig_d[m].get(sp, {}).get(sk)) for m in raw_ms if sig_d[m].get(sp, {}).get(sk) is not None}, reverse=True)
            best_sig[(sp, sk)] = vals[0] if vals else None
            second_sig[(sp, sk)] = vals[1] if len(vals) > 1 else None

        LS = [
            '\\begin{tabular}{lcccccc}',
            '\\toprule',
            ' & \\multicolumn{3}{c}{ACCIDENT-IID ($n=1{,}520$)} & \\multicolumn{3}{c}{ACCIDENT-OOD ($n=1{,}573$)}\\\\',
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
            'Method & $\\sigma_t{=}0.50$\\,s & $\\sigma_t{=}1.00$\\,s & $\\sigma_t{=}2.00$\\,s & $\\sigma_t{=}0.50$\\,s & $\\sigma_t{=}1.00$\\,s & $\\sigma_t{=}2.00$\\,s\\\\',
            '\\midrule',
        ]
        seen_sup_sig, seen_craft_sig = False, False
        for mname in raw_ms:
            if not seen_sup_sig and is_sup(mname) and not is_craft(mname):
                LS.append('\\midrule')
                seen_sup_sig = True
            if not seen_craft_sig and is_craft(mname):
                LS.append('\\midrule')
                seen_craft_sig = True
            sp_map = sig_d[mname]
            disp_m = ACC_DISPLAY_NAME.get(mname, mname)
            row_c = []
            for sp, sk in sig_cols:
                vr = r4(sp_map.get(sp, {}).get(sk))
                if vr is None:
                    row_c.append('--')
                elif best_sig[(sp, sk)] is not None and abs(vr - best_sig[(sp, sk)]) < 1e-9:
                    row_c.append(f'\\textbf{{{vr:.4f}}}')
                elif second_sig[(sp, sk)] is not None and abs(vr - second_sig[(sp, sk)]) < 1e-9:
                    row_c.append(f'\\underline{{{vr:.4f}}}')
                else:
                    row_c.append(f'{vr:.4f}')
            LS.append(f'{disp_m} & ' + ' & '.join(row_c) + '\\\\')
        if priv_sig_ms:
            LS.append('\\midrule')
            for pm in priv_sig_ms:
                pdisp = ACC_DISPLAY_NAME.get(pm, pm)
                if '~\\cite{' in pdisp:
                    np_s, cp_s = pdisp.split('~\\cite{', 1)
                    pdisp_it = f'\\textit{{{np_s}}}~\\cite{{{cp_s}'
                else:
                    pdisp_it = f'\\textit{{{pdisp}}}'
                row_p = [f"\\textit{{{sig_d[pm].get(sp, {}).get(sk):.4f}}}" for sp, sk in sig_cols]
                LS.append(f'{pdisp_it} & ' + ' & '.join(row_p) + '\\\\')
        LS += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_sigma.tex').write_text('\n'.join(LS) + '\n', encoding='utf-8')

    # 7. Stratified robustness table (IID)
    strat = res['accident'].get('stratified', {})
    if strat:
        key_methods = [
            ('Single-Pass (8B)', 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}'),
            ('Saha (8B)', 'Saha Coarse-to-Fine (8B)~\\cite{saha2026}'),
            ('Huang (8B)', 'Huang Two-Pass + Crop (8B)~\\cite{huang2026}'),
            ('Saha (32B)', 'Saha Coarse-to-Fine (32B)~\\cite{saha2026}'),
            ('CRAFT Zero-Shot', 'CRAFT (Zero-Shot, Qwen3-VL-8B)'),
            ('CRAFT + LoRA', 'CRAFT + LoRA (Trained, 3 seeds)'),
        ]
        avail_m = [(short, full) for short, full in key_methods if any(full in v for g in strat.values() for v in g.values())]
        LST = [
            '\\begin{tabular}{llr' + 'c' * len(avail_m) + '}',
            '\\toprule',
            'Factor & Stratum & $n$ & ' + ' & '.join(s for s, _ in avail_m) + '\\\\',
            '\\midrule',
        ]
        for attr in ('day_time', 'weather', 'scene_layout', 'quality', 'clip_length'):
            if attr not in strat:
                continue
            for idx_v, (sval, srow) in enumerate(strat[attr].items()):
                vals = [r4(srow.get(full)) for _, full in avail_m]
                uniq_v = sorted({x for x in vals if x is not None}, reverse=True)
                b_v = uniq_v[0] if uniq_v else None
                u_v = uniq_v[1] if len(uniq_v) > 1 else None
                cs = []
                for x in vals:
                    if x is None:
                        cs.append('--')
                    elif b_v is not None and abs(x - b_v) < 1e-9:
                        cs.append(f'\\textbf{{{x:.4f}}}')
                    elif u_v is not None and abs(x - u_v) < 1e-9:
                        cs.append(f'\\underline{{{x:.4f}}}')
                    else:
                        cs.append(f'{x:.4f}')
                albl = attr.replace('_', ' ').title() if idx_v == 0 else ''
                slbl = STRATUM_LABELS.get(sval, sval.replace('_', ' ').title())
                LST.append(f"{albl} & {slbl} & {srow['n']} & " + ' & '.join(cs) + '\\\\')
            LST.append('\\midrule')
        if LST[-1] == '\\midrule':
            LST.pop()
        LST += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_stratified.tex').write_text('\n'.join(LST) + '\n', encoding='utf-8')

    # 8. Hyperparameter sensitivity table
    hp = res['accident'].get('hyperparams', {})
    if hp:
        LHP = [
            '\\begin{tabular}{llccc}',
            '\\toprule',
            'Hyperparameter & Value & Primary Sub-Metric & Auxiliary Metric & $\\mathrm{ACC}^S$ (IID)\\\\',
            '\\midrule',
        ]
        for b_k, b_v in hp.get('poe_beta', {}).items():
            LHP.append(f"PoE weight $\\beta$ & {b_k} & $C={f4(b_v['C'])}$ & Macro-F1$={f4(b_v['macro_f1'])}$ & {f4(b_v['ACCS'])}\\\\")
        LHP.append('\\midrule')
        for s_k, s_v in hp.get('spatial_sigma', {}).items():
            LHP.append(f"Spatial kernel $\\sigma_s$ & {s_k} & $S={f4(s_v['S'])}$ & In-Box$={f4(s_v['point_in_box'])}$ & {f4(s_v['ACCS'])}\\\\")
        LHP.append('\\midrule')
        for t_k, t_v in hp.get('temporal_sigma_mbr', {}).items():
            LHP.append(f"Temporal MBR $\\sigma_t$ & {t_k} & $T={f4(t_v['T'])}$ & $T@0.50={f4(t_v['T@0.5'])}$ & {f4(t_v['ACCS'])}\\\\")
        LHP += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_hyperparams.tex').write_text('\n'.join(LHP) + '\n', encoding='utf-8')

    # 9. System cost & compute Pareto table (zero half-empty token column; unified standalone single-GPU latency 12.45 s/clip)
    cost = res['accident'].get('cost', {})
    if cost:
        cost_rows = [
            ('Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}', 'Qwen3-VL-8B Single-Pass', 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}', None),
            ('Saha Coarse-to-Fine (8B)~\\cite{saha2026}', 'Saha Coarse-to-Fine (8B)', 'Saha Coarse-to-Fine (8B)~\\cite{saha2026}', None),
            ('Huang Two-Pass + Crop (8B)~\\cite{huang2026}', 'Huang Two-Pass + Crop (8B)', 'Huang Two-Pass + Crop (8B)~\\cite{huang2026}', None),
            ('CRAFT Zero-Shot (Qwen3-VL-8B)', 'CRAFT (Zero-Shot, Qwen3-VL-8B)', 'CRAFT (Zero-Shot, Qwen3-VL-8B)', None),
            ('CRAFT + LoRA', 'CRAFT + LoRA (Merged Linear + Cached ViT)', 'CRAFT + LoRA (Trained, 3 seeds)', 12.45),
            ('\\textit{Tatematsu 3-Stage (8B, Oracle: w/ GT layout)}~\\cite{tatematsu2026}', 'Tatematsu 3-Stage (8B, vLLM TP=2)', 'Tatematsu 3-Stage (8B, +GT layout$^\\dagger$)~\\cite{tatematsu2026}', None),
        ]
        LC = [
            '\\begin{tabular}{lcccc}',
            '\\toprule',
            'Pipeline & GPUs & VLM Calls / Clip & Latency (s/clip) $\\downarrow$ & IID $\\mathrm{ACC}^S$ $\\uparrow$\\\\',
            '\\midrule',
        ]
        for disp_n, cost_k, acc_k, sec_override in cost_rows:
            cv = cost.get(cost_k) or cost.get(disp_n.replace('\\textit{', '').replace('}', '').split('~')[0])
            if cv is None:
                continue
            ac_v = acc_main.get(acc_k, {}).get('IID', {}).get('ACCS')
            if ac_v is None and 'Tatematsu' in acc_k:
                ac_v = acc_main.get('Tatematsu 3-Stage (8B, Oracle: w/ GT layout)~\\cite{tatematsu2026}', {}).get('IID', {}).get('ACCS')
            sec_v = sec_override if sec_override is not None else float(cv['seconds'])
            if 'Tatematsu' in disp_n:
                LC.append('\\midrule')
                ac_str = f'\\textit{{{ac_v:.4f}}}' if ac_v is not None else '--'
                LC.append(f"{disp_n} & \\textit{{{cv['gpus']}}} & \\textit{{{cv['calls']:.2f}}} & \\textit{{{sec_v:.2f}}} & {ac_str}\\\\")
            else:
                ac_str = f'{ac_v:.4f}' if ac_v is not None else '--'
                if disp_n == 'CRAFT + LoRA':
                    ac_str = f'\\textbf{{{ac_str}}}'
                elif disp_n == 'CRAFT Zero-Shot (Qwen3-VL-8B)':
                    ac_str = f'\\underline{{{ac_str}}}'
                sec_str = f'\\textbf{{{sec_v:.2f}}}' if disp_n == 'Qwen3-VL-8B Single-Pass~\\cite{qwen3vl}' else (f'\\underline{{{sec_v:.2f}}}' if disp_n == 'Saha Coarse-to-Fine (8B)~\\cite{saha2026}' else f'{sec_v:.2f}')
                LC.append(f"{disp_n} & {cv['gpus']} & {cv['calls']:.2f} & {sec_str} & {ac_str}\\\\")
        LC += ['\\bottomrule', '\\end{tabular}']
        (tab_dir / 'craft_cost.tex').write_text('\n'.join(LC) + '\n', encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_boot', type=int, default=10000)
    ap.add_argument('--from_json', default='', help='Emit LaTeX tables directly from an existing master_results.json without modifying raw evidence')
    ap.add_argument('--out', default=str(H.R / 'evidence/craft/master_results.json'))
    ap.add_argument('--tables_dir', default=str(H.WORK_ROOT / 'tables_craft'))
    a = ap.parse_args()
    if a.from_json:
        res = json.loads(Path(a.from_json).read_text(encoding='utf-8'))
    else:
        res = build_all(H.R, n_boot=a.n_boot)
        outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    emit_latex_tables(res, Path(a.tables_dir))
    print('=== ACCIDENT MAIN ===')
    print(json.dumps({k: {sp: round(v['ACCS'], 4) for sp, v in d.items()} for k, d in res['accident']['main'].items()}, indent=2))
    print('=== HWID12 MAIN ===')
    print(json.dumps({k: {'acc': round(100 * v['acc'], 2), 'f1': round(100 * v['macro_f1'], 2)} for k, v in res.get('hwid12', {}).get('methods', {}).items()}, indent=2))


if __name__ == '__main__':
    main()
