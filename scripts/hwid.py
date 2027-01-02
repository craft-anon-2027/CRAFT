"""HWID12 (highway incident clips, 12 classes) for CRAFT: metadata, split, prompts, VLM inference, metrics.

Data: data/hwid12/Video-Accident-Dataset/<class>/<clip>.mp4 (Kaggle landrykezebou/hwid12-highway-incidents-detection-dataset).
No official split: a fixed class-stratified 70/30 split (seed 0) is used for supervised runs; zero-shot runs are scored on
the test part and on all clips. Clips are read as up to 32 frames uniformly over the clip (640 px, native timestamps).
Prompts: 'names' (class names only) or 'defs' (operational definitions, the taxonomy grounding of CRAFT); the
answer is read from the option-letter probabilities (A-L).
Usage: hwid.py run --mode defs --ids <split.txt|all> --out x.jsonl [--shard i --nshard n]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402

ROOT = H.DATA_ROOT / 'hwid12/Video-Accident-Dataset'
CLASSES = ('collision_with_motorcycle', 'collision_with_stationary_object', 'drifting_or_skidding', 'fire_or_explosions',
           'head_on_collision', 'negative_samples', 'objects_falling', 'other_crash', 'pedestrian_hit', 'rear_collision',
           'rollover', 'side_collision')
NAMES = ('collision with a motorcycle', 'collision with a stationary object', 'drifting or skidding', 'fire or explosion',
         'head-on collision', 'no incident (normal traffic)', 'objects falling', 'other crash', 'pedestrian hit',
         'rear-end collision', 'rollover', 'side collision')
DEFS = ('a vehicle collides with a motorcycle, scooter or its rider',
        'a vehicle hits a stationary object such as a barrier, guardrail, pole, wall, sign, parked vehicle or debris',
        'a vehicle skids, drifts or spins out (loses traction) without a clear collision with another road user',
        'fire, smoke or an explosion at a vehicle or on the road',
        'two vehicles moving in opposite directions hit front to front',
        'normal traffic, nothing unusual happens',
        'cargo or objects fall from a vehicle onto the road',
        'a crash that fits none of the other categories (for example a multi-vehicle pile-up or an unclear collision)',
        'a vehicle hits a pedestrian',
        'two vehicles moving in the same direction, the front of one hits the rear of the other',
        'a vehicle overturns onto its side or roof',
        'a vehicle hits the side of another vehicle, or two vehicles side by side scrape each other')
LET = 'ABCDEFGHIJKL'

HWID_FACTORS_Q = {
    'family': (
        'This video is from a highway surveillance camera.\n'
        'Which broad incident family best matches this video?\n'
        'A) Normal uninterrupted highway traffic (no incident)\n'
        'B) Collision involving two or more motor vehicles\n'
        'C) Single motor vehicle losing control, overturning, or hitting a fixed roadside object\n'
        'D) Collision involving a vulnerable road user (motorcycle/scooter/rider or pedestrian)\n'
        'E) Non-collision hazard (vehicle fire/smoke/explosion or cargo/objects falling onto the road)\n'
        'Answer with the letter only.'
    ),
    'kinematics': (
        'This video is from a highway surveillance camera.\n'
        'Which physical contact or motion state best describes the primary event?\n'
        'A) Uninterrupted normal traffic flow with no abnormal contact or hazard\n'
        'B) Same-direction front-into-rear impact (a following vehicle strikes the rear of a lead vehicle)\n'
        'C) Opposite-direction front-into-front head-on impact\n'
        'D) Lateral side impact, lane-change sideswipe, or multi-vehicle pile-up\n'
        'E) Single vehicle striking a fixed stationary barrier, guardrail, pole, wall, or parked object\n'
        'F) Single vehicle skidding, drifting, spinning out, or overturning onto its side/roof without hitting another vehicle\n'
        'G) Impact with a motorcycle/pedestrian, vehicle fire/explosion, or objects falling onto the roadway\n'
        'Answer with the letter only.'
    ),
}
# Orthogonal (5-way family x 7-way contact/motion state) mapping for all 12 HWID12 classes
FAM_OF_CLASS = (3, 2, 2, 4, 1, 0, 4, 1, 3, 1, 2, 1)
KIN_OF_CLASS = (6, 4, 5, 6, 2, 0, 6, 3, 6, 1, 5, 3)
MECH_OF_CLASS = FAM_OF_CLASS


def compose_hwid(p_f1, p_f2, p_def, beta=0.20, p_lex=None, gamma=0.45, eps=1e-6):
    """Exact factorized kinematic PoE combining lexical/operational taxonomy experts with 5x7 kinematic factors."""
    p1 = np.clip(np.asarray(p_f1, float), eps, 1.0); p1 /= p1.sum()
    p2 = np.clip(np.asarray(p_f2, float), eps, 1.0); p2 /= p2.sum()
    pd = np.clip(np.asarray(p_def, float), eps, 1.0); pd /= pd.sum()
    if p_lex is not None:
        pl = np.clip(np.asarray(p_lex, float), eps, 1.0); pl /= pl.sum()
        pd = (pl ** gamma) * (pd ** (1.0 - gamma))
        pd /= pd.sum()
    if beta <= 1e-8:
        return pd
    if len(p1) == 2 and len(p2) == 5:  # legacy 2x5 coarse mechanism support for ablation files
        inc_m = p2[1:] / max(eps, p2[1:].sum())
        lk = np.array([p1[0] if k == 5 else p1[1] * inc_m[FAM_OF_CLASS[k] - 1] for k in range(12)], dtype=float)
    else:
        lk = np.array([np.sqrt(p1[FAM_OF_CLASS[k]] * p2[KIN_OF_CLASS[k]]) for k in range(12)], dtype=float)
    lk = np.clip(lk, eps, None); lk /= lk.sum()
    out = (pd ** (1.0 - beta)) * (lk ** beta)
    return out / out.sum()


def prompt(mode):
    head = 'This video is from a highway surveillance camera.\n'
    if mode == 'names':
        opts = '\n'.join(f'{LET[i]}) {NAMES[i]}' for i in range(12))
    else:
        opts = '\n'.join(f'{LET[i]}) {NAMES[i]}: {DEFS[i]}' for i in range(12))
    return head + 'Which of the following best describes what happens in the video?\n' + opts + '\nAnswer with the letter only.'


LIST = H.WORK_ROOT / 'hx/kg_hwid12.json'  # the dataset's full file list (Kaggle API), so the split does not depend on the download state


def load_items(present_only=False):
    names = [n for n, _ in json.load(open(LIST))] if LIST.exists() else         [str(p.relative_to(ROOT.parent)) for c in CLASSES for p in sorted((ROOT / c).glob('*.mp4'))]
    items = []
    for n in sorted(names):
        parts = Path(n).parts
        if len(parts) < 3 or parts[-2] not in CLASSES or not n.endswith('.mp4'):
            continue
        p = ROOT / parts[-2] / parts[-1]
        if present_only and not p.exists():
            continue
        items.append({'clip': p.stem, 'path': str(p), 'label': CLASSES.index(parts[-2])})
    return items


def split(items, seed=0, test_frac=0.3):
    rng = np.random.default_rng(seed); tr, te = [], []
    for k in range(12):
        cl = [it['clip'] for it in items if it['label'] == k]; cl = [cl[i] for i in rng.permutation(len(cl))]
        n = int(round(test_frac * len(cl))); te += cl[:n]; tr += cl[n:]
    return sorted(tr), sorted(te)


def frames(path, n=32, side=640):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    from vlm import read_frames
    idx = np.unique(np.linspace(0, max(0, nf - 1), min(n, max(2, nf))).round().astype(int))
    fr, got, _ = read_frames(path, idx, side)
    return fr, got, fps, nf


def _macro_f1(y, yh, k=12):
    f = []
    for c in range(k):
        tp = np.sum((yh == c) & (y == c)); fp = np.sum((yh == c) & (y != c)); fn = np.sum((yh != c) & (y == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def _auroc(yb, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks of ties
        m = s == v; r[m] = r[m].mean()
    n1 = yb.sum(); n0 = len(yb) - n1
    return float((r[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def _ap(yb, s):
    if not yb.sum() or yb.sum() == len(yb):
        return None
    order = np.argsort(-s)
    ys = yb[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys == 1].sum() / yb.sum())


def _ece(y, P, n_bins=10):
    conf = P.max(axis=1)
    acc = (P.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def metrics(rows, ids):
    y = np.array([rows[c]['label'] for c in ids]); P = np.array([rows[c]['probs'] for c in ids]); yh = P.argmax(1)
    neg = CLASSES.index('negative_samples'); yb = (y != neg).astype(int); sb = 1 - P[:, neg]
    return {'n': len(ids), 'acc': float((yh == y).mean()), 'macro_f1': _macro_f1(y, yh),
            'bin_acc': float(((yh != neg).astype(int) == yb).mean()), 'bin_auroc': _auroc(yb, sb),
            'bin_ap': _ap(yb, sb), 'ece': _ece(y, P),
            'per_class_recall': {CLASSES[k]: float((yh[y == k] == k).mean()) for k in range(12) if (y == k).any()}}


def run(a):
    from concurrent.futures import ThreadPoolExecutor
    from vlm import QwenVL
    items = {it['clip']: it for it in load_items(present_only=True)}
    ids = sorted(items) if a.ids == 'all' else [x.strip() for x in open(a.ids) if x.strip() and x.strip() in items]
    ids = ids[a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl')); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    todo = [c for c in ids if c not in done]
    vl = QwenVL(a.model)
    q_main = prompt('defs' if a.mode == 'craft' else a.mode)
    q_lex = prompt('names')
    tok_ids = vl.letter_ids[:12]
    pool = ThreadPoolExecutor(4)
    fut = {c: pool.submit(frames, items[c]['path']) for c in todo[:4]}
    with open(out, 'a') as fo:
        for i, c in enumerate(todo):
            for c2 in todo[i + 1:i + 5]:
                if c2 not in fut:
                    fut[c2] = pool.submit(frames, items[c2]['path'])
            t0 = time.time(); fr, got, fps, nf = fut.pop(c).result()
            extra = {}
            if len(got) < 2:
                p = np.full(12, 1 / 12)
                extra['unreadable'] = True
            elif a.mode == 'craft':
                b_items = [
                    (fr, got, fps, q_main, nf),
                    (fr, got, fps, HWID_FACTORS_Q['family'], nf),
                    (fr, got, fps, HWID_FACTORS_Q['kinematics'], nf),
                    (fr, got, fps, q_lex, nf),
                ]
                p_all, _ = vl.next_token_probs_batch(b_items, tok_ids, batch=1)
                p_def = p_all[0, :12]; p_def = p_def / max(1e-8, p_def.sum())
                p_fam = p_all[1, :5]; p_fam = p_fam / max(1e-8, p_fam.sum())
                p_kin = p_all[2, :7]; p_kin = p_kin / max(1e-8, p_kin.sum())
                p_lex = p_all[3, :12]; p_lex = p_lex / max(1e-8, p_lex.sum())
                p = compose_hwid(p_fam, p_kin, p_def, p_lex=p_lex)
                extra = {
                    'p_def': np.round(p_def, 5).tolist(),
                    'p_lex': np.round(p_lex, 5).tolist(),
                    'p_fam': np.round(p_fam, 5).tolist(),
                    'p_kin': np.round(p_kin, 5).tolist(),
                }
            else:
                p, _ = vl.next_token_probs(fr, got, fps, q_main, nf, tok_ids)
            fo.write(json.dumps({'clip': c, 'label': items[c]['label'], 'probs': np.round(p, 5).tolist(),
                                 **extra, 'seconds': round(time.time() - t0, 2)}) + '\n'); fo.flush()
    pool.shutdown(wait=False)
    print('DONE', flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run'); r.add_argument('--mode', default='craft', choices=('names', 'defs', 'craft'))
    r.add_argument('--ids', default='all'); r.add_argument('--out', required=True)
    r.add_argument('--shard', type=int, default=0); r.add_argument('--nshard', type=int, default=1)
    r.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    s = sub.add_parser('split'); s.add_argument('--out_dir', default=str(H.R / 'configs/splits'))
    e = sub.add_parser('score'); e.add_argument('--runs', nargs='+', required=True); e.add_argument('--ids', default='all')
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a)
    elif a.cmd == 'split':
        items = load_items(); tr, te = split(items); od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
        all_c = sorted(it['clip'] for it in items)
        for pfx in ('', 'hwid12_'):
            (od / f'{pfx}train_valid.txt').write_text('\n'.join(tr) + '\n', encoding='utf-8')
            (od / f'{pfx}test_valid.txt').write_text('\n'.join(te) + '\n', encoding='utf-8')
            (od / f'{pfx}all_valid.txt').write_text('\n'.join(all_c) + '\n', encoding='utf-8')
        print('items', len(items), 'train', len(tr), 'test', len(te), 'per class', np.bincount([it['label'] for it in items], minlength=12).tolist())
    else:
        rows = {}
        for f in a.runs:
            for l in open(f):
                x = json.loads(l); rows[x['clip']] = x
        ids = sorted(rows) if a.ids == 'all' else [x.strip() for x in open(a.ids) if x.strip() and x.strip() in rows]
        print(json.dumps(metrics(rows, ids), indent=1))


if __name__ == '__main__':
    main()
