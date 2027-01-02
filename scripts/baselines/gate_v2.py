"""Gate redesign after the chained evaluation (Sec. 5.6): a warm-up-safe, position-calibrated scene-normality gate.

Diagnosis (chained evaluation, post-hoc): the registered gate G escalates the first seconds of every clip far more
often than later cycles, so on ACCIDENT's trimmed clips (impact early) its recall advantage over random escalation is a
clip-position effect. Two causes are separated here:
  (a) warm-up artifact: novelty is set to 0 before the camera has LAG seconds of past, so the rise curve jumps at
      t ~ LAG; partial smoothing / rise windows at the clip edges add further edge effects;
  (b) reference length: novelty against a short past is larger and more volatile than against a long past.
Redesign (only the gate is changed; evidence features are the stored data/hx/evidence/<clip>.npz):
  * warm-up-safe rise: novelty undefined until the reference exists; smoothing and both 1-s rise windows only over
    defined frames (no zero fill, no partial windows);
  * score: global (CLIP frame) novelty rise, or local = max over the 7x7 patch cells of the per-cell novelty rise
    (a collision changes a small part of the frame);
  * position calibration (constant escalation rate): the threshold depends on how much past the camera has, i.e. on the
    cycle start bucket (0, 2, ..., 10, >=12 s); per-bucket thresholds are development quantiles, so every bucket
    escalates the same share of development cycles. On a live stream only the >=12 s threshold is used after warm-up.
Evaluation is position-controlled: the reference escalates at random with the gate's realised rate in each bucket
(exact expectation per clip), so knowing only the position of a cycle scores zero gain.
Usage: gate_v2.py dev   (development diagnosis + 5-fold grouped CV; no test clips touched)
       gate_v2.py test  (registered single test evaluation; registered test evaluation)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402

R = H.R
DATA_ROOT = H.DATA_ROOT
WORK_ROOT = H.WORK_ROOT
MODEL_ROOT = H.MODEL_ROOT
EVD = DATA_ROOT / 'hx/evidence'
GATE_JSON = WORK_ROOT / 'hx/test/gate_compare_all2027.json'
LAG, SMOOTH, WIN = 2.0, 0.5, 1.0
BUDGETS = (0.05, 0.10, 0.20, 0.30)
NB = 7  # start buckets 0,2,...,10, >=12 s
# Candidate scores, all declared before any development result on them was seen (G0-G2 were screened first):
#   G0 registered gate (global novelty rise, zero-filled warm-up); G1 global rise, warm-up-safe; G2 local rise
#   (max over 7x7 cells), warm-up-safe; N3 global novelty level; N4 local novelty level; Z5 zero-shot CLIP crash
#   probability (fixed prompts, no reference, hence no cold start); Z6 rise of Z5; C7 mean within-bucket percentile of
#   G2 and Z6 (development distribution); L8 learned gate (added after G0-C7 were screened): logistic regression on
#   reference-free frozen CLIP features of the cycle (mean frame embedding, last-1 s minus first-1 s embedding change,
#   top-5 patch-cell novelty changes (last 1 s minus first 1 s), Z5/Z6 maxima), fixed C=0.1, balanced classes, no position feature; trained on the
#   development clips only (out-of-fold scores under the grouped 5-fold split on development).
VARIANTS = ('G0', 'G1', 'G2', 'N3', 'N4', 'Z5', 'Z6', 'C7', 'L8')
L_C = 0.1
CLIP5 = DATA_ROOT / 'hx/clip5'
TEXT = DATA_ROOT / 'hx/gate_v2_text.npz'
PROMPTS = {'crash': ('a traffic camera image of a car crash', 'a collision between vehicles on the road',
                     'a traffic accident at an intersection', 'a damaged car after a crash on the road'),
           'normal': ('a traffic camera image of normal traffic', 'cars driving on the road',
                      'vehicles waiting at an intersection', 'an empty road seen from a traffic camera')}


def text_embeddings():
    if TEXT.exists():
        z = np.load(TEXT); return z['crash'], z['normal']
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    m = CLIPModel.from_pretrained(str(MODEL_ROOT / 'clip-vit-base-patch16')).eval()
    tok = CLIPTokenizer.from_pretrained(str(MODEL_ROOT / 'clip-vit-base-patch16'))
    out = {}
    with torch.no_grad():
        for k, ps in PROMPTS.items():
            e = m.get_text_features(**tok(list(ps), padding=True, return_tensors='pt'))
            e = torch.nn.functional.normalize(e, dim=-1).mean(0); out[k] = torch.nn.functional.normalize(e, dim=0).numpy()
    np.savez(TEXT, **out)
    return out['crash'], out['normal']


def bucket(start):
    return min(int(round(start / 2.0)), NB - 1)


def rise_valid(x, dt, first):
    """Rise (mean of next WIN s minus mean of previous WIN s) of x[first:] after Gaussian smoothing, full windows only.
    x: (n,) or (n, m). Returns (n,) or (n, m) with -inf where undefined."""
    n = len(x); out = np.full(x.shape, -np.inf)
    seg = x[first:].astype(float); w = max(1, int(round(WIN / dt)))
    if len(seg) < 2 * w + 1:
        return out
    c = gaussian_filter1d(seg, max(SMOOTH / dt, 0.5), axis=0)
    cs = np.concatenate([np.zeros((1,) + c.shape[1:]), np.cumsum(c, axis=0)])
    k = np.arange(w, len(seg) - w)
    after = (cs[k + w + 1] - cs[k + 1]) / w
    before = (cs[k] - cs[k - w]) / w
    out[first + k] = after - before
    return out


def clip_scores(clip, rows, tcrash, tnorm):
    """Per-cycle scores of every variant for one clip (rows: cycles with start/end/evidence); C7 is added later."""
    z = np.load(EVD / f'{clip}.npz'); t = z['t']
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
    first = int(round(LAG / dt)) + 1  # evidence.novelty leaves frames 0..lag at 0 (no past yet)
    rg = rise_valid(z['nov'], dt, first)
    rl = rise_valid(z['pnov'].astype(float), dt, first)
    rl = rl.max(1) if rl.ndim == 2 else rl
    ng = np.full(len(t), -np.inf); ng[first:] = z['nov'][first:]
    nl = np.full(len(t), -np.inf); nl[first:] = z['pnov'][first:].max(1)
    emb = np.load(CLIP5 / f'{clip}.npz')['emb'].astype(np.float32); pn = z['pnov'].astype(np.float32)
    lg = 100.0 * emb @ np.stack([tcrash, tnorm], 1); pz = 1 / (1 + np.exp(lg[:, 1] - lg[:, 0]))
    rz = rise_valid(pz, dt, 0)
    curves = {'G1': rg, 'G2': rl, 'N3': ng, 'N4': nl, 'Z5': pz, 'Z6': rz}
    out = {v: [] for v in VARIANTS if v not in ('C7', 'L8')}; feats = []
    for r in rows:
        sel = (t >= r['start']) & (t <= r['start'] + 4.0)
        out['G0'].append(r['evidence'])
        for v, cv in curves.items():
            out[v].append(float(cv[sel].max()) if sel.any() else -np.inf)
        ix = np.where(sel)[0] if sel.any() else np.array([min(len(t) - 1, int(r['start'] / dt))])
        a, b = ix[:max(1, int(round(WIN / dt)))], ix[-max(1, int(round(WIN / dt))):]
        iv = ix[ix >= first]  # patch novelty exists only once the camera has a past (warm-up-safe)
        pc = (pn[iv[-max(1, int(round(WIN / dt))):]].mean(0) - pn[iv[:max(1, int(round(WIN / dt)))]].mean(0)) if len(iv) >= 2 else np.zeros(pn.shape[1])
        feats.append(np.concatenate([emb[ix].mean(0), emb[b].mean(0) - emb[a].mean(0), np.sort(pc)[-5:],
                                     [pz[ix].max(), np.nan_to_num(rz[ix].max(), neginf=0.0)]]))
    res = {v: np.array(s) for v, s in out.items()}; res['X'] = np.array(feats, np.float32)
    return res


def add_combo(data, ref_clips):
    """C7 = mean of the within-bucket percentiles of G2 and Z6 in the development (reference) distribution."""
    ref = {}
    for v in ('G2', 'Z6'):
        s = np.concatenate([data[c][v] for c in ref_clips]); b = np.concatenate([data[c]['bucket'] for c in ref_clips])
        ref[v] = [np.sort(s[b == k]) for k in range(NB)]
    for c in data:
        d = data[c]; p = []
        for v in ('G2', 'Z6'):
            p.append(np.array([np.searchsorted(ref[v][k], x, side='right') / max(len(ref[v][k]), 1) for x, k in zip(d[v], d['bucket'])]))
        d['C7'] = (p[0] + p[1]) / 2


def load(ids):
    meta = H.load_meta(); G = json.load(open(GATE_JSON))['per_clip']; tc, tn = text_embeddings()
    data = {}
    for c in ids:
        rows = G[c]; ta = meta[c]['accident_time']
        data[c] = {'start': np.array([r['start'] for r in rows]), 'bucket': np.array([bucket(r['start']) for r in rows]),
                   'impact': np.array([r['start'] <= ta <= r['end'] for r in rows]), 'ta': ta,
                   'group': meta[c]['group'], **clip_scores(c, rows, tc, tn)}
    return meta, data


def fit_learned(data, clips):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([data[c]['X'] for c in clips]); y = np.concatenate([data[c]['impact'] for c in clips])
    return make_pipeline(StandardScaler(), LogisticRegression(C=L_C, class_weight='balanced', max_iter=5000)).fit(X, y)


def learned_oof(data, ids, folds):
    for k in range(5):
        m = fit_learned(data, [c for c in ids if folds[c] != k])
        for c in ids:
            if folds[c] == k:
                data[c]['L8'] = m.decision_function(data[c]['X'])


def thresholds(data, clips, v, r, calibrated=True):
    """Development thresholds: per start bucket (calibrated) or one global threshold, escalating a share r of cycles."""
    s = np.concatenate([data[c][v] for c in clips]); b = np.concatenate([data[c]['bucket'] for c in clips])
    if not calibrated:
        return np.full(NB, np.quantile(s, 1 - r))
    th = np.empty(NB)
    for k in range(NB):
        th[k] = np.quantile(s[b == k], 1 - r) if (b == k).sum() >= 20 else np.quantile(s, 1 - r)
    return th


def fire(d, v, th):
    return d[v] > th[d['bucket']]


def evaluate(data, clips, fires):
    """fires: clip -> bool per cycle. Returns per-clip gate hit, position-matched random expected hit, realised rates."""
    b = np.concatenate([data[c]['bucket'] for c in clips]); f = np.concatenate([fires[c] for c in clips])
    rate = np.array([f[b == k].mean() if (b == k).any() else 0.0 for k in range(NB)])
    hit = np.array([bool(fires[c][data[c]['impact']].any()) for c in clips], float)
    rnd = np.array([1 - np.prod(1 - rate[data[c]['bucket'][data[c]['impact']]]) for c in clips])
    return hit, rnd, rate, float(f.mean())


def boot_gain(data, clips, x, y, B=2000, seed=0):
    g = np.array([data[c]['group'] for c in clips]); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(seed); d = x - y; bs = []
    for _ in range(B):
        sel = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]); bs.append(d[sel].mean())
    bs = np.array(bs)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), float(2 * min((bs <= 0).mean(), (bs >= 0).mean()))


def within_bucket_auc(data, clips, v):
    """Impact cycles vs other cycles of the same start bucket; average over buckets weighted by impact cycles."""
    from scipy.stats import rankdata
    s = np.concatenate([data[c][v] for c in clips]); b = np.concatenate([data[c]['bucket'] for c in clips])
    y = np.concatenate([data[c]['impact'] for c in clips]); num = den = 0.0
    for k in range(NB):
        m = b == k; npos, nneg = y[m].sum(), (~y[m]).sum()
        if npos == 0 or nneg == 0:
            continue
        rk = rankdata(np.where(np.isfinite(s[m]), s[m], -1e9))
        auc = (rk[y[m]].sum() - npos * (npos + 1) / 2) / (npos * nneg)
        num += auc * npos; den += npos
    return num / den


def dev():
    meta = H.load_meta(); ids = H.split_ids(meta, 'iid', 'train'); folds = H.dev_folds(meta)
    meta, data = load(ids); add_combo(data, ids); learned_oof(data, ids, folds)
    out = {'clips': len(ids), 'cycles': int(sum(len(data[c]['start']) for c in ids))}
    b = np.concatenate([data[c]['bucket'] for c in ids]); y = np.concatenate([data[c]['impact'] for c in ids])
    out['cycles_per_bucket'] = np.bincount(b, minlength=NB).tolist()
    out['impact_cycles_per_bucket'] = np.bincount(b[y], minlength=NB).tolist()
    # cold-start diagnostic: escalation share per bucket at the global 10% threshold, mean score per bucket
    diag = {}
    for v in VARIANTS:
        s = np.concatenate([data[c][v] for c in ids]); th = np.quantile(s, 0.9)
        fin = np.isfinite(s)
        diag[v] = {'share_above_global10': [float((s[b == k] > th).mean()) for k in range(NB)],
                   'median_score': [float(np.median(s[(b == k) & fin & ~y])) if ((b == k) & fin & ~y).any() else None for k in range(NB)],
                   'auc_within_bucket': within_bucket_auc(data, ids, v)}
    out['diagnostic'] = diag
    late = [c for c in ids if data[c]['ta'] >= 6.0]
    res = {}
    for v in VARIANTS:
        for cal in (False, True):
            for r in BUDGETS:
                fires = {}
                for k in range(5):  # grouped 5-fold CV: thresholds from the other folds
                    tr = [c for c in ids if folds[c] != k]; th = thresholds(data, tr, v, r, cal)
                    for c in ids:
                        if folds[c] == k:
                            fires[c] = fire(data[c], v, th)
                hit, rnd, rate, tot = evaluate(data, ids, fires)
                pos = position_rule(data, ids, tot)
                lh = np.array([hit[ids.index(c)] for c in late]); lr = np.array([rnd[ids.index(c)] for c in late])
                res[f'{v}|{"cal" if cal else "global"}|{r:.2f}'] = {
                    'rate': tot, 'rate_per_bucket': rate.tolist(), 'recall': float(hit.mean()), 'random_matched': float(rnd.mean()),
                    'gain': boot_gain(data, ids, hit, rnd), 'position_rule': pos,
                    'late_recall': float(lh.mean()), 'late_random': float(lr.mean()), 'late_gain': boot_gain(data, late, lh, lr)}
    out['cv'] = res; out['late_clips'] = len(late)
    p = R / 'evidence/hx-final/gate_v2_dev.json'; p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('clips', 'cycles', 'cycles_per_bucket', 'impact_cycles_per_bucket', 'late_clips')}))
    for v in VARIANTS:
        print(v, 'share>global10 by bucket', np.round(diag[v]['share_above_global10'], 3), 'median', diag[v]['median_score'],
              'AUCwb %.3f' % diag[v]['auc_within_bucket'])
    for k, x in res.items():
        print(f"{k:18s} rate {x['rate']:.3f} recall {x['recall']:.3f} rnd {x['random_matched']:.3f} gain {x['gain'][0]:+.3f} "
              f"[{x['gain'][1]:+.3f},{x['gain'][2]:+.3f}] pos {x['position_rule']:.3f} | late {x['late_recall']:.3f} vs {x['late_random']:.3f} "
              f"[{x['late_gain'][1]:+.3f},{x['late_gain'][2]:+.3f}]")



def _boot_accs(A, B, groups, n=2000, seed=0):
    def _accs(m):
        return 0.0 if min(m) <= 0 else 3.0 / sum(1.0 / x for x in m)
    ug, inv = np.unique(groups, return_inverse=True)
    mem = [np.where(inv == k)[0] for k in range(len(ug))]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])
        d.append(_accs(A[idx].mean(0)) - _accs(B[idx].mean(0)))
    d = np.array(d)
    full = _accs(A.mean(0)) - _accs(B.mean(0))
    return {
        'delta': float(full),
        'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        'p': float(min(1.0, 2.0 * min((d <= 0).mean(), (d >= 0).mean()))),
    }

def position_rule(data, clips, rate):
    """Escalate all first cycles, then all second cycles, ... until the rate is reached (fractional last rank)."""
    n = sum(len(data[c]['start']) for c in clips); budget = rate * n; p_hit = {c: 0.0 for c in clips}; k = 0
    while budget > 1e-9:
        have = [c for c in clips if len(data[c]['start']) > k]
        if not have:
            break
        frac = min(1.0, budget / len(have)); budget -= frac * len(have)
        for c in have:
            if data[c]['impact'][k]:
                p_hit[c] = 1 - (1 - p_hit[c]) * (1 - frac)
        k += 1
    return float(np.mean(list(p_hit.values())))


def test():
    """Registered single test evaluation (IID-test, the clips of the chained evaluation). Development clips train L8
    and give every threshold; L8 thresholds are quantiles of its out-of-fold development scores."""
    from stats_accident import holm
    boot = _boot_accs
    try:
        import chain as CH  # optional pre-cached episode buffer evaluator
    except ImportError as exc:
        raise RuntimeError('Cached episode-chain buffers required for end-to-end chain test') from exc
    import os
    smoke = os.environ.get('GATE_V2_SMOKE') == '1'  # blind code check before registration: 40 clips, nothing shown
    X = CH.Chain('iidtest'); test_ids = X.clips[:40] if smoke else X.clips; X.clips = test_ids
    nr = 3 if smoke else CH.N_RANDOM
    meta = H.load_meta(); dev_ids = H.split_ids(meta, 'iid', 'train'); folds = H.dev_folds(meta)
    assert not set(dev_ids) & set(test_ids)
    _, data = load(dev_ids + test_ids); add_combo(data, dev_ids); learned_oof(data, dev_ids, folds)
    m = fit_learned(data, dev_ids)
    for c in test_ids:
        data[c]['L8'] = m.decision_function(data[c]['X'])
    late = [c for c in test_ids if data[c]['ta'] >= 6.0]; li = [test_ids.index(c) for c in late]
    groups = np.array([meta[c]['group'] for c in test_ids])
    res = {'clips': len(test_ids), 'cycles': int(sum(len(data[c]['start']) for c in test_ids)), 'late_clips': len(late),
           'auc_within_bucket': {v: within_bucket_auc(data, test_ids, v) for v in VARIANTS}, 'cycle': {}, 'chain': {}}
    offc = np.array([CH.components(X.off[c], meta[c], X.sx, X.sy) for c in test_ids])
    prim = []
    for v, cal in (('L8', True), ('G0', False), ('G0', True), ('Z6', True)):
        for r in BUDGETS:
            th = thresholds(data, dev_ids, v, r, cal); fires = {c: fire(data[c], v, th) for c in test_ids}
            hit, rnd, rate, tot = evaluate(data, test_ids, fires)
            key = f'{v}|{"cal" if cal else "global"}|{r:.2f}'
            row = {'rate': tot, 'rate_per_bucket': rate.tolist(), 'recall': float(hit.mean()), 'random_matched': float(rnd.mean()),
                   'gain': boot_gain(data, test_ids, hit, rnd), 'position_rule': position_rule(data, test_ids, tot),
                   'late_recall': float(hit[li].mean()), 'late_random': float(rnd[li].mean()),
                   'late_gain': boot_gain(data, late, hit[li], rnd[li])}
            res['cycle'][key] = row
            if v == 'L8':
                prim.append(row)
                # end to end: same chained protocol and cached answers; reference = random escalation at the gate's
                # realised rate in every start bucket (200 draws, seeds 1000-1199)
                gc, gm, gi = X.run(lambda c, s, e, f=fires: list(f[c]))
                draws = []
                for k in range(nr):
                    rng = np.random.default_rng(1000 + k)
                    draws.append(X.run(lambda c, s, e, rng=rng: list(rng.random(len(s)) < rate[data[c]['bucket']])))
                Rc = np.mean([d[0] for d in draws], 0)
                rinfo = {k: float(np.mean([d[2][k] for d in draws])) for k in draws[0][2]}
                res['chain'][f'{r:.2f}'] = {'gate': CH.summarize(gc, gi), 'random_position_matched': CH.summarize(Rc, rinfo),
                                            'gate_minus_random': boot(gc, Rc, groups), 'gate_minus_offline': boot(gc, offc, groups)}
    for row, pa in zip(prim, holm([x['gain'][3] for x in prim])):
        row['p_holm'] = float(pa)
    if smoke:
        print('SMOKE OK', len(test_ids), sorted(res['cycle']), sorted(res['chain']), sorted(res['chain']['0.10']))
        return
    out = R / 'evidence/hx-final/gate_v2_test.json'; out.write_text(json.dumps(res, indent=1))
    print('AUC within bucket', {k: round(v, 3) for k, v in res['auc_within_bucket'].items()})
    for k, x in res['cycle'].items():
        print(f"{k:16s} rate {x['rate']:.3f} recall {x['recall']:.3f} rnd {x['random_matched']:.3f} gain {x['gain'][0]:+.3f} "
              f"[{x['gain'][1]:+.3f},{x['gain'][2]:+.3f}] p {x['gain'][3]:.4f} holm {x.get('p_holm', float('nan')):.4f} pos {x['position_rule']:.3f} "
              f"| late {x['late_recall']:.3f} vs {x['late_random']:.3f} [{x['late_gain'][1]:+.3f},{x['late_gain'][2]:+.3f}]")
    for b, x in res['chain'].items():
        print(b, {k: round(x['gate'][k], 3) for k in ('rate', 'calls_per_clip', 'answered', 'ACCS')},
              {k: round(x['random_position_matched'][k], 3) for k in ('rate', 'calls_per_clip', 'answered', 'ACCS')},
              'g-r', x['gate_minus_random'], 'g-off', x['gate_minus_offline'])


if __name__ == '__main__':
    {'dev': dev, 'test': test}[sys.argv[1]]()
