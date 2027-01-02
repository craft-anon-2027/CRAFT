"""Qualitative examples of CRAFT on the IID test clips (descriptive figure; no tuning).

Clips are not hand-picked: each panel is drawn with a fixed seed (0) from the sorted list of IID-test clips that fall
into one outcome category of the frozen system's predictions (time = U1, point = U2, type = U3 probe):
  correct        |dt| <= 0.5 s, predicted point inside the annotated box, type correct
  head-on->t-bone  the most frequent type confusion (Sec. 5.1)
  rear-end->single  the second most frequent confusion
  late/early     |dt| > 2 s
Top row: frame at the annotated impact time with the annotated box (green), annotated centre (green dot) and our point
(red cross). Bottom row: frame at our predicted time. Writes runs/figures_craft/qualitative.pdf and a JSON receipt.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

T = H.WORK_ROOT / 'hx/test'


def jl(p):
    return {r['clip']: r for r in map(json.loads, open(p))}


def ours():
    co, fi = jl(T / 'coarse.jsonl'), jl(T / 'fine.s0.jsonl'); P = {}
    for c, r in co.items():
        if c in fi:
            p = dict(r['pred']); f = fi[c]
            p['center_x'], p['center_y'] = f['pred']['center_x'], f['pred']['center_y']
            p['type'] = max(f['type_probs'], key=f['type_probs'].get); P[c] = p
    return P


def frame_at(path, t, long_side=480):
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); idx = int(np.clip(round(t * fps), 0, max(0, n - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]; s = long_side / max(h, w)
    im = cv2.cvtColor(cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]; H_, W_ = max(h, int(round(w * 9 / 16))), max(w, int(round(h * 16 / 9)))  # letterbox to 16:9
    can = np.zeros((H_, W_, 3), np.uint8); oy, ox = (H_ - h) // 2, (W_ - w) // 2; can[oy:oy + h, ox:ox + w] = im
    return can, (ox, oy, w, h)


def main():
    ap = argparse.ArgumentParser(description='Render seeded qualitative examples on ACCIDENT-IID.')
    ap.add_argument('--out', default=str(H.WORK_ROOT / 'figures_craft/qualitative.pdf'))
    args = ap.parse_args()
    meta = H.load_meta(); P = ours(); ids = H.split_ids(meta, 'iid', 'test')
    def inside(c):  # noqa: E306
        g, p = meta[c], P[c]
        return g['x1'] <= p['center_x'] <= g['x2'] and g['y1'] <= p['center_y'] <= g['y2']
    dt = {c: P[c]['accident_time'] - meta[c]['accident_time'] for c in ids}
    cats = {
        'correct': [c for c in ids if abs(dt[c]) <= 0.5 and inside(c) and P[c]['type'] == meta[c]['type']],
        'head-on read as t-bone': [c for c in ids if meta[c]['type'] == 'head-on' and P[c]['type'] == 't-bone'],
        'rear-end read as single': [c for c in ids if meta[c]['type'] == 'rear-end' and P[c]['type'] == 'single'],
        'time off by > 2 s': [c for c in ids if abs(dt[c]) > 2.0],
    }
    rng = np.random.default_rng(0); pick = {k: str(rng.choice(sorted(v))) for k, v in cats.items()}
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix'})  # same font as the gate figure
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.75))
    for j, (k, c) in enumerate(pick.items()):
        g, p = meta[c], P[c]; path = H.DATA_ROOT / 'accident-v9' / g['path']
        for i, (t, lab) in enumerate(((g['accident_time'], 'annotated'), (p['accident_time'], 'ours'))):
            ax = axes[i, j]; got = frame_at(path, t)
            ax.set_xticks([]); ax.set_yticks([])
            if got is None:
                continue
            im, (ox, oy, w, h) = got; ax.imshow(im)
            ax.add_patch(plt.Rectangle((ox + g['x1'] * w, oy + g['y1'] * h), (g['x2'] - g['x1']) * w, (g['y2'] - g['y1']) * h,
                                       fill=False, ec='#00C000', lw=1.0))
            ax.plot(ox + g['center_x'] * w, oy + g['center_y'] * h, 'o', ms=3, color='#00C000')
            ax.plot(ox + p['center_x'] * w, oy + p['center_y'] * h, 'x', ms=6, mew=1.6, color='#E00000')
            ax.text(0.02, 0.97, f"{lab} t = {t:.1f} s", transform=ax.transAxes, va='top', fontsize=5.5, color='w',
                    bbox=dict(fc='k', alpha=0.55, pad=1.0, lw=0))
        axes[0, j].set_title(f"({'abcd'[j]}) {k}\nGT {g['type']}, ours {p['type']}", fontsize=6.5, pad=2)
    plt.tight_layout(pad=0.2, w_pad=0.25, h_pad=0.25)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'Author': None, 'Title': None}); plt.close(fig)
    rec = {k: {'n_candidates': len(cats[k]), 'clip': pick[k], 'gt': {x: meta[pick[k]][x] for x in ('accident_time', 'type', 'scene_layout', 'quality', 'day_time')},
               'ours': P[pick[k]]} for k in cats}
    rec_path = out.parent / 'qualitative_receipt.json'
    rec_path.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
