"""CV-first gate comparison on ACCIDENT clips: upstream HighwayVLM motion gate vs scene-normality evidence.

Each clip is replayed as upstream-style cycles (5 frames over 4 s, a new cycle every 2 s). A gate decides per cycle
whether to escalate to the VLM. Cost = fraction of cycles escalated; recall = fraction of clips whose impact cycle
(a cycle whose span contains the impact time) is escalated.
  upstream: highwayvlm.ingest.motion.analyze_motion on the 5 JPEG frames + should_call_vlm (periodic heartbeat 0),
            unchanged defaults (external/HighwayVLM d9f2571).
  evidence: max over the cycle span of the scene-normality rise curve (evidence.py); threshold swept -> curve, and
            the operating point matched to the upstream escalation rate.
Usage: gate_compare.py ids.txt out.json [n_jobs]
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
sys.path.insert(0, str(os.environ.get('HIGHWAYVLM_REPO', R / 'external/HighwayVLM')))
STEP, SPAN, NFR = 2.0, 4.0, 5


def clip_cycles(rel, clip):
    from highwayvlm.ingest.motion import analyze_motion, should_call_vlm
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(DATA_ROOT / 'accident-v9' / rel)); fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]; s = min(1.0, 1280 / max(h, w))
        frames.append(cv2.resize(fr, (int(w * s), int(h * s))) if s < 1 else fr)
    cap.release()
    nf = len(frames); dur = nf / fps
    starts = np.arange(0, max(dur - SPAN, 0) + 1e-6, STEP) if dur > SPAN else np.array([0.0])
    z = np.load(DATA_ROOT / 'hx/evidence' / f'{clip}.npz'); t = z['t']; rise = z['rise'].copy(); rise[~np.isfinite(rise)] = -1
    rows = []
    for s in starts:
        ts = np.linspace(s, min(s + SPAN, dur - 1e-3), NFR)
        fb = [cv2.imencode('.jpg', frames[min(int(round(x * fps)), nf - 1)], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for x in ts]
        m = analyze_motion(fb); call, _ = should_call_vlm(m, None, periodic_interval=0)
        sel = (t >= s) & (t <= s + SPAN)
        rows.append({'start': float(s), 'end': float(min(s + SPAN, dur)), 'upstream': bool(call),
                     'evidence': float(rise[sel].max()) if sel.any() else -1.0, 'night': bool(m.is_nighttime)})
    return clip, rows


def main(ids_file, out, n_jobs=48):
    import hxlib as H
    meta = H.load_meta()
    rels = [x.strip() for x in open(ids_file) if x.strip()]
    res = Parallel(n_jobs=int(n_jobs))(delayed(clip_cycles)(r, H.clip_id(r)) for r in rels)
    cyc = dict(res)
    allc = [(c, r) for c, rows in cyc.items() for r in rows]
    up_rate = float(np.mean([r['upstream'] for _, r in allc]))
    def hit(c, rows, pred):  # noqa: E301
        ta = meta[c]['accident_time']
        return any(pred(r) for r in rows if r['start'] <= ta <= r['end'])
    up_recall = float(np.mean([hit(c, rows, lambda r: r['upstream']) for c, rows in cyc.items()]))
    ev = np.array([r['evidence'] for _, r in allc])
    curve = []
    for q in np.linspace(0, 1, 41):
        th = np.quantile(ev, q)
        curve.append({'escalation_rate': float((ev > th).mean()), 'recall': float(np.mean([hit(c, rows, lambda r: r['evidence'] > th) for c, rows in cyc.items()]))})
    th_m = np.quantile(ev, 1 - up_rate)
    ev_recall_matched = float(np.mean([hit(c, rows, lambda r: r['evidence'] > th_m) for c, rows in cyc.items()]))
    summary = {'clips': len(cyc), 'cycles': len(allc), 'upstream_escalation_rate': up_rate, 'upstream_recall': up_recall,
               'evidence_recall_at_matched_rate': ev_recall_matched, 'evidence_curve': curve,
               'per_clip': {c: rows for c, rows in cyc.items()}}
    Path(out).write_text(json.dumps(summary))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('per_clip', 'evidence_curve')}, indent=1))
    print('curve', [(round(p['escalation_rate'], 2), round(p['recall'], 3)) for p in curve[::4]])


if __name__ == '__main__':
    main(*sys.argv[1:])
