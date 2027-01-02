"""External baseline (reimplementation): coarse-to-fine VLM + tracking pipeline of Saha et al. (arXiv 2608.08867).

No official code is released; this follows the paper's description with the SAME VLM as CRAFT
(Qwen3-VL-8B-Instruct instead of their Qwen3-VL-32B), greedy decoding:
  Pass 1 (coarse): up to 60 frames at 2 fps over the full clip with timestamp tokens -> JSON {accident_time, type}.
  Pass 2 (fine): +-2 s window around the coarse time; YOLO11x in tracking mode with BoT-SORT (ultralytics default
  botsort.yaml) at native frame rate, conf 0.1; 24 frames sampled uniformly from the window, boxes drawn with track
  IDs (visualisation threshold 0.3); normalised box lines "[Car 1: (x1,y1)-(x2,y2)]" for the tracks at the window
  centre; coarse type given as a soft hint -> JSON {accident_time, center_x, center_y, type}.
Declared differences: VLM size (8B vs 32B), drawing with OpenCV instead of `supervision`, box lines listed once
(centre frame) since the exact per-frame format is not specified.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402
from craft import map_type, sample_indices  # noqa: E402
from vlm import QwenVL, parse_json, read_frames  # noqa: E402

P1 = ('You are given a video from a fixed traffic CCTV camera that contains a traffic accident. Determine the timestamp '
      '(in seconds) at which the vehicles first make contact, and the collision type (one of: head-on, rear-end, '
      'sideswipe, single-vehicle, t-bone). Respond in JSON format: {"accident_time": float, "type": str}')
P2 = ('You are given a 4-second clip from a fixed traffic CCTV camera around a traffic accident. Tracked road users are '
      'drawn with boxes and IDs. Their normalized boxes at the centre of the clip are:\n{boxes}\n'
      'A first pass suggested the collision type "{hint}" (this may be wrong). Determine the exact timestamp (seconds) of '
      'the first contact, the impact location as normalized image coordinates (center_x, center_y in [0,1]) and the '
      'collision type (one of: head-on, rear-end, sideswipe, single-vehicle, t-bone). '
      'Respond in JSON format: {{"accident_time": float, "center_x": float, "center_y": float, "type": str}}')
NAMES = {0: 'Person', 1: 'Bicycle', 2: 'Car', 3: 'Motorcycle', 5: 'Bus', 7: 'Truck'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.utils import callbacks as ucb
    meta = H.load_meta()
    clips = [H.clip_id(x.strip()) for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl'))
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    vl = QwenVL(a.model); det = YOLO(str(H.MODEL_ROOT / 'hx/yolo11x.pt'))
    with open(out, 'a') as fo:
        for c in clips:
            if c in done:
                continue
            t0 = time.time(); path = H.DATA_ROOT / 'accident-v9' / meta[c]['path']
            cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            dur = nf / fps
            idx = sample_indices(nf, fps, 2.0, 60); fr, got, _ = read_frames(path, idx, 640)
            a1, _ = vl.generate(fr, got, fps, P1, nf, max_new_tokens=96); j1 = parse_json(a1) or {}
            try:
                tc = float(np.clip(float(j1.get('accident_time', dur / 2)), 0, dur))
            except Exception:
                tc = dur / 2
            hint = map_type(j1.get('type', 'single'))
            lo, hi = max(0, int((tc - 2) * fps)), min(nf - 1, int((tc + 2) * fps))
            cap = cv2.VideoCapture(str(path)); cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw, tracks = {}, {}
            # Fresh tracker per clip. Resetting only `predictor` makes ultralytics register its tracking callbacks
            # again on every clip (v1 bug: after n clips each frame ran n tracker updates), so restore the defaults.
            det.callbacks = ucb.get_default_callbacks(); det.predictor = None
            for f in range(lo, hi + 1):
                ok, im = cap.read()
                if not ok:
                    break
                r = det.track(im, persist=True, tracker='botsort.yaml', conf=0.1, verbose=False,
                              imgsz=640 if max(W, Hh) <= 750 else 1280)[0]
                boxes = []
                if r.boxes is not None and r.boxes.id is not None:
                    for b, i, k, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        if int(k) in NAMES:
                            boxes.append((int(i), int(k), float(s), b))
                tracks[f] = boxes; raw[f] = im
            cap.release()
            fsel = np.unique(np.linspace(lo, max(lo, min(hi, max(raw) if raw else lo)), 24).round().astype(int))
            fsel = [f for f in fsel if f in raw]
            ann = []
            for f in fsel:
                im = raw[f].copy()
                for i, k, s, b in tracks.get(f, []):
                    if s >= 0.3:
                        x1, y1, x2, y2 = map(int, b)
                        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(im, f'{NAMES[k]} {i}', (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                s_ = 640 / max(W, Hh); w = max(32, int(round(W * s_ / 32)) * 32); h = max(32, int(round(Hh * s_ / 32)) * 32)
                ann.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA))
            mid = fsel[len(fsel) // 2] if fsel else lo
            lines = [f'[{NAMES[k]} {i}: ({b[0] / W:.3f},{b[1] / Hh:.3f})-({b[2] / W:.3f},{b[3] / Hh:.3f})]'
                     for i, k, s, b in tracks.get(mid, []) if s >= 0.3] or ['(none)']
            pred = {'accident_time': tc, 'center_x': 0.5, 'center_y': 0.5, 'type': hint}
            a2 = ''
            if ann:
                a2, _ = vl.generate(np.stack(ann), fsel, fps, P2.format(boxes='\n'.join(lines), hint=hint), nf, max_new_tokens=128)
                j2 = parse_json(a2) or {}
                try:
                    t2 = float(j2.get('accident_time'))
                    if tc - 2.5 <= t2 <= tc + 2.5:
                        pred['accident_time'] = float(np.clip(t2, 0, dur))
                except Exception:
                    pass
                for k_ in ('center_x', 'center_y'):
                    try:
                        v = float(j2.get(k_))
                        pred[k_] = float(np.clip(v / 1000 if v > 1.5 else v, 0, 1))
                    except Exception:
                        pass
                if 'type' in j2:
                    pred['type'] = map_type(j2['type'])
            fo.write(json.dumps({'clip': c, 'ans1': a1, 'ans2': a2, 'pred': pred, 'seconds': round(time.time() - t0, 2)}) + '\n'); fo.flush()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
