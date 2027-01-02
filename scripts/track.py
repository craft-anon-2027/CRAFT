"""CRAFT stage A helper: road-user detection + ByteTrack tracking at native frame rate.

One npz per clip in data/hx/tracks/<clip>.npz with per-detection rows
  frame (int), tid (int, -1 if untracked), cls (COCO id), conf, x1, y1, x2, y2 (normalised to [0,1])
plus fps, n_frames, width, height. Settings are fixed for every clip and every protocol:
YOLO11x, conf 0.10, NMS IoU 0.70, imgsz 640 if the longer side <= 750 px else 1280 (ACCIDENT organizer rule),
ByteTrack (ultralytics default config, track_buffer 30), classes person/bicycle/car/motorcycle/bus/truck.
Usage: track.py --ids ids.txt --shard i --nshard n
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
VID = DATA_ROOT / 'accident-v9'
OUT = DATA_ROOT / 'hx/tracks'
CLASSES = [0, 1, 2, 3, 5, 7]


def run_clip(model, rel):
    clip = Path(rel).stem
    out = OUT / f'{clip}.npz'
    if out.exists():
        return 'skip'
    cap = cv2.VideoCapture(str(VID / rel))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    imgsz = 640 if max(W, H) <= 750 else 1280
    rows = []
    fi = 0
    model.predictor = None  # fresh tracker state per clip
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(frame, persist=True, tracker='bytetrack.yaml', conf=0.10, iou=0.70, imgsz=imgsz,
                          classes=CLASSES, verbose=False)[0]
        b = res.boxes
        if b is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            tid = b.id.cpu().numpy().astype(np.int64) if b.id is not None else -np.ones(len(b), np.int64)
            for k in range(len(b)):
                rows.append((fi, int(tid[k]), int(b.cls[k]), float(b.conf[k]),
                             xyxy[k, 0] / W, xyxy[k, 1] / H, xyxy[k, 2] / W, xyxy[k, 3] / H))
        fi += 1
    cap.release()
    a = np.array(rows, dtype=np.float64).reshape(-1, 8)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, det=a, fps=fps, n_frames=fi, width=W, height=H, imgsz=imgsz)
    os.replace(tmp, out)
    return f'{fi}f {len(a)}det'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    rels = [x.strip() for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    model = YOLO(str(MODEL_ROOT / 'hx/yolo11x.pt'))
    t0 = time.time()
    for i, rel in enumerate(rels):
        msg = run_clip(model, rel)
        print(json.dumps({'i': i, 'n': len(rels), 'clip': rel, 'msg': msg, 'elapsed': round(time.time() - t0)}), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    sys.exit(main())
