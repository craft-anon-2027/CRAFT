"""External baselines: ACCIDENT organizer heuristics (accidentbench/ACCIDENT 38b2297) on all 2,027 real clips.

Methods: naive (clip midpoint, image centre, majority type 'single'), optical-flow (Farneback + KernelCPD,
--target-fps 5) and bbox-dynamics (YOLO11x conf .15, imgsz 1280, ByteTrack box areas + KernelCPD, bbox midpoint).
The organizer scripts receive a BLINDED metadata view: label columns (accident_time/frame, center, box, type) are
replaced by placeholders, so predictions cannot depend on labels (their printed self-scores are meaningless).
Usage: baseline_organizer.py --method optical-flow|bbox-dynamics|naive [--workers 32]
Output: runs/hx/baselines/organizer_<method>/predictions.csv (+ native outputs)
"""
import argparse
import csv
import functools
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
REPO = R / 'work/external/ACCIDENT'
VIEW = DATA_ROOT / 'views/accident-v9-all2027-blind'
BLIND = {'accident_time': '0', 'accident_frame': '0', 'center_x': '0.5', 'center_y': '0.5', 'x1': '0.4', 'y1': '0.4',
         'x2': '0.6', 'y2': '0.6', 'type': 'single', 'rollover': '0'}


def build_view():
    rows = list(csv.DictReader(open(DATA_ROOT / 'accident-v9/metadata-real.csv', encoding='utf-8-sig')))
    (VIEW / 'real_videos').mkdir(parents=True, exist_ok=True)
    for r in rows:
        t = VIEW / r['path']
        if not t.exists():
            t.symlink_to((DATA_ROOT / 'accident-v9' / r['path']).resolve())
    with open(VIEW / 'metadata-real.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({**r, **BLIND})
    return len(rows)


def limit_threads():
    import cv2
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--method', required=True); ap.add_argument('--workers', type=int, default=32)
    a = ap.parse_args()
    n = build_view()
    out = WORK_ROOT / 'hx/baselines' / f'organizer_{a.method}'; out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'baselines/heuristic'))
    import importlib.util
    name = {'naive': 'naive', 'optical-flow': 'optical_flow', 'bbox-dynamics': 'bbox_dynamics'}[a.method]
    spec = importlib.util.spec_from_file_location('acc_' + name, REPO / 'baselines/heuristic' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.SCRIPT_DIR = out
    argv = [name + '.py', '--dataset-path', str(VIEW)]
    if a.method == 'optical-flow':
        import cv2
        from joblib import Parallel
        cv2.setNumThreads(1)
        mod.Parallel = functools.partial(Parallel, initializer=limit_threads)
        argv += ['--optical-flow-path', str(out / 'optical_flow.pkl'), '--target-fps', '5', '--n-jobs', str(a.workers)]
    if a.method == 'bbox-dynamics':
        argv += ['--detections-dir', str(out / 'detections'), '--model-path', str(MODEL_ROOT / 'hx/yolo11x.pt'),
                 '--batch-size', '8', '--image-resolution', '1280', '--confidence', '.15']
        # Declared adaptation: ruptures' KernelCPD(n_bkps=3) raises BadSegmentationParameters on signals too short to
        # hold three breakpoints; such clips get the organizer's own fallback for degenerate signals (middle frame).
        orig = mod.find_bbox_size_change
        fallbacks, snaps = [], []

        def safe_change(info, _orig=orig):
            # Second declared adaptation: some clips have decoding gaps in the detection frame list, and the organizer's
            # midpoint of two change-point frames can fall into a gap, which its spatial step cannot look up
            # (StopIteration); the frame is snapped to the nearest decoded frame (time shift <= half a gap).
            try:
                f, sizes = _orig(info)
            except Exception as exc:  # ruptures.exceptions.BadSegmentationParameters
                fallbacks.append(type(exc).__name__)
                return info['frames'][len(info['frames']) // 2], None
            fr = info['frames']; snapped = min(fr, key=lambda x: abs(x - int(f)))
            if snapped != int(f):
                snaps.append(1)
            return snapped, sizes
        mod.find_bbox_size_change = safe_change
    os.chdir(out)
    if a.method == 'bbox-dynamics' and (out / 'detections').is_dir() and len(list((out / 'detections').glob('*.json'))) == n:
        # Step 1 (organizer YOLO11x + ByteTrack detections) is complete and cached. Steps 2-3 are replicated with the
        # organizer's own functions plus three declared guards: clips whose detection list is empty (22; the organizer
        # decoder read no frame) get the official naive prediction; KernelCPD failures fall back to the middle frame;
        # the change-point frame is snapped to the nearest decoded frame (gap clips), as in safe_change above.
        import pandas as pd
        from itertools import combinations
        md = pd.read_csv(VIEW / 'metadata-real.csv', index_col='path'); rows, empty = [], 0
        for jf in sorted((out / 'detections').glob('*.json')):
            info = json.load(open(jf)); m = md.loc[info['path']]; fps = m['no_frames'] / m['duration']
            if not info['frames']:
                empty += 1
                rows.append({'path': info['path'], 'accident_time': m['duration'] / 2, 'center_x': .5, 'center_y': .5, 'type': 'single'})
                continue
            frame, _ = mod.find_bbox_size_change(info); frame = int(frame)
            bboxes = next(b for f, b in zip(info['frames'], info['bboxes']) if f == frame)
            if len(bboxes) == 0:
                cx, cy = .5, .5
            else:
                cs = [mod.midpoint((x1, y1), (x2, y2)) for (x1, y1, x2, y2) in bboxes]
                if len(cs) == 1:
                    cx, cy = cs[0][0] / m['width'], cs[0][1] / m['height']
                else:
                    c1, c2 = min(combinations(cs, 2), key=lambda p: mod.euclidean_distance(p[0], p[1]))
                    pc = mod.midpoint(c1, c2); cx, cy = pc[0] / m['width'], pc[1] / m['height']
            rows.append({'path': info['path'], 'accident_time': frame / fps, 'center_x': cx, 'center_y': cy, 'type': 'single'})
        pd.DataFrame(rows).to_csv(out / f'output_{name}.csv', index=False)
        fallbacks.extend(['EmptyDetections'] * empty)
    else:
        old = sys.argv; sys.argv = argv
        try:
            mod.main()
        finally:
            sys.argv = old
    import pandas as pd
    pred = pd.read_csv(out / f'output_{name}.csv')
    if a.method == 'naive':
        pred['type'] = 'single'  # native CSV copies the (here blinded) GT type; documented rule is constant 'single'
    pred[['path', 'accident_time', 'center_x', 'center_y', 'type']].to_csv(out / 'predictions.csv', index=False)
    extra = {'cpd_fallback_clips': len(fallbacks), 'gap_snapped_clips': len(snaps)} if a.method == 'bbox-dynamics' else {}
    (out / 'receipt.json').write_text(json.dumps({'method': a.method, 'clips': n, 'rows': len(pred), 'blind_view': str(VIEW),
                                                  'organizer_commit': '38b2297', 'labels_visible_to_method': False, **extra}, indent=1))
    print('DONE', len(pred))


if __name__ == '__main__':
    main()
