"""Huang et al. two-pass zero-shot grounding (arXiv 2605.01512) re-implemented with Qwen3-VL-8B (same-backbone baseline).

Verbatim prompts (their App. A); frame sampling and gates as in their Sec. 3:
  Pass 1: full clip, 1 fps, <= 30 frames, 720 px long edge, frames as images "frame k" -> {"time","x","y","type"}.
  Pass 2: window [t1 - 3, t1 + 3] at 5 fps, <= 30 frames, 1024 px, each frame labelled with its timestamp -> time / -1, x, y.
  Gate 1 (time): t* = t1 if t2 < 0 or t2 within tau = 0.3 s of a window edge, else t2.
  Gate 2 (space): Pass-2 point unless any coordinate is within m = 10 of the [0, 1000] border.
  Typing: their Gemini 3.1 flash-lite call is replaced by the same 8B model with their verbatim typing prompt on the
          ~6 s clip ending ~1 s after t* (5 fps), cropped 2.5x around (x*, y*); Pass-1 type as backup.
Temperature: greedy (theirs 0.1). Output jsonl: clip, pass1, pass2, type answer, pred, seconds. Resumable, sharded.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hxlib as H  # noqa: E402
from craft import map_type  # noqa: E402
from vlm import QwenVL, parse_json  # noqa: E402

P1 = ('This is a traffic surveillance video sampled at 1 frame per second. Frame numbers correspond to seconds in the '
      'video (frame 0 = 0s, frame 1 = 1s, ...). The video duration is {duration} seconds.\n\nA traffic accident occurs in '
      'this video. Please analyze carefully and answer:\n\n1. Time: At what second does the collision or accident impact '
      'occur?\n2. Location: Point to the exact location in the frame where the impact happens. Return coordinates as values '
      'between 0 and 1000, where (0,0) is top-left and (1000,1000) is bottom-right of the frame.\n3. Type: head-on, '
      'rear-end, t-bone, sideswipe, or single.\n\nReturn ONLY a JSON object:\n{{"time": <seconds>, "x": <0-1000>, '
      '"y": <0-1000>, "type": "<type>"}}')
P2 = ('These frames are extracted at 5 frames per second from a traffic surveillance video. Each frame is labeled with its '
      'precise timestamp. The time window shown is from {start}s to {end}s.\n\nA traffic accident occurs somewhere in this '
      'video. If the collision happens within this time window, identify:\n1. Exact time: The precise moment (to 0.1 '
      'second) of collision or impact.\n2. Exact location: The impact point, as coordinates between 0 and 1000.\n\nIf you '
      'cannot see a collision in these frames, return time as -1.\n\nReturn ONLY a JSON object:\n{{"time": <seconds with '
      '1 decimal or -1>, "x": <0-1000>, "y": <0-1000>}}')
PT = ('A traffic collision HAS occurred in this surveillance clip. You MUST classify its type. This clip shows ~6 seconds '
      'leading up to and including the collision moment.\n\nCollision types - pick exactly ONE:\n- head_on: Two vehicles '
      'approach from OPPOSITE directions, collide front-to-front.\n- rear_end: Two vehicles travel SAME direction; trailing '
      'one hits leading one from behind.\n- t_bone: One vehicle strikes the SIDE of another at roughly 90 degrees.\n'
      '- sideswipe: Two vehicles in parallel lanes make lateral/glancing contact.\n- single: Only ONE vehicle involved.\n\n'
      'Watch vehicle MOTION carefully across the clip. You MUST pick the most likely type.')
TYPE_MAP = {'head_on': 'head-on', 'rear_end': 'rear-end', 't_bone': 't-bone', 'sideswipe': 'sideswipe', 'single': 'single'}


def grab(path, times, fps, nf, long_side, crop=None):
    want = sorted({int(np.clip(round(t * fps), 0, nf - 1)) for t in times})
    cap = cv2.VideoCapture(str(path)); out, fi, k = {}, 0, 0
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[k]:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            if crop is not None:
                h, w = fr.shape[:2]; x0, y0, x1, y1 = crop
                fr = fr[int(y0 * h):max(int(y0 * h) + 32, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 32, int(x1 * w))]
            h, w = fr.shape[:2]; s = long_side / max(h, w)
            out[fi] = cv2.resize(fr, (max(32, int(round(w * s / 32)) * 32), max(32, int(round(h * s / 32)) * 32)),
                                 interpolation=cv2.INTER_AREA); k += 1
        fi += 1
    cap.release()
    return [(i, out[i]) for i in want if i in out]


def num(js, k, default=None):
    try:
        return float(js.get(k))
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    a = ap.parse_args()
    meta = H.load_meta()
    clips = [H.clip_id(x.strip()) for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl'))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    vl = QwenVL(a.model)
    with open(out, 'a') as fo:
        for c in clips:
            if c in done:
                continue
            t0 = time.time(); path = H.DATA_ROOT / 'accident-v9' / meta[c]['path']
            cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            dur = nf / fps
            # Pass 1
            secs = np.arange(0, dur, 1.0)
            if len(secs) > 30:
                secs = secs[np.linspace(0, len(secs) - 1, 30).round().astype(int)]
            f1 = grab(path, secs, fps, nf, 720)
            parts = []
            for (i, im) in f1:
                parts += [f'frame {int(round(i / fps))}', im]
            parts.append(P1.format(duration=round(dur, 1)))
            a1, _ = vl.generate_interleaved(parts, max_new_tokens=256); j1 = parse_json(a1) or {}
            t1 = float(np.clip(num(j1, 'time', dur / 2), 0, dur)); x1 = num(j1, 'x', 500.0); y1 = num(j1, 'y', 500.0)
            c1 = map_type(j1.get('type', 'single'))
            # Pass 2
            lo, hi = max(0.0, t1 - 3), min(dur, t1 + 3)
            ts = np.arange(lo, hi + 1e-6, 0.2)[:30]
            a2, side2 = None, None
            for side2 in (1024, 768, 512):  # 30 frames at 1024 px can exceed 24 GB in HF; smaller side only on OOM
                f2 = grab(path, ts, fps, nf, side2)
                parts = []
                for (i, im) in f2:
                    parts += [f'[{i / fps:.1f}s]', im]
                parts.append(P2.format(start=round(lo, 1), end=round(hi, 1)))
                oom = False
                try:
                    a2, _ = vl.generate_interleaved(parts, max_new_tokens=256)
                except torch.cuda.OutOfMemoryError:
                    oom = True
                if oom:
                    a2 = None; torch.cuda.empty_cache(); continue
                break
            a2 = a2 or ''; j2 = parse_json(a2) or {}
            t2 = num(j2, 'time', -1.0); x2 = num(j2, 'x'); y2 = num(j2, 'y')
            ts_ = t1 if (t2 is None or t2 < 0 or abs(t2 - lo) < 0.3 or abs(t2 - hi) < 0.3) else float(np.clip(t2, 0, dur))
            ok2 = x2 is not None and y2 is not None and 10 <= x2 <= 990 and 10 <= y2 <= 990
            xs, ys = (x2, y2) if ok2 else (x1, y1)
            xs, ys = float(np.clip(xs / 1000, 0, 1)), float(np.clip(ys / 1000, 0, 1))
            # Typing: ~6 s clip up to ~1 s after t*, 5 fps, crop 2.5x around the point
            hw = 0.5 / 2.5
            cx, cy = float(np.clip(xs, hw, 1 - hw)), float(np.clip(ys, hw, 1 - hw))
            fr3 = grab(path, np.arange(max(0, ts_ - 5), min(dur, ts_ + 1) + 1e-6, 0.2), fps, nf, 640,
                       crop=(cx - hw, cy - hw, cx + hw, cy + hw))
            ctype = c1; a3 = ''
            if len(fr3) >= 2:
                idx = [i for i, _ in fr3]; ims = np.stack([im for _, im in fr3])
                a3, _ = vl.generate(ims, idx, fps, PT + '\nAnswer with the type name only.', nf, max_new_tokens=16)
                m = re.search(r'head[_ -]?on|rear[_ -]?end|t[_ -]?bone|sideswipe|single', a3.lower())
                if m:
                    ctype = TYPE_MAP.get(m.group(0).replace('-', '_').replace(' ', '_'), c1)
            pred = {'accident_time': ts_, 'center_x': xs, 'center_y': ys, 'type': ctype}
            fo.write(json.dumps({'clip': c, 'pass1': a1, 'pass2': a2, 'pass2_side': side2, 'type_ans': a3, 'pred': pred,
                                 'seconds': round(time.time() - t0, 2)}) + '\n'); fo.flush()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
