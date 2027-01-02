"""External baseline: ACCIDENT organizer VLM protocol, end-to-end (accidentbench/ACCIDENT 38b2297, Qwen2.5-VL-7B).

Uses the organizer's QwenVLReasoner unchanged:
  temporal: every round(fps*0.5)-th frame, "Is there a traffic accident or collision? Yes or No answer only.",
            first 'yes' frame = onset (no 'yes' -> clip midpoint, the official naive time; declared);
  spatial:  the frame at the predicted onset, organizer pointing prompt; parsed point (pixel coordinates of the
            processor-resized image) normalised by that size; unparsable -> image centre;
  type:     the same full frame, organizer cls_prompt1 (with their class definitions), match_to_class;
            'single-vehicle' -> 'single'; unmatched -> 'single'.
For the 507 IID-train clips the temporal outputs of the earlier verified run
(runs/accident_iid_train507_qwen_temporal_seed42_native_cu_sdpa_v2) are reused (same code/model/sampling).
Usage: baseline_organizer_vlm.py --ids ids.txt --out out.jsonl [--shard i --nshard n]
"""
import argparse
import csv
import json
import math
import os
import sys
import time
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
CLS1 = ("What type of traffic accident is shown? Choose one from: "
        "t-bone - One vehicle crashes perpendicularly into the side of another."
        "sideswipe - Two vehicles traveling scrape along each other’s sides."
        "rear-end - One vehicle collides with the back of another."
        "single - A crash involving only one vehicle, with no other vehicles hit."
        "head-on - Two vehicles traveling in opposite directions collide front to front."
        "Return only single word")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    os.environ['ACCIDENT_QWEN_MODEL_PATH'] = str(MODEL_ROOT / 'Qwen2.5-VL-7B-Instruct')
    sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'baselines/llm'))
    from reasoning.qwen import QwenVLReasoner
    from reasoning.utils import get_every_nth_frame, get_frame_by_id
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    import hxlib as H
    meta = H.load_meta()
    prev = {}
    pf = WORK_ROOT / 'accident_iid_train507_qwen_temporal_seed42_native_cu_sdpa_v2/predictions.csv'
    for r in csv.DictReader(open(pf)):
        prev[H.clip_id(r['path'])] = None if r['pred_frame'] in ('', 'nan', 'None') else int(float(r['pred_frame']))
    clips = [H.clip_id(x.strip()) for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl'))
    try:
        import fcntl
        lock = open(str(out) + '.lock', 'w')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except OSError:
        print('LOCKED by another writer; exiting', flush=True); return
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    # Same runtime as the reused verified dev run (native_cu_seqlens_torch_flash_sdpa_v2): vision attention computed
    # block-wise without materialising the dense mask (mathematically equivalent; the default sdpa path runs out of
    # memory on high-resolution frames on a 24 GB GPU). Decoder, processor, prompts and generation unchanged.
    sys.path.insert(0, str(R / 'scripts/benchmark-accident'))
    import torch
    import run_qwen_cu_sdpa as CU
    rt = WORK_ROOT / 'hx/test/organizer_qwen_runtime'; rt.mkdir(parents=True, exist_ok=True)
    CU.install_runtime(torch, rt)
    model = QwenVLReasoner()
    ip = model.processor.image_processor
    with open(out, 'a') as fo:
        for c in clips:
            if c in done:
                continue
            t0 = time.time(); d = meta[c]; vp = str(DATA_ROOT / 'accident-v9' / d['path'])
            fps = d['no_frames'] / d['duration']
            if c in prev:
                fid, src = prev[c], 'reused_verified_dev_run'
            else:
                imgs = get_every_nth_frame(vp, n=round(fps * 0.5))
                fid, _ = model.accident_temporal_reasoning(imgs); src = 'computed'
            fid = None if fid is None else int(fid)
            t_pred = d['duration'] / 2 if fid is None else fid / fps
            frame = get_frame_by_id(vp, int(fid) if fid is not None else int(round(t_pred * fps)))
            (x, y), sp_raw = model.accident_spatial_reasoning(frame)
            W, Hh = frame.size
            rh, rw = smart_resize(Hh, W, factor=28, min_pixels=ip.min_pixels, max_pixels=ip.max_pixels)
            cx, cy = (0.5, 0.5) if x is None else (min(max(x / rw, 0), 1), min(max(y / rh, 0), 1))
            label, ty_raw = model.accident_cause_reasoning(frame, CLS1)
            ty = {'single-vehicle': 'single'}.get(label, label) if label else 'single'
            pred = {'accident_time': float(t_pred), 'center_x': float(cx), 'center_y': float(cy), 'type': ty}
            fo.write(json.dumps({'clip': c, 'pred': pred, 'onset_frame': fid, 'temporal_source': src, 'spatial_raw': sp_raw,
                                 'type_raw': ty_raw, 'seconds': round(time.time() - t0, 2)}) + '\n'); fo.flush()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
