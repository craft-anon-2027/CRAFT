"""1st-place ACCIDENT pipeline (Tatematsu & Takahashi, arXiv 2605.29325; Apache-2.0 code, exp160b) run unchanged except
for the backbone: Qwen3-VL-8B-Instruct instead of Qwen3-VL-32B-Instruct-FP8 (same-backbone baseline).

Stages, prompts, frame sampling (4 fps, <= 128 frames, 960 px, burned-in timestamps, two passes for clips > 32 s),
damped time refinement (blend 0.35, max shift 1.5 s), single-frame point grounding and the scene-layout type rule are
the authors' code (external/first_place/src/exp160b). Scene layout is read from the benchmark metadata, as in the
authors' setup. vLLM, tensor parallel over the visible GPUs (the 98k-token context does not fit one 24 GB card).
Output jsonl: clip, prediction, full stage output, seconds. Resumable. --shard/--nshard over clips.
"""
import argparse
import csv
import json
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
sys.path.insert(0, str(R / 'external/first_place/src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--tp', type=int, default=2); ap.add_argument('--gpu_mem', type=float, default=0.92)
    ap.add_argument('--max_model_len', type=int, default=98304)
    a = ap.parse_args()
    from exp160b import DEFAULT_CONFIG, Exp160bPredictor, resolve_video
    root = DATA_ROOT / 'accident-v9'
    meta_csv = WORK_ROOT / 'hx/first_place/test_metadata.csv'
    meta_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / 'metadata-real.csv')))
    with open(meta_csv, 'w', newline='') as f:  # the columns the authors' code reads (no labels)
        w = csv.DictWriter(f, fieldnames=['path', 'scene_layout']); w.writeheader()
        for r in rows:
            w.writerow({'path': r['path'], 'scene_layout': r['scene_layout']})
    by_clip = {Path(r['path']).stem: r['path'] for r in rows}
    clips = [Path(x.strip()).stem for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(checkpoint=str(MODEL_ROOT / 'Qwen3-VL-8B-Instruct'), tensor_parallel_size=a.tp,
               gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, metadata_path=str(meta_csv))
    pred = Exp160bPredictor(config=cfg)
    with open(out, 'a') as fo:
        for c in clips:
            if c in done:
                continue
            t0 = time.time(); rel = by_clip[c]
            o = pred.predict_video(resolve_video(root, rel), video_rel=rel)
            fo.write(json.dumps({'clip': c, 'pred': o['prediction'], 'out': o, 'seconds': round(time.time() - t0, 2)},
                                default=str) + '\n'); fo.flush()
    print('DONE', flush=True)


if __name__ == '__main__':
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    main()
