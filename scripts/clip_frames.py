"""CLIP ViT-B/16 frame embeddings at a fixed 5 fps for ACCIDENT clips (CRAFT evidence features).

data/hx/clip5/<clip>.npz: idx (native frame indices), t (seconds), emb (n, 512) L2-normalised image embeddings
(projected CLS), grid (n, 7, 7, 512) L2-normalised projected patch tokens average-pooled 2x2 (for spatial evidence).
Usage: clip_frames.py --ids ids.txt [--shard i --nshard n]
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
OUT = DATA_ROOT / 'hx/clip5'
RATE = 5.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ids', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    from transformers import CLIPModel
    m = CLIPModel.from_pretrained(str(MODEL_ROOT / 'clip-vit-base-patch16')).cuda().eval().half()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device='cuda').view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device='cuda').view(1, 3, 1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    rels = [x.strip() for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    for n, rel in enumerate(rels):
        clip = Path(rel).stem; out = OUT / f'{clip}.npz'
        if out.exists():
            continue
        cap = cv2.VideoCapture(str(DATA_ROOT / 'accident-v9' / rel)); fps = cap.get(cv2.CAP_PROP_FPS)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = np.unique(np.round(np.arange(0, nf / fps, 1 / RATE) * fps).astype(int)); want = want[want < nf]
        frames, idx, fi, k = [], [], 0, 0
        while k < len(want):
            ok, fr = cap.read()
            if not ok:
                break
            if fi == want[k]:
                frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)); idx.append(fi); k += 1
            fi += 1
        cap.release()
        embs, grids = [], []
        with torch.inference_mode():
            for i in range(0, len(frames), 128):
                x = torch.from_numpy(np.stack(frames[i:i + 128])).cuda().permute(0, 3, 1, 2).half() / 255
                x = (x - mean.half()) / std.half()
                vo = m.vision_model(pixel_values=x)
                cls = m.visual_projection(vo.pooler_output)
                pt = m.visual_projection(m.vision_model.post_layernorm(vo.last_hidden_state[:, 1:]))  # (b,196,512)
                pt = pt.view(-1, 14, 14, 512).permute(0, 3, 1, 2)
                pt = torch.nn.functional.avg_pool2d(pt, 2).permute(0, 2, 3, 1)  # (b,7,7,512)
                embs.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
                grids.append(torch.nn.functional.normalize(pt.float(), dim=-1).cpu().numpy().astype(np.float16))
        tmp = out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, idx=np.array(idx), t=np.array(idx) / fps, fps=fps, emb=np.concatenate(embs).astype(np.float16),
                            grid=np.concatenate(grids))
        os.replace(tmp, out)
        print(n, len(rels), clip, len(idx), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    sys.exit(main())
