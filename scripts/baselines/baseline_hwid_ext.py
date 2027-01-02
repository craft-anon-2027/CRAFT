"""External baselines on HWID12 (12 highway incident & normal classes), writing closed-set JSONL {clip, label, probs}:

  clip_zs   : CLIP ViT-B/16 (Radford et al., ICML 2021) zero-shot on 8 uniformly sampled frames.
  xclip_zs  : X-CLIP Base/32 (Ni et al., ECCV 2022) zero-shot video-text alignment on 8 frames.
  clip_lp   : CLIP ViT-B/16 L2-regularized linear probe trained on train split (supports multi-seed bootstrap/init).
  temp_clip : VadCLIP-inspired (Wu et al., AAAI 2024) temporal self-attention + text-prototype alignment over 16-frame
              CLIP ViT-B/16 sequences, trained on train split (multi-seed).
  videomae  : VideoMAE-Base (Tong et al., NeurIPS 2022, Kinetics-400) end-to-end fine-tuned on 16-frame clips (multi-seed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import hwid as W  # noqa: E402
import hxlib as H  # noqa: E402

PROMPTS = [f'a highway surveillance video of {n}' for n in W.NAMES]


def uniform_frames(path, n, size=None):
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if w <= 0 or nf <= 0:
        cap.release()
        return []
    want = sorted(set(np.linspace(0, max(0, nf - 1), n).round().astype(int)))
    pos_map = {}
    fi, k = 0, 0
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[k]:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            pos_map[fi] = cv2.resize(fr, (size, size), interpolation=cv2.INTER_AREA) if size else fr
            k += 1
        fi += 1
    cap.release()
    if not pos_map:
        return []
    raw_idxs = np.linspace(0, max(0, nf - 1), n).round().astype(int)
    avail = sorted(pos_map)
    out = [pos_map[i] if i in pos_map else pos_map[avail[-1]] for i in raw_idxs]
    return out


def extract_clip_seq_cache(items, n_frames: int, dev: str, cache_path: Path):
    if cache_path.exists():
        ck = torch.load(cache_path, map_location='cpu', weights_only=True)
        return ck['seq'], ck['text'], float(ck['scale'])
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(str(H.MODEL_ROOT / 'clip-vit-base-patch16')).to(dev).eval()
    pr = CLIPProcessor.from_pretrained(str(H.MODEL_ROOT / 'clip-vit-base-patch16'))
    seq = {}
    with torch.no_grad():
        t = pr(text=PROMPTS, return_tensors='pt', padding=True).to(dev)
        tf = m.get_text_features(**t)
        if not isinstance(tf, torch.Tensor):
            tf = tf.pooler_output
        te = F.normalize(tf.float(), dim=-1).cpu()
        scale = float(m.logit_scale.detach().exp().item())
        for it in items:
            fr = uniform_frames(it['path'], n_frames, 224)
            if not fr:
                continue
            x = pr(images=fr, return_tensors='pt').to(dev)
            imf = m.get_image_features(**x)
            if not isinstance(imf, torch.Tensor):
                imf = imf.pooler_output
            seq[it['clip']] = F.normalize(imf.float(), dim=-1).cpu()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'seq': seq, 'text': te, 'scale': scale}, cache_path)
    return seq, te, scale


class TemporalAlignHead(nn.Module):
    """Temporal Transformer + visual-text cosine classifier (VadCLIP-style temporal anomaly head)."""
    def __init__(self, d_model: int, text_proto: torch.Tensor, n_frames: int = 16):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, n_frames, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
                                               dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn_pool = nn.Linear(d_model, 1)
        self.proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 12)
        self.register_buffer('text_proto', text_proto)
        self.logit_scale = nn.Parameter(torch.tensor(2.65))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x + self.pos[:, :x.size(1)])
        w = torch.softmax(self.attn_pool(h), dim=1)
        pooled = (w * h).sum(dim=1)
        v = F.normalize(self.proj(pooled), dim=-1)
        t_logits = self.logit_scale.exp().clamp(max=100.0) * (v @ self.text_proto.t())
        return 0.5 * t_logits + 0.5 * self.head(pooled)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=('clip_zs', 'clip_lp', 'temp_clip', 'xclip_zs', 'videomae'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train', default='')
    ap.add_argument('--test', default='')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    items = {it['clip']: it for it in W.load_items(present_only=True)}
    tr_file = Path(a.train) if a.train else (H.R / 'configs/splits/hwid12_train_valid.txt')
    te_file = Path(a.test) if a.test else (H.R / 'configs/splits/hwid12_test_valid.txt')
    if not tr_file.exists():
        tr_file = H.WORK_ROOT / 'hx/hwid/train.txt'
        te_file = H.WORK_ROOT / 'hx/hwid/test.txt'
    tr = [c.strip() for c in tr_file.read_text().splitlines() if c.strip() in items]
    te = [c.strip() for c in te_file.read_text().splitlines() if c.strip() in items]
    all_ids = sorted(set(tr) | set(te))

    rows: dict[str, np.ndarray] = {}
    cache_p = H.WORK_ROOT / 'craft/hwid/clip16_seq_cache.pt'

    if a.method in ('clip_zs', 'clip_lp', 'temp_clip'):
        seq, te_proto, scale = extract_clip_seq_cache([items[c] for c in all_ids], 16, dev, cache_p)
        if a.method == 'clip_zs':
            for c in all_ids:
                if c in seq:
                    e = F.normalize(seq[c][::2].mean(0), dim=-1)
                    rows[c] = torch.softmax(scale * (e @ te_proto.t()), 0).numpy()
                else:
                    rows[c] = np.full(12, 1.0 / 12.0)
        elif a.method == 'clip_lp':
            tr_c = [c for c in tr if c in seq]
            Xtr = torch.stack([F.normalize(seq[c].mean(0), dim=-1) for c in tr_c]).to(dev)
            ytr = torch.tensor([items[c]['label'] for c in tr_c], device=dev)
            lin = nn.Linear(Xtr.shape[1], 12).to(dev)
            opt = torch.optim.AdamW(lin.parameters(), lr=5e-2, weight_decay=1e-3)
            for _ in range(300):
                idx = torch.randint(0, len(Xtr), (min(512, len(Xtr)),), device=dev) if a.seed > 0 else torch.arange(len(Xtr), device=dev)
                loss = F.cross_entropy(lin(Xtr[idx] * 10.0), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            lin.eval()
            with torch.no_grad():
                for c in te:
                    if c in seq:
                        e = F.normalize(seq[c].mean(0), dim=-1).to(dev)
                        rows[c] = torch.softmax(lin(e * 10.0), 0).cpu().numpy()
                    else:
                        rows[c] = np.full(12, 1.0 / 12.0)
        else:  # temp_clip (VadCLIP-style temporal transformer)
            tr_c = [c for c in tr if c in seq]
            Xtr = torch.stack([seq[c] for c in tr_c])
            ytr = torch.tensor([items[c]['label'] for c in tr_c])
            head = TemporalAlignHead(Xtr.shape[-1], te_proto.to(dev), n_frames=16).to(dev)
            opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
            dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20 * len(dl))
            head.train()
            for _ in range(20):
                for xb, yb in dl:
                    loss = F.cross_entropy(head(xb.to(dev)), yb.to(dev))
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            head.eval()
            with torch.no_grad():
                for c in te:
                    if c in seq:
                        rows[c] = torch.softmax(head(seq[c].unsqueeze(0).to(dev))[0], 0).cpu().numpy()
                    else:
                        rows[c] = np.full(12, 1.0 / 12.0)

    elif a.method == 'xclip_zs':
        from transformers import XCLIPModel, XCLIPProcessor
        p = str(H.MODEL_ROOT / 'xclip-base-patch32')
        m = XCLIPModel.from_pretrained(p).to(dev).eval()
        pr = XCLIPProcessor.from_pretrained(p)
        tok = pr.tokenizer(PROMPTS, return_tensors='pt', padding=True).to(dev)
        with torch.no_grad():
            for c in all_ids:
                fr = uniform_frames(items[c]['path'], 8, 224)
                if not fr:
                    rows[c] = np.full(12, 1.0 / 12.0)
                    continue
                vid = pr.image_processor(list(fr), return_tensors='pt')['pixel_values'].to(dev)
                if vid.ndim == 4:
                    vid = vid.unsqueeze(0)
                rows[c] = torch.softmax(m(pixel_values=vid, **tok).logits_per_video[0].float(), 0).cpu().numpy()

    else:  # videomae fine-tuning
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
        p = str(H.MODEL_ROOT / 'videomae-base-finetuned-kinetics')
        pr = VideoMAEImageProcessor.from_pretrained(p)
        m = VideoMAEForVideoClassification.from_pretrained(p, num_labels=12, ignore_mismatched_sizes=True).to(dev)

        class DS(torch.utils.data.Dataset):
            def __init__(self, ids):
                self.ids = ids
            def __len__(self):
                return len(self.ids)
            def __getitem__(self, i):
                c = self.ids[i]; fr = uniform_frames(items[c]['path'], 16, 224)
                x = pr(fr, return_tensors='pt')['pixel_values'][0] if fr else torch.zeros(16, 3, 224, 224)
                return x, items[c]['label'], c

        g = torch.Generator(); g.manual_seed(a.seed)
        dl = torch.utils.data.DataLoader(DS(tr), batch_size=8, shuffle=True, num_workers=6, drop_last=True, generator=g)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=0.05)
        epochs = 6
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-5, total_steps=epochs * len(dl), pct_start=0.1)
        m.train()
        for ep in range(epochs):
            tot = []
            for x, y, _ in dl:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(pixel_values=x.to(dev)).logits.float(), y.to(dev))
                opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot.append(loss.item())
            print(json.dumps({'method': 'videomae', 'seed': a.seed, 'epoch': ep, 'loss': round(float(np.mean(tot)), 4)}), flush=True)
        m.eval()
        with torch.no_grad():
            for x, _, cs in torch.utils.data.DataLoader(DS(te), batch_size=8, num_workers=6):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pz = torch.softmax(m(pixel_values=x.to(dev)).logits.float(), 1).cpu().numpy()
                for c, pp in zip(cs, pz):
                    rows[c] = pp

    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, 'w', encoding='utf-8') as fo:
        for c in sorted(rows):
            fo.write(json.dumps({'clip': c, 'label': items[c]['label'], 'probs': np.round(np.asarray(rows[c], float), 5).tolist()}) + '\n')
    print('DONE', a.method, 'seed', a.seed, 'rows', len(rows), flush=True)


if __name__ == '__main__':
    main()
