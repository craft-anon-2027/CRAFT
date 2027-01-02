"""CRAFT inference on ACCIDENT:
  Step 1 (C1-Hierarchy) : Lens 0 (Global pair-stamped scan) -> Lens 1 (Asymmetric [-3.0s,+1.5s] 4fps + context) ->
                          Lens 2 (Sub-second 8fps zoom) -> Outlier-gated Gaussian-Mixture MBR onset t*.
  Step 2 (C2-PoE)       : Pre-impact kinematic factor probes + operational-definition probe -> exact taxonomy PoE c*.
  Step 3 (C3-Spatial)   : Dual-bracket 1280px onset-anchored participant union boxes + contact-interface point -> p*.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import craft as C  # noqa: E402
import hxlib as H  # noqa: E402
from craft import map_type  # noqa: E402
from vlm import QwenVL, parse_json  # noqa: E402


def clip_header(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, nf


def _to_rgb_capped(bgr: np.ndarray, max_side: int = C.GR_SIDE) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        rgb = cv2.resize(rgb, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return rgb


def decode_needed_frames(path: Path, indices: set[int], seek_ok: bool = False) -> tuple[float, int, dict[int, np.ndarray]]:
    want = sorted(i for i in indices if i >= 0)
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: dict[int, np.ndarray] = {}
    if not want:
        cap.release()
        return fps, nf, out
    fi, k = 0, 0
    if seek_ok and want[0] >= 60 and (want[-1] - want[0]) <= 180:
        if cap.set(cv2.CAP_PROP_POS_FRAMES, want[0]):
            fi = want[0]
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[k]:
            out[fi] = _to_rgb_capped(fr)
            k += 1
        fi += 1
    cap.release()
    # Fallback to sequential scan if container seek landed past target
    if seek_ok and len(out) < len(want) and want[0] < nf:
        cap2 = cv2.VideoCapture(str(path))
        fi2, k2 = 0, 0
        miss = [w for w in want if w not in out]
        while k2 < len(miss):
            ok, fr = cap2.read()
            if not ok:
                break
            if fi2 == miss[k2]:
                out[fi2] = _to_rgb_capped(fr)
                k2 += 1
            fi2 += 1
        cap2.release()
    return fps, nf, out


def prefetch_clip(path: Path):
    fps, nf = clip_header(path)
    dur = nf / max(fps, 1e-3)
    wins = C.global_windows(dur)
    win_idx = [C.window_frame_indices(lo, hi, fps, nf, C.GL_FPS, C.GL_MAX_FRAMES) for lo, hi in wins]
    need = {int(i) for ix in win_idx for i in ix}
    _, _, raw = decode_needed_frames(path, need)
    return fps, nf, dur, wins, win_idx, raw


def nearest_frame(raw: dict[int, np.ndarray], idx: int) -> tuple[int, np.ndarray] | None:
    if idx in raw:
        return idx, raw[idx]
    if not raw:
        return None
    keys = sorted(raw)
    pos = min(len(keys) - 1, int(np.searchsorted(keys, idx)))
    if pos > 0 and abs(keys[pos - 1] - idx) < abs(keys[pos] - idx):
        pos -= 1
    return keys[pos], raw[keys[pos]]


def parse_global_ans(ans: str, dur: float, scale_wh: tuple[float, float] = (1000.0, 1000.0)) -> tuple[dict, bool]:
    sx, sy = float(scale_wh[0]), float(scale_wh[1])
    p = {'accident_time': 0.35 * dur, 'center_x': 0.5, 'center_y': 0.5, 'type': 'rear-end'}
    js = parse_json(ans)
    if not isinstance(js, dict):
        m = re.search(r'(\d+(?:\.\d+)?)\s*(?:s|sec|second)?', ans)
        if m:
            try:
                p['accident_time'] = float(np.clip(float(m.group(1)), 0.0, dur))
                return p, True
            except Exception:
                pass
        return p, False
    raw_t = js.get('accident_time')
    if raw_t is not None:
        try:
            p['accident_time'] = float(np.clip(float(raw_t), 0.0, dur))
        except Exception:
            pass
    pt = js.get('point') if js.get('point') is not None else js.get('point_2d')
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        try:
            vx, vy = float(pt[0]), float(pt[1])
            if vx > 1.0 or vy > 1.0:
                vx, vy = vx / sx, vy / sy
            p['center_x'] = float(np.clip(vx, 0.0, 1.0))
            p['center_y'] = float(np.clip(vy, 0.0, 1.0))
        except Exception:
            pass
    elif 'center_x' in js and 'center_y' in js:
        try:
            vx, vy = float(js['center_x']), float(js['center_y'])
            if vx > 1.0 or vy > 1.0:
                vx, vy = vx / sx, vy / sy
            p['center_x'] = float(np.clip(vx, 0.0, 1.0))
            p['center_y'] = float(np.clip(vy, 0.0, 1.0))
        except Exception:
            pass
    if js.get('type'):
        p['type'] = map_type(js.get('type'))
    return p, True


def parse_time_ans(ans: str, dur: float) -> float | None:
    js = parse_json(ans)
    if isinstance(js, dict) and js.get('accident_time') is not None:
        try:
            v = float(js['accident_time'])
            if 0.0 <= v <= dur:
                return v
        except Exception:
            pass
    m = re.search(r'(\d+(?:\.\d+)?)\s*(?:s|sec|second)?', ans)
    if m:
        try:
            v = float(m.group(1))
            if 0.0 <= v <= dur:
                return v
        except Exception:
            pass
    return None


def merge_two_passes(p1: dict, p2: dict, wins: list[tuple[float, float]]) -> dict:
    (_, hi1), (lo2, _) = wins[0], wins[1]
    v1, v2 = p1.get('valid_time', True), p2.get('valid_time', True)
    if v1 and not v2:
        return dict(p1)
    if v2 and not v1:
        return dict(p2)
    t1, t2 = p1['accident_time'], p2['accident_time']
    if t2 > hi1:
        return dict(p2)
    if t1 < lo2:
        return dict(p1)
    return {
        'accident_time': 0.5 * (t1 + t2),
        'center_x': 0.5 * (p1['center_x'] + p2['center_x']),
        'center_y': 0.5 * (p1['center_y'] + p2['center_y']),
        'type': p1['type'],
    }


def gen_stamped_seq(vl: QwenVL, raw_all: dict[int, np.ndarray], ix: np.ndarray, fps: float, nf: int, side: int, head: str, tail: str, max_new: int = 56):
    frs, idxs = [], []
    for fi_k in ix:
        nf_got = nearest_frame(raw_all, int(fi_k))
        if nf_got is not None:
            real_i, rgb = nf_got
            frs.append(rgb); idxs.append(real_i)
    if len(frs) < 2:
        return '', 0
    vid, got_ix = C.stamp_pair_video(frs, idxs, fps, side)
    prompt = (head + tail).strip()
    try:
        return vl.generate(vid, got_ix, fps, prompt, nf, max_new_tokens=max_new)
    except Exception:
        import torch
        torch.cuda.empty_cache()
        vid_s, got_s = C.stamp_pair_video(frs, idxs, fps, side, max_patches=20480)
        return vl.generate(vid_s, got_s, fps, prompt, nf, max_new_tokens=max_new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--model', default=str(H.MODEL_ROOT / 'Qwen3-VL-8B-Instruct'))
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--with_pt_ablation', action='store_true', default=False)
    a = ap.parse_args()

    meta = {**H.load_meta_synth(), **H.load_meta()} if H.META_SYN.exists() else H.load_meta()
    clips = [H.clip_id(x.strip()) for x in Path(a.ids).read_text().splitlines() if x.strip()][a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl'))
    out.parent.mkdir(parents=True, exist_ok=True)
    stem_prefix = re.sub(r'(?:\.s\d+)?\.jsonl$', '', out.name)
    def _done_set() -> set[str]:
        s_done: set[str] = set()
        for sib in out.parent.glob(f'{stem_prefix}*.jsonl'):
            sib_base = re.sub(r'(?:\.s\d+)?\.jsonl$', '', sib.name)
            if sib_base != stem_prefix and not sib_base.startswith(stem_prefix + '_'):
                continue
            try:
                s_done.update(json.loads(l)['clip'] for l in sib.read_text(encoding='utf-8').splitlines() if l.strip())
            except Exception:
                pass
        return s_done
    done = _done_set()
    todo = [c for c in clips if c not in done]

    vl = QwenVL(a.model)
    pool = ThreadPoolExecutor(4)
    path_of = lambda c: H.DATA_ROOT / 'accident-v9' / meta[c]['path']  # noqa: E731
    fut = {c: pool.submit(prefetch_clip, path_of(c)) for c in todo[:4]}

    with open(out, 'a', encoding='utf-8') as fo:
        for i, c in enumerate(todo):
            if i > 0 and i % 10 == 0:
                done = _done_set()
            if c in done:
                fut.pop(c, None)
                continue
            for c2 in todo[i + 1:i + 4]:
                if c2 not in fut and c2 not in done:
                    fut[c2] = pool.submit(prefetch_clip, path_of(c2))
            t_wall = time.time()
            path = path_of(c)
            fps, nf, dur, wins, win_idx, raw_all = (fut.pop(c).result() if c in fut else prefetch_clip(path))
            ntok, calls = 0, 0
            is_split = len(wins) > 1

            # --- Step 1: C1 Hierarchical Clock-Anchored Localization & GMM-MBR ---
            sample_rgb = next(iter(raw_all.values()), None)
            if vl.model_type == 'qwen2_5_vl' and sample_rgb is not None:
                n_p0 = max(1, (len(win_idx[0]) + 1) // 2) if win_idx else 1
                gh, gw = C._fit_dims(sample_rgb.shape[0], sample_rgb.shape[1], C.GL_SIDE, n_pairs=n_p0)
                gl_scale = (float(gw), float(gh))
            else:
                gl_scale = (1000.0, 1000.0)
            gl_preds, gl_raw = [], []
            for (w_lo, w_hi), ix in zip(wins, win_idx):
                head_gl = C.GLOBAL_HEAD.format(t_lo=w_lo, t_hi=w_hi, dur=dur)
                tail_gl = C.GLOBAL_SPLIT_TAIL.format(t_lo=w_lo, t_hi=w_hi) if is_split else C.GLOBAL_TAIL
                ans_gl, nt = gen_stamped_seq(vl, raw_all, ix, fps, nf, C.GL_SIDE, head_gl, tail_gl, max_new=56)
                ntok += nt; calls += 1
                js_gl = parse_json(ans_gl)
                raw_t = js_gl.get('accident_time') if isinstance(js_gl, dict) else None
                valid_t = True
                if is_split:
                    try:
                        if raw_t is not None and float(raw_t) < 0:
                            valid_t = False
                    except Exception:
                        pass
                gp, _ = parse_global_ans(ans_gl, dur, scale_wh=gl_scale)
                if not valid_t:
                    gp['accident_time'] = 0.5 * (w_lo + w_hi)
                gp['valid_time'] = valid_t
                gp['accident_time'] = float(np.clip(gp['accident_time'], 0.0, dur))
                gl_preds.append(gp); gl_raw.append(ans_gl)

            p_global = dict(gl_preds[0] if not is_split else merge_two_passes(gl_preds[0], gl_preds[1], wins))
            p_global.pop('valid_time', None)
            t0 = p_global['accident_time']

            # Lens 1: Asymmetric pre-impact context + 4 fps window at 960 px
            ix_l1 = C.lens1_indices(t0, dur, fps, nf)
            miss_l1 = set(map(int, ix_l1)) - raw_all.keys()
            if miss_l1:
                _, _, ex_l1 = decode_needed_frames(path, miss_l1, seek_ok=True)
                raw_all.update(ex_l1)
            ans_l1, nt = gen_stamped_seq(vl, raw_all, ix_l1, fps, nf, C.L1_SIDE, '', C.LENS1_PROMPT, max_new=28)
            ntok += nt; calls += 1
            t1 = parse_time_ans(ans_l1, dur)

            # Lens 2: Sub-second 8 fps contact zoom around coarse-mid consensus at 960 px
            t_mid = C.decode_gmm_mbr(t0, t1, None, dur, mode='lens1_only')
            ix_l2 = C.lens2_indices(t_mid, dur, fps, nf)
            miss_l2 = set(map(int, ix_l2)) - raw_all.keys()
            if miss_l2:
                _, _, ex_l2 = decode_needed_frames(path, miss_l2, seek_ok=True)
                raw_all.update(ex_l2)
            ans_l2, nt = gen_stamped_seq(vl, raw_all, ix_l2, fps, nf, C.L2_SIDE, '', C.LENS2_PROMPT, max_new=28)
            ntok += nt; calls += 1
            t2 = parse_time_ans(ans_l2, dur)

            t_mbr = C.decode_gmm_mbr(t0, t1, t2, dur, mode='mbr')
            t_argmax = C.decode_gmm_mbr(t0, t1, t2, dur, mode='argmax')
            t_l1only = C.decode_gmm_mbr(t0, t1, t2, dur, mode='lens1_only')
            t_l2raw = C.decode_gmm_mbr(t0, t1, t2, dur, mode='lens2_raw')

            # --- Step 2: C2 Factorized Kinematics + Exact Total-Probability Taxonomy PoE ---
            cw_lo, cw_hi = C.contact_window(t_mbr, dur)
            cw_ix = C.window_frame_indices(cw_lo, cw_hi, fps, nf, C.CW_FPS)
            gr_ix = [int(np.clip(round((t_mbr + off) * fps), 0, max(0, nf - 1))) for off in C.GR_OFFSETS]
            extra_need = (set(map(int, cw_ix)) | set(gr_ix)) - raw_all.keys()
            if extra_need:
                _, _, extra_raw = decode_needed_frames(path, extra_need, seek_ok=True)
                raw_all.update(extra_raw)

            got_cw = [int(j) for j in cw_ix if int(j) in raw_all]
            fp: dict[str, np.ndarray] = {}
            if len(got_cw) >= 2:
                fr_cw = C.resize_video_capped([raw_all[j] for j in got_cw], C.CW_SIDE, max_patches=10240)
                c2_prompts = [C.FACTOR_Q['vehicles'], C.FACTOR_Q['heading'], C.FACTOR_Q['contact'], C.TYPE_DEF_Q]
                if a.with_pt_ablation:
                    c2_prompts.append(C.TYPE_NODEF_Q)
                c2_items = [(fr_cw, got_cw, fps, q, nf) for q in c2_prompts]
                p5, nt = vl.next_token_probs_batch(c2_items, vl.letter_ids[:5], batch=1)
                ntok += nt; calls += len(c2_prompts)
                for idx_k, (fk, fn) in enumerate(C.FACTOR_N.items()):
                    v = p5[idx_k, :fn]; fp[fk] = v / max(1e-8, v.sum())
                p_def = p5[3, :5]; p_def = p_def / max(1e-8, p_def.sum())
                if a.with_pt_ablation:
                    p_nodef = p5[4, :5]; p_nodef = p_nodef / max(1e-8, p_nodef.sum())
                else:
                    p_nodef = p_def.copy()
            else:
                fp = {'vehicles': np.array([0.5, 0.5]), 'heading': np.full(3, 1 / 3), 'contact': np.full(4, 0.25)}
                p_def = np.full(5, 0.2); p_nodef = np.full(5, 0.2)

            p_comp = C.compose_factors(fp)
            p_poe = C.poe_type(p_def, p_comp, beta=C.POE_BETA)
            c_star = C.TYPES[int(np.argmax(p_poe))]

            # --- Step 3: C3 Dual-Bracket High-Res (1280px) Onset-Anchored Spatial MBR ---
            gr_imgs = []
            for j in gr_ix:
                got_f = nearest_frame(raw_all, j)
                if got_f is not None:
                    gr_imgs.append(C.resize_mult32(got_f[1], C.GR_SIDE))
            while 0 < len(gr_imgs) < 3:
                gr_imgs.append(gr_imgs[-1])

            pt_pre, box_pre, ans_pre = None, None, ''
            pt_post, box_post, pt_direct, ans_post = None, None, None, ''
            if len(gr_imgs) >= 3:
                im_pre, im_on, im_post = gr_imgs[0], gr_imgs[1], gr_imgs[2]
                gr_scale = (float(im_on.shape[1]), float(im_on.shape[0])) if vl.model_type == 'qwen2_5_vl' else (1000.0, 1000.0)
                ans_pre, nt = vl.generate_interleaved([C.GROUND_PRE_HEAD, im_pre, im_on, C.GROUND_PRE_TAIL], max_new_tokens=56)
                ntok += nt; calls += 1
                pt_pre, box_pre = C.parse_box_or_point(parse_json(ans_pre), scale_wh=gr_scale, raw_text=ans_pre)

                ans_post, nt = vl.generate_interleaved([C.GROUND_POST_HEAD, im_on, im_post, C.GROUND_POST_TAIL], max_new_tokens=64)
                ntok += nt; calls += 1
                js_post = parse_json(ans_post)
                pt_post, box_post = C.parse_box_or_point(js_post, scale_wh=gr_scale, raw_text=ans_post)
                pt_cand = (js_post.get('point') if js_post.get('point') is not None else js_post.get('point_2d')) if isinstance(js_post, dict) else None
                if pt_cand is None:
                    mp_d = re.search(r'"(?:point|point_2d)"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', ans_post)
                    if mp_d:
                        pt_cand = [float(mp_d.group(1)), float(mp_d.group(2))]
                if isinstance(pt_cand, (list, tuple)) and len(pt_cand) >= 2:
                    try:
                        vx, vy = float(pt_cand[0]), float(pt_cand[1])
                        if vx > 1.0 or vy > 1.0:
                            vx, vy = vx / gr_scale[0], vy / gr_scale[1]
                        pt_direct = (float(np.clip(vx, 0.0, 1.0)), float(np.clip(vy, 0.0, 1.0)))
                    except Exception:
                        pass

            cx_final, cy_final = C.decode_spatial_mbr(pt_pre, pt_post, [p_global['center_x'], p_global['center_y']], pt_direct=pt_direct)

            pred = {
                'accident_time': round(float(t_mbr), 4),
                'center_x': round(float(cx_final), 5),
                'center_y': round(float(cy_final), 5),
                'type': c_star,
            }
            rec = {
                'clip': c,
                'dur': round(float(dur), 3),
                'global_pred': p_global,
                'global_raw': gl_raw,
                't0': round(float(t0), 4),
                't1': round(float(t1), 4) if t1 is not None else None,
                't2': round(float(t2), 4) if t2 is not None else None,
                't_mbr': round(float(t_mbr), 4),
                't_argmax': round(float(t_argmax), 4),
                't_l1only': round(float(t_l1only), 4),
                't_l2raw': round(float(t_l2raw), 4),
                'cw': [round(cw_lo, 3), round(cw_hi, 3)],
                'factors': {k: np.round(v, 5).tolist() for k, v in fp.items()},
                'type_def': dict(zip(C.TYPES, np.round(p_def, 5).tolist())),
                'type_nodef': dict(zip(C.TYPES, np.round(p_nodef, 5).tolist())),
                'type_comp': dict(zip(C.TYPES, np.round(p_comp, 5).tolist())),
                'type_poe': dict(zip(C.TYPES, np.round(p_poe, 5).tolist())),
                'box_ans': ans_pre,
                'box': box_pre or box_post,
                'pt_pre': list(pt_pre) if pt_pre else None,
                'pt_post': list(pt_post) if pt_post else None,
                'pt_direct': list(pt_direct) if pt_direct else None,
                'pt_ans': ans_post,
                'pred': pred,
                'seconds': round(time.time() - t_wall, 2),
                'tokens': int(ntok),
                'calls': int(calls),
            }
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
    pool.shutdown(wait=False)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
