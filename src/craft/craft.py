"""CRAFT core: Contact-State, Road-User, and Factorized-Taxonomy Reasoning for Traffic Incident Grounding.

Shared identically by inference (`run_craft.py`) and unified single-loss LoRA training (`train_craft.py`):
  (C1) Pair-Synchronized Multi-Rate Clock-Stamped Localization & Outlier-Gated GMM-MBR (When: t*):
       - Lens 0 (Global Clock-Stamped Scan): up to 64 pair-stamped frames at 768 px (split with 4 s overlap if dur > 32 s) -> t0.
       - Lens 1 (Asymmetric Pre-Impact Context + 4 fps Window): context [-8s, +4s] + dense [-3.0s, +1.5s] at 4 fps, 960 px -> t1.
       - Lens 2 (Sub-Second 8 fps Contact Zoom): ultra-dense [-1.25s, +1.00s] at 8 fps (0.125 s spacing, 960 px) -> t2.
       - Decoded via outlier-gated Gaussian-Mixture Minimum Bayes Risk (GMM-MBR) under target Gaussian kernel sigma_t.
  (C2) Pre-Impact Kinematic Factorization & Exact Total-Probability Taxonomy Program PoE (What: c*):
       On the contact window [t* - 2.0, t* + 1.5] s (4 fps, 832 px), queries three observable physical primitives
       (vehicle multiplicity, relative pre-impact heading, initial contacting surfaces), maps them via the exact
       Bayesian total-probability taxonomy program Pi, and fuses Pi with operational-definition likelihoods via PoE.
  (C3) Dual-Bracket High-Resolution Road-User Box & Contact-Interface Spatial MBR (Where: p*):
       Anchors both pre-to-onset (t* - 0.5 s, t*) and onset-to-overlap (t*, t* + 0.35 s) frame pairs on the exact
       impact frame I_{t*} at 1280 px, fusing participant union boxes and contact-interface coordinates via Spatial MBR.
"""
from __future__ import annotations

import math
import numpy as np

try:
    from . import taxonomy as TX
except ImportError:
    import taxonomy as TX  # type: ignore[no-redef]

TYPES = ('head-on', 'rear-end', 'sideswipe', 'single', 't-bone')

# C1 multi-scale pair-synchronized clock-stamped video parameters (VRAM-capped <= 32,768 ViT patches -> 0% OOM on 24 GB)
MAX_VIT_PATCHES = 32768
GL_FPS, GL_MAX_FRAMES, GL_SIDE = 2.5, 64, 768
GL_SPLIT_SEC, GL_OVERLAP_SEC = 32.0, 4.0

L1_CTX_BEFORE, L1_CTX_AFTER, L1_CTX_FPS = 8.0, 4.0, 0.5
L1_WIN_BEFORE, L1_WIN_AFTER, L1_WIN_FPS, L1_MAX_FRAMES, L1_SIDE = 3.0, 1.5, 4.0, 20, 960

L2_WIN_BEFORE, L2_WIN_AFTER, L2_WIN_FPS, L2_MAX_FRAMES, L2_SIDE = 1.25, 1.00, 8.0, 18, 960

# C2 parameters (contact window + factorized kinematics + PoE)
CW_BEFORE, CW_AFTER, CW_FPS, CW_SIDE = 2.0, 1.5, 4.0, 832
POE_BETA = 0.35

# C3 parameters (dual-bracket 1280px onset-anchored participant box + contact-point Spatial MBR)
GR_OFFSETS = (-0.5, 0.0, 0.35)
GR_SIDE = 1280
SPATIAL_SIGMA = 0.20

TYPEDEF = (
    'Collision types: '
    '"single" = only ONE vehicle is involved (hits a barrier, pole, wall, curb, guardrail, or object, leaves the road, overturns, or spins out without hitting another vehicle); '
    '"rear-end" = two vehicles moving in the same direction, the front of the trailing vehicle strikes the rear of the leading vehicle; '
    '"sideswipe" = two vehicles moving roughly parallel make side-to-side contact; '
    '"t-bone" = perpendicular collision where the front of one vehicle strikes the side of another at roughly 90 degrees; '
    '"head-on" = two vehicles moving in opposite directions collide front-to-front.\n'
)

GLOBAL_HEAD = (
    'These sequential CCTV traffic surveillance frames ({t_lo:.1f}s to {t_hi:.1f}s of a {dur:.1f}s video) show a traffic accident. '
    'Every frame pair has an exact burned-in timestamp (`t=XX.XXs`) in the top-left corner.\n'
)
GLOBAL_TAIL = (
    '\n' + TYPEDEF +
    'A traffic collision or single-vehicle crash DEFINITELY occurs in these frames (inspect all lanes carefully, including distant background traffic, intersections, ramps, and roadside barriers).\n'
    'Find the EXACT `t=XX.XXs` timestamp when vehicles FIRST make physical contact or a single vehicle FIRST hits an object/loses control (do NOT pick post-crash aftermath, spin-out, or stopped wreckage), the 2D impact coordinates, and the collision type.\n'
    'Output ONLY JSON:\n'
    '{{"accident_time": <float seconds>, "point": [<x 0-1000>, <y 0-1000>], "type": "<head-on|rear-end|sideswipe|single|t-bone>"}}'
)
GLOBAL_SPLIT_TAIL = (
    '\n' + TYPEDEF +
    'If NO collision occurs inside {t_lo:.1f}s-{t_hi:.1f}s, output ONLY {{"accident_time": -1, "point": [500, 500], "type": "single"}}. '
    'Otherwise, find the EXACT `t=XX.XXs` timestamp of FIRST physical contact, the 2D impact coordinates, and the collision type, and output ONLY JSON:\n'
    '{{"accident_time": <float seconds>, "point": [<x 0-1000>, <y 0-1000>], "type": "<head-on|rear-end|sideswipe|single|t-bone>"}}'
)

LENS1_PROMPT = (
    'These sequential CCTV frames show a traffic accident with broader before/after motion context and dense 4 fps frames around the collision. '
    'Every frame pair has an exact burned-in timestamp (`t=XX.XXs`) in the top-left corner.\n'
    'Identify the EXACT `t=XX.XXs` timestamp when vehicles FIRST make physical contact or a single vehicle FIRST hits an object (do NOT choose peak deformation, aftermath, debris, spin-out, or stopped wreckage).\n'
    'Output ONLY JSON:\n'
    '{"accident_time": <float seconds>}'
)

LENS2_PROMPT = (
    'These high-rate (8 fps) CCTV frames zoom into the onset of a traffic accident, with exact burned-in timestamps (`t=XX.XXs`) in the top-left corner.\n'
    'Pinpoint the exact sub-second `t=XX.XXs` timestamp of initial physical contact (the exact transition from approach to contact).\n'
    'Output ONLY JSON:\n'
    '{"accident_time": <float seconds>}'
)

_CTX = (
    'These frames show a fixed traffic surveillance camera around the first physical contact of a traffic accident.\n'
)

FACTOR_Q = {
    'vehicles': _CTX + (
        'How many moving vehicles physically collide with each other in the initial impact?\n'
        'A) one vehicle only (single-vehicle crash into barrier/pole/curb/guardrail, rollover, or spin-out)\n'
        'B) two or more vehicles collide with each other\n'
        'Answer with the letter only.'
    ),
    'heading': _CTX + (
        'Just before the initial impact, how are the two colliding vehicles moving relative to each other?\n'
        'A) in the same travel direction (same lane or adjacent parallel lanes)\n'
        'B) in opposite directions, approaching head-to-head\n'
        'C) on crossing / intersecting paths at a roughly perpendicular angle\n'
        'Answer with the letter only.'
    ),
    'contact': _CTX + (
        'At the instant of initial impact, which surfaces of the two vehicles touch first?\n'
        'A) the front of one vehicle hits the rear bumper of the other\n'
        'B) the side of one vehicle grazes or strikes the side of the other\n'
        'C) the front of one vehicle hits the front of the other\n'
        'D) the front of one vehicle strikes the side of the other\n'
        'Answer with the letter only.'
    ),
}
FACTOR_N = {'vehicles': 2, 'heading': 3, 'contact': 4}
FACTOR_VALUES = {'vehicles': TX.F1, 'heading': TX.F2, 'contact': TX.F3}

TYPE_DEF_Q = (
    _CTX + TYPEDEF +
    'Which collision type is it?\nA) head-on\nB) rear-end\nC) sideswipe\nD) single\nE) t-bone\n'
    'Answer with the letter only.'
)

TYPE_NODEF_Q = (
    _CTX +
    'Which collision type is it?\nA) head-on\nB) rear-end\nC) sideswipe\nD) single\nE) t-bone\n'
    'Answer with the letter only.'
)

GROUND_PRE_HEAD = (
    'The two high-resolution images are frames from a fixed traffic surveillance camera: '
    'the first is 0.5 s before the first physical contact of a traffic accident, and the second is the exact moment of that contact.\n'
)
GROUND_PRE_TAIL = (
    'In the SECOND image (at initial contact), give one bounding box that tightly covers all road users physically involved in the collision '
    '(the colliding vehicles, or the single vehicle and the object it hits).\n'
    'Output ONLY JSON: {"box": [x1, y1, x2, y2]} normalized 0-1000 relative to image width and height.'
)

GROUND_POST_HEAD = (
    'The two high-resolution images are frames from a fixed traffic surveillance camera: '
    'the first is the exact moment of initial physical contact of a traffic accident, and the second is 0.35 s later during collision overlap.\n'
)
GROUND_POST_TAIL = (
    'In the FIRST image (at initial contact), give one tight bounding box covering all road users physically involved in the collision '
    'AND the exact 2D impact interface point where the collision occurs.\n'
    'Output ONLY JSON: {"box": [x1, y1, x2, y2], "point": [x, y]} normalized 0-1000 relative to image width and height.'
)


def decode_spatial_mbr(
    pt_pre: list[float] | tuple[float, float] | None,
    pt_post: list[float] | tuple[float, float] | None,
    pt_global: list[float] | tuple[float, float],
    pt_direct: list[float] | tuple[float, float] | None = None,
    sigma_s: float = SPATIAL_SIGMA,
) -> tuple[float, float]:
    """Consistency-gated Spatial MBR fusing pre-onset and post-onset 1280px participant boxes + interface point on I_{t*}."""
    if pt_pre is None and pt_post is None:
        base = pt_direct if pt_direct is not None else pt_global
        return float(np.clip(base[0], 0.0, 1.0)), float(np.clip(base[1], 0.0, 1.0))
    if pt_pre is None:
        cx, cy = float(pt_post[0]), float(pt_post[1])
    elif pt_post is None:
        cx, cy = float(pt_pre[0]), float(pt_pre[1])
    else:
        d2 = (float(pt_post[0]) - float(pt_pre[0])) ** 2 + (float(pt_post[1]) - float(pt_pre[1])) ** 2
        w_post = 0.50 * float(np.exp(-d2 / (2.0 * sigma_s ** 2)))
        cx = (1.0 - w_post) * float(pt_pre[0]) + w_post * float(pt_post[0])
        cy = (1.0 - w_post) * float(pt_pre[1]) + w_post * float(pt_post[1])
    if pt_direct is not None:
        d2_p = (float(pt_direct[0]) - cx) ** 2 + (float(pt_direct[1]) - cy) ** 2
        w_pt = 0.85 * float(np.exp(-d2_p / (2.0 * sigma_s ** 2)))
        cx = (1.0 - w_pt) * cx + w_pt * float(pt_direct[0])
        cy = (1.0 - w_pt) * cy + w_pt * float(pt_direct[1])
    return float(np.clip(cx, 0.0, 1.0)), float(np.clip(cy, 0.0, 1.0))


def stamp_clock(rgb: np.ndarray, t_sec: float) -> np.ndarray:
    """Return a copy of RGB frame with a clear high-contrast `t=XX.XXs` badge in top-left."""
    import cv2
    im = np.ascontiguousarray(rgb.copy())
    h, w = im.shape[:2]
    scale = max(0.60, min(0.95, max(h, w) / 720.0))
    thick = 2
    txt = f't={t_sec:.2f}s'
    (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x2, y2 = min(w - 2, 16 + tw), min(h - 2, 16 + th + base)
    cv2.rectangle(im, (6, 6), (x2, y2), (0, 0, 0), thickness=-1)
    cv2.putText(im, txt, (11, 11 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return im


def _fit_dims(h: int, w: int, long_side: int, n_pairs: int = 1, max_patches: int = 0) -> tuple[int, int]:
    s = long_side / max(w, h)
    nw = max(32, int(round(w * s / 32)) * 32)
    nh = max(32, int(round(h * s / 32)) * 32)
    if max_patches > 0 and n_pairs > 0:
        patches = n_pairs * (nh // 16) * (nw // 16)
        if patches > max_patches:
            ratio = math.sqrt(max_patches / float(patches))
            nw = max(32, int(math.floor(nw * ratio / 32)) * 32)
            nh = max(32, int(math.floor(nh * ratio / 32)) * 32)
    return nh, nw


def resize_mult32(rgb: np.ndarray, long_side: int) -> np.ndarray:
    import cv2
    nh, nw = _fit_dims(rgb.shape[0], rgb.shape[1], long_side)
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def resize_video_capped(raw_frames: list[np.ndarray], long_side: int, max_patches: int = MAX_VIT_PATCHES) -> np.ndarray:
    import cv2
    if not raw_frames:
        return np.zeros((0, 224, 224, 3), np.uint8)
    n_pairs = max(1, (len(raw_frames) + 1) // 2)
    nh, nw = _fit_dims(raw_frames[0].shape[0], raw_frames[0].shape[1], long_side, n_pairs=n_pairs, max_patches=max_patches)
    return np.stack([cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA) for fr in raw_frames])


def stamp_pair_video(
    raw_frames: list[np.ndarray],
    frame_indices: list[int],
    fps: float,
    long_side: int,
    max_patches: int = MAX_VIT_PATCHES,
) -> tuple[np.ndarray, list[int]]:
    """Resize frames under a strict ViT-patch budget and stamp identical `t=XX.XXs` badges on each (2p, 2p+1) pair."""
    import cv2
    if not raw_frames:
        return np.zeros((0, 224, 224, 3), np.uint8), []
    frs = list(raw_frames)
    idxs = [int(i) for i in frame_indices]
    if len(frs) % 2 == 1:
        frs.append(frs[-1])
        idxs.append(idxs[-1])
    n_pairs = len(frs) // 2
    nh, nw = _fit_dims(frs[0].shape[0], frs[0].shape[1], long_side, n_pairs=n_pairs, max_patches=max_patches)
    out = []
    for p in range(0, len(frs), 2):
        t_pair = 0.5 * (idxs[p] + idxs[p + 1]) / max(fps, 1e-3)
        out.append(stamp_clock(cv2.resize(frs[p], (nw, nh), interpolation=cv2.INTER_AREA), t_pair))
        out.append(stamp_clock(cv2.resize(frs[p + 1], (nw, nh), interpolation=cv2.INTER_AREA), t_pair))
    return np.stack(out), idxs


def global_windows(dur: float, split_sec: float = GL_SPLIT_SEC, overlap_sec: float = GL_OVERLAP_SEC) -> list[tuple[float, float]]:
    if dur <= split_sec:
        return [(0.0, float(dur))]
    mid = dur / 2.0
    return [(0.0, float(min(dur, mid + overlap_sec / 2.0))), (float(max(0.0, mid - overlap_sec / 2.0)), float(dur))]


def window_frame_indices(lo: float, hi: float, fps: float, nf: int, rate: float, max_frames: int = 0) -> np.ndarray:
    if nf <= 0 or fps <= 0:
        return np.zeros(0, dtype=int)
    hi_c = max(lo + 1.0 / max(rate, 1.0), hi)
    ts = np.arange(lo, hi_c + 1e-6, 1.0 / rate)
    if max_frames and len(ts) > max_frames:
        ts = ts[np.linspace(0, len(ts) - 1, max_frames).round().astype(int)]
    idx = np.unique(np.clip(np.round(ts * fps).astype(int), 0, nf - 1))
    if len(idx) == 1 and nf >= 2:
        idx = np.unique(np.array([max(0, idx[0] - 1), min(nf - 1, idx[0] + (1 if idx[0] == 0 else 0))], dtype=int))
    return idx


def lens1_indices(t0: float, dur: float, fps: float, nf: int) -> np.ndarray:
    """Context [-8s, +4s] at 0.5 fps + dense asymmetric pre-impact window [-3.0s, +1.5s] at 4 fps."""
    w_lo = max(0.0, t0 - L1_WIN_BEFORE)
    w_hi = min(dur, t0 + L1_WIN_AFTER)
    dense = window_frame_indices(w_lo, w_hi, fps, nf, L1_WIN_FPS, L1_MAX_FRAMES)
    c_before = window_frame_indices(max(0.0, t0 - L1_CTX_BEFORE), max(0.0, w_lo - 0.5), fps, nf, L1_CTX_FPS, 3) if w_lo > 0.8 else np.zeros(0, dtype=int)
    c_after = window_frame_indices(min(dur, w_hi + 0.5), min(dur, t0 + L1_CTX_AFTER), fps, nf, L1_CTX_FPS, 2) if w_hi < dur - 0.8 else np.zeros(0, dtype=int)
    return np.unique(np.concatenate([c_before, dense, c_after]))


def lens2_indices(t_mid: float, dur: float, fps: float, nf: int) -> np.ndarray:
    """Sub-second 8 fps contact zoom around t_mid [-1.25s, +1.00s]."""
    lo = max(0.0, t_mid - L2_WIN_BEFORE)
    hi = min(dur, t_mid + L2_WIN_AFTER)
    return window_frame_indices(lo, hi, fps, nf, L2_WIN_FPS, L2_MAX_FRAMES)


def decode_gmm_mbr(
    t0: float,
    t1: float | None,
    t2: float | None,
    dur: float,
    mode: str = 'mbr',
    sigma: float | None = None,
    max_shift_l1: float = 2.5,
    max_shift_l2: float = 1.25,
    step: float = 0.01,
) -> float:
    """Outlier-gated Hierarchical Gaussian-Mixture Minimum Bayes Risk (GMM-MBR) onset decoder."""
    if sigma is None:
        sigma = 0.65
    t0 = float(np.clip(t0, 0.0, dur))
    if mode == 'global':
        return t0
    t1_c = t0 if t1 is None else float(np.clip(t0 + np.clip(float(t1) - t0, -max_shift_l1, max_shift_l1), 0.0, dur))
    if mode == 'lens1_only':
        return float(0.58 * t0 + 0.42 * t1_c)
    anchor_1 = 0.58 * t0 + 0.42 * t1_c
    t2_c = anchor_1 if t2 is None else float(np.clip(anchor_1 + np.clip(float(t2) - anchor_1, -max_shift_l2, max_shift_l2), 0.0, dur))
    if mode == 'lens2_raw':
        return t2_c

    mus = np.array([t0, t1_c, t2_c], dtype=float)
    sds = np.array([1.00, 0.55, 0.25], dtype=float)
    pis = np.array([0.15, 0.25, 0.60], dtype=float)
    if t1 is not None:
        pis[1] *= float(np.exp(-((float(t1) - t0) ** 2) / (2.0 * 2.5 ** 2)))
    else:
        pis[1] = 0.0
    if t2 is not None:
        pis[2] *= float(np.exp(-((float(t2) - anchor_1) ** 2) / (2.0 * 1.5 ** 2)))
    else:
        pis[2] = 0.0
    pis = pis / max(1e-8, pis.sum())

    if mode == 'mean':
        return float(np.clip((pis * mus).sum(), 0.0, dur))
    if mode == 'argmax':
        lo_g, hi_g = max(0.0, float(mus.min()) - 0.5), min(dur, float(mus.max()) + 0.5)
        grid = np.arange(lo_g, hi_g + 1e-9, step)
        dens = (pis[None, :] / sds[None, :] * np.exp(-((grid[:, None] - mus[None, :]) ** 2) / (2.0 * sds[None, :] ** 2))).sum(1)
        return float(np.clip(grid[int(np.argmax(dens))], 0.0, dur))

    lo_g, hi_g = max(0.0, float(mus.min()) - 0.5), min(dur, float(mus.max()) + 0.5)
    grid = np.arange(lo_g, hi_g + 1e-9, step)
    if len(grid) == 0:
        return float(np.clip((pis * mus).sum(), 0.0, dur))
    eff_var = sigma ** 2 + sds ** 2
    reward = (pis[None, :] * np.sqrt(sigma ** 2 / eff_var[None, :]) *
              np.exp(-((grid[:, None] - mus[None, :]) ** 2) / (2.0 * eff_var[None, :]))).sum(1)
    return float(np.clip(grid[int(np.argmax(reward))], 0.0, dur))


def contact_window(t: float, dur: float, before: float = CW_BEFORE, after: float = CW_AFTER) -> tuple[float, float]:
    lo = max(0.0, t - before)
    hi = min(dur - 1e-3, t + after)
    if hi - lo < 1.0:
        lo = max(0.0, hi - 1.0)
        hi = min(max(1e-2, dur - 1e-3), lo + 1.0)
    return float(lo), float(hi)


def factor_targets(t: str) -> dict[str, int | None]:
    f = TX.type_to_factors(t)
    return {k: (None if f[k] is None else FACTOR_VALUES[k].index(f[k])) for k in FACTOR_Q}


def compose_factors(fp: dict[str, np.ndarray | list[float]]) -> np.ndarray:
    return TX.compose(fp['vehicles'], fp['heading'], fp['contact'])


def poe_type(p_def: np.ndarray | list[float], p_comp: np.ndarray | list[float], beta: float = POE_BETA, eps: float = 1e-6) -> np.ndarray:
    d = np.clip(np.asarray(p_def, dtype=float), eps, 1.0)
    c = np.clip(np.asarray(p_comp, dtype=float), eps, 1.0)
    d = d / d.sum()
    c = c / c.sum()
    out = (d ** (1.0 - beta)) * (c ** beta)
    return out / out.sum()


def box_target_json(d: dict) -> str:
    b = [int(round(np.clip(d[k], 0.0, 1.0) * 1000)) for k in ('x1', 'y1', 'x2', 'y2')]
    return '{"box": [%d, %d, %d, %d]}' % tuple(b)


def box_point_target_json(d: dict) -> str:
    return '{"box": [%d, %d, %d, %d], "point": [%d, %d]}' % (
        int(round(np.clip(d['x1'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['y1'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['x2'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['y2'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['center_x'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['center_y'], 0.0, 1.0) * 1000)),
    )


def time_only_target_json(d: dict) -> str:
    return '{"accident_time": %.2f}' % float(d['accident_time'])


def global_target_json(d: dict) -> str:
    return '{"accident_time": %.2f, "point": [%d, %d], "type": "%s"}' % (
        float(d['accident_time']),
        int(round(np.clip(d['center_x'], 0.0, 1.0) * 1000)),
        int(round(np.clip(d['center_y'], 0.0, 1.0) * 1000)),
        str(d['type']),
    )


def parse_box_or_point(
    js: dict | None,
    scale_wh: tuple[float, float] = (1000.0, 1000.0),
    raw_text: str = '',
) -> tuple[tuple[float, float] | None, list[float] | None]:
    sx, sy = float(scale_wh[0]), float(scale_wh[1])
    b, p = None, None
    if isinstance(js, dict):
        b = js.get('box') if js.get('box') is not None else js.get('bbox_2d')
        p = js.get('point') if js.get('point') is not None else js.get('point_2d')
    if b is None and raw_text:
        import re
        mb = re.search(r'"(?:box|bbox_2d)"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', raw_text)
        if mb:
            b = [float(mb.group(i)) for i in range(1, 5)]
    if p is None and raw_text:
        import re
        mp = re.search(r'"(?:point|point_2d)"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', raw_text)
        if mp:
            p = [float(mp.group(1)), float(mp.group(2))]
    try:
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            vals = [float(v) for v in b[:4]]
            if max(abs(v) for v in vals) > 1.0:
                x1, y1, x2, y2 = vals[0] / sx, vals[1] / sy, vals[2] / sx, vals[3] / sy
            else:
                x1, y1, x2, y2 = vals
            x1, x2 = float(np.clip(min(x1, x2), 0.0, 1.0)), float(np.clip(max(x1, x2), 0.0, 1.0))
            y1, y2 = float(np.clip(min(y1, y2), 0.0, 1.0)), float(np.clip(max(y1, y2), 0.0, 1.0))
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0), [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            vx, vy = float(p[0]), float(p[1])
            if vx > 1.0 or vy > 1.0:
                vx, vy = vx / sx, vy / sy
            return (float(np.clip(vx, 0.0, 1.0)), float(np.clip(vy, 0.0, 1.0))), None
    except Exception:
        return None, None
    return None, None

TYPE_KEYS = (
    ('head', 'head-on'),
    ('rear', 'rear-end'),
    ('side', 'sideswipe'),
    ('t-bone', 't-bone'),
    ('tbone', 't-bone'),
    ('t bone', 't-bone'),
    ('angle', 't-bone'),
    ('broadside', 't-bone'),
    ('single', 'single'),
)


def map_type(s: str) -> str:
    """Canonicalize free-form VLM collision type text to one of the 5 ACCIDENT labels."""
    low = str(s).lower()
    for k, v in TYPE_KEYS:
        if k in low:
            return v
    return 'single'


def sample_indices(nf: int, fps: float, rate: float = 2.0, max_frames: int = 60) -> np.ndarray:
    """Uniform frame indices at `rate` fps capped at `max_frames`."""
    n = int(min(max_frames, max(4, np.floor(nf / max(fps, 1e-3) * rate))))
    return np.unique(np.linspace(0, max(0, nf - 1), n).round().astype(int))
