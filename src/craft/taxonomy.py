"""Collision-geometry taxonomy program shared by training (factor targets) and inference (type composition).

ACCIDENT types are defined by geometry (benchmark definitions): single-vehicle = one vehicle; rear-end = same
direction, front of one hits the rear of the other; sideswipe = roughly parallel, sides graze; t-bone = front of one
hits the side of another at a roughly right angle; head-on = opposite directions, front to front.

Factors and their answer letters (multiple-choice probes):
  F1 vehicles : A one vehicle (with a barrier/object, rollover or spin-out) | B two or more vehicles
  F2 heading  : A same direction | B opposite directions | C crossing paths (roughly perpendicular)
  F3 contact  : A front of one and rear of the other | B side and side | C front and front | D front of one and side of
                the other
"""
import numpy as np

TYPES = ('head-on', 'rear-end', 'sideswipe', 'single', 't-bone')
F1 = ('one', 'two')
F2 = ('same', 'opposite', 'crossing')
F3 = ('front-rear', 'side-side', 'front-front', 'front-side')

# canonical factors of each two-vehicle type (the program's "type -> factors" map, used for real-data targets)
CANON = {'rear-end': ('same', 'front-rear'), 'sideswipe': ('same', 'side-side'), 'head-on': ('opposite', 'front-front'),
         't-bone': ('crossing', 'front-side')}


def type_to_factors(t):
    """Factor targets for a clip that only has a type label (real data)."""
    if t == 'single':
        return {'vehicles': 'one', 'heading': None, 'contact': None}
    h, c = CANON[t]
    return {'vehicles': 'two', 'heading': h, 'contact': c}


def program_type(f):
    """Deterministic type from simulator factors (dict with n_veh, heading, contact; image-space estimates)."""
    if f.get('n_veh', 2) < 2:
        return 'single'
    h, c = f.get('heading'), f.get('contact')
    if h == 'opposite':
        return 'head-on'
    if h == 'crossing':
        return 't-bone' if c in ('front-side', 'front-?', 'side-?', None, 'other') else \
            {'front-front': 'head-on', 'front-rear': 'rear-end', 'side-side': 'sideswipe'}.get(c, 't-bone')
    if h == 'same':
        return {'side-side': 'sideswipe', 'front-side': 'sideswipe'}.get(c, 'rear-end')
    # one vehicle (nearly) stationary: the mover's front hits the other's rear / side / front
    return {'front-?': 'rear-end', 'side-?': 'sideswipe', 'rear-?': 'rear-end'}.get(c, 'rear-end')


def compose_raw(p1, p2, p3, eps=1e-6):
    """Unnormalised-joint legacy composition (kept for diagnostic comparison)."""
    p1, p2, p3 = (np.asarray(x, float) + eps for x in (p1, p2, p3))
    p1, p2, p3 = p1 / p1.sum(), p2 / p2.sum(), p3 / p3.sum()
    score = {'single': p1[0]}
    for t, (h, c) in CANON.items():
        score[t] = p1[1] * p2[F2.index(h)] * p3[F3.index(c)]
    v = np.array([score[t] for t in TYPES])
    return v / v.sum()


def compose(p1, p2, p3, eps=1e-6):
    """Exact total-probability composition: P(single) = P(one); P(t | two) proportional to P(heading_t) * P(contact_t)."""
    p1, p2, p3 = (np.asarray(x, float) + eps for x in (p1, p2, p3))
    p1, p2, p3 = p1 / p1.sum(), p2 / p2.sum(), p3 / p3.sum()
    two_raw = {t: p2[F2.index(h)] * p3[F3.index(c)] for t, (h, c) in CANON.items()}
    z_two = sum(two_raw.values()) + eps
    score = {'single': float(p1[0])}
    for t, val in two_raw.items():
        score[t] = float(p1[1]) * float(val / z_two)
    v = np.array([score[t] for t in TYPES], dtype=float)
    return v / v.sum()

# ---------------------------------------------------------------------------
# 12-way HWID12 identifiable 5 x 7 orthogonal family-by-contact-state program
# ---------------------------------------------------------------------------
HWID_CLASSES = (
    'collision_with_motorcycle',
    'collision_with_stationary_object',
    'drifting_or_skidding',
    'fire_or_explosions',
    'head_on_collision',
    'negative_samples',
    'objects_falling',
    'other_crash',
    'pedestrian_hit',
    'rear_collision',
    'rollover',
    'side_collision',
)
# 5-way incident family index a(c) in {0..4} and 7-way contact/motion state index b(c) in {0..6}
FAM_OF_CLASS = (3, 2, 2, 4, 1, 0, 4, 1, 3, 1, 2, 1)
KIN_OF_CLASS = (6, 4, 5, 6, 2, 0, 6, 3, 6, 1, 5, 3)


def compose_hwid_kinematics(p_fam, p_kin, eps=1e-6):
    """Exact 5x7 orthogonal kinematic projection Pi_kin(c | V) proportional to sqrt(p_fam(a(c)) * p_kin(b(c)))."""
    p1 = np.clip(np.asarray(p_fam, float), eps, 1.0)
    p1 = p1 / p1.sum()
    p2 = np.clip(np.asarray(p_kin, float), eps, 1.0)
    p2 = p2 / p2.sum()
    lk = np.array([np.sqrt(p1[FAM_OF_CLASS[k]] * p2[KIN_OF_CLASS[k]]) for k in range(12)], dtype=float)
    lk = np.clip(lk, eps, None)
    return lk / lk.sum()


def compose_hwid(p_f1, p_f2, p_def, beta=0.20, p_lex=None, gamma=0.45, eps=1e-6):
    """Factorized kinematic PoE combining lexical/operational taxonomy experts with 5x7 kinematic factors."""
    p1 = np.clip(np.asarray(p_f1, float), eps, 1.0)
    p1 = p1 / p1.sum()
    p2 = np.clip(np.asarray(p_f2, float), eps, 1.0)
    p2 = p2 / p2.sum()
    pd = np.clip(np.asarray(p_def, float), eps, 1.0)
    pd = pd / pd.sum()
    if p_lex is not None:
        pl = np.clip(np.asarray(p_lex, float), eps, 1.0)
        pl = pl / pl.sum()
        pd = (pl ** gamma) * (pd ** (1.0 - gamma))
        pd = pd / pd.sum()
    if beta <= 1e-8:
        return pd
    if len(p1) == 2 and len(p2) == 5:
        inc_m = p2[1:] / max(eps, p2[1:].sum())
        lk = np.array([p1[0] if k == 5 else p1[1] * inc_m[FAM_OF_CLASS[k] - 1] for k in range(12)], dtype=float)
    else:
        lk = np.array([np.sqrt(p1[FAM_OF_CLASS[k]] * p2[KIN_OF_CLASS[k]]) for k in range(12)], dtype=float)
    lk = np.clip(lk, eps, None)
    lk = lk / lk.sum()
    out = (pd ** (1.0 - beta)) * (lk ** beta)
    return out / out.sum()
