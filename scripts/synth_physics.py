"""Physical collision factors from the ACCIDENT synthetic (CARLA) annotation logs.

For every synthetic clip: the first-contact frame (first collision event; video frame = iteration - offset), the
vehicles in contact, their relative heading at contact and the contact configuration (which parts touch), plus the
colliding actors' 2D boxes at the contact frame. The factors are the inputs of the collision-geometry taxonomy program
(taxonomy.py); their agreement with the annotated type is reported.

Factors
  n_veh     : number of vehicles in the first collision event (1 = single-vehicle, 2 = two vehicles)
  heading   : same | opposite | crossing   (|yaw difference| < 35 deg, > 145 deg, otherwise)
  contact   : front-rear | side-side | front-front | front-side | other  (sector of the other vehicle's centre in each
              vehicle's own frame at contact: front |a| < 45, rear |a| > 135, side otherwise)
Usage: synth_physics.py --out data/hx/synth_physics.jsonl
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
ROOT = DATA_ROOT / 'accident-v9'
VEH_TAGS = {10, 14, 15, 16, 17, 18, 19}  # CARLA vehicle semantic tags (0.9.13 uses 10; 0.9.14+ 14-19)


def load_ann(path):
    raw = open(path, 'rb').read()
    try:
        return json.loads(gzip.decompress(raw))
    except Exception:
        return json.loads(raw)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def centre(box):
    (x1, y1), (x2, y2) = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def angle(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu < 1e-6 or nv < 1e-6:
        return None
    c = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))
    return math.degrees(math.acos(c))


def sector(vel, to_other):
    """Which part of a vehicle faces the other: angle between its motion and the direction to the other vehicle."""
    a = angle(vel, to_other)
    if a is None:
        return None
    return 'front' if a < 45 else 'rear' if a > 135 else 'side'


def contact_class(s1, s2):
    if s1 is None or s2 is None:  # one vehicle (nearly) stationary: it is hit where the mover's front points
        s = s1 or s2
        return {'front': 'front-?', 'side': 'side-?', 'rear': 'rear-?'}.get(s, 'other')
    pair = tuple(sorted((s1, s2)))
    return {('front', 'rear'): 'front-rear', ('side', 'side'): 'side-side', ('front', 'front'): 'front-front',
            ('front', 'side'): 'front-side'}.get(pair, 'other')


def heading_class(va, vb, min_speed):
    """Relative motion direction in the image plane (camera pitch about -65 deg, near top-down)."""
    sa, sb = math.hypot(*va), math.hypot(*vb)
    if sa < min_speed or sb < min_speed:  # one vehicle stopped: direction undefined
        return 'one-static'
    d = angle(va, vb)
    return 'same' if d < 35 else 'opposite' if d > 145 else 'crossing'


def factors(ann, offset, lookback=10):
    """Image-space factors from the 2D boxes over `lookback` frames (0.5 s at 20 fps) before first contact."""
    if not ann['collision']:
        return None
    ev = ann['collision'][0]; it = ev['iteration']
    tags, frames = {}, {b['iteration']: {o['id']: o for o in b['objects']} for b in ann['base']}
    for b in ann['base']:
        for o in b['objects']:
            if o.get('tag') is not None:
                tags[o['id']] = o['tag']
    objs = frames.get(it) or frames[min(frames, key=lambda k: abs(k - it))]
    prev = frames.get(it - lookback) or frames[min(frames, key=lambda k: abs(k - (it - lookback)))]
    ids = list(dict.fromkeys(ev['ids']))
    veh = [i for i in ids if tags.get(i) in VEH_TAGS and i in objs and objs[i].get('2d_bbox')]
    out = {'contact_frame': it - offset, 'event_ids': ids, 'vehicle_ids': veh, 'n_veh': max(1, len(veh)),
           'collision_bbox': ev.get('collision_bbox'),
           'actor_boxes': {str(i): objs[i].get('2d_bbox') for i in ids if i in objs}}
    out['heading'] = None; out['contact'] = None
    if len(veh) >= 2:
        a, b = veh[0], veh[1]
        ca, cb = centre(objs[a]['2d_bbox']), centre(objs[b]['2d_bbox'])
        pa = centre(prev[a]['2d_bbox']) if a in prev and prev[a].get('2d_bbox') else ca
        pb = centre(prev[b]['2d_bbox']) if b in prev and prev[b].get('2d_bbox') else cb
        va, vb = (ca[0] - pa[0], ca[1] - pa[1]), (cb[0] - pb[0], cb[1] - pb[1])
        size = max(1.0, (objs[a]['2d_bbox'][1][0] - objs[a]['2d_bbox'][0][0] + objs[b]['2d_bbox'][1][0]
                         - objs[b]['2d_bbox'][0][0]) / 2)
        min_speed = 0.05 * size  # moved less than 5% of a box width in 0.5 s = stationary
        out['heading'] = heading_class(va, vb, min_speed)
        sa = sector(va, (cb[0] - ca[0], cb[1] - ca[1])) if math.hypot(*va) >= min_speed else None
        sb = sector(vb, (ca[0] - cb[0], ca[1] - cb[1])) if math.hypot(*vb) >= min_speed else None
        out['contact'] = contact_class(sa, sb)
        out['motion_angle'] = angle(va, vb)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from taxonomy import program_type
    meta = {os.path.basename(r['rgb_path'])[:-4]: r for r in csv.DictReader(open(ROOT / 'metadata-synthetic.csv'))}
    paths = {os.path.basename(p).split('.json')[0]: p for p in glob.glob(str(ROOT / 'synthetic_videos/annotations/*/*'))
             if os.path.isfile(p)}
    agree, conf, n = Counter(), Counter(), 0
    with open(a.out, 'w') as fo:
        for c, m in sorted(meta.items()):
            if c not in paths:
                continue
            try:
                f = factors(load_ann(paths[c]), int(m['annotations_start_offset']))
            except Exception as e:  # unreadable or truncated file
                f = {'error': str(e)[:120]}
            if not f or 'error' in f:
                fo.write(json.dumps({'clip': c, 'type': m['type'], 'factors': f}) + '\n'); continue
            f['label_frame'] = int(m['accident_frame']); f['program_type'] = program_type(f)
            fo.write(json.dumps({'clip': c, 'type': m['type'], 'factors': f}) + '\n'); n += 1
            agree[m['type']] += int(f['program_type'] == m['type']); conf[(m['type'], f['program_type'])] += 1
    tot = Counter(t for t, _ in conf.elements())
    print('clips', n, 'program agrees with label:', {t: f'{agree[t]}/{tot[t]}' for t in sorted(tot)})
    print('confusion (label, program):', sorted(conf.items(), key=lambda kv: -kv[1])[:20])


if __name__ == '__main__':
    main()
