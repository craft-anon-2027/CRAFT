"""External baseline: upstream HighwayVLM (d9f2571) run on ACCIDENT clips with a local VLM.

Faithfulness: upstream modules are imported unchanged from external/HighwayVLM (comparison prompt, multi-stage
crop verification + self-reflection in VLMClient.analyze_comparison, CV-first motion gate analyze_motion /
should_call_vlm, YOLOv8n vehicle + stopped-vehicle check, default thresholds). Pipeline confirmation helpers are
copied verbatim from highwayvlm/pipeline.py (importing that module would initialise its DB/storage).
Declared adaptations:
  * VLM: the paid OpenAI endpoint (gpt-4o-mini) is replaced by an OpenAI-compatible in-process shim serving the
    same local Qwen3-VL-8B-Instruct used by CRAFT (greedy decoding, temperature 0 as upstream).
  * Input: each clip is a camera stream; a cycle = 5 frames 1 s apart (upstream HLS: 5 frames ~5 s apart), cycles
    every 2 s; the VLM compares the first and last frame of a cycle (4 s apart) as upstream does. Frames are JPEG
    encoded at long side <= 1280 px. No false-alarm history (fresh camera).
  * Output mapping to the ACCIDENT task: time = centre of the cycle in which the first confirmed incident became
    pending; point = centre of its bbox (first incident with a bbox). No confirmed incident -> official naive
    prediction.
  * Collision type (--typehead): HighwayVLM has no collision typology. For the confirmed incident the same VLM is asked
    the organizers' type question (cls_prompt1, with their class definitions) on the two frames HighwayVLM compared in
    the confirming cycle, and the answer is matched to the five classes with the organizers' match_to_class rule
    (no match -> majority class). Without --typehead the type is the majority class ('single').
  * Backend (--server): HighwayVLM's own OpenAI client talks to a local OpenAI-compatible server (vLLM) serving the same
    VLM; otherwise an in-process shim (HF transformers) answers the same calls.
Usage: baseline_highwayvlm.py --ids ids.txt --out out.jsonl [--shard i --nshard n] [--heartbeat] [--typehead]
       [--server http://127.0.0.1:8000/v1]
"""
import difflib
import argparse
import base64
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / 'src', _ROOT / 'src' / 'craft', _ROOT / 'scripts', _ROOT / 'scripts' / 'analysis'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
R = Path(os.environ.get('CRAFT_ROOT', _ROOT))
DATA_ROOT = Path(os.environ.get('CRAFT_DATA_ROOT', R / 'data'))
WORK_ROOT = Path(os.environ.get('CRAFT_WORK_ROOT', R / 'runs'))
MODEL_ROOT = Path(os.environ.get('CRAFT_MODEL_ROOT', R / 'models'))
UP = Path(os.environ.get('HIGHWAYVLM_REPO', R / 'external/HighwayVLM'))
sys.path.insert(0, str(UP))

from highwayvlm.ingest.motion import analyze_motion, should_call_vlm  # noqa: E402
from highwayvlm.settings import get_incident_confirm_cycles, get_incident_high_confidence, get_incident_low_confidence  # noqa: E402
from highwayvlm.vlm.client import VLMClient  # noqa: E402

import hxlib as H  # noqa: E402


# ---- verbatim from highwayvlm/pipeline.py (d9f2571) ----
@dataclass
class PendingIncident:
    incident_types: set
    first_seen_at: str
    cycle_count: int = 1
    last_result: object = None
    last_raw_text: str = ''
    extra: dict = field(default_factory=dict)


def _incidents_match(prev_types, new_incidents):
    new_types = {i.type for i in new_incidents}
    return bool(prev_types & new_types)


_INVALID_INCIDENT_TYPES = {'', 'none', 'no_incident', 'no incidents', 'clear', 'false_alarm', 'false_positive', 'normal_traffic'}
_FALSE_ALARM_HINTS = ('false alarm', 'false positive', 'no incident', 'no incidents', 'no active incident', 'clear traffic',
                      'normal traffic')


def _incident_fields(incident):
    return (str(getattr(incident, 'type', '') or '').strip().lower(), str(getattr(incident, 'description', '') or '').strip().lower())


def _filter_valid_incidents(incidents, notes=None):
    valid = []
    for incident in incidents or []:
        t, d = _incident_fields(incident)
        if t in _INVALID_INCIDENT_TYPES:
            continue
        if d and any(h in d for h in _FALSE_ALARM_HINTS):
            continue
        valid.append(incident)
    return valid


def _should_confirm_immediately(result, stopped_vehicles, is_nighttime):
    if is_nighttime:
        return False
    return result.overall_confidence >= get_incident_high_confidence() and bool(stopped_vehicles)


def _is_low_confidence(result):
    return result.overall_confidence < get_incident_low_confidence()


def _get_confirm_cycles(is_nighttime):
    base = get_incident_confirm_cycles()
    return base + 1 if is_nighttime else base
# ---- end verbatim ----


class _Msg:
    def __init__(self, text):
        self.message = type('M', (), {'content': text})()


class _Resp:
    def __init__(self, text):
        self.choices = [_Msg(text)]


class LocalOpenAIShim:
    """client.chat.completions.create(model, messages, temperature, max_tokens, timeout) -> local Qwen3-VL."""

    def __init__(self, model_path, device='cuda:0'):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch, self.Image = torch, Image
        self.proc = AutoProcessor.from_pretrained(model_path)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16,
                                                                     attn_implementation='sdpa').to(device).eval()
        self.device = device; self.calls = 0; self.images = 0; self.gen_s = 0.0
        self.chat = type('C', (), {})(); self.chat.completions = type('CC', (), {})()
        self.chat.completions.create = self.create

    def create(self, model=None, messages=None, temperature=0.0, max_tokens=800, timeout=None, **kw):
        msgs, imgs = [], []
        for m in messages:
            if isinstance(m['content'], str):
                msgs.append({'role': m['role'], 'content': [{'type': 'text', 'text': m['content']}]}); continue
            parts = []
            for p in m['content']:
                if p['type'] == 'text':
                    parts.append({'type': 'text', 'text': p['text']})
                elif p['type'] == 'image_url':
                    b = base64.b64decode(p['image_url']['url'].split(',', 1)[1])
                    imgs.append(self.Image.open(io.BytesIO(b)).convert('RGB')); parts.append({'type': 'image'})
            msgs.append({'role': m['role'], 'content': parts})
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=imgs or None, return_tensors='pt').to(self.device)
        t0 = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=int(max_tokens or 800), do_sample=False)
        self.gen_s += time.time() - t0; self.calls += 1; self.images += len(imgs)
        return _Resp(self.proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0])


# organizers' cls_prompt1 and match_to_class (accidentbench/ACCIDENT 38b2297, baselines/llm/reasoning)
CLS1 = ("What type of traffic accident is shown? Choose one from: "
        "t-bone - One vehicle crashes perpendicularly into the side of another."
        "sideswipe - Two vehicles traveling scrape along each other’s sides."
        "rear-end - One vehicle collides with the back of another."
        "single - A crash involving only one vehicle, with no other vehicles hit."
        "head-on - Two vehicles traveling in opposite directions collide front to front."
        "Return only single word")
_CLASSES = ['t-bone', 'sideswipe', 'rear-end', 'single-vehicle', 'head-on']


def match_to_class(prediction, class_list=_CLASSES, threshold=0.6):
    m = difflib.get_close_matches(str(prediction).lower().strip(), class_list, n=1, cutoff=threshold)
    return m[0] if m else 'unknown'


def type_head(client, img_a, img_b):
    """Ask HighwayVLM's VLM the organizers' type question on the two compared frames; return (type, raw)."""
    def url(b):
        return 'data:image/jpeg;base64,' + base64.b64encode(b).decode()
    msgs = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url(img_a)}},
                                         {'type': 'image_url', 'image_url': {'url': url(img_b)}},
                                         {'type': 'text', 'text': CLS1}]}]
    raw = client.client.chat.completions.create(model=client.model, messages=msgs, temperature=0.0,
                                                max_tokens=16).choices[0].message.content or ''
    m = match_to_class(raw)
    return ('single' if m in ('single-vehicle', 'unknown') else m), raw


class CountingClient:
    """Wraps an openai.OpenAI client; counts calls and images like the in-process shim."""

    def __init__(self, inner):
        self.inner = inner; self.calls = 0; self.images = 0
        self.chat = type('C', (), {})(); self.chat.completions = type('CC', (), {})()
        self.chat.completions.create = self.create

    def create(self, **kw):
        self.calls += 1
        self.images += sum(1 for m in kw.get('messages', []) if not isinstance(m['content'], str)
                           for p in m['content'] if p.get('type') == 'image_url')
        return self.inner.chat.completions.create(**kw)


def jpeg(fr, long_side=1280):
    h, w = fr.shape[:2]; s = min(1.0, long_side / max(h, w))
    if s < 1:
        fr = cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def run_clip(client, detector, path, clip, step=2.0, span=4.0, nfr=5, heartbeat=False, typehead=False):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    nf = len(frames); dur = nf / fps
    starts = np.arange(0, max(dur - span, 0) + 1e-6, step) if dur > span else np.array([0.0])
    camera = {'name': clip, 'corridor': 'unknown', 'direction': 'unknown', 'camera_id': clip}
    pending = None; log = []; found = None
    for s in starts:
        ts = np.linspace(s, min(s + span, dur - 1e-3), nfr)
        fb = [jpeg(frames[min(int(round(t * fps)), nf - 1)]) for t in ts]
        motion = analyze_motion(fb)
        mid = fb[len(fb) // 2]
        vehicle = detector.detect(mid)
        stopped = detector.detect_stopped(fb[0], fb[-1])
        # upstream option: periodic heartbeat (periodic_interval > 0 with no previous call) escalates every cycle
        call, reason = should_call_vlm(motion, None, periodic_interval=1 if heartbeat else 0)
        if not call and pending is not None:
            call, reason = True, 'pending_incident_confirmation'
        rec = {'start': float(s), 'gate': reason, 'vlm': bool(call)}
        if not call:
            log.append(rec); continue
        motion_context = {'changed_pixel_fraction': round(motion.changed_pixel_fraction, 4), 'traffic_state': vehicle.traffic_state,
                          'vehicle_count': vehicle.vehicle_count, 'anomaly_detected': motion.anomaly_detected,
                          'anomaly_reason': motion.anomaly_reason, 'mean_brightness': round(motion.mean_brightness, 1),
                          'stopped_vehicles': stopped, 'false_alarm_context': None}
        try:
            result, raw = client.analyze_comparison(camera, fb[0], fb[-1], f'{s:.1f}s', content_type='image/jpeg',
                                                    motion_context=motion_context)
        except Exception as exc:  # upstream logs and continues
            rec['error'] = str(exc)[:200]; log.append(rec); continue
        confirmed = []
        night = motion.is_nighttime; need = _get_confirm_cycles(night)
        if result.incidents:
            if _is_low_confidence(result):
                pending = None
            elif _should_confirm_immediately(result, stopped, night):
                confirmed = result.incidents; pending = None; rec['confirm'] = 'immediate'; rec['pending_start'] = float(s)
            elif pending is not None and _incidents_match(pending.incident_types, result.incidents):
                pending.cycle_count += 1
                if pending.cycle_count >= need:
                    confirmed = result.incidents; rec['pending_start'] = pending.extra['start']; pending = None
                else:
                    pending.last_result = result
            else:
                pending = PendingIncident({i.type for i in result.incidents}, f'{s:.1f}', extra={'start': float(s)})
        else:
            pending = None
        confirmed = _filter_valid_incidents(confirmed, result.notes)
        rec['incidents'] = [{'type': i.type, 'bbox': i.bbox} for i in result.incidents]
        log.append(rec)
        if confirmed and found is None:
            inc = next((i for i in confirmed if i.bbox), confirmed[0])
            ps = rec.get('pending_start', float(s))
            found = {'accident_time': float(min(ps + span / 2, dur)), 'type': 'single',
                     'center_x': float((inc.bbox[0] + inc.bbox[2]) / 2) if inc.bbox else 0.5,
                     'center_y': float((inc.bbox[1] + inc.bbox[3]) / 2) if inc.bbox else 0.5, 'incident_type': inc.type}
            if typehead:
                try:
                    found['type'], found['type_raw'] = type_head(client, fb[0], fb[-1])
                except Exception as exc:
                    found['type_error'] = str(exc)[:200]
            break  # first confirmed incident decides the clip (later cycles are irrelevant to the task)
    pred = found or {'accident_time': dur / 2, 'center_x': 0.5, 'center_y': 0.5, 'type': 'single', 'incident_type': None}
    return pred, log, len(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--heartbeat', action='store_true', help='upstream periodic heartbeat: VLM on every cycle')
    ap.add_argument('--typehead', action='store_true', help='organizer type question on the confirmed incident')
    ap.add_argument('--server', default='', help='OpenAI-compatible server URL (vLLM); empty = in-process shim')
    ap.add_argument('--served_model', default='qwen3-vl-8b')
    a = ap.parse_args()
    a.out = str(Path(a.out).resolve()); a.ids = str(Path(a.ids).resolve())
    os.chdir(UP)  # upstream detector loads 'yolov8n.pt' from the working directory (shipped in the repo)
    from highwayvlm.ingest.vehicle import get_detector
    meta = H.load_meta()
    clips = [H.clip_id(x.strip()) for x in open(a.ids) if x.strip()][a.shard::a.nshard]
    out = Path(a.out if a.nshard == 1 else a.out.replace('.jsonl', f'.s{a.shard}.jsonl'))
    done = {json.loads(l)['clip'] for l in open(out)} if out.exists() else set()
    if a.server:  # HighwayVLM's own OpenAI client against a local OpenAI-compatible server
        client = VLMClient(a.served_model, api_key='EMPTY', base_url=a.server)
        counter = CountingClient(client.client); client.client = counter
    else:
        client = VLMClient('qwen3-vl-8b-local', api_key='local-shim-no-network', base_url='http://127.0.0.1:9/unused')
        counter = LocalOpenAIShim(str(MODEL_ROOT / 'Qwen3-VL-8B-Instruct')); client.client = counter
    detector = get_detector()
    with open(out, 'a') as fo:
        for c in clips:
            if c in done:
                continue
            t0 = time.time(); calls0 = counter.calls; imgs0 = counter.images
            pred, log, ncyc = run_clip(client, detector, DATA_ROOT / 'accident-v9' / meta[c]['path'], c, heartbeat=a.heartbeat,
                                       typehead=a.typehead)
            fo.write(json.dumps({'clip': c, 'pred': pred, 'cycles': ncyc, 'vlm_calls': counter.calls - calls0,
                                 'vlm_images': counter.images - imgs0, 'log': log, 'seconds': round(time.time() - t0, 2)}) + '\n')
            fo.flush()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
