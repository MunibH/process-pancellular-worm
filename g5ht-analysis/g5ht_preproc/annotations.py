"""Manual annotations: the food-encounter frame and user-marked bad frames.

Sources of truth (decided 2026-10-02):
  * encounter: ``<OUT_DIR>/qc/encounter.json`` (written by the Studio app, the NIR QC app
    ``python -m nir.qc`` or ``python -m g5ht_preproc.annotate``). ``metadata.json``
    ``encounter_frame`` (pipeline.ipynb) is only a fallback, with a warning on disagreement.
    If neither exists, a confident data-inferred estimate (encounter.py) may be used.
  * bad frames: union of ``metadata.json`` ``bad_frames`` and ``preprocess/annotations.json``.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import numpy as np

from .frames import frames_to_ranges, parse_frame_list
from .io import preprocess_dir, read_json, write_json


def encounter_json_path(out_dir: str) -> str:
    return os.path.join(out_dir, 'qc', 'encounter.json')


def annotations_path(out_dir: str, for_read: bool = False) -> str:
    """<preprocess[_tag]>/annotations.json; when reading under a tag, fall back to the untagged file so
    manual bad frames carry over to alternative-registration runs."""
    path = os.path.join(preprocess_dir(out_dir), 'annotations.json')
    if for_read and not os.path.exists(path):
        alt = os.path.join(out_dir, 'preprocess', 'annotations.json')
        if os.path.exists(alt):
            return alt
    return path


def suggestion_path(out_dir: str) -> str:
    return os.path.join(preprocess_dir(out_dir), 'qc', 'encounter_suggestion.json')


def read_metadata(out_dir: str) -> dict:
    return read_json(os.path.join(out_dir, 'metadata.json'), {}) or {}


def resolve_encounter(out_dir: str, suggestion: Optional[dict] = None, use_auto: bool = True) -> dict:
    """Return dict(frame, source in {'manual','metadata','auto','none'}, confidence, warnings)."""
    warnings = []
    manual = read_json(encounter_json_path(out_dir))
    meta_frame = read_metadata(out_dir).get('encounter_frame')
    if manual is not None and int(manual.get('confocal_volume', -1)) >= 0:
        f = int(manual['confocal_volume'])
        if meta_frame is not None and int(meta_frame) != f:
            warnings.append(f'qc/encounter.json says {f} but metadata.json says {meta_frame}; '
                            'using qc/encounter.json')
        return {'frame': f, 'source': 'manual', 'confidence': 1.0, 'warnings': warnings,
                'labeled_at': manual.get('labeled_at'), 'note': manual.get('note', '')}
    if meta_frame is not None:
        warnings.append('no qc/encounter.json; using metadata.json encounter_frame '
                        '(confirm it in the Studio / annotate CLI)')
        return {'frame': int(meta_frame), 'source': 'metadata', 'confidence': 0.8, 'warnings': warnings}
    if suggestion and suggestion.get('frame') is not None:
        if use_auto and suggestion.get('confident'):
            warnings.append('encounter inferred from data (not manually confirmed)')
            return {'frame': int(suggestion['frame']), 'source': 'auto',
                    'confidence': float(suggestion.get('confidence', 0)), 'warnings': warnings}
        warnings.append(f"low-confidence encounter suggestion {suggestion['frame']} not used; "
                        'label it to enable the pre-encounter baseline')
    return {'frame': None, 'source': 'none', 'confidence': 0.0, 'warnings': warnings}


def manual_bad_frames(out_dir: str, T: Optional[int] = None) -> np.ndarray:
    """Sorted unique frame indices marked bad by the user."""
    frames = set(parse_frame_list(read_metadata(out_dir).get('bad_frames') or []))
    ann = read_json(annotations_path(out_dir, for_read=True), {}) or {}
    frames |= set(parse_frame_list(ann.get('bad_frames') or []))
    frames -= set(parse_frame_list(ann.get('good_frames') or []))   # explicit un-marking
    out = np.array(sorted(frames), int)
    if T is not None:
        out = out[(out >= 0) & (out < T)]
    return out


def set_bad_frames(out_dir: str, frames, mode: str = 'replace') -> list:
    """Update preprocess/annotations.json bad frames. mode: 'replace' | 'add' | 'remove'."""
    ann = read_json(annotations_path(out_dir, for_read=True), {}) or {}
    cur = set(parse_frame_list(ann.get('bad_frames') or []))
    new = set(parse_frame_list(frames))
    if mode == 'add':
        cur |= new
        good = set(parse_frame_list(ann.get('good_frames') or [])) - new
        ann['good_frames'] = frames_to_ranges(good)
    elif mode == 'remove':
        cur -= new
        # frames that came from metadata.json can only be un-marked via good_frames
        ann['good_frames'] = frames_to_ranges(set(parse_frame_list(ann.get('good_frames') or [])) | new)
    else:
        cur = new
    ann['bad_frames'] = frames_to_ranges(cur)
    ann['updated_at'] = datetime.now().isoformat(timespec='seconds')
    write_json(annotations_path(out_dir), ann)
    return sorted(cur)


def save_encounter(out_dir: str, volume: int, t_s: Optional[np.ndarray] = None,
                   behavior=None, note: str = '', source: str = 'manual') -> str:
    """Write qc/encounter.json in the same schema as nir/qc/session.py::save_encounter."""
    volume = int(volume)
    nir_index = nir_raw = -1
    nir_time = float('nan')
    if behavior is not None:
        try:
            nir_index = behavior.volume_to_nir_index(volume)
            nir_raw = behavior.raw_nir_frame(nir_index)
            nir_time = float(behavior.nir_time[nir_index])
        except Exception:  # noqa: BLE001
            pass
    conf_t = float(t_s[volume]) if t_s is not None and 0 <= volume < len(t_s) else float('nan')
    payload = {
        'dataset': os.path.basename(out_dir.rstrip('/')),
        'n_confocal_volumes': int(len(t_s)) if t_s is not None else None,
        'nir_index': nir_index, 'nir_frame_raw': nir_raw, 'confocal_volume': volume,
        'nir_time_s': nir_time, 'confocal_time_s': conf_t,
        'source': source, 'note': note,
        'labeled_at': datetime.now().isoformat(timespec='seconds'),
    }
    path = encounter_json_path(out_dir)
    if os.path.exists(path):          # keep one backup of the previous label
        os.replace(path, path + '.bak')
    return write_json(path, payload)


def all_encounter_labels(out_dir: str) -> dict:
    """Every encounter label found for a dataset, {source: frame}, for QC consistency warnings.

    Sources: qc/encounter.json (canonical), qc/encounter.json.bak, qc/qc_session.json (NIR QC app
    session), metadata.json ``encounter_frame``.
    """
    import glob
    out = {}
    canon = read_json(encounter_json_path(out_dir))
    if canon and canon.get('confocal_volume') is not None:
        out['qc/encounter.json'] = int(canon['confocal_volume'])
    for path in sorted(glob.glob(os.path.join(out_dir, 'qc', 'encounter.json.bak*'))):
        d = read_json(path)
        if d and d.get('confocal_volume') is not None:
            out['qc/' + os.path.basename(path)] = int(d['confocal_volume'])
    sess = read_json(os.path.join(out_dir, 'qc', 'qc_session.json'))
    if sess:
        for key in ('confocal_volume', 'encounter_confocal_volume', 'encounter_frame'):
            if sess.get(key) is not None:
                out['qc/qc_session.json'] = int(sess[key])
                break
        enc = sess.get('encounter') if isinstance(sess.get('encounter'), dict) else None
        if enc and enc.get('confocal_volume') is not None and 'qc/qc_session.json' not in out:
            out['qc/qc_session.json'] = int(enc['confocal_volume'])
    mf = read_metadata(out_dir).get('encounter_frame')
    if mf is not None:
        out['metadata.json'] = int(mf)
    return out
