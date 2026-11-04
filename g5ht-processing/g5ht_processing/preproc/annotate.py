"""The manual annotations: the food-encounter volume and user-marked bad frames.

Light (no imaging data loaded), so it is fine to run anywhere::

    g5ht encounter show    --nd2 worm001.nd2          # every encounter label found + the suggestion
    g5ht encounter suggest --nd2 worm001.nd2          # the data-inferred changepoint estimate
    g5ht encounter set     --nd2 worm001.nd2 134      # label the encounter (-> <ds>/qc/encounter.json)
    g5ht encounter accept  --nd2 worm001.nd2          # accept the data-inferred suggestion
    python -m g5ht_processing.preproc.annotate worm001.nd2 --bad-frames 10-20,300 [--mode add|remove|replace]

Afterwards re-run stage B:  g5ht preprocess --nd2 worm001.nd2 --stages signal
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import annotations as ann
from . import io
from .frames import frames_to_ranges


def _t_s(out_dir):
    """Confocal time per volume, read lazily (only the small t_s array)."""
    import zarr
    for path in (io.output_path(out_dir), io.extract_path(out_dir)):
        if os.path.exists(path):
            g = zarr.open_group(path, mode='r')
            if 't_s' in g:
                return np.asarray(g['t_s'][...])
    return None


def _state(out_dir) -> dict:
    sug = io.read_json(ann.suggestion_path(out_dir))
    return {'encounter': ann.resolve_encounter(out_dir, sug),
            'labels': ann.all_encounter_labels(out_dir),
            'manual_bad_frames': frames_to_ranges(ann.manual_bad_frames(out_dir)),
            'suggestion': sug}


def show(target) -> int:
    """Print every encounter label (canonical qc/encounter.json, backups, metadata.json), the resolved one
    and the automatic suggestion."""
    out_dir = io.out_dir_from(target)
    st = _state(out_dir)
    print(json.dumps(st, indent=2, default=str))
    labels = set(st['labels'].values())
    if len(labels) > 1:
        print(f'WARNING: encounter labels disagree: {st["labels"]}')
    return 0


def suggest(target) -> int:
    """Print the data-inferred encounter (changepoints of pumping up / speed down / global signal up).

    Uses ``preprocess/qc/encounter_suggestion.json`` written by stage B; if there is none, infers it now from
    the stored preprocessed output (needs stage B to have run once)."""
    out_dir = io.out_dir_from(target)
    sug = io.read_json(ann.suggestion_path(out_dir))
    if not sug:
        from .context import behavior_signals, load_behavior_safe
        from .encounter import infer_encounter
        from .params import resolve_params
        pp = io.load_preprocessed(out_dir)
        T = len(pp.t_s)
        sig = behavior_signals(load_behavior_safe(out_dir, verbose=False), T)
        sig['global_signal'] = pp.global_signal
        sug = infer_encounter(sig, pp.fps, resolve_params(out_dir))
        io.write_json(ann.suggestion_path(out_dir), sug)
    print(json.dumps(sug, indent=2, default=str))
    if sug.get('frame') is None:
        print('no suggestion (no behaviour / no clear changepoint); label it manually: g5ht encounter set')
    else:
        print(f"suggested encounter: volume {sug['frame']} (confident={sug.get('confident')}); "
              'accept with `g5ht encounter accept` or override with `g5ht encounter set N`')
    return 0


def set_encounter(target, frame: int, note: str = '', source: str = 'manual') -> str:
    """Write ``<ds>/qc/encounter.json`` (keeps a .bak of the previous label). Returns the path."""
    out_dir = io.out_dir_from(target)
    from .context import load_behavior_safe
    beh = load_behavior_safe(out_dir, verbose=False)
    path = ann.save_encounter(out_dir, int(frame), t_s=_t_s(out_dir), behavior=beh, note=note, source=source)
    print(f'encounter = {int(frame)} -> {path}\nnext: g5ht preprocess --nd2 {target} --stages signal')
    return path


def accept_suggestion(target, note: str = '') -> str:
    out_dir = io.out_dir_from(target)
    sug = io.read_json(ann.suggestion_path(out_dir))
    if not sug or sug.get('frame') is None:
        raise SystemExit('no encounter suggestion found; run `g5ht preprocess --stages signal` first')
    note = (note + ' ' if note else '') + f"accepted data-inferred suggestion {sug.get('estimates')}"
    return set_encounter(target, int(sug['frame']), note=note, source='manual (accepted suggestion)')


def set_bad_frames(target, frames: str, mode: str = 'add') -> list:
    out_dir = io.out_dir_from(target)
    cur = ann.set_bad_frames(out_dir, frames, mode=mode)
    print(f'annotations.json bad frames ({mode}): {frames_to_ranges(cur) or "none"}')
    return cur


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('target', help='nd2 path or dataset OUT_DIR')
    ap.add_argument('--encounter', type=int, help='confocal volume index of the food encounter')
    ap.add_argument('--accept-suggestion', action='store_true', help='use the data-inferred encounter')
    ap.add_argument('--note', default='', help='free-text note stored with the encounter')
    ap.add_argument('--bad-frames', help="frames like '10-20,300'")
    ap.add_argument('--mode', default='add', choices=('add', 'remove', 'replace'))
    a = ap.parse_args(argv)
    if a.accept_suggestion:
        accept_suggestion(a.target, note=a.note)
    elif a.encounter is not None:
        set_encounter(a.target, a.encounter, note=a.note)
    if a.bad_frames is not None:
        set_bad_frames(a.target, a.bad_frames, mode=a.mode)
    show(a.target)


if __name__ == '__main__':
    main()
