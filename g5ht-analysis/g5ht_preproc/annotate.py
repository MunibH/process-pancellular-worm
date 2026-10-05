"""CLI for the manual steps: label the encounter and mark/unmark bad frames.

Light (no imaging data loaded), so it is fine to run anywhere::

    python -m g5ht_preproc.annotate worm001.nd2                       # show current state
    python -m g5ht_preproc.annotate worm001.nd2 --encounter 134       # label the encounter
    python -m g5ht_preproc.annotate worm001.nd2 --accept-suggestion   # accept the data-inferred one
    python -m g5ht_preproc.annotate worm001.nd2 --bad-frames 10-20,300 [--mode add|remove|replace]

Afterwards re-run stage B:  python run_preprocess.py worm001.nd2 --stages signal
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
    """Confocal time per volume, read lazily (only the small t_s array; never a legacy output)."""
    import zarr
    for path in (io.output_path(out_dir), io.extract_path(out_dir)):
        if os.path.exists(path):
            g = zarr.open_group(path, mode='r')
            if 't_s' in g:
                return np.asarray(g['t_s'][...])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('target', help='nd2 path or dataset OUT_DIR')
    ap.add_argument('--encounter', type=int, help='confocal volume index of the food encounter')
    ap.add_argument('--accept-suggestion', action='store_true', help='use the data-inferred encounter')
    ap.add_argument('--note', default='', help='free-text note stored with the encounter')
    ap.add_argument('--bad-frames', help="frames like '10-20,300'")
    ap.add_argument('--mode', default='add', choices=('add', 'remove', 'replace'))
    a = ap.parse_args()
    out_dir = io.out_dir_from(a.target)
    t_s = _t_s(out_dir)

    if a.accept_suggestion:
        sug = io.read_json(ann.suggestion_path(out_dir))
        if not sug or sug.get('frame') is None:
            raise SystemExit('no encounter suggestion found; run stage signal first')
        a.encounter = int(sug['frame'])
        a.note = (a.note + ' ' if a.note else '') + f"accepted data-inferred suggestion {sug.get('estimates')}"
    if a.encounter is not None:
        from .context import load_behavior_safe
        beh = load_behavior_safe(out_dir, verbose=False)
        path = ann.save_encounter(out_dir, a.encounter, t_s=t_s, behavior=beh, note=a.note,
                                  source='manual' if not a.accept_suggestion else 'manual (accepted suggestion)')
        print(f'encounter = {a.encounter} -> {path}')
    if a.bad_frames is not None:
        cur = ann.set_bad_frames(out_dir, a.bad_frames, mode=a.mode)
        print(f'annotations.json bad frames ({a.mode}): {frames_to_ranges(cur) or "none"}')

    enc = ann.resolve_encounter(out_dir, io.read_json(ann.suggestion_path(out_dir)))
    print(json.dumps({'encounter': enc,
                      'manual_bad_frames': frames_to_ranges(ann.manual_bad_frames(out_dir)),
                      'suggestion': io.read_json(ann.suggestion_path(out_dir))}, indent=2))
    if a.encounter is not None or a.bad_frames is not None:
        print('\nnext: python run_preprocess.py', a.target, '--stages signal')


if __name__ == '__main__':
    main()
