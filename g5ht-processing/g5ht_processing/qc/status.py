"""Processing status of every recording under the data root -> CSV (+ compact table).

    g5ht status [--out status.csv] [--root /orcd/data/flavell/001/g5ht/DATA] [--section DONE ...]

Walks ``<root>/<date>/*.nd2`` (bead ``*_chan_alignment.nd2`` files excluded), inspects each
dataset's output folder and writes one row per dataset. Only file stats, small JSON/CSV reads
and ``nir_rez.h5`` attributes are touched (no images), so it is fine on a login node.

To add a column, write ``def check(nd2_path, output_dir)`` and decorate it with
``@register('column_name')``.
"""
from __future__ import annotations

import json
import os
import os.path as osp
import re
import sys

import pandas as pd

from ..common.datasets import parse_datasets
from ..common.paths import DATA_ROOT, DATASETS_TXT

# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def find_datasets(data_root):
    """(nd2_path, output_dir) for every .nd2 under ``<data_root>/<7-8 digit date>/``."""
    datasets = []
    for entry in sorted(os.scandir(data_root), key=lambda e: e.name):
        if not entry.is_dir() or not re.fullmatch(r'\d{7,8}', entry.name):
            continue
        for f in sorted(os.scandir(entry.path), key=lambda e: e.name):
            if f.is_file() and f.name.endswith('.nd2') and not f.name.endswith('_chan_alignment.nd2'):
                datasets.append((f.path, osp.splitext(f.path)[0]))
    return datasets


# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------
CHECK_REGISTRY = []


def register(column_name):
    """Decorator that registers a check function under *column_name*."""
    def decorator(fn):
        CHECK_REGISTRY.append((column_name, fn))
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dir_exists_and_nonempty(path):
    if not osp.isdir(path):
        return False
    try:
        return next(os.scandir(path), None) is not None
    except PermissionError:
        return False


def _count_files(dirpath, ext=None):
    if not osp.isdir(dirpath):
        return 0
    return sum(1 for e in os.scandir(dirpath) if e.is_file() and (ext is None or e.name.endswith(ext)))


def _load_json(path):
    if not osp.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _load_metadata(output_dir):
    return _load_json(osp.join(output_dir, 'metadata.json'))


def _parse_nd2_filename(nd2_path):
    """date, strain, condition, worm_id from ``date-YYYYMMDD[_time-HHMM]_strain-X_condition-Y_wormNNN.nd2``."""
    basename = osp.splitext(osp.basename(nd2_path))[0]
    m = re.search(r'date-(\d{8})', basename)
    date = m.group(1) if m else osp.basename(osp.dirname(nd2_path))
    m = re.search(r'strain-([^_]+)', basename)
    strain = m.group(1) if m else None
    m = re.search(r'condition-([^_]+)', basename)
    condition = m.group(1) if m else None
    m = re.search(r'worm(\d+)', basename)
    worm = int(m.group(1)) if m else None
    return dict(date=date, strain=strain, condition=condition, worm_id=worm)


def _dir_size_gb(path):
    total = 0
    for dirpath, _d, filenames in os.walk(path):
        for fname in filenames:
            try:
                total += osp.getsize(osp.join(dirpath, fname))
            except OSError:
                pass
    return round(total / (1024 ** 3), 2)


def _verdict_lines(output_dir):
    vpath = osp.join(output_dir, 'validation', 'verdict.txt')
    if not osp.isfile(vpath):
        return None
    try:
        with open(vpath) as f:
            return [ln.rstrip('\n').split('\t') for ln in f]
    except OSError:
        return None


def _rez_format_version(output_dir):
    """``format_version`` attr of nir/nir_rez.h5 (None if missing/unreadable)."""
    p = osp.join(output_dir, 'nir', 'nir_rez.h5')
    if not osp.isfile(p):
        return None
    try:
        import h5py
        with h5py.File(p, 'r') as f:
            v = f.attrs.get('format_version', 1)
        return int(v)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Identity / nd2
# ---------------------------------------------------------------------------

@register('dataset')
def _dataset_name(nd2_path, output_dir):
    return osp.splitext(osp.basename(nd2_path))[0]

@register('date')
def _date(nd2_path, output_dir):
    return _parse_nd2_filename(nd2_path)['date']

@register('strain')
def _strain(nd2_path, output_dir):
    return _parse_nd2_filename(nd2_path)['strain']

@register('condition')
def _condition(nd2_path, output_dir):
    return _parse_nd2_filename(nd2_path)['condition']

@register('worm_id')
def _worm_id(nd2_path, output_dir):
    return _parse_nd2_filename(nd2_path)['worm_id']

@register('nd2_exists')
def _nd2_exists(nd2_path, output_dir):
    return osp.isfile(nd2_path)

@register('nd2_size_gb')
def _nd2_size(nd2_path, output_dir):
    return round(osp.getsize(nd2_path) / (1024 ** 3), 2) if osp.isfile(nd2_path) else None

@register('nir_h5_exists')
def _nir_h5(nd2_path, output_dir):
    return osp.isfile(output_dir + '.h5')


# ---------------------------------------------------------------------------
# metadata.json / validation
# ---------------------------------------------------------------------------

@register('metadata_json')
def _has_metadata(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'metadata.json'))

@register('validation_verdict')
def _validation_verdict(nd2_path, output_dir):
    """Overall PASS/WARN/FAIL written by qc.validate (validation/verdict.txt)."""
    lines = _verdict_lines(output_dir)
    return lines[0][0] if lines and lines[0] and lines[0][0] else None

@register('validation_suggestions')
def _validation_suggestions(nd2_path, output_dir):
    lines = _verdict_lines(output_dir)
    if not lines:
        return None
    hints = [p[1] for p in lines if p and p[0] == 'suggest' and len(p) > 1]
    return '; '.join(hints) if hints else None

@register('num_frames')
def _num_frames(nd2_path, output_dir):
    meta = _load_metadata(output_dir)
    return meta.get('nframes') if meta else None

@register('fps')
def _fps(nd2_path, output_dir):
    meta = _load_metadata(output_dir)
    return round(meta['fps'], 3) if meta and 'fps' in meta else None

@register('bad_frames')
def _bad_frames(nd2_path, output_dir):
    meta = _load_metadata(output_dir)
    return len(meta['bad_frames']) if meta and 'bad_frames' in meta else None

@register('encounter_frame')
def _encounter_frame(nd2_path, output_dir):
    """Encounter volume: qc/encounter.json (canonical) else metadata.json."""
    enc = _load_json(osp.join(output_dir, 'qc', 'encounter.json'))
    if enc and enc.get('confocal_volume') is not None:
        return enc['confocal_volume']
    meta = _load_metadata(output_dir)
    return meta.get('encounter_frame') if meta else None

@register('encounter_json')
def _encounter_json(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'qc', 'encounter.json'))


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------

@register('shear_corrected')
def _shear_corrected(nd2_path, output_dir):
    return _dir_exists_and_nonempty(osp.join(output_dir, 'shear_corrected'))

@register('chan_align_params')
def _chan_align(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'chan_align_params.csv'))

@register('channel_aligned')
def _channel_aligned(nd2_path, output_dir):
    return _dir_exists_and_nonempty(osp.join(output_dir, 'channel_aligned'))

@register('bleach_corrected')
def _bleach_corrected(nd2_path, output_dir):
    return _dir_exists_and_nonempty(osp.join(output_dir, 'bleach_corrected'))

@register('mip')
def _mip(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'mip_bleach_corrected.tif'))

@register('z_selection')
def _z_selection(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'z_selection.csv'))

@register('segmentation')
def _segmentation(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'label.tif'))

@register('spline')
def _spline(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'spline.json'))

@register('stage1_status')
def _stage1_status(nd2_path, output_dir):
    if not osp.isdir(output_dir):
        return 'NOT STARTED'
    steps = [
        ('shear_corrected', lambda: _dir_exists_and_nonempty(osp.join(output_dir, 'shear_corrected'))),
        ('channel_alignment', lambda: osp.isfile(osp.join(output_dir, 'chan_align_params.csv'))),
        ('channel_aligned', lambda: _dir_exists_and_nonempty(osp.join(output_dir, 'channel_aligned'))),
        ('bleach_corrected', lambda: _dir_exists_and_nonempty(osp.join(output_dir, 'bleach_corrected'))),
        ('mip', lambda: osp.isfile(osp.join(output_dir, 'mip_bleach_corrected.tif'))),
        ('z_selection', lambda: osp.isfile(osp.join(output_dir, 'z_selection.csv'))),
        ('segmentation', lambda: osp.isfile(osp.join(output_dir, 'label.tif'))),
        ('spline', lambda: osp.isfile(osp.join(output_dir, 'spline.json'))),
    ]
    last_complete = -1
    for i, (_name, check) in enumerate(steps):
        if check():
            last_complete = i
        else:
            break
    if last_complete == len(steps) - 1:
        return 'COMPLETE'
    if last_complete == -1:
        return 'IN PROGRESS' if any(check() for _, check in steps) else 'NOT STARTED'
    return f'INCOMPLETE (after {steps[last_complete][0]})'


# ---------------------------------------------------------------------------
# Stage 2 / WHOLISTIC / zarr
# ---------------------------------------------------------------------------

@register('nose_annotated')
def _nose_annotated(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'orient_nose.csv'))

@register('oriented')
def _oriented(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'oriented.json'))

@register('warped')
def _warped(nd2_path, output_dir):
    return _dir_exists_and_nonempty(osp.join(output_dir, 'warped'))

@register('fixed_frame_selected')
def _fixed_frame(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'fixed_frame_candidates.csv'))

@register('registered')
def _registered(nd2_path, output_dir):
    return _count_files(osp.join(output_dir, 'registered_elastix')) > 50

@register('num_registered_files')
def _num_registered(nd2_path, output_dir):
    return _count_files(osp.join(output_dir, 'registered_elastix'))

@register('finetuned')
def _finetuned(nd2_path, output_dir):
    return _count_files(osp.join(output_dir, 'registered_finetuned')) > 50

@register('num_finetuned_files')
def _num_finetuned(nd2_path, output_dir):
    return _count_files(osp.join(output_dir, 'registered_finetuned'))

@register('zarr')
def _zarr(nd2_path, output_dir):
    """Which registered zarr stores exist (e.g. 'registered_finetuned,registered_elastix')."""
    found = [n for n in ('registered_finetuned', 'registered_elastix') if osp.isdir(osp.join(output_dir, f'{n}.zarr'))]
    return ','.join(found) if found else None

@register('stage2_status')
def _stage2_status(nd2_path, output_dir):
    if not osp.isfile(osp.join(output_dir, 'spline.json')):
        return 'STAGE1 NOT COMPLETE'
    has_nose = osp.isfile(osp.join(output_dir, 'orient_nose.csv'))
    has_oriented = osp.isfile(osp.join(output_dir, 'oriented.json'))
    has_warped = _dir_exists_and_nonempty(osp.join(output_dir, 'warped'))
    has_registered = _count_files(osp.join(output_dir, 'registered_elastix')) > 50
    if has_registered:
        return 'COMPLETE'
    if has_warped:
        return 'INCOMPLETE (after warp)'
    if has_oriented:
        return 'INCOMPLETE (after orient)'
    if not has_nose:
        return 'NEEDS NOSE ANNOTATION'
    return 'IN PROGRESS'


# ---------------------------------------------------------------------------
# NIR
# ---------------------------------------------------------------------------

@register('nir_rez')
def _nir_rez(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'nir', 'nir_rez.h5'))

@register('nir_rez_v2')
def _nir_rez_v2(nd2_path, output_dir):
    """True when nir_rez.h5 has the corrected locomotion (format_version 2); False = needs `g5ht nir recompute-locomotion`."""
    v = _rez_format_version(output_dir)
    return None if v is None else v >= 2

@register('orient_check')
def _orient_check(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'nir', 'orient_check.csv'))

@register('pumps_csv')
def _pumps(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'nir', 'pumps.csv'))


# ---------------------------------------------------------------------------
# ROIs / preprocessing
# ---------------------------------------------------------------------------

@register('roi_tif')
def _roi_tif(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'roi.tif'))

@register('quantified_roi')
def _quantified_roi(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'quantified_roi.csv'))

@register('preprocessed_zarr')
def _preprocessed(nd2_path, output_dir):
    return osp.isdir(osp.join(output_dir, 'preprocess', 'preprocessed.zarr'))

@register('preprocess_qc')
def _preprocess_qc(nd2_path, output_dir):
    return osp.isfile(osp.join(output_dir, 'preprocess', 'qc', 'report.html'))


# ---------------------------------------------------------------------------
# Overall status
# ---------------------------------------------------------------------------

@register('overall_status')
def _overall_status(nd2_path, output_dir):
    """Single-word summary of how far the dataset has got through the pipeline."""
    if not osp.isdir(output_dir):
        return 'RAW'
    has_spline = osp.isfile(osp.join(output_dir, 'spline.json'))
    has_nose = osp.isfile(osp.join(output_dir, 'orient_nose.csv'))
    has_registered = _count_files(osp.join(output_dir, 'registered_elastix')) > 50
    has_zarr = _zarr(nd2_path, output_dir) is not None
    has_preproc = osp.isdir(osp.join(output_dir, 'preprocess', 'preprocessed.zarr'))
    if has_preproc:
        return 'PREPROCESSED'
    if has_zarr:
        return 'ZARR'
    if has_registered:
        return 'STAGE2_COMPLETE'
    if has_spline and has_nose:
        return 'STAGE2_IN_PROGRESS'
    if has_spline:
        return 'NEEDS_NOSE'
    any_output = any(osp.exists(osp.join(output_dir, f)) for f in
                     ('shear_corrected', 'bleach_corrected', 'mip_bleach_corrected.tif', 'label.tif', 'chan_align_params.csv'))
    return 'STAGE1_IN_PROGRESS' if any_output else 'RAW'


def _add_disk_usage_check():
    @register('disk_usage_gb')
    def _disk_usage(nd2_path, output_dir):
        return _dir_size_gb(output_dir) if osp.isdir(output_dir) else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
TABLE_COLUMNS = ['dataset', 'overall_status', 'stage1_status', 'stage2_status', 'finetuned', 'zarr',
                 'nir_rez_v2', 'encounter_frame', 'preprocessed_zarr', 'validation_verdict']


def run(root=None, out='status.csv', sections=None, disk_usage=False, datasets_txt=None) -> pd.DataFrame:
    """Build the status table (one row per dataset) and write it to ``out``."""
    root = str(root or DATA_ROOT)
    if disk_usage and not any(c == 'disk_usage_gb' for c, _ in CHECK_REGISTRY):
        _add_disk_usage_check()
    datasets = find_datasets(root)
    if sections:
        keep = set()
        for sec in sections:
            keep.update(parse_datasets(datasets_txt or DATASETS_TXT, sec))
        datasets = [(nd2, od) for nd2, od in datasets if nd2 in keep]
        missing = keep - {nd2 for nd2, _ in datasets}
        for nd2 in sorted(missing):   # listed in datasets.txt but outside <root>: still report it
            datasets.append((nd2, osp.splitext(nd2)[0]))
    if not datasets:
        print(f'No .nd2 files found under {root}' + (f' in sections {sections}' if sections else ''))
        return pd.DataFrame()
    print(f'{len(datasets)} dataset(s) under {root}' + (f' (sections {", ".join(sections)})' if sections else ''))
    rows = []
    for nd2_path, output_dir in datasets:
        row = {}
        for col, fn in CHECK_REGISTRY:
            try:
                row[col] = fn(nd2_path, output_dir)
            except Exception as exc:   # noqa: BLE001 - one bad check must not kill the report
                row[col] = f'ERROR: {exc}'
        rows.append(row)
    df = pd.DataFrame(rows)
    if out:
        df.to_csv(out, index=False)
    cols = [c for c in TABLE_COLUMNS if c in df.columns]
    with pd.option_context('display.width', 250, 'display.max_rows', None, 'display.max_colwidth', 60):
        print(df[cols].to_string(index=False))
    if 'overall_status' in df.columns:
        print('\n--- Summary ---')
        for status, n in df['overall_status'].value_counts().items():
            print(f'  {status:25s} {n}')
    print(f'  {"TOTAL":25s} {len(df)}')
    if out:
        print(f'\nReport written to {out}')
    return df


def main(out='status.csv', root=None, sections=None, disk_usage=False) -> int:
    df = run(root=root, out=out, sections=sections, disk_usage=disk_usage)
    return 0 if len(df) else 1


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='status.csv')
    ap.add_argument('--root', default=None)
    ap.add_argument('--section', action='append')
    ap.add_argument('--disk-usage', action='store_true', help='also compute per-dataset disk usage (slow)')
    a = ap.parse_args()
    sys.exit(main(out=a.out, root=a.root, sections=a.section, disk_usage=a.disk_usage))
