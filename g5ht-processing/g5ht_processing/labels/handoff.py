"""Hand-off of the manual labelling jobs between the cluster and your own machine.

Three labels are made by hand; this module shows which datasets still need them, packs what the
annotator needs, prints the copy commands, and checks + installs what comes back::

    g5ht labels status [--section PREPROCESS]            which datasets lack which label
    g5ht labels export --kind roi   [--nd2 ... | --section S] [--pending]
    g5ht labels import --kind roi   --src <zip or folder>
    g5ht labels export --kind pumps [--nd2 ... | --section S] [--pending]
    g5ht labels import --kind pumps --src <zip or folder>

* **encounter** (``<ds>/qc/encounter.json``) is labelled on the cluster: ``g5ht encounter set`` or
  ``notebooks/label_encounter.ipynb``; nothing to transfer.
* **roi** (nerve ring and the other anatomical ROIs): polygons drawn in labelme on the fixed-frame
  RFP slices ``<ds>/fixed_png/fixed_zNN.png``. Export zips the PNGs (and any existing JSONs) per
  dataset; import copies the ``fixed_zNN.json`` files back, backs up the ones it replaces and rebuilds
  ``<ds>/roi.tif`` (``export/roi.py``).
* **pumps** (pharyngeal pumping): one row per pump, marked on ``<ds>/nir/nir_video.mp4`` (frame number,
  time and volume are burned into the video). The video is about 1.5 GB, so export does not zip it: it
  prints the copy command. Import checks the CSV and installs it as ``<ds>/nir/pumps.csv``, the only
  file the pipeline reads pumping from.

Bundle layout (both directions): ``<dataset name>/<files>``; extra top-level folders are ignored.
"""
from __future__ import annotations

import getpass
import json
import os
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from ..common.datasets import Dataset
from ..common.paths import DATA_ROOT
from ..preproc.access import ROI_LABELS, canonical_roi_name

KINDS = ('roi', 'pumps')
SSH_HOST = os.environ.get('G5HT_SSH_HOST', 'orcd-login.mit.edu')

ROI_HOWTO = """Nerve ring / anatomical ROIs in labelme
=======================================
One folder per recording, each with fixed_zNN.png = RFP z-slices of the fixed (reference) volume.

    pip install labelme
    labelme <recording-folder> --nodata --autosave

Draw POLYGONS ("Create Polygons") on every slice where the structure is visible. Label names
(short forms NR, PC, MC, IM, TB, VNC, DNC are accepted, any case):

    {labels}

labelme saves fixed_zNN.json next to each PNG. Slices without a structure need no JSON.
When done, zip the recording folders (PNG files may be left out) and send the zip back:

    g5ht labels import --kind roi --src <zip>
"""

PUMPS_HOWTO = """Pharyngeal pumping annotation
=============================
Video: nir/nir_video.mp4 (20 frames/s). The overlay shows "Frame", "Time (sec)" and the confocal
volume "Vol". Mark ONE ROW PER PUMP at the moment the grinder contracts.

File to send back: pumps.csv, the Datavyu export of a column named "pumps":

    pumps.ordinal,pumps.onset,pumps.offset,pumps.code01,
    0,346,0,"",
    1,612,0,"",

Only pumps.onset is used: the time of the pump in MILLISECONDS FROM THE START OF THE VIDEO
(= start of the NIR recording). Annotate from the first frame; if you stop early, the pumping
rate is undefined (NaN) after your last pump, not zero.

Put the file in a folder named after the recording and import it:

    <recording name>/pumps.csv
    g5ht labels import --kind pumps --src <folder or zip>
"""


def handoff_dir() -> Path:
    return Path(os.environ.get('G5HT_HANDOFF_DIR', DATA_ROOT / 'label_handoff'))


def _ds(d) -> Dataset:
    return d if isinstance(d, Dataset) else Dataset.from_path(d)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------ status
def label_status(ds) -> dict:
    """What exists for one dataset (file checks and small JSON reads only)."""
    ds = _ds(ds)
    enc = (_read_json(ds.path('qc', 'encounter.json')) or {}).get('confocal_volume')
    meta_enc = (_read_json(ds.path('metadata.json')) or {}).get('encounter_frame')
    png_dir = Path(ds.path('fixed_png'))
    pngs = sorted(png_dir.glob('fixed_z*.png')) if png_dir.is_dir() else []
    jsons = sorted(png_dir.glob('fixed_z[0-9][0-9]*.json')) if png_dir.is_dir() else []
    roi_tif = ds.path('roi.tif')
    stale = bool(jsons) and os.path.exists(roi_tif) and max(j.stat().st_mtime for j in jsons) > os.path.getmtime(roi_tif)
    if os.path.exists(roi_tif) and not stale:
        roi = 'labelled'
    elif stale:
        roi = 'json newer than roi.tif'
    elif jsons:
        roi = 'json present, run g5ht roi build'
    else:
        roi = 'MISSING'
    return {
        'dataset': ds.name,
        'encounter': 'labelled' if enc is not None else ('metadata only' if meta_enc is not None else 'MISSING'),
        'encounter_volume': enc if enc is not None else meta_enc,
        'roi_png': len(pngs), 'roi_json': len(jsons), 'roi': roi,
        'pumps': 'labelled' if ds.exists('nir', 'pumps.csv') else 'MISSING',
        'nir_video': ds.exists('nir', 'nir_video.mp4'),
    }


def status(datasets, verbose: bool = True):
    """Table of the three manual labels over ``datasets`` (pandas DataFrame)."""
    import pandas as pd
    df = pd.DataFrame([label_status(d) for d in datasets])
    if verbose and len(df):
        with pd.option_context('display.width', 220, 'display.max_rows', None, 'display.max_colwidth', 70):
            print(df.to_string(index=False))
        print('\nnot labelled: ' + ', '.join(f"{k} {int((df[k] != 'labelled').sum())}/{len(df)}"
                                             for k in ('encounter', 'roi', 'pumps')))
        print('encounter: g5ht encounter set N --nd2 ...   or notebooks/label_encounter.ipynb\n'
              'roi:       g5ht labels export --kind roi --pending\n'
              'pumps:     g5ht labels export --kind pumps --pending')
    return df


def pending(datasets, kind: str) -> list:
    """Datasets that still need this label."""
    return [d for d in datasets if label_status(d)[kind] != 'labelled']


# ------------------------------------------------------------------------------------ export
def transfer_commands(kind: str, zip_path=None, datasets=(), user=None, host=None) -> str:
    """Commands to run on your own machine (PowerShell; the macOS/Linux form is in the comment)."""
    remote = f'{user or getpass.getuser()}@{host or SSH_HOST}'
    inbox = handoff_dir() / 'inbox'
    if kind == 'roi':
        z = Path(zip_path)
        back = f'{z.stem}_labelled.zip'
        return (
            '# --- on your own machine ---------------------------------------------------------------\n'
            'mkdir g5ht_labels; cd g5ht_labels\n'
            f'scp {remote}:{z} .\n'
            f'Expand-Archive {z.name} -DestinationPath {z.stem}        # macOS/Linux: unzip {z.name} -d {z.stem}\n'
            f'cd {z.stem}\n'
            'labelme <recording-folder> --nodata --autosave          # one recording at a time; see HOW_TO_LABEL.txt\n'
            f'# when done, from inside {z.stem}/ :\n'
            f'Compress-Archive -Path date-* -DestinationPath ..\\{back}   # macOS/Linux: zip -r ../{back} date-*\n'
            f'scp ..\\{back} {remote}:{inbox}/\n'
            '# --- back on the cluster ----------------------------------------------------------------\n'
            f'g5ht labels import --kind roi --src {inbox / back}\n')
    lines = ['# --- on your own machine: fetch the videos (about 1.5 GB each) ---------------------------',
             'mkdir g5ht_pumps; cd g5ht_pumps']
    for d in datasets:
        ds = _ds(d)
        lines.append(f'mkdir {ds.name}; scp {remote}:{ds.path("nir", "nir_video.mp4")} {ds.name}/')
    lines += ['# annotate each video (see the how-to above) and save <recording name>/pumps.csv, then zip and send:',
              'Compress-Archive -Path date-* -DestinationPath pumps_labelled.zip   # macOS/Linux: zip -r pumps_labelled.zip date-* -i "*.csv"',
              f'scp pumps_labelled.zip {remote}:{inbox}/',
              '# --- back on the cluster ----------------------------------------------------------------',
              f'g5ht labels import --kind pumps --src {inbox / "pumps_labelled.zip"}']
    return '\n'.join(lines) + '\n'


def export(datasets, kind: str, name=None, force_png: bool = False):
    """Pack what the annotator needs and print the copy commands.

    roi:   ``<handoff>/outbox/<name>.zip`` with ``<dataset>/fixed_zNN.png`` (+ existing ``.json``). The PNGs are
           exported first (as ``g5ht roi export``) when missing.
    pumps: nothing is copied (the videos are large); the how-to and the copy commands are printed and the how-to
           is written to ``<handoff>/outbox/HOW_TO_LABEL_pumps.txt``.

    Returns the zip path (roi) or the how-to path (pumps).
    """
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}')
    datasets = [_ds(d) for d in datasets]
    outbox = handoff_dir() / 'outbox'
    outbox.mkdir(parents=True, exist_ok=True)
    (handoff_dir() / 'inbox').mkdir(parents=True, exist_ok=True)
    if kind == 'pumps':
        have = [d for d in datasets if d.exists('nir', 'nir_video.mp4')]
        for d in datasets:
            if d not in have:
                print(f'[labels] {d.name}: no nir/nir_video.mp4 (run g5ht nir run); skipped')
        howto = outbox / 'HOW_TO_LABEL_pumps.txt'
        howto.write_text(PUMPS_HOWTO)
        print(PUMPS_HOWTO)
        print(transfer_commands('pumps', datasets=have))
        return howto
    from ..export.roi import export_fixed_png
    out = outbox / f"{name or 'roi_' + time.strftime('%Y%m%d-%H%M')}.zip"
    n = {}
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_STORED) as z:            # PNGs do not compress
        z.writestr('HOW_TO_LABEL.txt', ROI_HOWTO.format(labels=', '.join(ROI_LABELS)))
        for d in datasets:
            try:
                export_fixed_png(d, force=force_png)
            except FileNotFoundError as e:
                print(f'[labels] {d.name}: {e}; skipped')
                continue
            png_dir = Path(d.path('fixed_png'))
            files = sorted(png_dir.glob('fixed_z*.png')) + sorted(png_dir.glob('fixed_z*.json'))
            for p in files:
                z.write(p, f'{d.name}/{p.name}')
            n[d.name] = sum(p.suffix == '.png' for p in files)
    print(f'[labels] exported {sum(n.values())} slices of {len(n)} dataset(s) -> {out} ({out.stat().st_size / 1e6:.1f} MB)')
    print(transfer_commands('roi', zip_path=out))
    return out


# ------------------------------------------------------------------------------------ import
def _entries(src):
    """Yield (posix relative path, reader) for every file in a zip or a directory."""
    src = Path(src)
    if src.is_dir():
        for p in sorted(src.rglob('*')):
            if p.is_file():
                yield PurePosixPath(p.relative_to(src).as_posix()), p.read_bytes
    else:
        z = zipfile.ZipFile(src)
        for info in z.infolist():
            if not info.is_dir():                                   # PowerShell 5 zips use backslashes
                yield PurePosixPath(info.filename.replace('\\', '/')), (lambda i=info: z.read(i))


def _dataset_of(rel: PurePosixPath, skip: str):
    """Dataset named by the folder holding the file (``<name>/file`` or ``<name>/<skip>/file``)."""
    parts = [p for p in rel.parts[:-1] if p != skip]
    if not parts:
        return '', None
    try:
        return parts[-1], Dataset.from_path(parts[-1])
    except FileNotFoundError:
        return parts[-1], None


def _backup(path: str, ds_name: str, stamp: str) -> None:
    dest = handoff_dir() / 'backups' / stamp / ds_name
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest / Path(path).name)


def check_roi_json(data: dict, png_shape=None) -> list:
    """Problems of one labelme JSON (empty list = fine). Ones starting with 'REJECTED' block the import."""
    probs = []
    known = {x.lower() for x in ROI_LABELS}
    shapes = data.get('shapes', [])
    polys = [s for s in shapes if s.get('shape_type', 'polygon') == 'polygon' and len(s.get('points', [])) >= 3]
    if not polys:
        probs.append('REJECTED: no polygon with >= 3 points')
    for s in shapes:
        if s.get('shape_type', 'polygon') != 'polygon':
            probs.append(f"shape '{s.get('label')}' is a {s.get('shape_type')}, not a polygon (ignored)")
        elif canonical_roi_name(s.get('label', '')).lower() not in known:
            probs.append(f"unknown label '{s.get('label')}' (kept as its own ROI)")
    if png_shape is not None and data.get('imageHeight') and (data['imageHeight'], data['imageWidth']) != tuple(png_shape[:2]):
        probs.append(f"REJECTED: image size {data['imageHeight']}x{data['imageWidth']} != PNG {png_shape[0]}x{png_shape[1]}")
    return probs


def import_roi(src, dry_run: bool = False) -> list:
    """Install ``<dataset>/fixed_zNN.json`` files from a zip/folder and rebuild ``roi.tif``. Returns report rows."""
    import imageio.v3 as iio
    from ..export.roi import build_roi_tif
    stamp = time.strftime('%Y%m%d-%H%M%S')
    rows, touched = [], {}
    for rel, read in _entries(src):
        if rel.suffix.lower() != '.json' or not rel.name.startswith('fixed_z'):
            continue
        name, ds = _dataset_of(rel, 'fixed_png')
        row = {'dataset': name, 'file': rel.name}
        if ds is None:
            rows.append({**row, 'status': 'unknown dataset'})
            continue
        try:
            data = json.loads(read())
        except Exception as e:  # noqa: BLE001
            rows.append({**row, 'status': f'REJECTED: bad json ({e})'})
            continue
        png = ds.path('fixed_png', rel.stem + '.png')
        if not os.path.exists(png):
            rows.append({**row, 'status': 'REJECTED: no matching PNG on the cluster (wrong recording?)'})
            continue
        probs = check_roi_json(data, iio.imread(png).shape)
        if any(p.startswith('REJECTED') for p in probs):
            rows.append({**row, 'status': '; '.join(probs)})
            continue
        data['imageData'] = None                                    # the PNG sits next to the JSON
        dest = ds.path('fixed_png', rel.name)
        old = _read_json(dest) if os.path.exists(dest) else None
        if old is not None and {**old, 'imageData': None} == data:           # same labels (embedded image aside)
            rows.append({**row, 'status': 'unchanged'})
            continue
        if not dry_run:
            if os.path.exists(dest):
                _backup(dest, ds.name, stamp)
            with open(dest, 'w') as f:
                json.dump(data, f, indent=2)
        touched[ds.name] = ds
        rows.append({**row, 'status': ('would install' if dry_run else 'installed') + ('; ' + '; '.join(probs) if probs else '')})
    for r in rows:
        print(f"  {r['dataset'][-45:]:45s} {r['file']:16s} {r['status']}")
    for ds in touched.values():
        if not dry_run:
            build_roi_tif(ds, force=True)
        st = label_status(ds)
        print(f"[labels] {ds.name}: {st['roi_json']} of {st['roi_png']} slices labelled"
              + ('' if dry_run else f'; rebuilt roi.tif. Check it: g5ht roi check --nd2 {ds.nd2}'))
    if not rows:
        print(f'[labels] no <dataset>/fixed_zNN.json files found in {src}')
    return rows


def check_pumps_csv(path_or_bytes, nir_duration_s=None):
    """(problems, info) for a pumps.csv. A problem starting with 'REJECTED' blocks the import."""
    import io as _io

    import pandas as pd
    probs = []
    try:
        df = pd.read_csv(_io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes)
    except Exception as e:  # noqa: BLE001
        return [f'REJECTED: not a readable CSV ({e})'], {}
    if 'pumps.onset' not in df.columns:
        return [f"REJECTED: no 'pumps.onset' column (found {list(df.columns)[:6]})"], {}
    t = pd.to_numeric(df['pumps.onset'], errors='coerce').to_numpy(float) / 1000.0
    n_bad = int((~np.isfinite(t)).sum())
    t = np.sort(t[np.isfinite(t)])
    if t.size < 2:
        return ['REJECTED: fewer than 2 pump onsets'], {}
    if n_bad:
        probs.append(f'{n_bad} non-numeric onsets ignored')
    if (t < 0).any():
        probs.append('REJECTED: negative onsets')
    info = {'n_pumps': int(t.size), 'first_s': float(t[0]), 'last_s': float(t[-1]),
            'mean_rate_hz': float((t.size - 1) / max(t[-1] - t[0], 1e-9))}
    if np.median(np.diff(t)) < 0.02:
        probs.append(f'REJECTED: median interval {1000 * np.median(np.diff(t)):.1f} ms: onsets must be in '
                     'milliseconds from the start of the video (these look like seconds or frames)')
    elif info['mean_rate_hz'] > 8:
        probs.append(f"mean rate {info['mean_rate_hz']:.1f} Hz is above what a worm pumps (check the time unit)")
    if nir_duration_s is not None:
        if t[-1] > nir_duration_s + 1:
            probs.append(f'REJECTED: last onset {t[-1]:.0f} s is after the end of the NIR recording ({nir_duration_s:.0f} s)')
        elif t[-1] < 0.5 * nir_duration_s:
            probs.append(f'annotation stops at {t[-1]:.0f} s of {nir_duration_s:.0f} s (pumping is NaN after that)')
    return probs, info


def _nir_duration(ds: Dataset):
    try:
        from ..nir.sync import load_sync_h5
        t = np.asarray(load_sync_h5(ds.path('nir', 'sync_results.h5')).get('nir_time_sec'), float)
        return float(np.nanmax(t))
    except Exception:  # noqa: BLE001
        return None


def import_pumps(src, dry_run: bool = False) -> list:
    """Install ``<dataset>/pumps.csv`` files from a zip/folder as ``<ds>/nir/pumps.csv``. Returns report rows."""
    stamp = time.strftime('%Y%m%d-%H%M%S')
    rows = []
    for rel, read in _entries(src):
        if rel.name.lower() != 'pumps.csv':
            continue
        name, ds = _dataset_of(rel, 'nir')
        if ds is None:
            rows.append({'dataset': name, 'status': 'unknown dataset'})
            continue
        raw = read()
        probs, info = check_pumps_csv(raw, _nir_duration(ds))
        if any(p.startswith('REJECTED') for p in probs):
            rows.append({'dataset': name, 'status': '; '.join(probs)})
            continue
        dest = ds.path('nir', 'pumps.csv')
        if os.path.exists(dest):
            with open(dest, 'rb') as f:
                same = f.read() == raw
            if same:
                rows.append({'dataset': name, 'status': 'unchanged', **info})
                continue
        if not dry_run:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.exists(dest):
                _backup(dest, ds.name, stamp)
            with open(dest, 'wb') as f:
                f.write(raw)
        rows.append({'dataset': name, **info,
                     'status': ('would install' if dry_run else 'installed') + ('; ' + '; '.join(probs) if probs else '')})
    for r in rows:
        extra = f"  ({r['n_pumps']} pumps, {r['first_s']:.0f}-{r['last_s']:.0f} s, {r['mean_rate_hz']:.2f} Hz)" if 'n_pumps' in r else ''
        print(f"  {r['dataset'][-45:]:45s} {r['status']}{extra}")
    if not rows:
        print(f'[labels] no <dataset>/pumps.csv files found in {src}')
    elif not dry_run and any(r['status'].startswith('installed') for r in rows):
        print('[labels] next: g5ht preprocess --nd2 <dataset> --stages signal   (puts the pumping rate into beh_pumping)')
    return rows


def import_(src, kind: str, dry_run: bool = False) -> list:
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}')
    return import_roi(src, dry_run) if kind == 'roi' else import_pumps(src, dry_run)
