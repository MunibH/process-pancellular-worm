"""I/O: the registered source zarr, the stage-A extract cache and the final preprocessed zarr.

Layout under ``<OUT_DIR>/preprocess/``::

    extract.zarr        stage-A cache (binned, background-subtracted channels + references)
    preprocessed.zarr   final output (schema v2, see README)
    params.json         per-dataset parameter overrides (non-default fields only)
    annotations.json    manual bad frames (+ notes)
    qc/                 figures, report.html, qc_report.txt, summary.json
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Optional

import numpy as np
import zarr

from .params import SCHEMA_VERSION


# ------------------------------------------------------------------------- paths
def preprocess_dir(out_dir: str) -> str:
    """``<OUT_DIR>/preprocess[_<tag>]`` (tag from env ``G5HT_TAG``, see params.output_tag)."""
    from .params import output_tag
    return os.path.join(out_dir, 'preprocess' + output_tag())


def extract_path(out_dir: str) -> str:
    return os.path.join(preprocess_dir(out_dir), 'extract.zarr')


def output_path(out_dir: str) -> str:
    return os.path.join(preprocess_dir(out_dir), 'preprocessed.zarr')


def qc_dir(out_dir: str) -> str:
    d = os.path.join(preprocess_dir(out_dir), 'qc')
    os.makedirs(d, exist_ok=True)
    return d


def out_dir_from(path_or_nd2: str) -> str:
    """Accept an nd2 path, a dataset dir, or a preprocessed.zarr path -> dataset OUT_DIR."""
    p = os.path.abspath(path_or_nd2.rstrip('/'))
    if p.endswith('.nd2'):
        return os.path.splitext(p)[0]
    if p.endswith('.zarr'):
        d = os.path.dirname(p)
        return os.path.dirname(d) if os.path.basename(d).startswith('preprocess') else d
    return p


# ------------------------------------------------------------------------- json helpers
def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: str, obj) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(json_safe(obj), f, indent=2)
    os.replace(tmp, path)
    return path


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------- source
def resolve_mask_path(out_dir: str, attrs: dict) -> str:
    p = attrs.get('fixed_mask_path')
    if p and os.path.exists(p):
        return p
    hits = sorted(glob.glob(os.path.join(out_dir, 'fixed_mask_*.tif')))
    if hits:
        return hits[0]
    p = os.path.join(out_dir, 'mask.tif')
    if os.path.exists(p):
        return p
    raise FileNotFoundError(f'no anatomical mask for {out_dir} (fixed_mask_path / fixed_mask_*.tif / mask.tif)')


def open_source(out_dir: str, reg_type: str):
    """Open ``<OUT_DIR>/<reg_type>.zarr`` -> (zarr array, attrs dict)."""
    path = os.path.join(out_dir, f'{reg_type}.zarr')
    if not os.path.exists(path):
        raise FileNotFoundError(f'registered zarr not found: {path} (run g5ht-pipeline tiff_to_zarr.py)')
    arr = zarr.open_array(path, mode='r')
    attrs = dict(arr.attrs)
    attrs['source_zarr'] = path
    return arr, attrs


def load_raw(arr, n_threads: int = 8, t_range=None) -> np.ndarray:
    """Read the (T, C, Z, H, W) uint16 movie into RAM with parallel per-frame chunk reads."""
    T = arr.shape[0]
    t0, t1 = (0, T) if t_range is None else (max(0, t_range[0]), min(T, t_range[1]))
    out = np.empty((t1 - t0,) + tuple(arr.shape[1:]), dtype=arr.dtype)
    step = 8

    def read(i):
        j = min(i + step, t1)
        out[i - t0:j - t0] = arr[i:j]

    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as ex:
        list(ex.map(read, range(t0, t1, step)))
    return out


def source_fingerprint(attrs: dict) -> dict:
    return {k: attrs.get(k) for k in ('source_zarr', 'created_at', 'n_frames', 'n_z', 'height', 'width')}


# ------------------------------------------------------------------------- zarr writing
def new_group(path: str):
    """Create a fresh group at ``path + '.tmp'`` (caller finalizes with :func:`commit`)."""
    tmp = path + '.tmp'
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    return zarr.open_group(tmp, mode='w')


def commit(path: str) -> str:
    """Atomically replace ``path`` with ``path + '.tmp'``."""
    tmp = path + '.tmp'
    old = path + '.old'
    if os.path.exists(old):
        shutil.rmtree(old)
    if os.path.exists(path):
        os.rename(path, old)
    os.rename(tmp, path)
    if os.path.exists(old):
        shutil.rmtree(old)
    return path


def create(group, name: str, shape, dtype, chunks=None, fill=None):
    kw = {}
    if fill is not None:
        kw['fill_value'] = fill
    return group.create_array(name, shape=tuple(int(s) for s in shape), dtype=dtype,
                              chunks=tuple(int(c) for c in (chunks or shape)), **kw)


def put(group, name: str, data, chunks=None):
    data = np.asarray(data)
    a = create(group, name, data.shape, data.dtype, chunks=chunks)
    a[...] = data
    return a


def set_attrs(group, attrs: dict):
    group.attrs.update(json_safe(attrs))


# ------------------------------------------------------------------------- reading outputs
class Lazy:
    """Attribute access to a zarr group's arrays, loaded (and cached) as numpy on first use."""

    def __init__(self, group):
        object.__setattr__(self, '_g', group)
        object.__setattr__(self, '_cache', {})

    def __getattr__(self, name):
        cache = object.__getattribute__(self, '_cache')
        if name in cache:
            return cache[name]
        g = object.__getattribute__(self, '_g')
        if name in g:
            val = np.asarray(g[name][...])
            cache[name] = val
            return val
        raise AttributeError(name)

    def __setattr__(self, name, value):
        object.__getattribute__(self, '_cache')[name] = value

    def has(self, name) -> bool:
        return name in object.__getattribute__(self, '_g') or name in object.__getattribute__(self, '_cache')

    def array(self, name):
        """The underlying zarr array (for chunked/partial reads)."""
        return object.__getattribute__(self, '_g')[name]

    def keys(self):
        return list(object.__getattribute__(self, '_g').array_keys())


class Preprocessed(Lazy):
    """Lazily-loaded preprocessed recording.

    Array attributes (loaded on first access): ``dRR0_filtered`` (analysis-ready), ``dRR0``,
    ``ratio``, ``valid_mask``, ``exclude_reason``, ``R0_pre``, ``R0_pct``, ``rfp_ref``,
    ``gfp_ref``, ``weight``, ``snr_map``, ``bad_tz``, ``zncc_tz``, ``frame_ok``, ``bad_sample``,
    ``filled``, ``t_s``, ``zmip``, ... Metadata: ``meta`` (attrs dict), ``fps``, ``cfg.fps``,
    ``encounter_frame``, ``baseline_source``, ``out_dir``.

    ``baseline='pct'`` returns the global-percentile variant of dRR0 / dRR0_filtered / zmip
    instead of the primary (pre-encounter) baseline; it is derived exactly from the stored maps.
    """

    def __init__(self, group, out_dir: str, baseline: str = 'primary'):
        super().__init__(group)
        meta = dict(group.attrs)
        object.__setattr__(self, 'meta', meta)
        object.__setattr__(self, 'out_dir', out_dir)
        object.__setattr__(self, 'baseline', baseline)
        object.__setattr__(self, 'fps', float(meta.get('fps', 1 / 0.533)))
        object.__setattr__(self, 'cfg', SimpleNamespace(**{**meta.get('params', {}),
                                                           'fps': float(meta.get('fps', 1 / 0.533))}))
        enc = meta.get('encounter') or {}
        object.__setattr__(self, 'encounter_frame', enc.get('frame'))
        object.__setattr__(self, 'baseline_source', (meta.get('baseline') or {}).get('source'))

    def __getattr__(self, name):
        if name in ('dRR0', 'dRR0_filtered', 'zmip') and object.__getattribute__(self, 'baseline') == 'pct' \
                and (object.__getattribute__(self, 'meta').get('baseline') or {}).get('source') != 'percentile':
            cache = object.__getattribute__(self, '_cache')
            key = name + '__pct'
            if key not in cache:
                if name == 'zmip':
                    x = self.dRR0_filtered
                    with np.errstate(all='ignore'):
                        cache[key] = np.nanmax(np.where(self.valid_mask[None], x, np.nan), axis=1)
                else:
                    g = object.__getattribute__(self, '_g')
                    x = np.asarray(g[name][...])
                    with np.errstate(all='ignore'):
                        scale = (self.R0_primary / self.R0_pct)[None]
                        cache[key] = ((x + 1.0) * scale - 1.0).astype(np.float32)
            return cache[key]
        return super().__getattr__(name)

    @property
    def R0_primary(self):
        src = self.baseline_source
        return self.R0_pre if src == 'pre_encounter' else self.R0_pct

    @property
    def shape(self):
        return tuple(self.array('dRR0_filtered').shape)

    @property
    def encounter_time_s(self):
        f = self.encounter_frame
        return None if f is None else float(self.t_s[int(f)])

    def summary(self) -> dict:
        return read_json(os.path.join(qc_dir(self.out_dir), 'summary.json'), {})


def load_preprocessed(path_or_nd2: str, baseline: str = 'primary'):
    """Load a preprocessed recording (schema v2) lazily; v1 (legacy) outputs are also accepted.

    Args:
        path_or_nd2: nd2 path, dataset OUT_DIR, or a preprocessed.zarr path.
        baseline: 'primary' (pre-encounter when available) or 'pct' (global percentile).
    """
    if baseline not in ('primary', 'pct'):
        raise ValueError("baseline must be 'primary' or 'pct'")
    out_dir = out_dir_from(path_or_nd2)
    path = path_or_nd2 if str(path_or_nd2).rstrip('/').endswith('.zarr') else output_path(out_dir)
    if not os.path.exists(path):
        legacy = os.path.join(out_dir, 'preprocess_legacy', 'preprocessed.zarr')
        if os.path.exists(legacy):
            path = legacy
        else:
            raise FileNotFoundError(f'no preprocessed output at {path}; run run_preprocess.py first')
    g = zarr.open_group(path, mode='r')
    if int(g.attrs.get('schema_version', 1)) < 2:
        import sys
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if here not in sys.path:
            sys.path.insert(0, here)
        from preprocess_tools.io import load_reliable_processed
        print(f'[io] {path} is a legacy (v1) output; loading with preprocess_tools.io')
        return load_reliable_processed(path)
    return Preprocessed(g, out_dir, baseline=baseline)


def load_extract(out_dir: str) -> Optional[Lazy]:
    p = extract_path(out_dir)
    if not os.path.exists(p):
        return None
    g = zarr.open_group(p, mode='r')
    lz = Lazy(g)
    object.__setattr__(lz, 'meta', dict(g.attrs))
    return lz


def schema_attrs() -> dict:
    return {'schema_version': SCHEMA_VERSION}
