"""Single-channel signals for notebook 26: the GFP and the RFP fluorescence on the same three views as the ratio.

The preprocessed product only holds the ratio signal. The two channels (binned, background-subtracted) live in the
stage-A cache ``<dataset>/preprocess/extract.zarr`` as (T, 39, 66, 166) arrays: about 2 GB each, so they are cut
once per worm into

    cache/xworm/<worm>_chan.npz
        gfp_kymo, rfp_kymo (T, 166)      mean over depth and D-V of the product's valid voxels
        gfp_img,  rfp_img  (T, 66, 166)  mean over depth
        gfp_sec,  rfp_sec  (T, 39, 66)   mean over the nerve-ring band of notebook 23 (absent without a band)
        band_px, t_s, created

    extract(worm, cfg)      make the file (compute node; ``g5ht-analysis slurm xworm --stage extract --all-worms``)
    state(worm, cfg)        'ok' | 'missing' | 'stale' (band moved, or the extract cache is newer)
    load(worm, cfg)         the arrays of ``cfg.load.signal`` as relative fluorescence F / median(F) - 1, bleach
                            curve of the product divided out, low-passed like the product's ratio signal

Only voxels of the product's ``valid_mask`` enter, so the three views show the same tissue as the ratio views.
A plain mean over the valid voxels is used (the product's pooled ratio additionally re-weights for voxels that are
missing in a frame; with a single channel there is no ratio to protect, and whole bad frames are NaN anyway).
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from ..common import registry
from ..common.paths import cache_dir
from ..nralign import data as ND
from .config import Config

STUDY = 'xworm'
CHANNELS = ('gfp', 'rfp')


def path(worm: str, cfg: Config) -> str:
    d = cfg.load.chan_cache_dir or cache_dir(STUDY)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{worm}_chan.npz')


def _extract_path(worm: str) -> str:
    from g5ht_processing.preproc.io import extract_path
    return extract_path(registry.worm(worm).dir)


def _band(worm: str, cfg: Config):
    try:
        return ND.load_record(worm, cfg.nr_cfg())['band']
    except ValueError:
        return None


def state(worm: str, cfg: Config) -> str:
    p = path(worm, cfg)
    if not os.path.exists(p):
        return 'missing'
    try:
        with np.load(p) as z:
            cached = tuple(z['band_px']) if 'band_px' in z.files and z['band_px'].size == 2 else None
    except Exception:  # noqa: BLE001  (unreadable = rebuild)
        return 'stale'
    band = _band(worm, cfg)
    if (band is None) != (cached is None) or (band is not None and not ND.same_band(cached, band)):
        return 'stale'
    try:
        src = _extract_path(worm)
        if os.path.exists(src) and os.path.getmtime(os.path.join(src, 'gfp')) > os.path.getmtime(p):
            return 'stale'
    except OSError:
        pass
    return 'ok'


def extract(worm: str, cfg: Config | None = None, force: bool = False, verbose: bool = True):
    """Cut both channels of one worm (reads ~4 GB plane by plane, holds ~0.5 GB). Returns the path, or None when
    the file is up to date or the worm has no extract cache."""
    from g5ht_processing.preproc.io import load_extract, load_preprocessed
    cfg = cfg or Config()
    p = path(worm, cfg)
    if not force and state(worm, cfg) == 'ok':
        if verbose:
            print(f'[xworm] {worm}: channel cache up to date ({p})')
        return None
    w = registry.worm(worm)
    ex = load_extract(w.dir)
    if ex is None:
        if verbose:
            print(f'[xworm] {worm}: no extract.zarr (run `g5ht preprocess --stages extract`)')
        return None
    pp = load_preprocessed(w.nd2)
    vm = np.asarray(pp.valid_mask, bool)                         # (Z, H, W)
    t = np.asarray(pp.t_s, float)
    T, (nz, ny, nx) = len(t), vm.shape
    band = _band(worm, cfg)
    cols = ND.band_cols(band, nx) if band is not None else None
    out = {'t_s': t, 'band_px': np.asarray(band if band is not None else [], float)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for ch in CHANNELS:
            arr = ex.array(ch)
            if arr.shape != (T, nz, ny, nx):
                raise ValueError(f'{worm}: extract {ch} is {arr.shape}, product is {(T, nz, ny, nx)}: re-run '
                                 f'preprocessing (both stages)')
            s = np.zeros((T, ny, nx), np.float32)
            n = np.zeros((T, ny, nx), np.float32)
            sec = np.full((T, nz, ny), np.nan, np.float32) if cols is not None else None
            for z in range(nz):
                if not vm[z].any():
                    continue
                blk = np.asarray(arr[:, z], np.float32)
                blk[:, ~vm[z]] = np.nan
                ok = np.isfinite(blk)
                s += np.where(ok, blk, 0)
                n += ok
                if sec is not None and vm[z][:, cols].any():
                    sec[:, z] = np.nanmean(blk[:, :, cols], axis=-1)
            out[f'{ch}_img'] = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)
            out[f'{ch}_kymo'] = np.where(n.sum(1) > 0, s.sum(1) / np.maximum(n.sum(1), 1), np.nan).astype(np.float32)
            if sec is not None:
                out[f'{ch}_sec'] = sec
    tmp = p[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **out)
    os.replace(tmp, p)
    if verbose:
        print(f'[xworm] {worm}: gfp + rfp -> {p}')
    return p


def load(worm: str, cfg: Config, pp=None) -> dict:
    """The arrays of ``cfg.load.signal`` ('gfp' | 'rfp') for one worm, as relative fluorescence:

        K (T, 166), img (T, 66, 166), sec (T, 39, 66) | None       F / median_t(F) - 1 per pixel

    after dividing out the product's fitted bleach curve of that channel and low-passing like the product
    (``filter.channel_hz``, gaps up to 3 s filled). Bad frames are NaN. The per-pixel median only sets the unit;
    the quiet baseline of the notebook replaces it. Raises ``FileNotFoundError`` when the cache is missing / stale."""
    from g5ht_processing.preproc.temporal import interpolate_gaps, lowpass
    ch = cfg.load.signal
    if ch not in CHANNELS:
        raise ValueError(f"load.signal must be 'ratio', 'gfp' or 'rfp', not {ch!r}")
    st = state(worm, cfg)
    if st != 'ok':
        raise FileNotFoundError(f'{worm}: channel cache is {st}; run `g5ht-analysis slurm xworm --stage extract '
                                f'--worms {worm}` (or notebook 24)')
    pp = pp or ND._pp(worm)
    ok = np.asarray(pp.frame_ok, bool)
    t = np.asarray(pp.t_s, float)
    fps = 1.0 / float(np.nanmedian(np.diff(t)))
    curve = np.asarray(getattr(pp, f'bleach_{ch}'), float) if pp.has(f'bleach_{ch}') else np.ones(len(t))
    curve = np.where(np.isfinite(curve) & (curve > 0), curve, 1.0)
    out = {}
    with np.load(path(worm, cfg)) as z:
        for key, name in (('K', 'kymo'), ('img', 'img'), ('sec', 'sec')):
            if f'{ch}_{name}' not in z.files:
                out[key] = None
                continue
            F = z[f'{ch}_{name}'].astype(np.float32)
            if len(F) != len(t):
                raise FileNotFoundError(f'{worm}: channel cache has {len(F)} volumes, the product {len(t)}; re-run '
                                        f'the extract stage of xworm')
            F = F / curve.reshape((-1,) + (1,) * (F.ndim - 1)).astype(np.float32)
            F[~ok] = np.nan
            shape = F.shape
            F2 = F.reshape(len(F), -1)
            if cfg.filter.channel_hz:
                F2, _ = interpolate_gaps(F2, int(round(3.0 * fps)))
                F2 = lowpass(F2, fps, cfg.filter.channel_hz, 4)
                F2[~ok] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                med = np.nanmedian(F2, axis=0)
            med = np.where(med > 0, med, np.nan)
            out[key] = (F2 / med - 1.0).reshape(shape)
    return out
