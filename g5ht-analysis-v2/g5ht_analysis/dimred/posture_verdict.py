"""Step 4 of the amplitude-aware posture tests: a verdict per posture-coupled dimred component.

A component flagged as posture-coupled (``validation.flag_posture``) is labelled

* **candidate biology** when its spatial footprint sits on voxels whose posture-locked amplitude exceeds what the
  GFP controls predict (footprint-weighted mean excess z >= ``Z_BIOLOGY``), the excess is coherent over the footprint
  (fraction of positive excess >= ``COHERENT_FRAC``) and the sensor's event-triggered amplitude at the footprint's
  A-P position lies above the control envelope (when that envelope is available);
* **consistent with artifact** when the footprint-weighted excess z is below ``Z_ARTIFACT``;
* **undetermined** otherwise.

The excess map comes from ``g5ht_analysis.artifacts.posture_amplitude`` (``<preprocess>/qc/posture_excess.npz``); without it
every posture-coupled component is ``no control model``. Used inside ``pipeline.run`` and post hoc on saved runs:

    uv run --no-sync python -m g5ht_analysis.dimred.posture_verdict --nd2 <worm.nd2> [--run default]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Optional

import numpy as np

Z_BIOLOGY = 1.0
Z_ARTIFACT = 0.5
COHERENT_FRAC = 0.65


def _pool_to_grid(vol: np.ndarray, grid_shape: tuple) -> np.ndarray:
    """Block-mean a preprocess-grid map onto the (possibly pooled) dimred grid; NaN-aware."""
    vol = np.asarray(vol, np.float32)
    if tuple(vol.shape) == tuple(grid_shape):
        return vol
    f = [max(1, int(round(a / b))) for a, b in zip(vol.shape, grid_shape)]
    Z, H, W = [g * k for g, k in zip(grid_shape, f)]
    pad = np.full((Z, H, W), np.nan, np.float32)
    pad[:min(Z, vol.shape[0]), :min(H, vol.shape[1]), :min(W, vol.shape[2])] = vol[:Z, :H, :W]
    r = pad.reshape(grid_shape[0], f[0], grid_shape[1], f[1], grid_shape[2], f[2])
    with np.errstate(all='ignore'):
        return np.nanmean(r, axis=(1, 3, 5))


def component_verdicts(spatial: np.ndarray, zyx: np.ndarray, grid_shape: tuple, excess: dict,
                       flags_posture: Optional[list] = None) -> list:
    """Per component (rows of ``spatial`` (k, V), any units): dict with the footprint-weighted excess z, the
    coherent fraction, the A-P envelope margin and the verdict. Components without a posture flag get
    verdict 'not posture-coupled' (the numbers are still reported)."""
    zmap = _pool_to_grid(excess['z'], grid_shape)
    zv = zmap[tuple(np.asarray(zyx).T)]                                        # (V,)
    pta = np.asarray(excess.get('pta_excess_ap', []), float)
    apn = np.asarray(excess.get('ap_norm', []), float)
    ap_col = None
    if pta.size and apn.size:
        # normalised A-P coordinate of every dimred voxel: x index on the dimred grid -> preprocess x -> ap_norm
        fx = max(1, int(round(len(apn) / grid_shape[2])))
        ap_col = apn[np.clip(np.asarray(zyx)[:, 2] * fx, 0, len(apn) - 1)]
        nb = len(pta)
    out = []
    for i in range(spatial.shape[0]):
        w = np.abs(np.real(spatial[i])).astype(float)
        ok = np.isfinite(zv) & (w > 0)
        if ok.sum() < 20 or w[ok].sum() <= 0:
            out.append({'z_excess': np.nan, 'coherent_frac': np.nan, 'ap_margin': np.nan, 'verdict': 'undetermined'})
            continue
        ww = w[ok] / w[ok].sum()
        zmean = float((ww * zv[ok]).sum())
        coh = float((ww * (zv[ok] > 0)).sum())
        margin = np.nan
        if ap_col is not None:
            b = np.clip((ap_col[ok] * nb).astype(int), 0, nb - 1)
            m = pta[b]
            good = np.isfinite(m)
            if good.any():
                margin = float((ww[good] * m[good]).sum() / ww[good].sum())
        flagged = bool(flags_posture[i]) if flags_posture is not None else True
        if not flagged:
            verdict = 'not posture-coupled'
        elif zmean >= Z_BIOLOGY and coh >= COHERENT_FRAC and (np.isnan(margin) or margin > 0):
            verdict = 'candidate biology'
        elif zmean < Z_ARTIFACT or (np.isfinite(margin) and margin < 0 and zmean < Z_BIOLOGY):
            verdict = 'consistent with artifact'
        else:
            verdict = 'undetermined'
        out.append({'z_excess': zmean, 'coherent_frac': coh, 'ap_margin': margin, 'verdict': verdict})
    return out


def verdict_text(v: dict) -> str:
    s = f"{v['verdict']} (excess z {v['z_excess']:+.2f}, coherent {100 * v['coherent_frac']:.0f} %"
    if np.isfinite(v.get('ap_margin', np.nan)):
        s += f", A-P margin {v['ap_margin']:+.3f}"
    return s + ')'


def run_saved(target: str, run: str = 'default', verbose: bool = True) -> dict:
    """Post hoc on a saved run: every window's decompositions -> ``posture_verdict.json`` in the run dir."""
    from g5ht_processing.preproc.io import out_dir_from, write_json
    from ..artifacts.posture_amplitude import load_excess
    from . import methods as M
    from .pipeline import run_dir
    od = out_dir_from(target)
    out = run_dir(od, run)
    excess = load_excess(od)
    if excess is None:
        raise FileNotFoundError(f'no posture_excess.npz for {od}; run g5ht_analysis.artifacts.posture_amplitude + the control model (artifacts.story.fit_and_write_excess) first')
    vox = np.load(os.path.join(out, 'voxels.npz'), allow_pickle=True)
    zyx, grid = vox['zyx'], tuple(int(x) for x in vox['grid_shape'])
    result = {}
    for w in sorted(os.listdir(out)):
        wdir = os.path.join(out, w)
        vj = os.path.join(wdir, 'validation.json')
        if not os.path.isdir(wdir) or not os.path.exists(vj):
            continue
        with open(vj) as fh:
            val = json.load(fh)
        fl_all = val.get('flags_posture', {})
        result[w] = {}
        for f in sorted(os.listdir(wdir)):
            if not f.endswith('.npz') or f == 'voxels.npz':
                continue
            name = f[:-4]
            dec = M.Decomposition.load(os.path.join(wdir, f))
            if dec.spatial_scaled.shape[1] != len(zyx):
                continue                                   # fitted on a voxel subset (no saved geometry)
            vs = component_verdicts(dec.spatial_scaled, zyx, grid, excess, fl_all.get(name))
            result[w][name] = [{**v, 'label': dec.labels[i] if dec.labels else f'{name} {i + 1}'} for i, v in enumerate(vs)]
            if verbose:
                flagged = [v for v in result[w][name] if v['verdict'] != 'not posture-coupled']
                if flagged:
                    print(f'[{w}/{name}] ' + '; '.join(f"{v['label']}: {verdict_text(v)}" for v in flagged))
    write_json(os.path.join(out, 'posture_verdict.json'), result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nd2', required=True)
    ap.add_argument('--run', default='default')
    a = ap.parse_args(argv)
    run_saved(a.nd2, a.run)


if __name__ == '__main__':
    main()
