"""Hand-drawn anatomical ROIs (labelme) on the fixed frame, and their traces.

Flow (``GUIDE.md`` "ROIs"):

    g5ht roi export  --nd2 X   # RFP z-slices of the fixed frame -> <ds>/fixed_png/fixed_zNN.png (+ README.txt)
    # draw polygons with labelme on your laptop (labels: see ROI_LABELS), save fixed_zNN.json next to each png
    g5ht roi build   --nd2 X   # fixed_png/fixed_zNN.json -> <ds>/roi.tif  (uint8 (Z,H,W), ImageJ 'Labels')
    g5ht roi check   --nd2 X   # <ds>/roi_overlay.png: contours on the RFP max projection
    g5ht roi quantify --nd2 X  # <ds>/quantified_roi.csv/.png from preprocess/preprocessed.zarr

``roi.tif`` label values follow the FIXED canonical order ``ROI_LABELS`` (value = index + 1, 0 = background),
so the value -> name mapping is identical for every dataset (the old notebook used ``list(set(...))`` and the
order changed between runs). Labels not in ``ROI_LABELS`` are appended after them, in sorted order.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from ..common.datasets import Dataset
from ..preproc.access import ROI_LABELS, ROI_ORDER, canonical_roi_name, load_roi, roi_color

README = """Label the RFP (structural) channel of the fixed frame with labelme (https://github.com/wkentaro/labelme):

    pip install labelme ; labelme <this folder>

One polygon per structure per z-slice; use exactly these label names (short forms PC, MC, IM, TB, NR, VNC, DNC are
also accepted):

    {labels}

labelme writes fixed_zNN.json next to each fixed_zNN.png. Copy the .json files back into this folder and run
    g5ht roi build --nd2 <dataset>
"""


def _fixed_rfp(ds: Dataset) -> np.ndarray:
    import tifffile
    if ds.fixed_tif is None:
        raise FileNotFoundError(f'no fixed_NNNN.tif in {ds.dir} (run stage 2 step 10 first)')
    vol = tifffile.imread(ds.fixed_tif)
    return vol[:, 1] if vol.ndim == 4 else vol            # (Z, H, W) RFP


def export_fixed_png(ds: Dataset, force: bool = False, pct=(0.5, 99.8)) -> str:
    """Write ``<ds>/fixed_png/fixed_zNN.png`` (8-bit RFP, scaled by the volume's percentiles) for labelme."""
    import imageio.v3 as iio
    out = ds.path('fixed_png')
    if os.path.isdir(out) and glob.glob(os.path.join(out, 'fixed_z*.png')) and not force:
        print(f'[roi] {out} exists (use --force to re-export)')
        return out
    rfp = _fixed_rfp(ds).astype(np.float32)
    lo, hi = np.percentile(rfp, pct)
    os.makedirs(out, exist_ok=True)
    for z in range(rfp.shape[0]):
        img = np.clip((rfp[z] - lo) / max(hi - lo, 1e-6), 0, 1)
        iio.imwrite(os.path.join(out, f'fixed_z{z:02d}.png'), (img * 255).astype(np.uint8))
    with open(os.path.join(out, 'README.txt'), 'w') as f:
        f.write(README.format(labels=', '.join(ROI_LABELS)))
    print(f'[roi] wrote {rfp.shape[0]} slices -> {out}')
    return out


def labelme_jsons(ds: Dataset) -> list[str]:
    return sorted(glob.glob(ds.path('fixed_png', 'fixed_z[0-9][0-9]*.json')))


def _slice_index(path: str) -> int:
    return int(os.path.basename(path)[7:9])


def rasterize(jsons: list[str], shape_zhw) -> tuple[np.ndarray, list[str]]:
    """labelme json files -> ``(roi (Z, H, W) uint8, names)`` with canonical label order."""
    from skimage.draw import polygon
    Z, H, W = shape_zhw
    shapes = []
    for path in jsons:
        with open(path) as f:
            d = json.load(f)
        z = _slice_index(path)
        for sh in d.get('shapes', []):
            if sh.get('shape_type', 'polygon') != 'polygon' or len(sh.get('points', [])) < 3:
                continue
            shapes.append((z, canonical_roi_name(sh['label']), np.asarray(sh['points'], float)))
    found = {name for _, name, _ in shapes}
    # keep ALL canonical labels in their fixed slots (value = position + 1) so values are dataset-independent
    names = list(ROI_LABELS) + sorted(found - set(ROI_LABELS))
    roi = np.zeros((Z, H, W), np.uint8)
    for z, name, pts in shapes:
        if not 0 <= z < Z:
            continue
        rr, cc = polygon(pts[:, 1], pts[:, 0], shape=(H, W))     # labelme points are (x, y)
        roi[z, rr, cc] = names.index(name) + 1
    return roi, names


def build_roi_tif(ds: Dataset, force: bool = False) -> str:
    """``fixed_png/fixed_zNN.json`` -> ``<ds>/roi.tif`` (uint8 (Z,H,W), ImageJ metadata ``Labels``)."""
    import tifffile
    out = ds.path('roi.tif')
    if os.path.exists(out) and not force:
        print(f'[roi] {out} exists (use --force to rebuild)')
        return out
    jsons = labelme_jsons(ds)
    if not jsons:
        raise FileNotFoundError(f'no labelme json files in {ds.path("fixed_png")}; label the slices first')
    rfp = _fixed_rfp(ds)
    roi, names = rasterize(jsons, rfp.shape)
    present = [n for i, n in enumerate(names) if (roi == i + 1).any()]
    tifffile.imwrite(out, roi, imagej=True, metadata={'Labels': names})
    print(f'[roi] {len(jsons)} labelled slices, ROIs present: {present} -> {out}')
    return out


def overlay(ds: Dataset, roi=None, names=None, drop=('dorsal_nerve_cord',)):
    """Matplotlib figure: ROI contours on the RFP max projection of the fixed frame."""
    import matplotlib.pyplot as plt
    if roi is None:
        roi, names = load_roi(ds.dir)
    rfp = _fixed_rfp(ds).astype(np.float32).max(0)
    hi = np.percentile(rfp, 99.8)
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.imshow(np.clip(rfp / max(hi, 1e-6), 0, 1), cmap='gray')
    handles = []
    for i, name in enumerate(names):
        m = (roi == i + 1).any(0)
        if not m.any() or name in drop:
            continue
        cs = ax.contour(m.astype(float), levels=[0.5], colors=[roi_color(name, i)], linewidths=1.2)
        handles.append(plt.Line2D([], [], color=roi_color(name, i), label=name))
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
    ax.set_axis_off()
    ax.set_title(f'{ds.name}: ROIs on fixed frame {ds.fixed_index} (RFP max projection)', fontsize=9)
    return fig


def check(ds: Dataset) -> str:
    out = ds.path('roi_overlay.png')
    fig = overlay(ds)
    fig.savefig(out, dpi=150)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f'[roi] overlay -> {out}')
    return out


def quantify(ds: Dataset, reg_type: str = 'registered_finetuned', tag: str = '', signals=('ratio', 'dRR0_filtered'),
             weighted: bool = True) -> str:
    """Per-ROI mean traces (inverse-noise weighted, valid voxels only) from ``preprocessed.zarr``.

    Writes ``<ds>/quantified_roi.csv`` (columns ``t_s``, ``t_enc_s``, ``frame_ok``, ``<roi>_<signal>``) and
    ``quantified_roi.png`` (dR/R0 per ROI, anterior -> posterior, aligned to the encounter).
    """
    import pandas as pd
    from ..preproc import io as pio
    from ..preproc.access import aligned_time, roi_masks, roi_traces
    if tag:
        os.environ['G5HT_TAG'] = tag
    pp = pio.load_preprocessed(ds)
    if reg_type and (pp.meta.get('params') or {}).get('reg_type', reg_type) != reg_type:
        print(f"[roi] WARNING: preprocessed output was built from {pp.meta['params'].get('reg_type')!r}, not {reg_type!r}")
    bin_hw = int(pp.meta['params'].get('bin_hw', 3))
    masks, _, names = roi_masks(ds.dir, pp.valid_mask.shape, bin_hw)
    if not masks:
        raise FileNotFoundError(f'no roi.tif in {ds.dir}; run `g5ht roi build` first')
    df = pd.DataFrame({'t_s': np.asarray(pp.t_s), 't_enc_s': aligned_time(pp), 'frame_ok': np.asarray(pp.frame_ok, bool)})
    for sig in signals:
        tr = roi_traces(pp, masks, signal=sig, weighted=weighted)
        for n in names:
            df[f'{n}_{sig}'] = tr[n].values
    out = ds.path('quantified_roi.csv')
    df.to_csv(out, index=False)
    _plot_traces(ds, df, names, signals[-1], pp.encounter_frame is not None)
    print(f'[roi] {len(names)} ROIs x {len(signals)} signals -> {out}')
    return out


def _plot_traces(ds: Dataset, df, names, sig, has_enc, drop=('dorsal_nerve_cord',)):
    import matplotlib.pyplot as plt
    order = [n for n in ROI_ORDER if n in names] + [n for n in names if n not in ROI_ORDER]
    order = [n for n in order if n not in drop and np.isfinite(df[f'{n}_{sig}']).any()]
    t = df['t_enc_s'].values if has_enc else df['t_s'].values
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for i, n in enumerate(order):
        y = df[f'{n}_{sig}'].values.copy()
        y[~df['frame_ok'].values] = np.nan
        ax.plot(t, y, color=roi_color(n, i), lw=1.5, label=n)
    if has_enc:
        ax.axvline(0, color='0.4', ls='--', lw=1, label='encounter')
        ax.set_xlabel('time from encounter (s)')
    else:
        ax.set_xlabel('time (s)')
    ax.set_ylabel(r'$\Delta R / R_0$' if 'dRR0' in sig else sig)
    ax.axhline(0, color='0.8', lw=0.5)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_title(f'{ds.name}: ROI {sig} (weighted mean of valid voxels)', fontsize=9)
    fig.savefig(ds.path('quantified_roi.png'), dpi=150)
    plt.close(fig)
