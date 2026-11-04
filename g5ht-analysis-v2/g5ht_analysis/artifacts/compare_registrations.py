"""Compare preprocessing + dimred outputs of one recording under several registrations (output tags).

    python -m g5ht_analysis.artifacts.compare_registrations --nd2 /path/worm.nd2 --tags '' elastix \
        --out compare_registrations.html

For each tag (''=registered_finetuned in ``preprocess/``, ``elastix`` = ``preprocess_elastix/`` etc.) the
table reports masked, ratio-based quantities only (the raw TIFF intensities differ between registrations):
valid voxels and their overlap, patch ZNCC (median, 10th percentile, pre / post encounter), bad frames and
flagged samples, RFP excess noise, the negative-control region, posture coupling, nerve-ring response,
and the dimred summary (rank, flagged, NMF K / reproducibility, top-PC split-half r). Kymographs are shown
side by side.
"""
from __future__ import annotations

import argparse
import base64
import html
import io as _io
import json
import os

import numpy as np
import pandas as pd

from g5ht_processing.preproc import io


def _with_tag(tag: str):
    old = os.environ.get('G5HT_TAG')
    if tag:
        os.environ['G5HT_TAG'] = tag
    else:
        os.environ.pop('G5HT_TAG', None)
    return old


def _restore(old):
    if old is None:
        os.environ.pop('G5HT_TAG', None)
    else:
        os.environ['G5HT_TAG'] = old


def summarise(out_dir: str, tag: str) -> dict:
    """Numbers for one registration (reads the stored QC summary, the zarr maps and the dimred summary)."""
    from g5ht_processing.preproc.params import output_tag  # noqa: F401
    old = _with_tag(tag)
    try:
        pdir = io.preprocess_dir(out_dir)
        if not os.path.exists(io.output_path(out_dir)):
            return {'tag': tag or 'finetuned', 'error': f'no output in {pdir}'}
        pp = io.load_preprocessed(out_dir)
        m = pp.meta
        v = np.asarray(pp.valid_mask, bool)
        ok = np.asarray(pp.frame_ok, bool)
        enc = pp.encounter_frame
        T = len(ok)
        pre = ok & (np.arange(T) < (enc if enc is not None else 0))
        post = ok & ~pre
        row = {'tag': tag or 'finetuned', 'reg_type': m['params'].get('reg_type'), 'correction': m['params'].get('correction'),
               'n_valid': int(v.sum()), 'pct_valid_of_tissue': m['mask']['pct_valid_of_tissue'],
               'bad_frames': int((~ok).sum()), 'startup_frames': int(((np.asarray(pp.bad_reason_t) & 16) > 0).sum())}
        E = io.load_extract(out_dir)
        if E is not None and E.has('zncc_patch_tz'):
            zp = np.asarray(E.zncc_patch_tz, float)
            with np.errstate(all='ignore'):
                row['patch_zncc_median'] = float(np.nanmedian(zp[ok]))
                row['patch_zncc_p10'] = float(np.nanpercentile(zp[ok], 10))
                if pre.any():
                    row['patch_zncc_pre'] = float(np.nanmedian(zp[pre]))
                row['patch_zncc_post'] = float(np.nanmedian(zp[post]))
        with np.errstate(all='ignore'):
            row['patch_flagged_frac'] = float(np.nanmedian(np.asarray(pp.patch_bad_frac)[v])) if pp.has('patch_bad_frac') else None
            row['rfp_excess_median'] = float(np.nanmedian(np.asarray(pp.rfp_excess)[v]))
            row['snr_median'] = float(np.nanmedian(np.asarray(pp.snr_map)[v]))
            row['coherence_median'] = float(np.nanmedian(np.asarray(pp.coherence_map)[v])) if pp.has('coherence_map') else None
        nr = (m.get('null_region') or {}).get('noise_floor') or {}
        row.update({'null_std_pre': nr.get('std_pre'), 'null_floor_pre': nr.get('floor_pre'), 'null_r_zncc_pre': nr.get('r_zncc_pre')})
        pc = m.get('posture_coupling') or {}
        for w in ('all', 'pre', 'post'):
            if pc.get(w):
                row[f'posture_r_{w}'] = pc[w]['median']
        sc = m.get('scatter_test') or {}
        row['scatter_ratio'] = sc.get('ratio_annulus_over_tissue')
        # nerve-ring response (ROI) and population traces
        from g5ht_processing.preproc.access import roi_masks, roi_traces
        Z, Hb, Wb = v.shape
        rois, _, _ = roi_masks(out_dir, (Z, Hb, Wb), int(m['params']['bin_hw']))
        if 'nerve_ring' in rois and enc is not None:
            tr = roi_traces(pp, {'nerve_ring': rois['nerve_ring']})['nerve_ring'].to_numpy()
            w = min(int(round(60 * pp.fps)), T - enc)
            with np.errstate(all='ignore'):
                row['nr_response'] = float(np.nanmean(tr[enc:enc + w]) - np.nanmean(tr[pre]))
        with np.errstate(all='ignore'):
            kymo = np.nanmean(np.asarray(pp.zmip), axis=1)
        row['_kymo'] = kymo
        row['_t'] = np.asarray(pp.t_s)
        row['_valid'] = v
        # dimred
        from ..dimred.pipeline import run_dir
        sp = os.path.join(run_dir(out_dir, 'default'), 'summary.json')
        if os.path.exists(sp):
            s = json.load(open(sp))
            row.update({'dimred_rank': s.get('rank'), 'dimred_flagged': s.get('n_flagged'),
                        'dimred_nmf': s.get('n_nmf', s.get('nmf')), 'dimred_nmf_r': s.get('nmf_split_half_r'),
                        'dimred_parcels_ari': s.get('parcel_split_half_ari'), 'dimred_smooth_um': s['data'].get('smooth_um'),
                        'dimred_posture_coupled': s.get('n_posture_coupled')})
            vp = os.path.join(run_dir(out_dir, 'default'), 'all', 'validation.json')
            if os.path.exists(vp):
                vv = json.load(open(vp))
                sh = ((vv.get('reliability') or {}).get('pca') or {}).get('split_half', {}).get('spatial_r')
                if not sh:                      # runs written before validation.json carried 'reliability'
                    sh = ((s.get('windows') or {}).get('all') or {}).get('pca_split_half_r')
                if sh:
                    row['dimred_pca_split_half_top3'] = float(np.mean(np.asarray(sh, float)[:3]))
        return row
    finally:
        _restore(old)


def _png(fig) -> str:
    import matplotlib.pyplot as plt
    buf = _io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def report(rows: list, out: str) -> str:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tab = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]).set_index('tag').T
    imgs = ''
    valid = [r for r in rows if '_kymo' in r]
    if valid:
        fig, ax = plt.subplots(len(valid), 1, figsize=(13, 3.2 * len(valid)), sharex=True, squeeze=False)
        for a, r in zip(ax[:, 0], valid):
            k = r['_kymo']
            with np.errstate(all='ignore'):
                lo, hi = np.nanpercentile(k, [2, 98]) if np.isfinite(k).any() else (0, 1)
            a.imshow(k.T, aspect='auto', cmap='magma', vmin=lo, vmax=hi, extent=[r['_t'][0], r['_t'][-1], k.shape[1], 0],
                     interpolation='nearest')
            a.set_title(f"{r['tag']}: kymograph (z-MIP of dR/R0, D-V mean)", fontsize=9)
        ax[-1, 0].set_xlabel('time (s)')
        fig.tight_layout()
        imgs += f'<h2>Kymographs</h2><img src="data:image/png;base64,{_png(fig)}"/>'
        if len(valid) >= 2:
            a, b = valid[0]['_valid'], valid[1]['_valid']
            inter, union = int((a & b).sum()), int((a | b).sum())
            imgs += f'<p>valid-voxel overlap (Jaccard) between {valid[0]["tag"]} and {valid[1]["tag"]}: {inter / max(union, 1):.2f} ({inter} / {union})</p>'
    body = tab.to_html(float_format=lambda x: f'{x:.3g}')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Registration comparison</title>
<style>body{{font:14px system-ui;max-width:1200px;margin:0 auto;padding:16px}} table{{border-collapse:collapse;font-size:12px}}
td,th{{padding:3px 10px;border-bottom:1px solid #ddd;text-align:left}} img{{max-width:100%}}</style></head><body>
<h1>Registration comparison</h1><p>Masked, ratio-based quantities only; raw TIFF intensities differ between registrations.</p>
{body}{imgs}</body></html>"""
    with open(out, 'w') as f:
        f.write(page)
    tab.to_csv(out.replace('.html', '.csv'))
    print(f'[compare_registrations] -> {out}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--nd2', required=True)
    ap.add_argument('--tags', nargs='+', default=['', 'elastix'])
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    od = io.out_dir_from(a.nd2)
    rows = [summarise(od, t) for t in a.tags]
    out = a.out or os.path.join(od, 'compare_registrations.html')
    report(rows, out)


if __name__ == '__main__':
    main()
