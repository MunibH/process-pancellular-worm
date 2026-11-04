"""Cross-dataset comparison of decompositions.

Components live in each worm's own (straightened, registered) space, so they are compared through
anatomy-anchored descriptors rather than voxel maps:
  * ROI loading profile: mean signed map value in each roi.tif region (terminal bulb, isthmus,
    nerve ring, ...), normalized per component;
  * A-P profile: mean |map| in bins of A-P distance from the nerve ring centroid;
  * scalar summaries: reliable dimensionality, variance explained per epoch, DMD timescales,
    propagation speeds.

    python -m g5ht_analysis.dimred.compare --run default --out dimred_compare.html worm1.nd2 worm2.nd2 ...
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .constants import ROI_ORDER


def roi_profile(d, dec, normalize: bool = True) -> pd.DataFrame:
    """(k, n_roi) mean signed map value per anatomical ROI (dR/R0 units; real part for complex)."""
    from .data import roi_index
    rois = roi_index(d)
    S = dec.spatial(d)
    S = np.real(S) if np.iscomplexobj(S) else S
    P = np.full((dec.k, len(rois)), np.nan)
    for j, (nm, m) in enumerate(rois.items()):
        P[:, j] = S[:, m].mean(1)
    if normalize and P.size:
        P = P / np.maximum(np.nanmax(np.abs(P), 1, keepdims=True), 1e-12)
    return pd.DataFrame(P, index=dec.labels or [f'c{i + 1}' for i in range(dec.k)], columns=list(rois))


def ap_profile(d, dec, bins_um=np.arange(-60, 121, 10)) -> pd.DataFrame:
    """(k, n_bins) mean |map| per A-P bin (um from the nerve ring centroid), each row max-normalized."""
    ap = d.ap_um
    S = np.abs(dec.spatial(d))
    idx = np.digitize(ap, bins_um) - 1
    P = np.full((dec.k, len(bins_um) - 1), np.nan)
    for b in range(len(bins_um) - 1):
        m = idx == b
        if m.sum() >= 5:
            P[:, b] = S[:, m].mean(1)
    P = P / np.maximum(np.nanmax(P, 1, keepdims=True), 1e-12)
    cols = [f'{bins_um[i]:.0f}..{bins_um[i + 1]:.0f}' for i in range(len(bins_um) - 1)]
    return pd.DataFrame(P, index=dec.labels or [f'c{i + 1}' for i in range(dec.k)], columns=cols)


def match_across(profiles: Dict[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """Hungarian-match components of every dataset to ``reference`` by ROI-profile correlation."""
    ref = profiles[reference]
    rows = []
    for name, P in profiles.items():
        cols = [c for c in ref.columns if c in P.columns]
        A = np.nan_to_num(ref[cols].to_numpy())
        B = np.nan_to_num(P[cols].to_numpy())
        Az = (A - A.mean(1, keepdims=True)) / np.maximum(A.std(1, keepdims=True), 1e-12)
        Bz = (B - B.mean(1, keepdims=True)) / np.maximum(B.std(1, keepdims=True), 1e-12)
        C = Az @ Bz.T / max(len(cols), 1)
        i, j = linear_sum_assignment(-C)
        for a, b in zip(i, j):
            rows.append({'dataset': name, 'ref_component': ref.index[a], 'component': P.index[b], 'r': C[a, b]})
    return pd.DataFrame(rows)


def run_dir(od, run):
    from .pipeline import run_dir as _rd
    return _rd(od, run)


def load_summaries(targets: List[str], run: str = 'default') -> pd.DataFrame:
    """One row per dataset from <OUT_DIR>/dimred/<run>/summary.json."""
    import json
    from g5ht_processing.preproc.io import out_dir_from
    rows = []
    for t in targets:
        od = out_dir_from(t)
        p = os.path.join(run_dir(od, run), 'summary.json')
        if not os.path.exists(p):
            print(f'[compare] missing {p}')
            continue
        s = json.load(open(p))
        flat = {'dataset': os.path.basename(od)}
        for k, v in s.items():
            if isinstance(v, (int, float, str)) or v is None:
                flat[k] = v
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, (int, float, str)) or v2 is None:
                        flat[f'{k}.{k2}'] = v2
        rows.append(flat)
    return pd.DataFrame(rows)


def compare_runs(targets: List[str], run: str = 'default', method: str = 'ica') -> dict:
    """Load saved runs, build ROI profiles for ``method`` and match them to the first dataset."""
    from g5ht_processing.preproc.io import out_dir_from
    profiles = {}
    for t in targets:
        od = out_dir_from(t)
        p = os.path.join(run_dir(od, run), f'roi_profile_{method}.csv')
        if os.path.exists(p):
            profiles[os.path.basename(od)] = pd.read_csv(p, index_col=0)
    out = {'summaries': load_summaries(targets, run), 'profiles': profiles}
    if len(profiles) >= 2:
        out['matches'] = match_across(profiles, next(iter(profiles)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('targets', nargs='+')
    ap.add_argument('--run', default='default')
    ap.add_argument('--method', default='ica')
    ap.add_argument('--out', default='dimred_compare.html')
    a = ap.parse_args(argv)
    res = compare_runs(a.targets, a.run, a.method)
    from .report import compare_html
    with open(a.out, 'w') as f:
        f.write(compare_html(res, a.run, a.method))
    print(f'-> {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
