#!/usr/bin/env python
"""Benchmark three shear-correction strategies across randomly sampled datasets/frames.

Three methods compared
----------------------
  old        Sequential registration: each z-slice registered to the *first* z-slice
             (z=0) of the same volume using the RFP channel (brightest-slice pivoting).
             Mirrors the production shear_correct.shear_correct() function.

  new_rigid  Sequential adjacent-slice registration (z → z+1) with a rigid transform.
             Cumulative transforms are composed, decomposed into (angle, tx, ty),
             smoothed with a low-degree polynomial, then applied in one shot.
             Correction is gated: skipped when max corner displacement < DISP_THRESHOLD px.

  new_trans  Same as new_rigid but restricted to pure translation (no rotation).
             Faster and more stable when rotational shear is negligible.

Quality metrics
---------------
  adj_corr_delta   Mean adjacent-slice correlation (after - before).  Higher is better.
  adj_corr_after   Absolute mean adjacent-slice correlation after correction.
  runtime_s        Wall-clock seconds for the correction step only.

Outputs (all under --output-dir)
---------------------------------
  summary.csv                      One row per (dataset, frame, method).
  summary_plot.png                 Multi-panel comparison across all datasets/frames.
  <dataset_slug>/
      frame_<N>_comparison.png     Side-by-side MIPs and YZ reslices for each frame.
      frame_<N>_trajectory.png     tx/ty/angle trajectory plots (new methods only).

Usage
-----
  uv run --no-sync python benchmark_shear_correct.py
  uv run python benchmark_shear_correct.py --n-datasets 5 --n-frames 5
  uv run python benchmark_shear_correct.py --datasets /path/to/datasets.txt \\
      --output-dir /path/to/output --seed 99 --n-datasets 10 --n-frames 10
  uv run python benchmark_shear_correct.py --force   # re-run even if outputs exist


Arguments
---------
  --datasets     Path to datasets.txt  [default: datasets.txt beside this script]
  --output-dir   Where to write results [default: shear_benchmark/ beside this script]
  --n-datasets   Number of datasets to sample [default: 10]
  --n-frames     Number of frames per dataset [default: 10]
  --seed         Random seed for reproducibility [default: 42]
  --stack-length Z-planes per volume [default: 41]
  --noise-pth    Path to noise .tif [default: noise/noise_111125.tif beside this script]
  --poly-degree  Polynomial degree for trajectory smoothing (new methods) [default: 2]
  --disp-thresh  Displacement gate (px) for new methods [default: 1.0]
  --force        Overwrite existing per-frame outputs
"""

import argparse
import csv
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # no display needed on headless compute nodes
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import affine_transform

# ── make sure pipeline modules are importable ─────────────────────────────────
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

import itk
import utils
from shear_correct import get_stack, shear_correct as _sc_old

# ─────────────────────────────────────────────────────────────────────────────
# Constants / defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_DATASETS  = SCRIPT_DIR / 'datasets.txt'
DEFAULT_OUTPUT    = SCRIPT_DIR / 'shear_benchmark'
DEFAULT_NOISE     = SCRIPT_DIR / 'noise' / 'noise_111125.tif'
STACK_LENGTH      = 41
POLY_DEGREE_DEF   = 2
DISP_THRESH_DEF   = 1.0
REF_CHANNEL       = 1      # RFP used for registration (matches production code)

METHODS = ['old', 'new_rigid', 'new_trans']
METHOD_COLORS = {'old': '#1f77b4', 'new_rigid': '#d62728', 'new_trans': '#2ca02c'}
METHOD_LABELS = {
    'old'      : 'Old (fixed z=0)',
    'new_rigid': 'New — rigid',
    'new_trans': 'New — translation',
}


# ─────────────────────────────────────────────────────────────────────────────
# Dataset discovery
# ─────────────────────────────────────────────────────────────────────────────

def _parse_all_nd2(datasets_path):
    """Return every nd2 path in datasets.txt that exists on disk."""
    paths = []
    with open(datasets_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # strip trailing parenthetical comments like "(doesn't work…)"
            p = re.sub(r'\s*\(.*\)\s*$', '', line).strip()
            # strip trailing dash comments like "- noise subtraction…"
            p = re.sub(r'\s*-\s.*$', '', p).strip()
            if p.endswith('.nd2') and os.path.exists(p):
                paths.append(p)
    return list(dict.fromkeys(paths))   # deduplicate, preserve order


# ─────────────────────────────────────────────────────────────────────────────
# Shear correction implementations
# ─────────────────────────────────────────────────────────────────────────────

def _build_parameter_object(mode):
    po = itk.ParameterObject.New()
    pmap = po.GetDefaultParameterMap(mode, 4)
    pmap['AutomaticTransformInitialization'] = ['true']
    pmap['AutomaticTransformInitializationMethod'] = ['CenterOfGravity']
    pmap['MaximumNumberOfIterations'] = ['512']
    pmap['NumberOfSpatialSamples'] = ['2048']
    po.AddParameterMap(pmap)
    return po


def _build_old_parameter_object():
    po = itk.ParameterObject.New()
    pmap = po.GetDefaultParameterMap('rigid', 4)
    po.AddParameterMap(pmap)
    return po


# ── NEW METHOD helpers ────────────────────────────────────────────────────────

def _euler2d_matrix(angle, tx, ty, cx, cy):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    cvec = np.array([cx, cy])
    v = cvec - R @ cvec + np.array([tx, ty])
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2]  = v
    return M


def _decompose(M, center):
    R    = M[:2, :2]
    v    = M[:2, 2]
    angle = np.arctan2(R[1, 0], R[0, 0])
    t0    = v - center + R @ center
    return angle, t0


def _corner_disp(angle, t0, W, H, center):
    c, s = np.cos(angle), np.sin(angle)
    R  = np.array([[c, -s], [s, c]])
    v  = center - R @ center + t0
    corners = np.array([[0, 0], [W-1, 0], [0, H-1], [W-1, H-1]], float)
    warped  = corners @ R.T + v
    return np.max(np.linalg.norm(warped - corners, axis=1))


def _apply_rigid(img, angle, t0, center):
    c, s = np.cos(angle), np.sin(angle)
    R    = np.array([[c, -s], [s, c]])
    v    = center - R @ center + t0
    M_sc = np.array([[c, s], [-s, c]])    # (y,x) order for scipy
    off  = np.array([v[1], v[0]])
    return affine_transform(img.astype(np.float32), M_sc, offset=off,
                            order=1, mode='constant', cval=0.0)


def _run_new_method(volume, mode, poly_degree, disp_threshold):
    """
    Sequential adjacent-slice registration with cumulative transform smoothing.
    mode: 'rigid' or 'translation'
    Returns (corrected_volume, trajectory_dict, corrected_flag).
    """
    n_z, n_ch, H, W = volume.shape
    c0  = np.array([(W - 1) / 2.0, (H - 1) / 2.0])
    po  = _build_parameter_object(mode)

    M_cum        = np.eye(3)
    cum_matrices = [np.eye(3)]

    for z in range(1, n_z):
        try:
            fixed  = itk.image_from_array(np.ascontiguousarray(volume[z-1, REF_CHANNEL].astype(np.float32)))
            moving = itk.image_from_array(np.ascontiguousarray(volume[z,   REF_CHANNEL].astype(np.float32)))
            _, params = itk.elastix_registration_method(
                fixed, moving, parameter_object=po, number_of_threads=8, log_to_console=False)
            p = [float(v) for v in params.GetParameter(0, 'TransformParameters')]
            if mode == 'rigid':
                angle, tx, ty = p[0], p[1], p[2]
                try:
                    cor = [float(v) for v in params.GetParameter(0, 'CenterOfRotationPoint')]
                    cx, cy = cor[0], cor[1]
                except Exception:
                    cx, cy = c0[0], c0[1]
                M_inc = _euler2d_matrix(angle, tx, ty, cx, cy)
            else:
                M_inc = _euler2d_matrix(0.0, p[0], p[1], 0.0, 0.0)
            M_cum = M_inc @ M_cum
        except Exception:
            pass
        cum_matrices.append(M_cum.copy())

    z_all      = np.arange(n_z)
    angles_raw = np.zeros(n_z)
    tx_raw     = np.zeros(n_z)
    ty_raw     = np.zeros(n_z)
    for z in range(n_z):
        a, t0 = _decompose(cum_matrices[z], c0)
        angles_raw[z] = a
        tx_raw[z], ty_raw[z] = t0

    angle_smooth = np.polyval(np.polyfit(z_all, angles_raw, poly_degree), z_all)
    tx_smooth    = np.polyval(np.polyfit(z_all, tx_raw,     poly_degree), z_all)
    ty_smooth    = np.polyval(np.polyfit(z_all, ty_raw,     poly_degree), z_all)

    max_disp = max(_corner_disp(angle_smooth[z],
                                np.array([tx_smooth[z], ty_smooth[z]]), W, H, c0)
                   for z in range(n_z))

    traj = dict(z=z_all, tx_raw=tx_raw, ty_raw=ty_raw, angles_raw=angles_raw,
                tx_smooth=tx_smooth, ty_smooth=ty_smooth, angle_smooth=angle_smooth,
                max_disp=max_disp)

    if max_disp < disp_threshold:
        return volume.copy(), traj, False

    out = volume.copy()
    for z in range(n_z):
        a  = angle_smooth[z]
        t0 = np.array([tx_smooth[z], ty_smooth[z]])
        for ch in range(n_ch):
            out[z, ch] = _apply_rigid(volume[z, ch], a, t0, c0)
    return out, traj, True


def _run_old_method(volume):
    """
    Old method: register each z-slice to the z with highest RFP mean,
    propagating outward in both directions. Mirrors production code.
    """
    po = _build_old_parameter_object()
    return _sc_old(volume, po, log_dir=None, frame_index=None)


# ─────────────────────────────────────────────────────────────────────────────
# Quality metrics
# ─────────────────────────────────────────────────────────────────────────────

def _adj_corr(vol, ch=REF_CHANNEL):
    n_z = vol.shape[0]
    return np.array([
        np.corrcoef(vol[z, ch].ravel(), vol[z+1, ch].ravel())[0, 1]
        for z in range(n_z - 1)
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Visualizations
# ─────────────────────────────────────────────────────────────────────────────

def _save_frame_comparison(out_dir, frame_idx, raw_vol, results):
    """
    results: dict  method -> {'vol': ndarray, 'traj': dict|None, 'corrected': bool,
                               'adj_corr_before': float, 'adj_corr_after': float,
                               'adj_corr_delta': float, 'runtime_s': float}
    """
    n_ch = raw_vol.shape[1]
    W    = raw_vol.shape[3]
    mid  = W // 2
    n_methods = len(METHODS)

    # ── MIP comparison ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(n_ch, n_methods + 1,
                             figsize=((n_methods + 1) * 4, n_ch * 4))
    axes = np.atleast_2d(axes)

    for c in range(n_ch):
        vmax = np.percentile(raw_vol[:, c], 99.5)
        ch_label = 'GFP' if c == 0 else 'RFP'

        ax = axes[c, 0]
        ax.imshow(raw_vol[:, c].max(axis=0), cmap='gray', vmin=0, vmax=vmax)
        ax.set_title(f'Raw\n{ch_label}', fontsize=8)
        ax.axis('off')

        for mi, method in enumerate(METHODS):
            corr_vol = results[method]['vol']
            delta    = results[method]['adj_corr_delta']
            rt       = results[method]['runtime_s']
            ax = axes[c, mi + 1]
            ax.imshow(corr_vol[:, c].max(axis=0), cmap='gray', vmin=0, vmax=vmax)
            ax.set_title(f'{METHOD_LABELS[method]}\nΔcorr={delta:+.4f}  {rt:.1f}s',
                         fontsize=7)
            ax.axis('off')

    plt.suptitle(f'MIP comparison — frame {frame_idx}', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'frame_{frame_idx:04d}_mip.png'),
                dpi=120, bbox_inches='tight')
    plt.close()

    # ── YZ reslice comparison ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, n_methods + 1,
                             figsize=((n_methods + 1) * 3.5, 5))
    axes = np.atleast_1d(axes)

    vmax_yz = np.percentile(raw_vol[:, REF_CHANNEL, :, mid], 99.5)
    axes[0].imshow(raw_vol[:, REF_CHANNEL, :, mid], cmap='gray',
                   aspect='auto', vmin=0, vmax=vmax_yz)
    axes[0].set_title('Raw YZ', fontsize=8)
    axes[0].set_xlabel('y'); axes[0].set_ylabel('z')

    for mi, method in enumerate(METHODS):
        corr_vol = results[method]['vol']
        delta    = results[method]['adj_corr_delta']
        axes[mi + 1].imshow(corr_vol[:, REF_CHANNEL, :, mid], cmap='gray',
                            aspect='auto', vmin=0, vmax=vmax_yz)
        axes[mi + 1].set_title(f'{METHOD_LABELS[method]}\nΔcorr={delta:+.4f}', fontsize=7)
        axes[mi + 1].set_xlabel('y')

    plt.suptitle(f'YZ reslice (x={mid}) — frame {frame_idx}', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'frame_{frame_idx:04d}_yz.png'),
                dpi=120, bbox_inches='tight')
    plt.close()

    # ── Trajectory plots for new methods ─────────────────────────────────────
    for method in ['new_rigid', 'new_trans']:
        traj = results[method].get('traj')
        if traj is None:
            continue
        z_all = traj['z']
        fig, ax = plt.subplots(1, 3, figsize=(13, 3))
        for axi, (key_r, key_s, label) in enumerate([
            ('tx_raw', 'tx_smooth', 'tx (px)'),
            ('ty_raw', 'ty_smooth', 'ty (px)'),
            ('angles_raw', 'angle_smooth', 'angle (deg)'),
        ]):
            raw_v   = traj[key_r]
            smth_v  = traj[key_s]
            if 'angle' in key_r:
                raw_v  = np.degrees(raw_v)
                smth_v = np.degrees(smth_v)
            ax[axi].plot(z_all, raw_v, '.', alpha=0.5, label='raw')
            ax[axi].plot(z_all, smth_v, '-', lw=2, label='smoothed')
            ax[axi].set_title(label); ax[axi].set_xlabel('z'); ax[axi].legend(fontsize=7)
        plt.suptitle(
            f'{METHOD_LABELS[method]} trajectory — frame {frame_idx} '
            f'(max_disp={traj["max_disp"]:.2f}px, '
            f'corrected={results[method]["corrected"]})', fontsize=9)
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_dir, f'frame_{frame_idx:04d}_traj_{method}.png'),
            dpi=100, bbox_inches='tight')
        plt.close()

    # ── Adjacent-slice correlation curves ─────────────────────────────────────
    corr_before = _adj_corr(raw_vol)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(corr_before, color='gray', lw=1.2, label='before (raw)', zorder=0)
    for method in METHODS:
        corr_after = _adj_corr(results[method]['vol'])
        ax.plot(corr_after, color=METHOD_COLORS[method],
                lw=1.2, alpha=0.85, label=METHOD_LABELS[method])
    ax.set_xlabel('z pair')
    ax.set_ylabel('adj-slice correlation')
    ax.set_title(f'Adjacent-slice correlation — frame {frame_idx}')
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'frame_{frame_idx:04d}_corr.png'),
                dpi=100, bbox_inches='tight')
    plt.close()


def _save_summary_plot(out_path, df_rows):
    """
    df_rows: list of dicts with keys: method, adj_corr_delta, adj_corr_after, runtime_s
    """
    import pandas as pd
    df = pd.DataFrame(df_rows)

    fig = plt.figure(figsize=(16, 10))
    gs  = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

    # ── 1. Box plot: adj_corr_delta per method ────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    data_delta = [df.loc[df['method'] == m, 'adj_corr_delta'].values for m in METHODS]
    bp = ax1.boxplot(data_delta, patch_artist=True, widths=0.5,
                     medianprops=dict(color='k', lw=2))
    for patch, method in zip(bp['boxes'], METHODS):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.7)
    ax1.set_xticks(range(1, len(METHODS) + 1))
    ax1.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=7, rotation=10)
    ax1.axhline(0, color='gray', ls='--', lw=0.8)
    ax1.set_ylabel('Δ adj-slice corr (after − before)')
    ax1.set_title('Improvement in adj-slice corr\n(higher = better)')

    # ── 2. Box plot: adj_corr_after per method ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    data_after = [df.loc[df['method'] == m, 'adj_corr_after'].values for m in METHODS]
    bp2 = ax2.boxplot(data_after, patch_artist=True, widths=0.5,
                      medianprops=dict(color='k', lw=2))
    for patch, method in zip(bp2['boxes'], METHODS):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.7)
    ax2.set_xticks(range(1, len(METHODS) + 1))
    ax2.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=7, rotation=10)
    ax2.set_ylabel('adj-slice corr after correction')
    ax2.set_title('Absolute adj-slice corr after\n(higher = better)')

    # ── 3. Box plot: runtime ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    data_rt = [df.loc[df['method'] == m, 'runtime_s'].values for m in METHODS]
    bp3 = ax3.boxplot(data_rt, patch_artist=True, widths=0.5,
                      medianprops=dict(color='k', lw=2))
    for patch, method in zip(bp3['boxes'], METHODS):
        patch.set_facecolor(METHOD_COLORS[method])
        patch.set_alpha(0.7)
    ax3.set_xticks(range(1, len(METHODS) + 1))
    ax3.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=7, rotation=10)
    ax3.set_ylabel('Runtime (s)')
    ax3.set_title('Computation time per frame\n(lower = better)')

    # ── 4. Scatter: delta vs adj_corr_before ──────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    for method in METHODS:
        sub = df[df['method'] == method]
        ax4.scatter(sub['adj_corr_before'], sub['adj_corr_delta'],
                    color=METHOD_COLORS[method], alpha=0.6, s=25, label=METHOD_LABELS[method])
    ax4.axhline(0, color='gray', ls='--', lw=0.8)
    ax4.set_xlabel('adj-slice corr before')
    ax4.set_ylabel('Δ corr (after − before)')
    ax4.set_title('Improvement vs baseline quality')
    ax4.legend(fontsize=7)

    # ── 5. Per-dataset mean delta ─────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    datasets_short = [os.path.basename(d) for d in df['dataset'].unique()]
    dataset_full   = df['dataset'].unique()
    x = np.arange(len(dataset_full))
    width = 0.25
    for mi, method in enumerate(METHODS):
        means = [df[(df['dataset'] == d) & (df['method'] == method)]['adj_corr_delta'].mean()
                 for d in dataset_full]
        ax5.bar(x + mi * width, means, width, color=METHOD_COLORS[method],
                alpha=0.8, label=METHOD_LABELS[method])
    ax5.set_xticks(x + width)
    ax5.set_xticklabels([s[:20] for s in datasets_short], fontsize=5, rotation=45, ha='right')
    ax5.axhline(0, color='gray', ls='--', lw=0.8)
    ax5.set_ylabel('Mean Δ adj-slice corr')
    ax5.set_title('Per-dataset mean improvement')
    ax5.legend(fontsize=6)

    # ── 6. CDF of delta ───────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    for method in METHODS:
        vals = np.sort(df.loc[df['method'] == method, 'adj_corr_delta'].values)
        cdf  = np.linspace(0, 1, len(vals))
        ax6.plot(vals, cdf, color=METHOD_COLORS[method], lw=2, label=METHOD_LABELS[method])
    ax6.axvline(0, color='gray', ls='--', lw=0.8)
    ax6.set_xlabel('Δ adj-slice corr')
    ax6.set_ylabel('CDF')
    ax6.set_title('CDF of improvement\n(curve to right = better)')
    ax6.legend(fontsize=7)

    fig.suptitle(
        f'Shear correction benchmark\n'
        f'{len(dataset_full)} datasets × {df["frame_idx"].nunique()} frames sampled',
        fontsize=12, fontweight='bold')

    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"Summary plot saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark three shear-correction strategies.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--datasets',    default=str(DEFAULT_DATASETS))
    parser.add_argument('--output-dir',  default=str(DEFAULT_OUTPUT))
    parser.add_argument('--n-datasets',  type=int, default=10)
    parser.add_argument('--n-frames',    type=int, default=10)
    parser.add_argument('--seed',        type=int, default=42)
    parser.add_argument('--stack-length',type=int, default=STACK_LENGTH)
    parser.add_argument('--noise-pth',   default=str(DEFAULT_NOISE))
    parser.add_argument('--poly-degree', type=int, default=POLY_DEGREE_DEF)
    parser.add_argument('--disp-thresh', type=float, default=DISP_THRESH_DEF)
    parser.add_argument('--force', action='store_true',
                        help='Re-run even if per-frame outputs already exist.')
    args = parser.parse_args()

    rng           = np.random.default_rng(args.seed)
    output_dir    = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stack_length  = args.stack_length
    noise_stack   = utils.get_noise_stack(args.noise_pth, stack_length)

    # ── discover and sample datasets ──────────────────────────────────────────
    all_nd2 = _parse_all_nd2(args.datasets)
    if not all_nd2:
        print("No valid nd2 paths found in datasets.txt — aborting.")
        sys.exit(1)

    n_ds = min(args.n_datasets, len(all_nd2))
    sampled_ds = list(rng.choice(all_nd2, size=n_ds, replace=False))
    print(f"Sampling {n_ds} datasets from {len(all_nd2)} available:")
    for p in sampled_ds:
        print(f"  {p}")

    # ── CSV writer ────────────────────────────────────────────────────────────
    csv_path = output_dir / 'summary.csv'
    csv_fields = ['dataset', 'frame_idx', 'method',
                  'adj_corr_before', 'adj_corr_after', 'adj_corr_delta',
                  'corrected', 'max_disp', 'runtime_s', 'error']

    csv_rows_all = []   # accumulated for summary plot

    csv_fh  = open(csv_path, 'w', newline='')
    writer  = csv.DictWriter(csv_fh, fieldnames=csv_fields)
    writer.writeheader()

    # ── process each dataset ──────────────────────────────────────────────────
    for di, nd2_path in enumerate(sampled_ds):
        ds_slug = Path(nd2_path).stem
        ds_out  = output_dir / ds_slug
        ds_out.mkdir(exist_ok=True)

        print(f"\n[{di+1}/{n_ds}] {ds_slug}")

        try:
            num_frames, height, width, num_channels = utils.get_range_from_nd2(
                nd2_path, stack_length=stack_length)
        except Exception as e:
            print(f"  Cannot read nd2 metadata: {e} — skipping.")
            continue

        # z-keep rule (mirrors batch_pipeline_stage1.py)
        date_str = Path(nd2_path).name.split('_')[0].split('-')[1]
        date_obj = datetime.strptime(date_str, '%Y%m%d')
        z2keep = (0, stack_length - 2) if date_obj < datetime(2025, 12, 1) else (2, stack_length)
        stack_shape = (stack_length, num_channels, height, width)

        # sample frames, avoiding first/last 5% of recording
        margin = max(1, int(num_frames * 0.05))
        valid_range = list(range(margin, num_frames - margin)) or list(range(num_frames))
        n_frames = min(args.n_frames, len(valid_range))
        frame_indices = sorted(rng.choice(valid_range, size=n_frames, replace=False).tolist())
        print(f"  frames: {frame_indices}")

        for frame_idx in frame_indices:
            frame_csv_stub = dict(dataset=nd2_path, frame_idx=frame_idx)
            done_marker = ds_out / f'frame_{frame_idx:04d}_mip.png'
            if done_marker.exists() and not args.force:
                print(f"    frame {frame_idx}: already done, skipping (--force to re-run)")
                # try to reload csv rows for summary plot
                continue

            print(f"    frame {frame_idx} ...", end=' ', flush=True)

            # load raw volume
            try:
                raw_vol = get_stack(nd2_path, frame_idx, noise_stack,
                                    stack_shape=stack_shape, zplane_to_keep=z2keep)
            except Exception as e:
                print(f"LOAD ERROR: {e}")
                for method in METHODS:
                    writer.writerow({**frame_csv_stub, 'method': method, 'error': str(e)})
                continue

            corr_before = float(_adj_corr(raw_vol).mean())
            results = {}

            # ── OLD method ────────────────────────────────────────────────────
            try:
                t0 = time.perf_counter()
                vol_old = _run_old_method(raw_vol.copy())
                rt_old  = time.perf_counter() - t0
                ca_old  = float(_adj_corr(vol_old).mean())
                results['old'] = dict(vol=vol_old, traj=None, corrected=True,
                                      adj_corr_before=corr_before,
                                      adj_corr_after=ca_old,
                                      adj_corr_delta=ca_old - corr_before,
                                      max_disp=np.nan, runtime_s=rt_old, error='')
            except Exception as e:
                print(f"\n    OLD method error: {e}")
                results['old'] = dict(vol=raw_vol.copy(), traj=None, corrected=False,
                                      adj_corr_before=corr_before, adj_corr_after=corr_before,
                                      adj_corr_delta=0.0, max_disp=np.nan,
                                      runtime_s=0.0, error=str(e))

            # ── NEW methods ───────────────────────────────────────────────────
            for method, mode in [('new_rigid', 'rigid'), ('new_trans', 'translation')]:
                try:
                    t0 = time.perf_counter()
                    corr_vol, traj, corrected = _run_new_method(
                        raw_vol.copy(), mode, args.poly_degree, args.disp_thresh)
                    rt = time.perf_counter() - t0
                    ca = float(_adj_corr(corr_vol).mean())
                    results[method] = dict(vol=corr_vol, traj=traj, corrected=corrected,
                                           adj_corr_before=corr_before,
                                           adj_corr_after=ca,
                                           adj_corr_delta=ca - corr_before,
                                           max_disp=float(traj['max_disp']),
                                           runtime_s=rt, error='')
                except Exception as e:
                    print(f"\n    {method} error: {e}")
                    traceback.print_exc()
                    results[method] = dict(vol=raw_vol.copy(), traj=None, corrected=False,
                                           adj_corr_before=corr_before,
                                           adj_corr_after=corr_before,
                                           adj_corr_delta=0.0, max_disp=np.nan,
                                           runtime_s=0.0, error=str(e))

            # write csv rows
            for method in METHODS:
                r = results[method]
                row = {**frame_csv_stub, 'method': method,
                       'adj_corr_before': round(r['adj_corr_before'], 6),
                       'adj_corr_after' : round(r['adj_corr_after'],  6),
                       'adj_corr_delta' : round(r['adj_corr_delta'],  6),
                       'corrected'      : r['corrected'],
                       'max_disp'       : round(r['max_disp'], 4) if not np.isnan(r['max_disp']) else '',
                       'runtime_s'      : round(r['runtime_s'], 2),
                       'error'          : r['error']}
                writer.writerow(row)
                csv_rows_all.append({**row, 'dataset': nd2_path, 'frame_idx': frame_idx})

            csv_fh.flush()

            # save per-frame visualizations
            try:
                _save_frame_comparison(str(ds_out), frame_idx, raw_vol, results)
            except Exception as e:
                print(f"\n    Visualization error: {e}")

            deltas = ' | '.join(f"{m}: {results[m]['adj_corr_delta']:+.4f}"
                                for m in METHODS)
            times  = ' | '.join(f"{m}: {results[m]['runtime_s']:.1f}s"
                                 for m in METHODS)
            print(f"Δcorr [{deltas}]  time [{times}]")

    csv_fh.close()
    print(f"\nCSV saved → {csv_path}")

    # ── summary plot ──────────────────────────────────────────────────────────
    if csv_rows_all:
        try:
            _save_summary_plot(str(output_dir / 'summary_plot.png'), csv_rows_all)
        except Exception as e:
            print(f"Summary plot error: {e}")
            traceback.print_exc()

    # ── text summary ──────────────────────────────────────────────────────────
    if csv_rows_all:
        import pandas as pd
        df = pd.DataFrame(csv_rows_all)
        print("\n" + "=" * 70)
        print("BENCHMARK SUMMARY")
        print("=" * 70)
        for method in METHODS:
            sub = df[df['method'] == method]
            print(f"\n  {METHOD_LABELS[method]}")
            print(f"    Δcorr   mean={sub['adj_corr_delta'].mean():+.5f}  "
                  f"median={sub['adj_corr_delta'].median():+.5f}  "
                  f"std={sub['adj_corr_delta'].std():.5f}")
            print(f"    corr after  mean={sub['adj_corr_after'].mean():.5f}")
            print(f"    runtime     mean={sub['runtime_s'].mean():.1f}s  "
                  f"median={sub['runtime_s'].median():.1f}s")
        print("=" * 70)
        print(f"\nOutput directory: {output_dir}")


if __name__ == '__main__':
    main()
