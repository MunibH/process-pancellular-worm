# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/behavior_analysis_20260928.py
# Verbatim legacy code; reads v1 preprocessed.zarr (nbconvert export of an old preprocess_qc_dash.ipynb). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
#!/usr/bin/env python
# coding: utf-8

# # INTRO

# In[ ]:


import os
import glob
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

import utils
import preprocess_tools.io as pio
import preprocess_tools.params as pparams
import preprocess_tools.qc_viewer_mpl as qcv
import preprocess_tools.figures as fig_tools

from plot_utils import default_plt_params
default_plt_params()

from plot_utils import CUSTOM_CMAP


# In[ ]:


nd2_path = '/orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001.nd2' # analyzed


out_dir = utils.get_output_dir(nd2_path)
dirs = fig_tools.ensure_preprocess_dirs(out_dir)  # idempotent -- just resolves paths
assert os.path.exists(os.path.join(dirs['root'], 'preprocessed.zarr')), (
    f"No preprocess output found in {dirs['root']} -- run "
    f"`python run_preprocess.py {nd2_path}` first."
)

cfg, rel_cfg = pparams.load_pipeline_config(os.path.join(dirs['root'], 'config.json'))
print('OUT_DIR:', out_dir)
print('preprocess dir:', dirs['root'])
print(f'fps={cfg.fps:.3f} Hz, mask_method={cfg.mask_method}, spatial_method={cfg.spatial_method}')


# In[ ]:


proc = pio.load_reliable_processed(os.path.join(dirs['root'], 'preprocessed.zarr'))

print('dRR0_filtered shape (T,Z,H,W):', proc.dRR0_filtered.shape)
print('valid_mask coverage: {:.1%}'.format(proc.valid_mask.mean()))
bad_z_list = np.flatnonzero(proc.bad_z).tolist() if proc.bad_z is not None else 'n/a'
print('chronic-bad Z-planes:', bad_z_list)



# # BEHAVIOR VS SEROTONIN

# In[ ]:


import importlib 
import nir.aggregate as nagg
importlib.reload(nagg)

nir_dir = os.path.join(out_dir, 'nir')


beh = nagg.load_behavior(os.path.join(nir_dir, 'nir_rez.h5'),
                    os.path.join(nir_dir, 'sync_results.h5'),
                    os.path.join(nir_dir, 'nir_params.json'),
                    pumps_path=os.path.join(nir_dir, 'pumps.csv'))


# ### 1. Align & assemble data for analysis

# In[ ]:


import json
import pandas as pd
from io import StringIO

trace_path = os.path.join(out_dir, 'qc', "qc_traces.csv")
encounter_json = os.path.join(out_dir, 'qc', 'encounter.json')
with open(encounter_json, 'r') as file:
    encounter = json.load(file)
encounter_vol = encounter_frame = encounter['confocal_volume']
encounter_time_s = encounter['confocal_time_s']

pick_lines = []
time_series_lines = []

with open(trace_path, "r") as f:
    for line in f:
        # Header comments
        if line.startswith("# QC picks export"):
            continue
        # Pick metadata header line
        elif line.startswith("# pick_name"):
            pick_lines.append(line.lstrip("# ").strip())
        # Pick metadata rows (start with 'v' and are comma-separated)
        elif line.startswith("v") and not line.startswith("t_volume"):
            pick_lines.append(line.strip())
        # Time-series header and data
        elif line.startswith("t_volume") or (time_series_lines and line.strip()):
            time_series_lines.append(line.strip())

# Parse both strings into pandas DataFrames
df_picks = pd.read_csv(StringIO("\n".join(pick_lines)))
df_time_series = pd.read_csv(StringIO("\n".join(time_series_lines)))


# In[ ]:


# behavior data
from scipy import stats

mip = np.nanmax(proc.dRR0_filtered, axis=1) # T,H,W
mip_1d = np.nanmean(mip, axis=(1, 2))

T = min(mip.shape[0], len(beh.velocity_confocal), len(beh.reversals_confocal), len(beh.angle_matrix_confocal))
print(f'Aligning to T = {T} frames ')

beh_df = pd.DataFrame({
    'time':     beh.confocal_time[:T] - beh.confocal_time[0],
    'vel':     beh.velocity_confocal[:T],
    'speed':   np.abs(beh.velocity_confocal[:T]),
    'reversal':  beh.reversals_confocal[:T],          # fraction of NIR frames reversing within this confocal frame
    'pump_rate': beh.pumping_rate_confocal[:T]
})

angles = beh.angle_matrix_confocal[:T]                        # (T, N_spline), radians
# beh_df['total_abs_curv'] = np.nansum(np.abs(angles), axis=1)
beh_df['mean_abs_curv']  = np.nanmean(np.abs(angles), axis=1)
beh_df['head_angle']     = np.nanmean(angles[:, 0:10], axis=1)

print(beh_df.shape)
beh_df.head()


# it might be that the head angle correlates with decrease in signal during reversals

# In[ ]:


xx = beh_df['time'] - encounter_time_s

reversal_mask = beh.reversals_confocal.astype(bool)
if len(reversal_mask) > len(beh_df['speed']):
    reversal_mask = reversal_mask[:len(beh_df['speed'])]

fig, axes = plt.subplots(
    6, 1, 
    figsize=(13, 7), 
    sharex=True, 
    gridspec_kw={'height_ratios': [1, 1, 1, 1, 1, 2]}
)

axes[0].plot(xx, beh_df['speed'], c='k')
axes[0].set_ylabel('Speed. \n(mm/s)')

axes[1].plot(xx, beh_df['vel'], c='k')
axes[1].set_ylabel('Vel. \n(mm/s)')

axes[2].plot(xx, beh_df['mean_abs_curv'], c='k')
axes[2].set_ylabel('Mean ang \n (rad)')

axes[3].plot(xx, beh_df['head_angle'], c='k')
axes[3].set_ylabel('Head ang \n (rad)')

axes[4].plot(xx, beh_df['pump_rate'], c='k')
axes[4].set_ylabel('pumps/sec')


axes[5].plot(xx, mip_1d, c="#41AF5B", lw=2)
axes[5].set_ylabel('ΔR/R')

# Loop over axes to add vertical dashed line AND reversal shading
for ax in axes:
    ax.axvline(0, c='k', ls='--')

    # Shade reversal periods across the full y-range of each axis
    ax.fill_between(
        xx, 0, 1, 
        where=reversal_mask, 
        transform=ax.get_xaxis_transform(), 
        color='gray', 
        alpha=0.3, 
        lw=0
    )

    ax.set_xlim((xx.values[0], xx.values[-1]))

plt.xlabel('Time from encounter (s)')
plt.show()


# In[ ]:


# --- Restrict to frames where serotonin dynamics are expected: pre-encounter window + on food ---

PRE_ENCOUNTER_SEC = 0  # include this many seconds before the food encounter

assert encounter_frame < T, f'encounter_frame={encounter_frame} falls outside the truncated range T={T}'

dt = np.nanmedian(np.diff(beh_df['time']))
n_pre_frames = int(round(PRE_ENCOUNTER_SEC / dt))
window_start = max(encounter_frame - n_pre_frames, 0)

on_food_window = np.zeros(len(beh_df), dtype=bool)
on_food_window[window_start:] = True  # pre-encounter lead-in through end of recording (on food)
beh_df['on_food_window'] = on_food_window

print(f'dt={dt:.3f}s -> {n_pre_frames} frames for a {PRE_ENCOUNTER_SEC}s pre-encounter window')
print(f'encounter_frame={encounter_frame}, window_start={window_start}, '
      f'{on_food_window.sum()}/{len(beh_df)} frames retained ({on_food_window.mean()*100:.1f}%)')

fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(beh_df['time'], mip_1d, color='black', lw=1)
ax.axvspan(beh_df['time'].iloc[window_start], beh_df['time'].iloc[-1], color='gray', alpha=0.2, label='analysis window')
ax.axvline(beh_df['time'].iloc[encounter_frame], color='crimson', ls='--', label='encounter')
ax.set_xlabel('time (s)')
ax.set_ylabel('ΔR/R')
ax.legend()
plt.tight_layout()
plt.show()

# everything downstream should use these _food-suffixed versions instead of the full recording
beh_df_food = beh_df.loc[on_food_window].reset_index(drop=True)
angles_food = angles[on_food_window]
mip_1d_food = mip_1d[on_food_window]
print(beh_df_food.shape)


# ### 2. speed vs. ROI trace, raw correlation
# 
# TODO: think about bootstrapping in a way that accounts for global changes, or do some sort of detrending

# In[ ]:


def corr_report(x, y, xlabel, ylabel, ax=None, color_by_time=False, cmap='viridis'):
    """Scatter x vs y with Pearson + Spearman correlation, ignoring NaNs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    r_p, p_p = stats.pearsonr(x[mask], y[mask])
    r_s, p_s = stats.spearmanr(x[mask], y[mask])

    if ax is None:
        _, ax = plt.subplots()

    if color_by_time:
        # Use valid array indices (time sequence) for coloring
        time_colors = np.arange(len(x))[mask]
        sc = ax.scatter(
            x[mask], y[mask], 
            c=time_colors, 
            cmap=cmap, 
            s=12, 
            alpha=0.6
        )
        cbar = plt.colorbar(sc, ax=ax, shrink = 0.5, pad = 0.1)
        cbar.set_label('Frame')
    else:
        ax.scatter(x[mask], y[mask], s=8, alpha=0.4, color='steelblue')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'pearson r={r_p:.2f} (p={p_p:.1e})\nspearman r={r_s:.2f} (p={p_s:.1e})')
    return r_p, p_p, r_s, p_s

# --- Example Usage ---
fig, ax = plt.subplots(1, 1, figsize=(5,5))
corr_report(beh_df_food['vel'], mip_1d_food, 'vel (mm/s)', 'ΔR/R', ax=ax, color_by_time=True)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 1, figsize=(5,5))
corr_report(beh_df_food['speed'], mip_1d_food, 'speed (mm/s)', 'ΔR/R', ax=ax, color_by_time=True)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 1, figsize=(5,5))
corr_report(beh_df_food['mean_abs_curv'], mip_1d_food, 'mean ang (rad)', 'ΔR/R', ax=ax, color_by_time=True)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 1, figsize=(5,5))
corr_report(beh_df_food['head_angle'], mip_1d_food, 'head ang (rad)', 'ΔR/R', ax=ax, color_by_time=True)
plt.tight_layout()
plt.show()


fig, ax = plt.subplots(1, 1, figsize=(5,5))
corr_report(beh_df_food['pump_rate'], mip_1d_food, 'pump/sec', 'ΔR/R', ax=ax, color_by_time=True)
plt.tight_layout()
plt.show()


# ### 3. bin speed, look for a relationship in the binned means
# 

# In[ ]:


def bin_and_correlate(x, y, n_bins=30, xlabel='x', ylabel='y', ax=None):
    """Quantile-bin x, compute mean +/- SEM of y per bin, plot, and correlate bin means vs bin x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    edges = np.nanquantile(x, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9  # include max value in the last bin
    bin_idx = np.digitize(x, edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    x_mean, y_mean, y_sem = [], [], []
    for b in range(n_bins):
        sel = bin_idx == b
        if sel.sum() == 0:
            continue
        x_mean.append(x[sel].mean())
        y_mean.append(y[sel].mean())
        y_sem.append(y[sel].std(ddof=1) / np.sqrt(sel.sum()))
    x_mean, y_mean, y_sem = map(np.array, (x_mean, y_mean, y_sem))

    r, p = stats.pearsonr(x_mean, y_mean)

    if ax is None:
        _, ax = plt.subplots()
    ax.errorbar(x_mean, y_mean, yerr=y_sem, fmt='o-', color='darkorange', capsize=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f'{ylabel} (bin mean \u00b1 SEM)')
    ax.set_title(f'binned r={r:.2f} (p={p:.1e}), n_bins={n_bins}')
    return x_mean, y_mean, y_sem, r, p

fig, ax = plt.subplots(figsize=(5, 4))
bin_and_correlate(beh_df_food['speed'], mip_1d_food, n_bins=20, xlabel='speed (mm/s)', ylabel='ΔR/R', ax=ax)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(5, 4))
bin_and_correlate(beh_df_food['pump_rate'], mip_1d_food, n_bins=20, xlabel='pump/sec', ylabel='ΔR/R', ax=ax)
plt.tight_layout()
plt.show()


# ### 4. bin the ROI trace instead, look at mean speed per bin
# 

# In[ ]:


fig, ax = plt.subplots(figsize=(5, 4))
bin_and_correlate(mip_1d_food, beh_df_food['speed'], n_bins=15, xlabel='ΔR/R', ylabel='speed', ax=ax)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(5, 4))
bin_and_correlate(mip_1d_food, beh_df_food['pump_rate'], n_bins=20, xlabel='ΔR/R', ylabel='pump/sec', ax=ax)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(5, 4))
bin_and_correlate(mip_1d, beh_df['pump_rate'], n_bins=20, xlabel='ΔR/R', ylabel='pump/sec on and off food', ax=ax)
plt.tight_layout()
plt.show()


# ### 5. reversals vs. ROI trace
# 
# TODO. reversal-averaged activity needs to account for existing overall decay, maybe within reversal normalization? or the detrending I'm doing now?
# 

# In[ ]:


def shade_reversals(ax, time_arr, rev_arr, color='gray', alpha=0.1):
    """Shade axvspans over any interval flagged as a reversal."""
    for i in range(len(rev_arr)):
        if rev_arr[i]:
            t1 = time_arr[i + 1] if i < len(rev_arr) - 1 else time_arr[-1]
            ax.axvspan(time_arr[i], t1, color=color, alpha=alpha)


is_rev = beh_df_food['reversal'].values > 0.2
fwd_vals = mip_1d_food[~is_rev & np.isfinite(mip_1d_food)]
rev_vals = mip_1d_food[is_rev & np.isfinite(mip_1d_food)]

u_stat, p_val = stats.mannwhitneyu(fwd_vals, rev_vals, alternative='two-sided')

fig, axes = plt.subplot_mosaic(
    [['roi', 'roi'], ['speed', 'speed'], ['box', 'eta']],
    figsize=(14, 11),
)

# roi trace, full-width top row
axes['roi'].plot(beh_df['time'], mip_1d, color='#41AF5B', lw=2)
shade_reversals(axes['roi'], beh.confocal_time, beh.reversals_confocal)
# axes['roi'].axvspan(beh.confocal_time[window_start], beh.confocal_time[-1], color='gray', alpha=0.15, label='analysis window')
axes['roi'].axvline(beh.confocal_time[encounter_frame], color='black', ls='-', label='encounter')
axes['roi'].set_ylabel('ΔR/R')
# axes['roi'].legend()

# plot speed, full-width middle row
axes['speed'].plot(beh.confocal_time, beh.velocity_confocal)
shade_reversals(axes['speed'], beh.confocal_time,beh. reversals_confocal)
# axes['speed'].axvspan(beh.confocal_time[window_start], beh.confocal_time[-1], color='gray', alpha=0.15, label='analysis window')
axes['speed'].axvline(beh.confocal_time[encounter_frame], color='black', ls='-', label='encounter')
axes['speed'].axhline(0, color='black', ls='--')
axes['speed'].set_xlabel('time (s)')
axes['speed'].set_ylabel('Vel. (mm/s)')
# axes['speed'].legend()

axes['box'].boxplot([fwd_vals, rev_vals], labels=['forward', 'reversal'], showfliers=False)
axes['box'].set_ylabel('ΔR/R')
axes['box'].set_title(f'Mann-Whitney U p={p_val:.1e}')

# # event-triggered average around reversal onsets
# onsets = np.where(np.diff(is_rev.astype(int)) == 1)[0] + 1
# win = 40  # frames before/after
# snippets = []
# for onset in onsets:
#     if onset - win >= 0 and onset + win < len(mip_1d_food):
#         snippets.append(mip_1d_food[onset - win:onset + win + 1])
# if snippets:
#     snippets = np.array(snippets)
#     mean_trace = np.nanmean(snippets, axis=0)
#     sem_trace = np.nanstd(snippets, axis=0, ddof=1) / np.sqrt(snippets.shape[0])
#     t_axis = np.arange(-win, win + 1)
#     axes['eta'].plot(t_axis, mean_trace, color='#41AF5B')
#     axes['eta'].fill_between(t_axis, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3, color='#41AF5B')
#     axes['eta'].axvline(0, ls='--', color='gray')
#     axes['eta'].set_xlabel('frames from reversal onset')
#     axes['eta'].set_ylabel('ΔR/R')
#     axes['eta'].set_title(f'n={len(onsets)} reversals')
# else:
#     axes['eta'].set_title('not enough reversal onsets for peri-event average')
# plt.tight_layout()
# plt.show()

# # Event-triggered average around reversal onsets (Onset-Normalized)
# onsets = np.where(np.diff(is_rev.astype(int)) == 1)[0] + 1
# win = 40  # frames before/after
# snippets = []

# for onset in onsets:
#     if onset - win >= 0 and onset + win < len(mip_1d_food):
#         snip = mip_1d_food[onset - win : onset + win + 1]

#         # --- Normalization: Anchor t=0 (frame index 'win') to 0 ---
#         snip_normalized = snip - snip[win]
#         snippets.append(snip_normalized)

# if snippets:
#     snippets = np.array(snippets)
#     mean_trace = np.nanmean(snippets, axis=0)
#     sem_trace = np.nanstd(snippets, axis=0, ddof=1) / np.sqrt(snippets.shape[0])

#     # Convert frame units to time seconds if dt is available
#     t_axis = np.arange(-win, win + 1)

#     axes['eta'].plot(t_axis, mean_trace, color='#41AF5B', lw=2)
#     axes['eta'].fill_between(t_axis, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3, color='#41AF5B')

#     # Guidelines
#     axes['eta'].axvline(0, ls='--', color='gray', alpha=0.8)
#     axes['eta'].axhline(0, ls=':', color='black', alpha=0.5)

#     axes['eta'].set_xlabel('frames from reversal onset')
#     axes['eta'].set_ylabel('Δ(ΔR/R) rel. to onset')
#     axes['eta'].set_title(f'Onset-normalized ETA (n={len(snippets)})')
# else:
#     axes['eta'].set_title('not enough reversal onsets for peri-event average')
# plt.tight_layout()
# plt.show()

# Event-triggered average around reversal onsets (Z-Score Normalized)
onsets = np.where(np.diff(is_rev.astype(int)) == 1)[0] + 1
win = 40  # frames before/after
snippets = []

for onset in onsets:
    if onset - win >= 0 and onset + win < len(mip_1d_food):
        snip = mip_1d_food[onset - win : onset + win + 1]

        # --- Normalization: Z-score per snippet (mean=0, std=1) ---
        snip_std = np.nanstd(snip)
        if snip_std > 0:  # Prevent division by zero if signal is flat
            snip_normalized = (snip - np.nanmean(snip)) / snip_std
            snippets.append(snip_normalized)

if snippets:
    snippets = np.array(snippets)
    mean_trace = np.nanmean(snippets, axis=0)
    sem_trace = np.nanstd(snippets, axis=0, ddof=1) / np.sqrt(snippets.shape[0])

    t_axis = np.arange(-win, win + 1)

    axes['eta'].plot(t_axis, mean_trace, color='#41AF5B', lw=2)
    axes['eta'].fill_between(t_axis, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3, color='#41AF5B')

    # Guidelines
    axes['eta'].axvline(0, ls='--', color='gray', alpha=0.8)
    axes['eta'].axhline(0, ls=':', color='black', alpha=0.5)

    axes['eta'].set_xlabel('frames from reversal onset')
    axes['eta'].set_ylabel('zscore')
    axes['eta'].set_title(f'n={len(snippets)} reversals')
else:
    axes['eta'].set_title('not enough reversal onsets for peri-event average')
plt.tight_layout()
plt.show()


# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

def compute_quantile_baseline(signal, dt, window_sec=100, quantile=0.2):
    """
    Computes rolling low-quantile baseline to handle sparse upward calcium transients.
    """
    baseline_win = max(3, int(round(window_sec / dt)) | 1)
    # Using 20th percentile avoids tracking upward spikes/transients
    baseline = pd.Series(signal).rolling(
        baseline_win, center=True, min_periods=1
    ).quantile(quantile).to_numpy()
    return baseline

# --- Sensitivity Analysis Across Baseline Windows ---
window_candidates_sec = [20, 40, 60, 80, 100, 120, 150, 200, 300]
p_values = []
effect_sizes = []

for win_sec in window_candidates_sec:
    bl = compute_quantile_baseline(mip_1d, dt, window_sec=win_sec, quantile=0.2)
    detrended = mip_1d - bl
    detrended_food = detrended[on_food_window]

    fwd = detrended_food[~is_rev & np.isfinite(detrended_food)]
    rev = detrended_food[is_rev & np.isfinite(detrended_food)]

    u_stat, p = stats.mannwhitneyu(fwd, rev, alternative='two-sided')
    # Rank-biserial correlation as an effect size metric
    effect_size = 1 - (2 * u_stat) / (len(fwd) * len(rev))

    p_values.append(p)
    effect_sizes.append(effect_size)

# Plot parameter sensitivity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

ax1.plot(window_candidates_sec, p_values, 'o-', color='purple')
ax1.set_yscale('log')
ax1.axhline(0.05, color='red', ls='--', label='p=0.05')
ax1.set_xlabel('Baseline Window (s)')
ax1.set_ylabel('p-value (Mann-Whitney U)')
ax1.set_title('p-value Sensitivity')
ax1.legend()

ax2.plot(window_candidates_sec, effect_sizes, 'o-', color='teal')
ax2.set_xlabel('Baseline Window (s)')
ax2.set_ylabel('Effect Size (Rank-Biserial r)')
ax2.set_title('Effect Size Sensitivity')

plt.tight_layout()
plt.show()


# In[ ]:


# same as above with detrended signal

BASELINE_WIN_SEC = 150  # Selected from plateau region
QUANTILE = 0.50         # 20th percentile to ignore upward calcium spikes

baseline_win = max(3, int(round(BASELINE_WIN_SEC / dt)) | 1)

# Lower quantile baseline prevents upward bias during frequent reversals
roi_baseline_all = pd.Series(mip_1d).rolling(
    baseline_win, center=True, min_periods=1
).quantile(QUANTILE).to_numpy()

roi_detrend_all = mip_1d - roi_baseline_all
roi_detrend_food = roi_detrend_all[on_food_window]

fwd_vals = roi_detrend_food[~is_rev & np.isfinite(roi_detrend_food)]
rev_vals = roi_detrend_food[is_rev & np.isfinite(roi_detrend_food)]

u_stat, p_val = stats.mannwhitneyu(fwd_vals, rev_vals, alternative='two-sided')

fig, axes = plt.subplot_mosaic(
    [['roi', 'roi'], ['speed', 'speed'], ['box', 'eta']],
    figsize=(14, 11),
)

# roi trace, full-width top row
axes['roi'].plot(beh_df['time'], roi_detrend_all, color='#41AF5B')
shade_reversals(axes['roi'], beh.confocal_time, beh.reversals_confocal)
# axes['roi'].axvspan(beh.confocal_time[window_start], beh.confocal_time[-1], color='gray', alpha=0.15, label='analysis window')
axes['roi'].axvline(beh.confocal_time[encounter_frame], color='black', ls='-', label='encounter')
axes['roi'].set_ylabel('ΔR/R detrended')
# axes['roi'].legend()

# plot speed, full-width middle row
axes['speed'].plot(beh.confocal_time, beh.velocity_confocal)
shade_reversals(axes['speed'], beh.confocal_time,beh. reversals_confocal)
# axes['speed'].axvspan(beh.confocal_time[window_start], beh.confocal_time[-1], color='gray', alpha=0.15, label='analysis window')
axes['speed'].axvline(beh.confocal_time[encounter_frame], color='black', ls='--', label='encounter')
axes['speed'].axhline(0, color='black', ls='--')
axes['speed'].set_xlabel('time (s)')
axes['speed'].set_ylabel('Vel. (mm/s)')
# axes['speed'].legend()

axes['box'].boxplot([fwd_vals, rev_vals], labels=['forward', 'reversal'], showfliers=False)
axes['box'].set_ylabel('ΔR/R')
axes['box'].set_title(f'Mann-Whitney U p={p_val:.1e}')

# event-triggered average around reversal onsets
onsets = np.where(np.diff(is_rev.astype(int)) == 1)[0] + 1
win = 40  # frames before/after
snippets = []
for onset in onsets:
    if onset - win >= 0 and onset + win < len(roi_detrend_food):
        snippets.append(roi_detrend_food[onset - win:onset + win + 1])
if snippets:
    snippets = np.array(snippets)
    mean_trace = np.nanmean(snippets, axis=0)
    sem_trace = np.nanstd(snippets, axis=0, ddof=1) / np.sqrt(snippets.shape[0])
    t_axis = np.arange(-win, win + 1)
    axes['eta'].plot(t_axis, mean_trace, color='#41AF5B')
    axes['eta'].fill_between(t_axis, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3, color='#41AF5B')
    axes['eta'].axvline(0, ls='--', color='gray')
    axes['eta'].set_xlabel('frames from reversal onset')
    axes['eta'].set_ylabel('ΔR/R')
    axes['eta'].set_title(f'n={len(onsets)} reversal onsets')
else:
    axes['eta'].set_title('not enough reversal onsets for peri-event average')
plt.tight_layout()
plt.show()


# ### 6. body angle/posture vs. ROI trace
# 

# In[ ]:


n_pos = angles_food.shape[1]
r_by_pos = np.full(n_pos, np.nan)
p_by_pos = np.full(n_pos, np.nan)
for i in range(n_pos):
    a = angles_food[:, i]
    mask = np.isfinite(a) & np.isfinite(mip_1d_food)
    if mask.sum() > 10:
        r_by_pos[i], p_by_pos[i] = stats.pearsonr(a[mask], mip_1d_food[mask])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(r_by_pos, color='teal')
sig = p_by_pos < 0.05
axes[0].scatter(np.where(sig)[0], r_by_pos[sig], color='red', s=15, zorder=3, label='p<0.05')
axes[0].axhline(0, color='gray', lw=0.75)
axes[0].set_xlabel('body position (head \u2192 tail)')
axes[0].set_ylabel(f'pearson r vs ΔR/R')
axes[0].legend()

corr_report(beh_df_food['mean_abs_curv'], mip_1d_food, 'body-bend amplitude (std over body)', 'ΔR/R', ax=axes[1])
plt.tight_layout()
plt.show()


# ### 7. cross-correlation (lag) between speed and ROI trace
# 

# In[ ]:


def lagged_corr(x, y, max_lag, dt, xlabel='x', ylabel='y'):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x_f, y_f = np.where(mask, x, np.nanmean(x)), np.where(mask, y, np.nanmean(y))
    lags = np.arange(-max_lag, max_lag + 1)
    rs = []
    for lag in lags:
        if lag < 0:
            r, _ = stats.pearsonr(x_f[:lag], y_f[-lag:])
        elif lag > 0:
            r, _ = stats.pearsonr(x_f[lag:], y_f[:-lag])
        else:
            r, _ = stats.pearsonr(x_f, y_f)
        rs.append(r)
    rs = np.array(rs)
    best_lag = lags[np.argmax(np.abs(rs))]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lags * dt, rs, color='black', lw=2)
    ax.axvline(0, color='gray', ls='--')
    ax.axvline(best_lag * dt, color='red', ls='-', label=f'best lag = {best_lag*dt:.1f}s')
    ax.set_xlabel(f'lag (s), positive = {ylabel} lags {xlabel}')
    ax.set_ylabel('pearson r')
    ax.legend()
    plt.tight_layout()
    plt.show()
    return lags, rs

dt = np.nanmedian(np.diff(beh_df_food['time']))
lags, rs = lagged_corr(beh_df_food['pump_rate'], mip_1d_food, max_lag=100, dt=dt, xlabel='speed', ylabel='ΔR/R')


# ### 8. some sort of modeling of speed/vel vs. signal
# - TODO:
#   - compare to NSM
#   - Rsquared doesn't care about amplitude, but motion artifacts might just be small correlated signals, need a complementary metric that does care about ampltidue
#   - gfp controls
#   - incorporate spatiotemporal information..i.e. lags b/w behavior and 5-HT might just be 5-HT appearing in another region of the FOV

# In[ ]:


# ===========================================================================
# SECTION 8 -- Behavior <-> extracellular 5-HT encoding / decoding models
# 8.0  Config + numerical utilities
# ===========================================================================
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
from scipy.ndimage import gaussian_filter, gaussian_filter1d, binary_fill_holes, binary_closing, binary_dilation
from scipy.signal import savgol_filter
from tqdm import tqdm

RNG = np.random.default_rng(0)

CFG = dict(
    # --- spatial / temporal preprocessing -------------------------------
    spatial_sigma_px   = 0,   # NaN-aware gaussian smoothing of each frame, but already filtered above so set to 0
    min_finite_frac    = 0.90,   # pixel kept if finite in >=90% of frames
    temporal_sigma_s   = 0.0,    # extra temporal smoothing (0 = rely on dRR0_filtered)
    detrend            = False,
    detrend_win_s      = 150.0,  # from your sensitivity sweep plateau
    detrend_quantile   = 0.50,   # median -> removes drift, keeps transients symmetric

    # --- design matrix --------------------------------------------------
    lag_min_s          = -6.0,   # negative lag = signal LEADS behavior (predictive)
    lag_max_s          = 15.0,   # positive lag = behavior LEADS signal (causal/response)
    n_lag_basis        = 9,
    n_posture_pcs      = 4,      # "eigenworm" posture modes from angle matrix

    # --- cross-validation ----------------------------------------------
    n_folds            = 6,
    embargo_s          = 15.0,   # train samples within this of a test block are dropped
    alphas             = np.logspace(-1, 6, 22),
    inner_folds        = 3,

    # --- benchmark / null models ---------------------------------------
    ar_order_s         = 1.0,    # AR history length for the self-prediction benchmark
    n_shuffles_global  = 100,
    n_shuffles_pixel   = 100,
    min_shift_s        = 45.0,   # circular shifts must exceed signal autocorr timescale

    # --- decoding -------------------------------------------------------
    n_signal_pcs       = 25,     # PCA on pixels before decoding (fit inside train fold)
)

# ---------------------------------------------------------------------------
# NaN-aware helpers
# ---------------------------------------------------------------------------
def nan_gaussian_2d(frame, sigma, min_weight=0.35):
    """Edge/NaN-aware gaussian smoothing of a single 2-D frame."""
    if sigma <= 0:
        return frame.astype(float)
    m   = np.isfinite(frame).astype(float)
    f0  = np.where(np.isfinite(frame), frame, 0.0)
    num = gaussian_filter(f0, sigma, mode='nearest')
    den = gaussian_filter(m,  sigma, mode='nearest')
    with np.errstate(invalid='ignore', divide='ignore'):
        out = num / den
    out[den < min_weight] = np.nan
    return out


def nan_gaussian_stack(stack, sigma):
    """Apply nan_gaussian_2d frame-by-frame to a (T,H,W) stack."""
    if sigma <= 0:
        return stack.astype(float)
    out = np.empty(stack.shape, float)
    for t in range(stack.shape[0]):
        out[t] = nan_gaussian_2d(stack[t], sigma)
    return out


def rolling_quantile_baseline(x, win_samples, q=0.5):
    win = max(3, int(win_samples) | 1)
    return pd.Series(x).rolling(win, center=True, min_periods=1).quantile(q).to_numpy()


def shift_nan(x, k):
    """x[t-k]; k>0 pulls from the PAST. Out-of-range -> NaN (rows dropped later)."""
    out = np.full_like(x, np.nan, dtype=float)
    if k == 0:
        out[:] = x
    elif k > 0:
        out[k:] = x[:-k]
    else:
        out[:k] = x[-k:]
    return out


def savgol_safe(x, win_s, dt, deriv=0, poly=2):
    """Savitzky-Golay (optionally derivative) robust to NaNs and short windows."""
    x = np.asarray(x, float)
    n = max(poly + 2, int(round(win_s / dt)) | 1)
    n = min(n, (len(x) - 1) | 1)
    xi = pd.Series(x).interpolate(limit_direction='both').to_numpy()
    y  = savgol_filter(xi, n, poly, deriv=deriv, delta=dt, mode='interp')
    return np.where(np.isfinite(x), y, np.nan)


# ---------------------------------------------------------------------------
# Lag basis (raised cosines) + design construction
# ---------------------------------------------------------------------------
def raised_cosine_basis(lag_samples, n_basis):
    """Smooth, normalized, overlapping bumps tiling the lag axis."""
    lags = np.asarray(lag_samples, float)
    centers = np.linspace(lags.min(), lags.max(), n_basis)
    width = (centers[1] - centers[0]) * 2.0 if n_basis > 1 else max(lags.ptp(), 1.0)
    B = np.zeros((len(lags), n_basis))
    for j, c in enumerate(centers):
        d = (lags - c) * np.pi / width
        sel = np.abs(d) <= np.pi
        B[sel, j] = 0.5 * (1.0 + np.cos(d[sel]))
    B /= (B.sum(0, keepdims=True) + 1e-12)
    return B, centers


def project_onto_lag_basis(x, B, lag_samples):
    """Return (T, n_basis) temporal projections of feature x onto the lag basis."""
    T, nb = len(x), B.shape[1]
    out = np.full((T, nb), np.nan)
    for j in range(nb):
        acc   = np.zeros(T)
        valid = np.ones(T, bool)
        for k, L in enumerate(lag_samples):
            w = B[k, j]
            if w == 0.0:
                continue
            s = shift_nan(x, int(L))
            acc   += w * np.nan_to_num(s)
            valid &= np.isfinite(s)
        out[:, j] = np.where(valid, acc, np.nan)
    return out


def build_design(features, B, lag_samples):
    """features: dict name -> (T,) array. Returns X (T,F), column names, index maps."""
    cols, names, groups = [], [], {}
    for fname, x in features.items():
        P = project_onto_lag_basis(np.asarray(x, float), B, lag_samples)
        groups[fname] = list(range(len(names), len(names) + P.shape[1]))
        cols.append(P)
        names += [f'{fname}__b{j}' for j in range(P.shape[1])]
    return np.concatenate(cols, axis=1), names, groups


def ar_design(y, order_samples):
    """Autoregressive history design for a single target."""
    cols = [shift_nan(y, k) for k in range(1, order_samples + 1)]
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Blocked CV with embargo, multi-output ridge via one SVD
# ---------------------------------------------------------------------------
def blocked_folds(n, k, embargo):
    """Contiguous test blocks; training excludes an embargo margin around them."""
    idx = np.arange(n)
    bnds = np.linspace(0, n, k + 1).astype(int)
    folds = []
    for b0, b1 in zip(bnds[:-1], bnds[1:]):
        test = idx[b0:b1]
        keep = np.ones(n, bool)
        keep[max(0, b0 - embargo): min(n, b1 + embargo)] = False
        folds.append((idx[keep], test))
    return folds


def _ridge_paths(Xc, Yc, alphas):
    """Coefficients for every alpha from a single SVD. -> (n_alpha, F, P)"""
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    UtY = U.T @ Yc
    return np.stack([Vt.T @ ((s / (s**2 + a))[:, None] * UtY) for a in alphas])


def _r2(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if y_true.ndim == 1:
        y_true, y_pred = y_true[:, None], y_pred[:, None]
    ok  = np.isfinite(y_true) & np.isfinite(y_pred)
    out = np.full(y_true.shape[1], np.nan)
    for p in range(y_true.shape[1]):
        m = ok[:, p]
        if m.sum() < 10:
            continue
        yt, yp = y_true[m, p], y_pred[m, p]
        sst = np.sum((yt - yt.mean()) ** 2)
        out[p] = np.nan if sst <= 0 else 1.0 - np.sum((yt - yp) ** 2) / sst
    return out


def cv_ridge(X, Y, folds, alphas, inner_folds=3, embargo=0, fixed_alpha=None):
    """
    Blocked-CV ridge. Standardization and alpha selection use TRAIN data only.
    Y may be (T,) or (T,P). Returns pooled/per-fold R2, CV predictions, mean coefs.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    single = Y.ndim == 1
    if single:
        Y = Y[:, None]
    T, P = Y.shape

    Yhat   = np.full((T, P), np.nan)
    r2_fold, coefs, chosen = [], [], []

    for tr, te in folds:
        mtr = np.all(np.isfinite(X[tr]), 1) & np.all(np.isfinite(Y[tr]), 1)
        mte = np.all(np.isfinite(X[te]), 1)
        tr_i, te_i = tr[mtr], te[mte]
        if len(tr_i) < 30 or len(te_i) < 10:
            continue

        mu, sd = X[tr_i].mean(0), X[tr_i].std(0) + 1e-12
        ymu    = np.nanmean(Y[tr_i], 0)
        Xtr    = (X[tr_i] - mu) / sd
        Ytr    = np.nan_to_num(Y[tr_i] - ymu)
        Xte    = (X[te_i] - mu) / sd

        # --- inner blocked CV to pick a single shared alpha (stable, fast) ---
        if fixed_alpha is None:
            inner = blocked_folds(len(tr_i), inner_folds, embargo)
            sc = np.zeros(len(alphas))
            for itr, ite in inner:
                imu, isd = Xtr[itr].mean(0), Xtr[itr].std(0) + 1e-12
                Bp = _ridge_paths((Xtr[itr] - imu) / isd,
                                  Ytr[itr] - Ytr[itr].mean(0), alphas)
                for ai in range(len(alphas)):
                    pred = ((Xtr[ite] - imu) / isd) @ Bp[ai] + Ytr[itr].mean(0)
                    sc[ai] += np.nanmean(_r2(Ytr[ite], pred))
            a = alphas[int(np.argmax(sc))]
        else:
            a = float(fixed_alpha)
        chosen.append(a)

        Bhat = _ridge_paths(Xtr, Ytr, [a])[0]
        Yhat[te_i] = Xte @ Bhat + ymu
        r2_fold.append(_r2(Y[te_i], Yhat[te_i]))
        coefs.append(Bhat)

    r2_fold = np.array(r2_fold) if r2_fold else np.full((1, P), np.nan)
    res = dict(
        r2_pooled = _r2(Y, Yhat),
        r2_folds  = r2_fold,
        r2_mean   = np.nanmean(r2_fold, 0),
        r2_sem    = np.nanstd(r2_fold, 0, ddof=1) / max(1, np.sqrt(len(r2_fold))),
        y_pred    = Yhat[:, 0] if single else Yhat,
        coefs     = np.nanmean(coefs, 0) if coefs else None,
        coefs_folds = np.array(coefs) if coefs else None,
        alphas    = np.array(chosen),
    )
    return res


def circshift_rows(X, k):
    return np.roll(X, k, axis=0)


def bh_fdr(p):
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    order = np.argsort(pv)
    n = len(pv)
    qv = np.empty(n)
    qv[order] = np.minimum.accumulate((pv[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    q[ok] = np.clip(qv, 0, 1)
    return q


print('8.0 utilities loaded')


# In[ ]:


# ===========================================================================
# 8.0b  FIXED masking + non-eroding spatial smoothing
#       Replaces nan_gaussian_2d / nan_gaussian_stack from cell 8.0.
# ===========================================================================
from scipy.ndimage import binary_fill_holes, binary_closing, binary_dilation

CFG.update(
    mask_z_reduce      = 'any',   # 'any' is the ONLY choice consistent with a z-MIP
    min_finite_frac_pre= 0.50,    # support definition, computed on RAW data
    min_finite_frac    = 0.50,    # final check, AFTER temporal gap-filling
    fill_gap_s         = 3.0,     # interpolate interior temporal gaps up to this long
    mask_close_px      = 1,       # morphological closing to seal 1-px pinholes
    mask_fill_holes    = True,
)


def reduce_valid_mask_to_hw(vm, T, Z, H, W, z_reduce='any', min_time_frac=0.50):
    """
    Collapse proc.valid_mask (any of (H,W)/(Z,H,W)/(T,H,W)/(T,Z,H,W)) to (H,W).

    z_reduce='any'  -> a column is usable if ANY z-plane is valid.
                       This is the correct reduction for a MAX projection over z:
                       nanmax needs exactly one finite plane.
    z_reduce='mean' -> majority vote over z (the old, overly strict behavior);
                       kept only for the side-by-side diagnostic.
    """
    vm = np.asarray(vm)
    b = np.isfinite(vm) & (np.nan_to_num(vm, nan=0.0) > 0.5) if vm.dtype.kind == 'f' \
        else vm.astype(bool)

    def collapse_z(x, axis):
        return x.any(axis=axis) if z_reduce == 'any' else (x.mean(axis=axis) > 0.5)

    if b.ndim == 2:                                   # (H,W)
        return b
    if b.ndim == 4:                                   # (T,Z,H,W)
        m_t = collapse_z(b[:T], 1)                    # -> (T,H,W)
        return m_t.mean(0) >= min_time_frac
    if b.ndim == 3:
        if b.shape[0] == Z and Z != T:                # (Z,H,W)
            return collapse_z(b, 0)
        if b.shape[0] == T:                           # (T,H,W)
            return b[:T].mean(0) >= min_time_frac
        return collapse_z(b, 0)                       # ambiguous -> treat axis0 as z
    raise ValueError(f'unhandled valid_mask ndim={b.ndim}, shape={b.shape}')


def nan_gaussian_2d_in_support(frame, sigma, support):
    """
    NaN-aware gaussian smoothing that CANNOT erode.

    Output is defined on exactly `support`: every support pixel with at least one
    finite neighbour inside the kernel receives a value. There is no min_weight
    cutoff, so the mask footprint is invariant to sigma.
    """
    if sigma <= 0:
        return np.where(support, frame.astype(float), np.nan)
    m  = (np.isfinite(frame) & support).astype(float)
    f0 = np.where(m > 0, np.nan_to_num(frame, nan=0.0), 0.0)
    # 'constant'/cval=0 on BOTH numerator and denominator -> correct normalization
    num = gaussian_filter(f0, sigma, mode='constant', cval=0.0)
    den = gaussian_filter(m,  sigma, mode='constant', cval=0.0)
    out = np.full(frame.shape, np.nan, float)
    ok  = den > 1e-8
    out[ok] = num[ok] / den[ok]
    out[~support] = np.nan          # footprint fixed by support, never by smoothing
    return out


def smooth_stack_in_support(stack, sigma, support):
    out = np.empty(stack.shape, float)
    for t in range(stack.shape[0]):
        out[t] = nan_gaussian_2d_in_support(stack[t], sigma, support)
    return out


def fill_time_gaps(Y, max_gap_samples):
    """
    Linearly interpolate short INTERIOR temporal gaps per pixel, then limited
    edge fill. Recovers pixels that would otherwise be discarded for a handful
    of dropped frames -- far preferable to deleting the pixel entirely.
    """
    if max_gap_samples < 1:
        return Y
    df = pd.DataFrame(Y)
    df = df.interpolate(axis=0, method='linear', limit=int(max_gap_samples),
                        limit_area='inside')
    df = df.ffill(axis=0, limit=int(max_gap_samples)) \
           .bfill(axis=0, limit=int(max_gap_samples))
    return df.to_numpy()


def tidy_mask(mask, close_px=1, fill_holes=True):
    """Seal pinholes/interior holes without changing the outer boundary."""
    m = mask.copy()
    if close_px and close_px > 0:
        k = np.ones((2 * close_px + 1, 2 * close_px + 1), bool)
        m = binary_closing(m, structure=k)
    if fill_holes:
        m = binary_fill_holes(m)
    return m & (mask | binary_dilation(mask, iterations=max(1, close_px)))


print('8.0b  fixed mask/smoothing helpers loaded')


# In[ ]:


beh.pumping_rate_confocal


# In[ ]:


# ===========================================================================
# 8.1  z-MIP -> support-preserving smoothing, masking, detrending  [FIXED]
# ===========================================================================

# ---- 0. behavior --------------------------------------
from nir.aggregate import load_behavior
nir_dir = os.path.join(out_dir, 'nir')
beh = load_behavior(os.path.join(nir_dir, 'nir_rez.h5'),
                    os.path.join(nir_dir, 'sync_results.h5'),
                    os.path.join(nir_dir, 'nir_params.json'),
                    pumps_path=os.path.join(nir_dir, 'pumps.csv'))
encounter_json = os.path.join(out_dir, 'qc', 'encounter.json')
with open(encounter_json, 'r') as file:
    encounter = json.load(file)
encounter_vol = encounter_frame = encounter['confocal_volume']
encounter_time_s = encounter['confocal_time_s']

# ---- 1. z-MIP (no smoothing yet) ----------------------------------------
with np.errstate(all='ignore'):
    mipTHW_raw = np.nanmax(proc.dRR0_filtered, axis=1).astype(float)     # (T,H,W)
Tfull, H, W = mipTHW_raw.shape
Zn = proc.dRR0_filtered.shape[1]

T = int(min(Tfull, len(beh.velocity_confocal), len(beh.reversals_confocal),
            len(beh.angle_matrix_confocal), len(beh.confocal_time)))
mipTHW_raw = mipTHW_raw[:T]
print(f'z-MIP (T,H,W) = {mipTHW_raw.shape} | Z = {Zn} | aligned T = {T}')

# ---- 2. define the SUPPORT from raw data, before any smoothing ----------
finite_frac_raw = np.isfinite(mipTHW_raw).mean(0)                        # (H,W)
data_support    = finite_frac_raw >= CFG['min_finite_frac_pre']

# ---- 3. pipeline valid_mask, reduced over z with ANY (MIP-consistent) ---
vm = getattr(proc, 'valid_mask', None)
vm_any = vm_majority = None
if vm is not None:
    vm_any = reduce_valid_mask_to_hw(vm, T, Zn, H, W, z_reduce='any',
                                     min_time_frac=CFG['min_finite_frac_pre'])
    vm_majority = reduce_valid_mask_to_hw(vm, T, Zn, H, W, z_reduce='mean',
                                          min_time_frac=CFG['min_finite_frac_pre'])
    print(f'valid_mask shape {np.asarray(vm).shape} -> (H,W): '
          f'ANY-over-z keeps {vm_any.sum()} px, '
          f'majority-over-z keeps {vm_majority.sum()} px  '
          f'({vm_any.sum() - vm_majority.sum()} px recovered by the fix)')
    support = data_support & vm_any
else:
    support = data_support.copy()

support = tidy_mask(support, CFG['mask_close_px'], CFG['mask_fill_holes'])
support &= data_support | binary_dilation(data_support, iterations=1)
print(f'support: {support.sum()} px ({100*support.sum()/(H*W):.1f}% of FOV)')

# ---- 4. smooth WITHIN the support -- footprint cannot shrink ------------
mipTHW = smooth_stack_in_support(mipTHW_raw, CFG['spatial_sigma_px'], support)
shrink = support.sum() - np.isfinite(mipTHW).any(0).sum()
print(f'pixels lost to smoothing: {shrink}   <-- must be 0')

# ---- 5. time base -------------------------------------------------------
t_conf = np.asarray(beh.confocal_time[:T], float)
t_rel0 = t_conf - t_conf[0]
dt     = float(np.nanmedian(np.diff(t_rel0)))
fps_b  = 1.0 / dt
print(f'dt = {dt:.3f} s ({fps_b:.2f} Hz)')

# ---- 6. pixel matrix, gap-fill, THEN final validity test ---------------
Ypix_pre = mipTHW[:, support]                                            # (T, n_support)
Ypix_pre = fill_time_gaps(Ypix_pre, int(round(CFG['fill_gap_s'] / dt)))

col_finite = np.isfinite(Ypix_pre).mean(0)
col_std    = np.nanstd(Ypix_pre, 0)
col_keep   = (col_finite >= CFG['min_finite_frac']) & np.isfinite(col_std) & (col_std > 0)

pix_mask = np.zeros((H, W), bool)
sup_idx  = np.flatnonzero(support.ravel())
pix_mask.ravel()[sup_idx[col_keep]] = True

n_pix    = int(pix_mask.sum())
Ypix_raw = Ypix_pre[:, col_keep]
print(f'final valid pixels: {n_pix} / {H*W} ({100*n_pix/(H*W):.1f}%)  '
      f'| dropped from support: {support.sum() - n_pix}')

if CFG['temporal_sigma_s'] > 0:
    sg = CFG['temporal_sigma_s'] / dt
    Ypix_raw = np.column_stack([
        gaussian_filter1d(pd.Series(Ypix_raw[:, i])
                          .interpolate(limit_direction='both').to_numpy(),
                          sg, mode='nearest')
        for i in range(Ypix_raw.shape[1])])

# ---- 7. detrend ---------------------------------------------------------
win = int(round(CFG['detrend_win_s'] / dt))
if CFG['detrend']:
    base_pix = np.column_stack([
        rolling_quantile_baseline(Ypix_raw[:, i], win, CFG['detrend_quantile'])
        for i in range(Ypix_raw.shape[1])])
    Ypix = Ypix_raw - base_pix
else:
    base_pix, Ypix = np.zeros_like(Ypix_raw), Ypix_raw.copy()

g_raw   = np.nanmean(Ypix_raw, 1)
g_base  = rolling_quantile_baseline(g_raw, win, CFG['detrend_quantile'])
g_det   = g_raw - g_base
g_deriv = savgol_safe(g_det, 3.0, dt, deriv=1)

# ---- 8. behavior feature bank (unchanged) ------------------------------
vel  = np.asarray(beh.velocity_confocal[:T], float)
revs = np.asarray(beh.reversals_confocal[:T], float)
ang  = np.asarray(beh.angle_matrix_confocal[:T], float)
pump = np.asarray(beh.pumping_rate_confocal[:T], float)

speed     = np.abs(vel)
acc       = savgol_safe(vel, 3.0, dt, deriv=1)
head      = np.nanmean(ang[:, :10], 1)
curv      = np.nanmean(np.abs(ang), 1)
head_av   = np.abs(savgol_safe(head, 2.0, dt, deriv=1))
rev_state = (revs > 0.2).astype(float)

ang_f = pd.DataFrame(np.where(np.isfinite(ang), ang, np.nan)) \
          .interpolate(limit_direction='both').to_numpy()
ang_c = ang_f - ang_f.mean(0, keepdims=True)
Uw, Sw, Vtw = np.linalg.svd(ang_c, full_matrices=False)
post_pcs = Uw[:, :CFG['n_posture_pcs']] * Sw[:CFG['n_posture_pcs']]
print('posture PC var explained:',
      np.round((Sw**2 / np.sum(Sw**2))[:CFG['n_posture_pcs']] * 100, 1), '%')

FEATURES = {'velocity': vel, 'speed': speed, 'accel': acc, 'reversal': rev_state,
            'head_angle': head, 'head_angspd': head_av, 'mean_curv': curv, 'pumping': pump}
for i in range(CFG['n_posture_pcs']):
    FEATURES[f'postPC{i+1}'] = post_pcs[:, i]

enc_idx  = int(min(encounter_frame, T - 1))
win_mask = np.zeros(T, bool); win_mask[enc_idx:] = True
print(f'analysis window: {win_mask.sum()} / {T} frames from encounter onward')

pix_std = np.full((H, W), np.nan)
pix_std[pix_mask] = np.nanstd(Ypix_raw, 0)


# ================== FIGURE 8.1a : MASK PROVENANCE =========================
ref = np.nanmean(proc.rfp_ref, axis=0)
cm_b = plt.cm.viridis.copy(); cm_b.set_bad('black')

stages = [('FOV',                 np.ones((H, W), bool)),
          ('data support\n(finite frac ≥ pre)', data_support)]
if vm_majority is not None:
    stages += [('valid_mask\nMAJORITY over z (OLD)', vm_majority),
               ('valid_mask\nANY over z (FIXED)',    vm_any)]
stages += [('support\n(data & ANY, tidied)', support),
           ('FINAL pix_mask\n(after gap-fill)', pix_mask)]

fig = plt.figure(figsize=(16, 8))
gs = GridSpec(2, len(stages), figure=fig, height_ratios=[1, 0.9],
              hspace=0.35, wspace=0.15)

for i, (nm, m) in enumerate(stages):
    ax = fig.add_subplot(gs[0, i])
    ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5),
              vmax=np.nanpercentile(ref, 99))
    ax.imshow(np.ma.masked_where(~m, np.ones_like(ref)), cmap='autumn',
              alpha=0.45, vmin=0, vmax=1)
    ax.contour(m.astype(float), levels=[0.5], colors='#41AF5B', linewidths=1.2)
    ax.set_title(f'{nm}\n{m.sum()} px ({100*m.sum()/(H*W):.1f}%)', fontsize=9)
    ax.axis('off')

ax = fig.add_subplot(gs[1, :2])
names = [s[0].replace('\n', ' ') for s in stages]
cnts  = [s[1].sum() for s in stages]
bars = ax.bar(range(len(cnts)), cnts,
              color=['0.7', '#2C7FB8', 'crimson', '#41AF5B', '#E2711D', 'purple'][:len(cnts)])
for b, c in zip(bars, cnts):
    ax.text(b.get_x() + b.get_width()/2, c, f'{c}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=25, ha='right', fontsize=7)
ax.set_ylabel('pixels retained'); ax.set_title('mask attrition by stage', fontsize=10)

ax = fig.add_subplot(gs[1, 2])
im = ax.imshow(np.where(support, finite_frac_raw, np.nan), cmap=cm_b, vmin=0, vmax=1)
ax.set_title('finite-frame fraction\n(RAW, inside support)', fontsize=9); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 3])
im = ax.imshow(pix_std, cmap='magma'); ax.axis('off')
ax.set_title('per-pixel SD of ΔR/R\n(now matches mask)', fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 4:])
lost = support & ~pix_mask
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ax.imshow(np.ma.masked_where(~lost, np.ones_like(ref)), cmap='cool', alpha=0.9)
ax.set_title(f'pixels still dropped after gap-fill: {lost.sum()}\n'
             f'(should be few & scattered, not a rim)', fontsize=9)
ax.axis('off')

fig.suptitle('8.1a  Mask provenance — where pixels are lost, stage by stage',
             fontweight='bold')
plt.show()


# ================== FIGURE 8.1b : signals / QC (as before) ================
def acf(x, nlag):
    x = np.nan_to_num(np.asarray(x, float) - np.nanmean(x))
    a = np.correlate(x, x, 'full')[len(x) - 1:]
    return a[:nlag] / a[0]

fig = plt.figure(figsize=(15, 8))
gs  = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 1.1], hspace=0.5, wspace=0.3)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ax.contour(pix_mask.astype(float), levels=[0.5], colors='#41AF5B', linewidths=1.4)
ax.set_title(f'anatomy + final mask ({n_pix} px)'); ax.axis('off')

ax = fig.add_subplot(gs[0, 1])
im = ax.imshow(pix_std, cmap='magma'); ax.axis('off'); ax.set_title('per-pixel SD of ΔR/R')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[0, 2])
snap = np.where(pix_mask, mipTHW[min(enc_idx + int(20/dt), T-1)], np.nan)
v = np.nanpercentile(np.abs(snap[np.isfinite(snap)]), 98)
cmd = plt.cm.RdBu_r.copy(); cmd.set_bad('black')
im = ax.imshow(snap, cmap=cmd, vmin=-v, vmax=v); ax.axis('off')
ax.set_title('example smoothed frame\n(+20 s post-encounter)')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, :])
ax.plot(t_rel0, g_raw, color='0.4', lw=1, label='z-MIP mean (raw)')
ax.plot(t_rel0, g_base, color='crimson', lw=1.6,
        label=f'rolling q{CFG["detrend_quantile"]} baseline ({CFG["detrend_win_s"]:.0f}s)')
ax.axvline(t_rel0[enc_idx], color='k', ls='--', label='encounter')
ax.set_ylabel('ΔR/R'); ax.legend(fontsize=8, ncol=3); ax.set_title('drift removal')

ax = fig.add_subplot(gs[2, :2])
ax.plot(t_rel0, g_det, color='#41AF5B', lw=1.2, label='detrended signal')
sc = np.nanstd(g_det) / (np.nanstd(g_deriv) + 1e-12)
ax.plot(t_rel0, g_deriv * sc, color='purple', lw=0.9, alpha=0.7, label='d/dt (scaled)')
ax.axvline(t_rel0[enc_idx], color='k', ls='--'); ax.axhline(0, color='k', lw=0.6)
ax.set_xlabel('time (s)'); ax.set_ylabel('ΔR/R'); ax.legend(fontsize=8)
ax.set_title('modeling targets')

nlag = int(120 / dt)
ax = fig.add_subplot(gs[2, 2])
ax.plot(np.arange(nlag)*dt, acf(g_det, nlag), color='#41AF5B', label='signal')
ax.plot(np.arange(nlag)*dt, acf(vel, nlag), color='navy', label='velocity')
ax.axhline(0, color='k', lw=0.6)
ax.axvline(CFG['embargo_s'], color='orange', ls=':', label='CV embargo')
ax.axvline(CFG['min_shift_s'], color='red', ls=':', label='min circshift')
ax.set_xlabel('lag (s)'); ax.set_ylabel('ACF'); ax.legend(fontsize=7)
ax.set_title('autocorrelation (why blocked CV)')

fig.suptitle('8.1b  Preprocessing / QC', fontweight='bold')
plt.show()


# In[ ]:


# ===========================================================================
# 8.2  Lag basis, design matrix, collinearity diagnostics
# ===========================================================================
lag_samples = np.arange(int(round(CFG['lag_min_s'] / dt)),
                        int(round(CFG['lag_max_s'] / dt)) + 1)
lag_times   = lag_samples * dt
Bbasis, bcenters = raised_cosine_basis(lag_samples, CFG['n_lag_basis'])

Xbeh, beh_names, beh_groups = build_design(FEATURES, Bbasis, lag_samples)
print(f'design matrix: {Xbeh.shape[0]} x {Xbeh.shape[1]} '
      f'({len(FEATURES)} features x {CFG["n_lag_basis"]} basis fns)')

ar_order = int(round(CFG['ar_order_s'] / dt))
Xar_g    = ar_design(g_det, ar_order)

# rows usable in every model, restricted to the on-food window
row_ok = (np.all(np.isfinite(Xbeh), 1) & np.all(np.isfinite(Xar_g), 1)
          & np.isfinite(g_det) & np.isfinite(g_deriv) & win_mask)
rows   = np.flatnonzero(row_ok)
n_used = len(rows)
print(f'usable rows: {n_used} ({n_used*dt:.0f} s)')

Xb    = Xbeh[rows]
Xa    = Xar_g[rows]
Xab   = np.hstack([Xa, Xb])
y_sig = g_det[rows]
y_der = g_deriv[rows]
Ypx   = Ypix[rows]
t_ax  = t_rel0[rows] - t_rel0[enc_idx]

folds    = blocked_folds(n_used, CFG['n_folds'], int(round(CFG['embargo_s'] / dt)))
emb_samp = int(round(CFG['embargo_s'] / dt))

# =========================== FIGURE 8.2 ====================================
fig = plt.figure(figsize=(15, 8))
gs  = GridSpec(2, 3, figure=fig, width_ratios=[1, 1.6, 1], hspace=0.4, wspace=0.3)

ax = fig.add_subplot(gs[0, 0])
for j in range(Bbasis.shape[1]):
    ax.plot(lag_times, Bbasis[:, j], lw=1.6)
ax.axvline(0, color='k', ls='--', lw=0.8)
ax.set_xlabel('lag (s)  [+ = behavior leads]'); ax.set_ylabel('weight')
ax.set_title(f'raised-cosine lag basis (n={CFG["n_lag_basis"]})')

ax = fig.add_subplot(gs[0, 1])
Xz = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-12)
im = ax.imshow(Xz.T, aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3,
               extent=[t_ax[0], t_ax[-1], Xb.shape[1], 0])
for f, idxs in beh_groups.items():
    ax.axhline(idxs[0], color='k', lw=0.5)
    ax.text(t_ax[0] - 0.02 * (t_ax[-1] - t_ax[0]), np.mean(idxs), f,
            ha='right', va='center', fontsize=7)
ax.set_xlabel('time from encounter (s)'); ax.set_yticks([])
ax.set_title('design matrix (z-scored)')
plt.colorbar(im, ax=ax, fraction=0.03)

ax = fig.add_subplot(gs[0, 2])
Fz = np.column_stack([FEATURES[k][rows] for k in FEATURES])
Fz = (Fz - np.nanmean(Fz, 0)) / (np.nanstd(Fz, 0) + 1e-12)
C  = np.corrcoef(np.nan_to_num(Fz).T)
im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES))); ax.set_yticks(range(len(FEATURES)))
ax.set_xticklabels(FEATURES.keys(), rotation=90, fontsize=7)
ax.set_yticklabels(FEATURES.keys(), fontsize=7)
ax.set_title('feature collinearity\n(why ridge)')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, :2])
for k in ['velocity', 'speed', 'head_angle', 'mean_curv']:
    v = FEATURES[k][rows]
    ax.plot(t_ax, (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12), lw=0.9, label=k, alpha=0.8)
ax.plot(t_ax, (y_sig - y_sig.mean()) / y_sig.std(), color='k', lw=1.8, label='5-HT (detrended)')
ax.fill_between(t_ax, 0, 1, where=rev_state[rows] > 0, transform=ax.get_xaxis_transform(),
                color='gray', alpha=0.25, lw=0)
ax.axvline(0, color='k', ls='--')
ax.set_xlabel('time from encounter (s)'); ax.set_ylabel('z'); ax.legend(fontsize=7, ncol=5)
ax.set_title('behavior features vs signal (gray = reversals)')

ax = fig.add_subplot(gs[1, 2])
for i, (tr, te) in enumerate(folds):
    ax.plot(te, np.full(len(te), i), '|', color='crimson', ms=4)
    ax.plot(tr, np.full(len(tr), i), '|', color='0.75', ms=4)
ax.set_xlabel('sample'); ax.set_ylabel('fold')
ax.set_title(f'blocked CV, {CFG["embargo_s"]:.0f}s embargo\n(red=test, gray=train)')

fig.suptitle('8.2  Design matrix and cross-validation scheme', fontweight='bold')
plt.show()


# In[ ]:


# ===========================================================================
# 8.3  Global-signal encoding models + variance partitioning + kernels
# ===========================================================================
A, IF, EMB = CFG['alphas'], CFG['inner_folds'], emb_samp

models = {}
print('fitting global models ...')
models[('signal', 'behavior')]   = cv_ridge(Xb,  y_sig, folds, A, IF, EMB)
models[('signal', 'AR')]         = cv_ridge(Xa,  y_sig, folds, A, IF, EMB)
models[('signal', 'AR+behavior')]= cv_ridge(Xab, y_sig, folds, A, IF, EMB)
models[('dsignal', 'behavior')]  = cv_ridge(Xb,  y_der, folds, A, IF, EMB)
models[('dsignal', 'AR')]        = cv_ridge(ar_design(g_deriv, ar_order)[rows],
                                            y_der, folds, A, IF, EMB)

for (tgt, mdl), r in models.items():
    print(f'  {tgt:8s} | {mdl:12s} R2 = {r["r2_mean"][0]:+.4f} '
          f'± {r["r2_sem"][0]:.4f} (pooled {r["r2_pooled"][0]:+.4f})')

dR2_unique = (models[('signal','AR+behavior')]['r2_mean'][0]
              - models[('signal','AR')]['r2_mean'][0])
print(f'\nUNIQUE behavior contribution (AR+beh − AR): ΔR² = {dR2_unique:+.4f}')

# ---- circular-shift null for behavior-only models -----------------------
def shift_null(Xdesign, y, n_sh, fixed_alpha):
    lo = int(round(CFG['min_shift_s'] / dt))
    hi = len(y) - lo
    out = np.empty(n_sh)
    for i in tqdm(range(n_sh), desc='shift null', leave=False):
        k = int(RNG.integers(lo, hi))
        out[i] = cv_ridge(circshift_rows(Xdesign, k), y, folds, [fixed_alpha],
                          fixed_alpha=fixed_alpha, embargo=EMB)['r2_mean'][0]
    return out

a_sig = float(np.median(models[('signal','behavior')]['alphas']))
a_der = float(np.median(models[('dsignal','behavior')]['alphas']))
null_sig = shift_null(Xb, y_sig, CFG['n_shuffles_global'], a_sig)
null_der = shift_null(Xb, y_der, CFG['n_shuffles_global'], a_der)

def emp_p(obs, null):
    return (1 + np.sum(null >= obs)) / (1 + len(null))

obs_sig = models[('signal','behavior')]['r2_mean'][0]
obs_der = models[('dsignal','behavior')]['r2_mean'][0]
p_sig, p_der = emp_p(obs_sig, null_sig), emp_p(obs_der, null_der)
z_sig = (obs_sig - null_sig.mean()) / (null_sig.std() + 1e-12)
z_der = (obs_der - null_der.mean()) / (null_der.std() + 1e-12)
print(f'signal : R2={obs_sig:+.4f}  p_shift={p_sig:.4g}  z={z_sig:+.2f}')
print(f'dsignal: R2={obs_der:+.4f}  p_shift={p_der:.4g}  z={z_der:+.2f}')

# ---- single-feature and leave-one-feature-out contributions ------------
solo, loo = {}, {}
for f, idxs in beh_groups.items():
    solo[f] = cv_ridge(Xb[:, idxs], y_sig, folds, A, IF, EMB)['r2_mean'][0]
    keep = [c for c in range(Xb.shape[1]) if c not in idxs]
    loo[f] = obs_sig - cv_ridge(Xb[:, keep], y_sig, folds, A, IF, EMB)['r2_mean'][0]

# ---- kernels: coefficient folds -> time-domain filters with CI ---------
def kernels_from_coefs(res, groups, B):
    out = {}
    for f, idxs in groups.items():
        # coefs_folds: (n_fold, F, 1) -> per-fold kernel over lag axis
        cf = res['coefs_folds'][:, idxs, 0]                  # (n_fold, n_basis)
        K  = cf @ B.T                                        # (n_fold, n_lag)
        out[f] = (K.mean(0), K.std(0, ddof=1) / np.sqrt(K.shape[0]), K)
    return out

kern = kernels_from_coefs(models[('signal','behavior')], beh_groups, Bbasis)

# =========================== FIGURE 8.3a : predictions ====================
res_b  = models[('signal','behavior')]
res_ab = models[('signal','AR+behavior')]
resid  = y_sig - res_b['y_pred']

fig = plt.figure(figsize=(15, 10))
gs  = GridSpec(4, 3, figure=fig, height_ratios=[1.2, 1.2, 1, 1], hspace=0.55, wspace=0.32)

ax = fig.add_subplot(gs[0, :])
ax.plot(t_ax, y_sig, color='k', lw=1.4, label='measured (detrended)')
ax.plot(t_ax, res_b['y_pred'], color='#E2711D', lw=1.4,
        label=f'behavior model, held-out (R²={obs_sig:.3f})')
for tr, te in folds:
    ax.axvline(t_ax[te[0]], color='0.85', lw=0.8, zorder=0)
ax.fill_between(t_ax, 0, 1, where=rev_state[rows] > 0, transform=ax.get_xaxis_transform(),
                color='gray', alpha=0.2, lw=0)
ax.axvline(0, color='k', ls='--')
ax.set_ylabel('ΔR/R'); ax.legend(fontsize=9, ncol=2)
ax.set_title('Cross-validated prediction from behavior alone (all frames held out)')

ax = fig.add_subplot(gs[1, :])
ax.plot(t_ax, y_sig, color='k', lw=1.4, label='measured')
ax.plot(t_ax, res_ab['y_pred'], color='#2C7FB8', lw=1.3,
        label=f'AR+behavior (R²={res_ab["r2_mean"][0]:.3f})')
ax.plot(t_ax, models[('signal','AR')]['y_pred'], color='crimson', lw=1.0, alpha=0.8,
        label=f'AR only (R²={models[("signal","AR")]["r2_mean"][0]:.3f})')
ax.axvline(0, color='k', ls='--')
ax.set_xlabel('time from encounter (s)'); ax.set_ylabel('ΔR/R'); ax.legend(fontsize=9, ncol=3)
ax.set_title('Benchmark: does behavior add anything beyond the signal’s own past?')

ax = fig.add_subplot(gs[2, 0])
ok = np.isfinite(res_b['y_pred'])
ax.scatter(res_b['y_pred'][ok], y_sig[ok], s=6, alpha=0.3, c=t_ax[ok], cmap='viridis')
lims = [min(np.nanmin(res_b['y_pred']), y_sig.min()), max(np.nanmax(res_b['y_pred']), y_sig.max())]
ax.plot(lims, lims, 'k--', lw=1)
r = stats.pearsonr(res_b['y_pred'][ok], y_sig[ok])[0]
ax.set_xlabel('predicted'); ax.set_ylabel('measured'); ax.set_title(f'held-out r={r:.2f}')

ax = fig.add_subplot(gs[2, 1])
w = 0.35
xs = np.arange(len(folds))
ax.bar(xs - w/2, res_b['r2_folds'][:, 0], w, label='behavior', color='#E2711D')
ax.bar(xs + w/2, res_ab['r2_folds'][:, 0] - models[('signal','AR')]['r2_folds'][:, 0], w,
       label='beh. unique (Δ vs AR)', color='#2C7FB8')
ax.axhline(0, color='k', lw=0.8)
ax.set_xlabel('fold'); ax.set_ylabel('R²'); ax.legend(fontsize=8)
ax.set_title('per-fold stability')

ax = fig.add_subplot(gs[2, 2])
nl = int(60 / dt)
ax.plot(np.arange(nl) * dt, acf(y_sig, nl), color='k', label='signal')
ax.plot(np.arange(nl) * dt, acf(resid, nl), color='#E2711D', label='residual')
ax.axhline(0, color='k', lw=0.6)
ax.set_xlabel('lag (s)'); ax.set_ylabel('ACF'); ax.legend(fontsize=8)
ax.set_title('residual structure')

ax = fig.add_subplot(gs[3, 0])
for nl_, ob, lab, c in [(null_sig, obs_sig, 'signal', '#41AF5B'),
                        (null_der, obs_der, 'd/dt signal', 'purple')]:
    ax.hist(nl_, bins=30, alpha=0.5, color=c, label=f'{lab} null')
    ax.axvline(ob, color=c, lw=2.5)
ax.set_xlabel('CV R² (circular-shift null)'); ax.set_ylabel('count')
ax.legend(fontsize=7)
ax.set_title(f'shift test: p={p_sig:.3g} / {p_der:.3g}')

ax = fig.add_subplot(gs[3, 1])
ks = sorted(solo, key=lambda k: solo[k])
ax.barh(range(len(ks)), [solo[k] for k in ks], color='#41AF5B')
ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=7)
ax.axvline(0, color='k', lw=0.8); ax.set_xlabel('CV R² (feature alone)')
ax.set_title('single-feature models')

ax = fig.add_subplot(gs[3, 2])
ks = sorted(loo, key=lambda k: loo[k])
ax.barh(range(len(ks)), [loo[k] for k in ks], color='#E2711D')
ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=7)
ax.axvline(0, color='k', lw=0.8); ax.set_xlabel('ΔR² when removed')
ax.set_title('unique contribution (LOO)')

fig.suptitle('8.3a  Global encoding model: prediction and validation', fontweight='bold')
plt.show()

# =========================== FIGURE 8.3b : kernels ========================
ncol = 4
nrow = int(np.ceil(len(kern) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), sharex=True)
axes = np.atleast_1d(axes).ravel()
for i, (f, (m, s, _)) in enumerate(kern.items()):
    ax = axes[i]
    ax.plot(lag_times, m, color='#2C7FB8', lw=2)
    ax.fill_between(lag_times, m - 2*s, m + 2*s, color='#2C7FB8', alpha=0.25)
    ax.axhline(0, color='k', lw=0.7); ax.axvline(0, color='k', ls='--', lw=0.8)
    pk = lag_times[np.nanargmax(np.abs(m))]
    ax.axvline(pk, color='crimson', ls=':', lw=1.2)
    ax.set_title(f'{f}  (peak {pk:+.1f}s)', fontsize=10)
    if i % ncol == 0: ax.set_ylabel('weight')
for j in range(len(kern), len(axes)): axes[j].axis('off')
for ax in axes[-ncol:]: ax.set_xlabel('lag (s)   [+ = behavior leads signal]')
fig.suptitle('8.3b  Temporal kernels ± 2 SEM across folds  '
             '(multivariate ⇒ confounds between features removed)', fontweight='bold')
plt.tight_layout()
plt.show()


# In[ ]:


# ===========================================================================
# 8.4  Pixelwise encoding: R2 map, FDR significance, kernel amplitude / lag maps
# ===========================================================================
print(f'pixelwise ridge on {Ypx.shape[1]} pixels ...')
Ypx_ok = np.where(np.isfinite(Ypx), Ypx, np.nan)
col_ok = np.isfinite(Ypx_ok).all(0)
Ypx_fit = Ypx_ok[:, col_ok]

res_px = cv_ridge(Xb, Ypx_fit, folds, A, IF, EMB)
a_px   = float(np.median(res_px['alphas']))
r2_px  = res_px['r2_mean']
print(f'pixel R2: median {np.nanmedian(r2_px):+.4f}, '
      f'95th pct {np.nanpercentile(r2_px, 95):+.4f}, max {np.nanmax(r2_px):+.4f}')

# --- circular-shift null per pixel (fixed alpha for tractability) --------
null_px = np.empty((CFG['n_shuffles_pixel'], Ypx_fit.shape[1]))
lo, hi = int(round(CFG['min_shift_s'] / dt)), len(y_sig) - int(round(CFG['min_shift_s'] / dt))
for i in tqdm(range(CFG['n_shuffles_pixel']), desc='pixel null'):
    k = int(RNG.integers(lo, hi))
    null_px[i] = cv_ridge(circshift_rows(Xb, k), Ypx_fit, folds, [a_px],
                          fixed_alpha=a_px, embargo=EMB)['r2_mean']

p_px = (1 + np.sum(null_px >= r2_px[None, :], 0)) / (1 + CFG['n_shuffles_pixel'])
q_px = bh_fdr(p_px)
sig_px = q_px < 0.05
print(f'pixels significant at FDR<0.05: {sig_px.sum()} / {len(q_px)} '
      f'({100*sig_px.mean():.1f}%)')

# --- kernel amplitude / peak-lag maps for a chosen feature --------------
FEAT_MAP = 'velocity'
idxs = beh_groups[FEAT_MAP]
Kpx  = (res_px['coefs'][idxs, :].T @ Bbasis.T)        # (n_pix, n_lag)
amp_px = Kpx[np.arange(Kpx.shape[0]), np.nanargmax(np.abs(Kpx), 1)]
lagpk_px = lag_times[np.nanargmax(np.abs(Kpx), 1)]

def to_map(vec, mask, cols):
    """Scatter a per-valid-pixel vector back into an (H,W) image."""
    full = np.full(int(mask.sum()), np.nan)
    full[cols] = vec
    img = np.full(mask.shape, np.nan)
    img[mask] = full
    return img

r2_map   = to_map(r2_px, pix_mask, col_ok)
q_map    = to_map(q_px, pix_mask, col_ok)
amp_map  = to_map(amp_px, pix_mask, col_ok)
lag_map  = to_map(np.where(sig_px, lagpk_px, np.nan), pix_mask, col_ok)
sig_mask = to_map(sig_px.astype(float), pix_mask, col_ok)

cm_r2  = plt.cm.magma.copy();   cm_r2.set_bad('black')
cm_div = plt.cm.RdBu_r.copy();  cm_div.set_bad('black')
try:
    cm_lag = CUSTOM_CMAP.copy(); cm_lag.set_bad('black')
except Exception:
    cm_lag = plt.cm.coolwarm.copy(); cm_lag.set_bad('black')

fig = plt.figure(figsize=(16, 9))
gs  = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.25)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ax.set_title('anatomy (static channel)'); ax.axis('off')

ax = fig.add_subplot(gs[0, 1])
v = np.nanpercentile(np.abs(r2_map[np.isfinite(r2_map)]), 99)
im = ax.imshow(r2_map, cmap=cm_r2, vmin=0, vmax=max(v, 1e-3))
ax.set_title('CV R²  (behavior → pixel 5-HT)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='R²')

ax = fig.add_subplot(gs[0, 2])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ov = np.ma.masked_invalid(np.where(sig_mask > 0, r2_map, np.nan))
im = ax.imshow(ov, cmap=cm_r2, vmin=0, vmax=max(v, 1e-3), alpha=0.9)
ax.contour(np.nan_to_num(sig_mask), levels=[0.5], colors='#41AF5B', linewidths=1.0)
ax.set_title('significant pixels only (FDR<0.05)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='R²')

ax = fig.add_subplot(gs[1, 0])
va = np.nanpercentile(np.abs(amp_map[np.isfinite(amp_map)]), 98)
im = ax.imshow(amp_map, cmap=cm_div, vmin=-va, vmax=va)
ax.set_title(f'{FEAT_MAP} kernel peak weight'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 1])
im = ax.imshow(lag_map, cmap=cm_lag, vmin=CFG['lag_min_s'], vmax=CFG['lag_max_s'])
ax.set_title(f'{FEAT_MAP} peak lag (s), sig. pixels\nspatially coherent ⇒ biology, not jitter')
ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='lag (s)')

ax = fig.add_subplot(gs[1, 2])
im = ax.imshow(-np.log10(q_map), cmap='viridis')
ax.set_title('−log10 q (BH-FDR)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 0])
ax.hist(r2_px, bins=60, color='#41AF5B', alpha=0.85, label='observed')
ax.hist(null_px.ravel(), bins=60, color='0.6', alpha=0.55, density=False,
        weights=np.full(null_px.size, 1 / CFG['n_shuffles_pixel']), label='shift null')
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel('CV R²'); ax.set_ylabel('pixels'); ax.legend(fontsize=8)
ax.set_title('observed vs null R² distribution')

ax = fig.add_subplot(gs[2, 1])
top = np.argsort(np.nan_to_num(r2_px))[::-1][:max(1, int(0.05 * len(r2_px)))]
ax.plot(lag_times, Kpx[top].T, color='0.7', lw=0.5, alpha=0.5)
ax.plot(lag_times, np.nanmean(Kpx[top], 0), color='crimson', lw=2.5, label='top-5% mean')
ax.plot(lag_times, np.nanmean(Kpx, 0), color='navy', lw=2, label='all pixels')
ax.axhline(0, color='k', lw=0.7); ax.axvline(0, color='k', ls='--', lw=0.8)
ax.set_xlabel('lag (s)'); ax.set_ylabel('weight'); ax.legend(fontsize=8)
ax.set_title(f'{FEAT_MAP} kernels across pixels')

ax = fig.add_subplot(gs[2, 2])
if top.size:
    ytop = np.nanmean(Ypx_fit[:, top], 1)
    ptop = np.nanmean(res_px['y_pred'][:, top], 1)
    ax.plot(t_ax, ytop, color='k', lw=1.3, label='top-5% pixels')
    ax.plot(t_ax, ptop, color='#E2711D', lw=1.3,
            label=f'prediction (R²={_r2(ytop, ptop)[0]:.3f})')
    ax.axvline(0, color='k', ls='--')
    ax.set_xlabel('time from encounter (s)'); ax.set_ylabel('ΔR/R'); ax.legend(fontsize=8)
ax.set_title('held-out reconstruction, best pixels')

fig.suptitle('8.4  Pixelwise encoding model (z-MIP)', fontweight='bold')
plt.show()


# In[ ]:


fig = plt.figure(figsize=(16, 9))
gs  = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.25)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ax.set_title('anatomy'); ax.axis('off')

ax = fig.add_subplot(gs[0, 1])
v = np.nanpercentile(np.abs(r2_map[np.isfinite(r2_map)]), 90)
im = ax.imshow(r2_map, cmap=cm_r2, vmin=0, vmax=max(v, 1e-3))
ax.set_title('CV R²  (behavior → 5-HT)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='R²')

ax = fig.add_subplot(gs[0, 2])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
ov = np.ma.masked_invalid(np.where(sig_mask > 0, r2_map, np.nan))
im = ax.imshow(ov, cmap=cm_r2, vmin=0, vmax=max(v, 1e-3), alpha=0.9)
ax.contour(np.nan_to_num(sig_mask), levels=[0.5], colors='#41AF5B', linewidths=1.0)
ax.set_title('significant pixels only (FDR<0.05)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='R²')

ax = fig.add_subplot(gs[1, 0])
va = np.nanpercentile(np.abs(amp_map[np.isfinite(amp_map)]), 98)
im = ax.imshow(amp_map, cmap=cm_div, vmin=-va, vmax=va)
ax.set_title(f'{FEAT_MAP} kernel peak weight'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[1, 1])
im = ax.imshow(lag_map, cmap=cm_lag, vmin=CFG['lag_min_s'], vmax=CFG['lag_max_s'])
ax.set_title(f'{FEAT_MAP} peak lag (s), sig. pixels\nspatially coherent ⇒ biology, not jitter')
ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046, label='lag (s)')

ax = fig.add_subplot(gs[1, 2])
im = ax.imshow(-np.log10(q_map), cmap='viridis')
ax.set_title('−log10 q (BH-FDR)'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 0])
ax.hist(r2_px, bins=60, color='#41AF5B', alpha=0.85, label='observed')
ax.hist(null_px.ravel(), bins=60, color='0.6', alpha=0.55, density=False,
        weights=np.full(null_px.size, 1 / CFG['n_shuffles_pixel']), label='shift null')
ax.axvline(0, color='k', lw=0.8)
ax.set_xlabel('CV R²'); ax.set_ylabel('pixels'); ax.legend(fontsize=8)
ax.set_title('observed vs null R² distribution')

ax = fig.add_subplot(gs[2, 1])
top = np.argsort(np.nan_to_num(r2_px))[::-1][:max(1, int(0.05 * len(r2_px)))]
ax.plot(lag_times, Kpx[top].T, color='0.7', lw=0.5, alpha=0.5)
ax.plot(lag_times, np.nanmean(Kpx[top], 0), color='crimson', lw=2.5, label='top-5% mean')
ax.plot(lag_times, np.nanmean(Kpx, 0), color='navy', lw=2, label='all pixels')
ax.axhline(0, color='k', lw=0.7); ax.axvline(0, color='k', ls='--', lw=0.8)
ax.set_xlabel('lag (s)'); ax.set_ylabel('weight'); ax.legend(fontsize=8)
ax.set_title(f'{FEAT_MAP} kernels across pixels')

ax = fig.add_subplot(gs[2, 2])
if top.size:
    ytop = np.nanmean(Ypx_fit[:, top], 1)
    ptop = np.nanmean(res_px['y_pred'][:, top], 1)
    ax.plot(t_ax, ytop, color='k', lw=1.3, label='top-5% pixels')
    ax.plot(t_ax, ptop, color='#E2711D', lw=1.3,
            label=f'prediction (R²={_r2(ytop, ptop)[0]:.3f})')
    ax.axvline(0, color='k', ls='--')
    ax.set_xlabel('time from encounter (s)'); ax.set_ylabel('ΔR/R'); ax.legend(fontsize=8)
ax.set_title('held-out reconstruction, best pixels')

fig.suptitle('8.4  Pixelwise encoding model (z-MIP)', fontweight='bold')
plt.show()


# In[ ]:


# ===========================================================================
# 8.5  Decoding: can behavior be read out of the 5-HT field?
#      PCA is fit INSIDE each training fold -> no leakage.
# ===========================================================================
sig_lags = np.arange(int(round(-CFG['lag_max_s'] / dt)),
                     int(round(-CFG['lag_min_s'] / dt)) + 1)
Bdec, _  = raised_cosine_basis(sig_lags, CFG['n_lag_basis'])

def decode_cv(Ysig, target, folds, alphas, n_pcs, emb):
    T_, P_ = Ysig.shape
    pred   = np.full(T_, np.nan)
    r2f, wmaps = [], []
    for tr, te in folds:
        mtr = np.isfinite(target[tr])
        tr_i, te_i = tr[mtr], te
        mu, sd = Ysig[tr_i].mean(0), Ysig[tr_i].std(0) + 1e-12
        Ztr = (Ysig[tr_i] - mu) / sd
        Zte = (Ysig[te_i] - mu) / sd
        k   = min(n_pcs, min(Ztr.shape) - 1)
        Uc, Sc, Vtc = np.linalg.svd(Ztr, full_matrices=False)
        Vk  = Vtc[:k].T                                   # (P, k) loadings
        Ptr, Pte = Ztr @ Vk, Zte @ Vk

        Dtr = np.concatenate([project_onto_lag_basis(Ptr[:, j], Bdec, sig_lags)
                              for j in range(k)], 1)
        Dte = np.concatenate([project_onto_lag_basis(Pte[:, j], Bdec, sig_lags)
                              for j in range(k)], 1)
        ok_tr = np.all(np.isfinite(Dtr), 1)
        ok_te = np.all(np.isfinite(Dte), 1)
        if ok_tr.sum() < 40 or ok_te.sum() < 10:
            continue
        dmu, dsd = Dtr[ok_tr].mean(0), Dtr[ok_tr].std(0) + 1e-12
        ymu = target[tr_i][ok_tr].mean()

        inner = blocked_folds(int(ok_tr.sum()), CFG['inner_folds'], emb)
        Xi = (Dtr[ok_tr] - dmu) / dsd
        yi = target[tr_i][ok_tr] - ymu
        sc = np.zeros(len(alphas))
        for itr, ite in inner:
            Bp = _ridge_paths(Xi[itr], yi[itr][:, None], alphas)
            for ai in range(len(alphas)):
                sc[ai] += _r2(yi[ite], (Xi[ite] @ Bp[ai]).ravel())[0]
        a = alphas[int(np.argmax(sc))]
        coef = _ridge_paths(Xi, yi[:, None], [a])[0][:, 0]

        pr = ((Dte[ok_te] - dmu) / dsd) @ coef + ymu
        pred[te_i[ok_te]] = pr
        r2f.append(_r2(target[te_i[ok_te]], pr)[0])
        # project coefficients back to pixel space (sum |kernel| per PC)
        Kpc = coef.reshape(k, CFG['n_lag_basis']) @ Bdec.T      # (k, n_lag)
        wmaps.append(Vk @ np.sum(Kpc, 1))                        # (P,)
    return pred, np.array(r2f), (np.nanmean(wmaps, 0) if wmaps else None)

dec_targets = {'velocity': vel[rows], 'speed': speed[rows],
               'head_angle': head[rows], 'mean_curv': curv[rows], 'pumping': pump[rows]}

dec_res = {}
for name, tgt in dec_targets.items():
    pr, r2f, wm = decode_cv(Ypx_fit, np.asarray(tgt, float), folds, A,
                            CFG['n_signal_pcs'], EMB)
    dec_res[name] = dict(pred=pr, r2=np.nanmean(r2f), sem=np.nanstd(r2f, ddof=1)/np.sqrt(max(1,len(r2f))),
                         r2_folds=r2f, wmap=wm)
    print(f'decode {name:11s}: CV R² = {np.nanmean(r2f):+.4f} ± {dec_res[name]["sem"]:.4f}')

# shift null for the velocity decoder (shift the neural side)
null_dec = []
for i in tqdm(range(60), desc='decoder null'):
    k = int(RNG.integers(lo, hi))
    _, r2f_, _ = decode_cv(circshift_rows(Ypx_fit, k), np.asarray(vel[rows], float),
                           folds, [a_px], CFG['n_signal_pcs'], EMB)
    null_dec.append(np.nanmean(r2f_))
null_dec = np.array(null_dec)
p_dec = emp_p(dec_res['velocity']['r2'], null_dec)
print(f'velocity decoder: p_shift = {p_dec:.4g}')

fig = plt.figure(figsize=(15, 9))
gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.3)

ax = fig.add_subplot(gs[0, :])
ax.plot(t_ax, vel[rows], color='k', lw=1.3, label='measured velocity')
ax.plot(t_ax, dec_res['velocity']['pred'], color='#7B3294', lw=1.3,
        label=f'decoded from 5-HT (R²={dec_res["velocity"]["r2"]:.3f})')
ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', ls='--')
ax.set_ylabel('mm/s'); ax.legend(fontsize=9, ncol=2)
ax.set_title('Held-out velocity decoded from the 5-HT field')

ax = fig.add_subplot(gs[1, 0])
ok = np.isfinite(dec_res['velocity']['pred'])
ax.scatter(dec_res['velocity']['pred'][ok], vel[rows][ok], s=6, alpha=0.3,
           c=t_ax[ok], cmap='viridis')
ax.set_xlabel('decoded'); ax.set_ylabel('measured'); ax.set_title('velocity decoding')

ax = fig.add_subplot(gs[1, 1])
ks = list(dec_res)
ax.bar(range(len(ks)), [dec_res[k]['r2'] for k in ks],
       yerr=[dec_res[k]['sem'] for k in ks], color='#7B3294', capsize=4)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, rotation=30, fontsize=8)
ax.set_ylabel('CV R²'); ax.set_title('decodable behavior variables')

ax = fig.add_subplot(gs[1, 2])
ax.hist(null_dec, bins=20, color='0.6', alpha=0.7, label='shift null')
ax.axvline(dec_res['velocity']['r2'], color='#7B3294', lw=2.5, label='observed')
ax.set_xlabel('CV R²'); ax.legend(fontsize=8); ax.set_title(f'p = {p_dec:.3g}')

ax = fig.add_subplot(gs[2, 0])
wmap = to_map(dec_res['velocity']['wmap'], pix_mask, col_ok)
vw = np.nanpercentile(np.abs(wmap[np.isfinite(wmap)]), 98)
im = ax.imshow(wmap, cmap=cm_div, vmin=-vw, vmax=vw)
ax.set_title('velocity decoder weights'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 1])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
im = ax.imshow(np.ma.masked_invalid(wmap), cmap=cm_div, vmin=-vw, vmax=vw, alpha=0.75)
ax.set_title('decoder weights on anatomy'); ax.axis('off')

ax = fig.add_subplot(gs[2, 2])
ax.scatter(np.abs(dec_res['velocity']['wmap']), r2_px, s=5, alpha=0.3, color='teal')
rr = stats.spearmanr(np.abs(dec_res['velocity']['wmap']), r2_px, nan_policy='omit')
ax.set_xlabel('|decoder weight|'); ax.set_ylabel('encoding R²')
ax.set_title(f'encoding ↔ decoding agreement\nSpearman ρ={rr.correlation:.2f}')

fig.suptitle('8.5  Decoding model (5-HT field → behavior)', fontweight='bold')
plt.show()


# In[ ]:


dec_res.keys()


# In[ ]:


fig = plt.figure(figsize=(15, 9))
gs  = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.3)

ax = fig.add_subplot(gs[0, :])
ax.plot(t_ax, head[rows], color='k', lw=1.0, label='measured head ang')
ax.plot(t_ax, dec_res['head_angle']['pred'], color='#ff00c3', lw=1.5,
        label=f'decoded from 5-HT (R²={dec_res["head_angle"]["r2"]:.3f})')
ax.set_ylabel('rad')
# ax.plot(t_ax, vel[rows], color='k', lw=1.0, label='measured velocity')
# ax.plot(t_ax, dec_res['velocity']['pred'], color='#ff00c3', lw=1.5,
#         label=f'decoded from 5-HT (R²={dec_res["velocity"]["r2"]:.3f})')
# ax.set_ylabel('mm/s'); 
# ax.plot(t_ax, pump[rows], color='k', lw=1.0, label='measured pump')
# ax.plot(t_ax, dec_res['pumping']['pred'], color='#ff00c3', lw=1.5,
#         label=f'decoded from 5-HT (R²={dec_res["pumping"]["r2"]:.3f})')
# ax.set_ylabel('pump/sec')
ax.set_xlabel('Time from encounter (s)')
ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', ls='--')
ax.legend(fontsize=9, ncol=2)
# ax.set_title('Held-out velocity decoded from the 5-HT field')

ax = fig.add_subplot(gs[1, 0])
ok = np.isfinite(dec_res['velocity']['pred'])
ax.scatter(dec_res['velocity']['pred'][ok], vel[rows][ok], s=6, alpha=0.3,
           c=t_ax[ok], cmap='viridis')
ax.set_xlabel('decoded'); ax.set_ylabel('measured'); ax.set_title('velocity decoding')

ax = fig.add_subplot(gs[1, 1])
ks = list(dec_res)
ax.bar(range(len(ks)), [dec_res[k]['r2'] for k in ks],
       yerr=[dec_res[k]['sem'] for k in ks], color='#7B3294', capsize=4)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, rotation=30, fontsize=8)
ax.set_ylabel('CV R²'); ax.set_title('decodable behavior variables')

ax = fig.add_subplot(gs[1, 2])
ax.hist(null_dec, bins=20, color='0.6', alpha=0.7, label='shift null')
ax.axvline(dec_res['velocity']['r2'], color='#7B3294', lw=2.5, label='observed')
ax.set_xlabel('CV R²'); ax.legend(fontsize=8); ax.set_title(f'p = {p_dec:.3g}')

ax = fig.add_subplot(gs[2, 0])
wmap = to_map(dec_res['velocity']['wmap'], pix_mask, col_ok)
vw = np.nanpercentile(np.abs(wmap[np.isfinite(wmap)]), 98)
im = ax.imshow(wmap, cmap=cm_div, vmin=-vw, vmax=vw)
ax.set_title('velocity decoder weights'); ax.axis('off')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = fig.add_subplot(gs[2, 1])
ax.imshow(ref, cmap='gray', vmin=np.nanpercentile(ref, 5), vmax=np.nanpercentile(ref, 99))
im = ax.imshow(np.ma.masked_invalid(wmap), cmap=cm_div, vmin=-vw, vmax=vw, alpha=0.75)
ax.set_title('decoder weights on anatomy'); ax.axis('off')

ax = fig.add_subplot(gs[2, 2])
ax.scatter(np.abs(dec_res['velocity']['wmap']), r2_px, s=5, alpha=0.3, color='teal')
rr = stats.spearmanr(np.abs(dec_res['velocity']['wmap']), r2_px, nan_policy='omit')
ax.set_xlabel('|decoder weight|'); ax.set_ylabel('encoding R²')
ax.set_title(f'encoding ↔ decoding agreement\nSpearman ρ={rr.correlation:.2f}')

fig.suptitle('8.5  Decoding model (5-HT field → behavior)', fontweight='bold')
plt.show()


# In[ ]:


# ===========================================================================
# 8.6  Event-triggered validation (model vs data) + summary table
# ===========================================================================
def eta(x, onsets, win, normalize='none'):
    out = []
    for o in onsets:
        if o - win >= 0 and o + win < len(x):
            s = x[o - win:o + win + 1].astype(float)
            if not np.isfinite(s).all():
                continue
            if normalize == 'z' and np.nanstd(s) > 0:
                s = (s - np.nanmean(s)) / np.nanstd(s)
            elif normalize == 'base':
                s = s - np.nanmean(s[:win // 2])
            out.append(s)
    return np.array(out)

rv = rev_state[rows] > 0
rev_on = np.flatnonzero(np.diff(rv.astype(int)) == 1) + 1
fwd_on = np.flatnonzero(np.diff(rv.astype(int)) == -1) + 1
wn = int(round(30 / dt))
tl = np.arange(-wn, wn + 1) * dt

fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))

for col, (onsets, lab) in enumerate([(rev_on, 'reversal onset'), (fwd_on, 'forward onset')]):
    for row_i, (sig_, pred_, nm, c) in enumerate([
            (y_sig, res_b['y_pred'], 'behavior model', '#E2711D'),
            (y_sig, res_ab['y_pred'], 'AR+behavior model', '#2C7FB8')]):
        ax = axes[row_i, col]
        Ed = eta(sig_, onsets, wn, 'base')
        Ep = eta(np.nan_to_num(pred_, nan=np.nanmean(pred_)), onsets, wn, 'base')
        for E, cc, ll in [(Ed, 'k', 'data'), (Ep, c, nm)]:
            if len(E) == 0: continue
            m = E.mean(0); s = E.std(0, ddof=1) / np.sqrt(len(E))
            ax.plot(tl, m, color=cc, lw=2, label=ll)
            ax.fill_between(tl, m - s, m + s, color=cc, alpha=0.25)
        ax.axvline(0, color='gray', ls='--'); ax.axhline(0, color='k', lw=0.6)
        ax.set_title(f'{lab} (n={len(Ed)}) — {nm}', fontsize=10)
        ax.set_xlabel('time from onset (s)'); ax.set_ylabel('ΔR/R (baselined)')
        ax.legend(fontsize=8)

ax = axes[0, 2]
Ev = eta(np.asarray(vel[rows], float), rev_on, wn, 'none')
Ed = eta(dec_res['velocity']['pred'], rev_on, wn, 'none')
for E, cc, ll in [(Ev, 'k', 'measured vel'), (Ed, '#7B3294', 'decoded vel')]:
    if len(E):
        m = E.mean(0); s = E.std(0, ddof=1) / np.sqrt(len(E))
        ax.plot(tl, m, color=cc, lw=2, label=ll); ax.fill_between(tl, m-s, m+s, color=cc, alpha=0.25)
ax.axvline(0, color='gray', ls='--'); ax.axhline(0, color='k', lw=0.6)
ax.legend(fontsize=8); ax.set_title('decoder reproduces reversal dynamics')
ax.set_xlabel('time from reversal onset (s)'); ax.set_ylabel('mm/s')

ax = axes[1, 2]
labels = ['beh→sig', 'AR→sig', 'AR+beh→sig', 'beh→dsig', 'sig→vel']
vals   = [obs_sig, models[('signal','AR')]['r2_mean'][0], res_ab['r2_mean'][0],
          obs_der, dec_res['velocity']['r2']]
errs   = [models[('signal','behavior')]['r2_sem'][0], models[('signal','AR')]['r2_sem'][0],
          res_ab['r2_sem'][0], models[('dsignal','behavior')]['r2_sem'][0],
          dec_res['velocity']['sem']]
ax.bar(range(5), vals, yerr=errs, capsize=4,
       color=['#E2711D', 'crimson', '#2C7FB8', 'purple', '#7B3294'])
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, rotation=25, fontsize=8)
ax.set_ylabel('CV R²'); ax.set_title('model comparison summary')

fig.suptitle('8.6  Event-triggered validation and summary', fontweight='bold')
plt.tight_layout()
plt.show()

# ---------------------------- printed summary ----------------------------
summary = pd.DataFrame([
    dict(analysis='encoding: behavior → signal',      r2=obs_sig,
         sem=models[('signal','behavior')]['r2_sem'][0], p_shift=p_sig),
    dict(analysis='encoding: AR only → signal',
         r2=models[('signal','AR')]['r2_mean'][0],
         sem=models[('signal','AR')]['r2_sem'][0], p_shift=np.nan),
    dict(analysis='encoding: AR + behavior → signal', r2=res_ab['r2_mean'][0],
         sem=res_ab['r2_sem'][0], p_shift=np.nan),
    dict(analysis='UNIQUE behavior (ΔR² vs AR)',      r2=dR2_unique, sem=np.nan, p_shift=np.nan),
    dict(analysis='encoding: behavior → d/dt signal', r2=obs_der,
         sem=models[('dsignal','behavior')]['r2_sem'][0], p_shift=p_der),
    dict(analysis='decoding: signal → velocity',      r2=dec_res['velocity']['r2'],
         sem=dec_res['velocity']['sem'], p_shift=p_dec),
]).set_index('analysis')

print('\n================= SECTION 8 SUMMARY =================')
print(summary.round(4).to_string())
print(f'\nusable frames: {n_used} ({n_used*dt:.0f} s) | valid pixels: {Ypx_fit.shape[1]}')
print(f'significant pixels (FDR<0.05): {sig_px.sum()} ({100*sig_px.mean():.1f}%)')
print('top single-feature predictors:',
      ', '.join(f'{k}={solo[k]:+.3f}' for k in sorted(solo, key=solo.get, reverse=True)[:4]))
print('largest unique (LOO) contributions:',
      ', '.join(f'{k}={loo[k]:+.3f}' for k in sorted(loo, key=loo.get, reverse=True)[:4]))
print(f'population peak kernel lag ({FEAT_MAP}): '
      f'{np.nanmedian(lagpk_px[sig_px]) if sig_px.any() else np.nan:+.2f} s')


# Decision	Rationale
# Linear encoding model with lagged features	Standard in the field: "It is also common to include several time-lagged versions of each feature... accounting for the fact that the neural signal may respond to particular feature patterns in time"
# Frontiers
# More details about Frontiers
# . GRAB-type sensors have slow release/reuptake kinetics, so instantaneous correlation is the wrong test — you need a temporal filter (kernel).
# Raised-cosine lag basis (not raw lags)	A ±10 s window at ~1.9 Hz = ~38 lags/feature × 12 features = 450+ params. A 9-element smooth basis cuts this ~4×, enforces smooth kernels (physically sensible for a diffusing neuromodulator), and reduces variance.
# Ridge, not OLS	Linear encoding models "struggle with interpreting variables that are related to each other... the problem of collinearity"
# YouTube
# More details about YouTube
# . Speed,
# Contiguous-block CV + embargo gap	Random K-fold is invalid here: signal autocorrelation τ ≫ frame period means a random test frame's neighbors are in training → R² inflated toward 1. Contiguous folds with an embargo gap on both sides of each test block removes this leakage.
# Circular-shift / block surrogates for p-values	Shuffling frames destroys autocorrelation and produces absurdly small p-values. Circular shifts preserve the full autocorrelation structure of both signals and only destroy their temporal alignment — the correct null for "is this relationship time-locked?"
# AR(p) benchmark model	Critical for this dataset. A slowly-drifting, autocorrelated trace is highly self-predictable, so any smooth regressor gets a spuriously good R². The meaningful quantity is ΔR² = R²(AR + behavior) − R²(AR): variance explained by behavior beyond what the signal's own past explains. This is the single most important control here.
# Rolling-quantile detrend	Photobleaching/slow drift + the large post-encounter transient are shared low-frequency variance that will correlate with any slowly-varying behavior. Detrending at 150 s (from your existing sensitivity sweep) keeps behavior-timescale dynamics and removes the confound. Both detrended and raw targets are reported.
# Target = signal and d/dt signal	For a release/clearance sensor, behavior may drive release rate rather than level. grad(signal) tests this explicitly; a biphasic kernel on the level target also indicates derivative encoding
# eLife
# More details about eLife
# .
# Encoding and decoding	"Decoding quantifies what information is present in the neural activity while encoding quantifies how neural activity represents this information"
# Neural Encoding and Decoding at Scale
# More details about Neural Encoding and Decoding at Scale
# . Encoding gives interpretable per-pixel kernels and spatial maps; decoding is the sensitive population-level test (survives per-pixel noise from registration error). Doing both is how you avoid concluding "no signal" from a noisy pixelwise map.
# Pixelwise maps + BH-FDR	10k pixels ⇒ multiple comparisons. FDR on shift-based p-values gives an honest "where is it" map. Registration error is spatially structured, so I also map best lag — a real biological signal should give spatially coherent lags, whereas registration artifact gives lag ≈ 0 with edge-localized weights. That's a built-in artifact diagnostic.
# 
# How to interpret the output (decision rules I'd hold you to)
# 
# Claim a real behavior-related signal only if all of these hold:
# 
#     beh→sig CV R² > 0 with p_shift < 0.05 — survives an autocorrelation-preserving null.
#     ΔR² (AR+beh − AR) > 0 and stable across folds. If behavior only "works" without the AR term, you're fitting shared slow drift, not behavior.
#     Kernel shapes in 8.3b are consistent across folds (±2 SEM excludes zero) and peak at a non-zero, physiologically plausible lag.
#     The pixelwise FDR map is spatially contiguous and the peak-lag map is spatially smooth. Registration artifacts localize to high-gradient edges (compare against the SD map in 8.1) and give lag ≈ 0.
#     Encoding and decoding agree (final panel of 8.5, Spearman ρ > 0).
# 
# Likely outcomes worth taking seriously:
# 
#     Derivative coding: beh→d/dt signal ≫ beh→signal, or biphasic kernels. Expected for a release/clearance sensor — 5-HT release rate tracks behavior while the level integrates it. This is the single most likely "interesting" result in this dataset and is why I included the derivative target.
#     Negative lag dominance: 5-HT rising before reversal onset ⇒ modulatory/causal role, not a motion artifact (artifacts cannot lead the behavior).
#     Reversal state carrying the unique LOO variance while continuous speed does not ⇒ state-dependent rather than graded encoding.
# 
# Red flags the code exposes rather than hides:
# 
#     speed and mean_curv both look predictive alone but neither survives LOO ⇒ collinearity, report the kernel from the joint model only.
#     High R² for AR and near-zero ΔR² ⇒ report a null result; with one animal that's the honest conclusion.
#     Significant pixels tracing the worm outline with lag ≈ 0 ⇒ residual registration error, not 5-HT dynamics.
# 
# Cheap knobs if it runs slowly: drop n_shuffles_pixel to 30 while exploring, reduce n_signal_pcs to 15, and raise spatial_sigma_px to 2 (also mitigates registration jitter). Everything else is already a single SVD per fold.

# # Working with Manual ROIs

# In[ ]:


import pandas as pd
import tifffile

LABEL_COLORS = {
    # long-form labels
    'procorpus':          '#F94144',
    'metacorpus':         '#FF9129',
    'isthmus':            '#F3BD3E',
    'terminal_bulb':      '#FFD981',
    'nerve_ring':         '#90BE6D',
    'ventral_nerve_cord': '#43AA8B',
    'dorsal_nerve_cord':  '#3275a8',
    # short-form labels
    'PC':                 '#F94144',
    'MC':                 '#FF9129',
    'IM':                 '#F3BD3E',
    'TB':                 '#FFD981',
    'NR':                 '#90BE6D',
    'VNC':                '#43AA8B',
    'DNC':                '#3275a8',
    # lower-case short-form labels
    'pc':                 '#F94144',
    'mc':                 '#FF9129',
    'im':                 '#F3BD3E',
    'tb':                 '#FFD981',
    'nr':                 '#90BE6D',
    'vnc':                '#43AA8B',
    'dnc':                '#3275a8',
}

_FALLBACK_COLORS = ['#17becf', '#bcbd22', '#7f7f7f', '#aec7e8', '#ffbb78', '#98df8a']

def get_label_color(label, fallback_idx=0):
    """Return the hex color for a given label, with fallback for unknown labels."""
    if label in LABEL_COLORS:
        return LABEL_COLORS[label]
    return _FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)]

def load_roi(input_dir):
    """Load roi.tif and return (roi_array, roi_labels)."""
    roi_path = os.path.join(input_dir, 'roi.tif')
    roi = tifffile.imread(roi_path)
    with tifffile.TiffFile(roi_path) as tif:
        labels = tif.imagej_metadata['Labels']
    return roi, labels

def load_fixed(input_dir):
    """Load the fixed_XXXX*.tif reference image."""
    fixed_fn = glob.glob(os.path.join(input_dir, 'fixed_[0-9][0-9][0-9][0-9]*.tif'))
    if not fixed_fn:
        raise FileNotFoundError(f"No fixed_XXXX*.tif found in {input_dir}")
    return tifffile.imread(fixed_fn[0])[:,1,:,:]


# In[ ]:


## not using this metadata anymore
# metadata_path = os.path.join(out_dir, 'metadata.json')
# if os.path.exists(metadata_path):
#     with open(metadata_path, 'r') as f:
#        metadata = json.load(f)

quantified_roi_path = os.path.join(out_dir, 'quantified_roi.csv')
if os.path.exists(quantified_roi_path):
    roi_df = pd.read_csv(quantified_roi_path)
# roi_df.head()
# frame,time_sec,metacorpus,ventral_nerve_cord,nerve_ring,isthmus,procorpus
# 0,0.0,0.03848700272159486,0.04703209049712582,0.05627012870825582,0.03316601871981,0.039860243170689556
# 1,0.533,0.03490767770880374,0.04937910728569037,0.05419597879499172,0.03135765003145975,0.037570734686598876
# 2,1.066,0.035972937434262754,0.0460754683704636,0.05376420374792131,0.029853580812788386,0.03981833941433255
# ...
# T,...

roi_tif_pth = os.path.join(out_dir, 'roi.tif')
roi, roi_labels = load_roi(out_dir) # np array, shape is (Z, H, W). value for each voxel assigns it to an ROI, which corresponds to labels[value] 


# load the reference volume that rois were labeled on. Eventually need to use binned ref from above, but for now just using this.
fixed_ref = load_fixed(out_dir)


# In[ ]:


import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap, BoundaryNorm

# 1. Project ROIs to 2D
roi_max = np.nanmax(roi, axis=0)

# Mask background 0s
roi_masked = np.ma.masked_equal(roi_max, 0)

# 2. Build map of colors corresponding to 1..N index labels
colors = [get_label_color(label, i) for i, label in enumerate(roi_labels)]

# 3. Create discrete colormap and norm
cmap = ListedColormap(colors)
cmap.set_bad(color='none')  # Transparent for masked/zero pixels

# Boundaries for integer labels: 1st label maps to range [0.5, 1.5], 2nd to [1.5, 2.5], etc.
bounds = np.arange(0.5, len(colors) + 1.5, 1)
norm = BoundaryNorm(bounds, cmap.N)

# 4. Plot
fig = plt.figure(figsize=(12, 12))
gs = GridSpec(1, 1, figure=fig)

ax = fig.add_subplot(gs[0, 0])

# Reference background
ax.imshow(
    np.nanmax(fixed_ref, 0),
    cmap='gray',
    vmin=np.nanpercentile(fixed_ref, 5),
    vmax=np.nanpercentile(fixed_ref, 99.5),
)

# Custom colored overlay
ax.imshow(
    roi_masked,
    cmap=cmap,
    norm=norm,
    alpha=0.5,
)

ax.axis('off')


# In[ ]:


import numpy as np
import plotly.graph_objects as go

def build_coords(shape, spacing):
    """
    Build 3D coordinate grids matching array shape (Z, Y, X),
    accounting for anisotropic voxel spacing.
    """
    z_coords = np.arange(shape[0]) * spacing[0]
    y_coords = np.arange(shape[1]) * spacing[1]
    x_coords = np.arange(shape[2]) * spacing[2]

    Zc, Yc, Xc = np.meshgrid(z_coords, y_coords, x_coords, indexing="ij")
    return Xc, Yc, Zc


def plot_3d_overlay(
    fixed_ref=None,
    roi=None,
    roi_labels=None,
    get_label_color=None,
    spacing=(3.0, 1.0, 1.0),
    show_ref=True,
    show_roi=True,
    ref_threshold=None,  # Absolute value threshold
    ref_opacity=0.15,
    ref_surface_count=15,
    roi_opacity=0.7,
    output_html="3d_overlay.html",
    downsample=1,
):
    """
    ref_threshold: 
    - None: use full range
    - number: absolute intensity threshold (e.g., 50 = only show voxels > 50)
    """
    fig = go.Figure()

    def ds(arr):
        return arr[::downsample, ::downsample, ::downsample] if downsample > 1 else arr

    # ------------------------------------------------------------------
    # 1. Reference volume
    # ------------------------------------------------------------------
    if show_ref and fixed_ref is not None:
        ref = ds(fixed_ref).astype(np.float32)
        eff_spacing = tuple(s * downsample for s in spacing)
        Xc, Yc, Zc = build_coords(ref.shape, eff_spacing)

        vmin = np.nanpercentile(ref, 5)
        vmax = np.nanpercentile(ref, 99.5)

        # Apply threshold by just adjusting isomin
        if ref_threshold is not None:
            vmin = ref_threshold  # Only this line needed!

        fig.add_trace(
            go.Volume(
                x=Xc.flatten(),
                y=Yc.flatten(),
                z=Zc.flatten(),
                value=ref.flatten(),
                isomin=vmin,
                isomax=vmax,
                opacity=ref_opacity,
                surface_count=ref_surface_count,
                colorscale="gray",
                showscale=False,
                name="Reference",
            )
        )


    # ------------------------------------------------------------------
    # 2. ROI isosurfaces (one trace per label)
    # ------------------------------------------------------------------
    if show_roi and roi is not None:
        roi_ds = ds(roi)
        eff_spacing = tuple(s * downsample for s in spacing)
        Xc, Yc, Zc = build_coords(roi_ds.shape, eff_spacing)

        unique_roi_ids = np.unique(roi_ds)
        unique_roi_ids = unique_roi_ids[unique_roi_ids > 0]

        for roi_id in unique_roi_ids:
            label_idx = int(roi_id) - 1
            if roi_labels is not None and label_idx < len(roi_labels):
                label_name = roi_labels[label_idx]
                color = get_label_color(label_name, label_idx)
            else:
                label_name = f"ROI_{roi_id}"
                color = "red"

            mask = (roi_ds == roi_id).astype(np.uint8)

            fig.add_trace(
                go.Isosurface(
                    x=Xc.flatten(),
                    y=Yc.flatten(),
                    z=Zc.flatten(),
                    value=mask.flatten(),
                    isomin=0.5,
                    isomax=0.5,
                    surface_count=1,
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    opacity=roi_opacity,
                    name=label_name,
                    caps=dict(x_show=False, y_show=False, z_show=False),
                )
            )

    # ------------------------------------------------------------------
    # 3. Layout
    # ------------------------------------------------------------------
    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=30, b=0),
        title="3D ROI Overlay",
    )

    fig.write_html(output_html, include_plotlyjs=True, full_html=True)
    print(f"Saved interactive 3D plot to: {output_html}")

    return fig


# In[ ]:


plot_3d_overlay(
    fixed_ref=fixed_ref,
    roi=roi,
    roi_labels=roi_labels,
    get_label_color=get_label_color,
    spacing=(3.0, 1.0, 1.0),
    ref_threshold=100, 
    output_html="3d_roi_overlay.html",
    downsample=3,
    roi_opacity=0.4
)


# In[ ]:


# Check your data distribution
print(f"Min: {np.nanmin(fixed_ref)}")
print(f"Max: {np.nanmax(fixed_ref)}")
print(f"Median: {np.nanmedian(fixed_ref)}")
print(f"5th percentile: {np.nanpercentile(fixed_ref, 5)}")
print(f"50th percentile: {np.nanpercentile(fixed_ref, 50)}")
print(f"95th percentile: {np.nanpercentile(fixed_ref, 95)}")

# Then try different percentiles: 50, 60, 70, 80


# In[ ]:




