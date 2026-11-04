"""Figures written next to nir_rez.h5 (oriented splines, behaviours, spline intensity, tracking)."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


from .params import Params
from . import utils as nru

# =============================================================================
# HELPERS
# =============================================================================

def _build_intensity_matrix(intensity_profiles):
    """Stack list of per-frame intensity arrays into (n_frames, n_points),
    filling invalid/None frames with NaN so they show as blanks."""
    n_frames = len(intensity_profiles)
    n_points = next((len(p) for p in intensity_profiles if p is not None), 0)
    mat = np.full((n_frames, n_points), np.nan)
    for i, p in enumerate(intensity_profiles):
        if p is not None:
            mat[i] = p
    return mat

# =============================================================================
# PLOTTING
# =============================================================================

def plot_oriented_splines(rez, save_pth=None, save_fn="oriented_splines.png", save=True):

    if save_pth is None and save:
        Warning(f'{save_fn} not saved because save_pth is None')
        save=False

    splines = rez['splines']
    # ix = nru.downsample_idx(len(splines), 1000)
    ix = range(len(splines))

    fig, ax = plt.subplots(1,1,figsize=(6,6))
    for i in ix:
        sp = splines[i]
        ax.plot(sp[:,1], sp[:,0], 'k-', linewidth=1, alpha=0.1)
        ax.plot(sp[0,1], sp[0,0], 'bo', markersize=4) # first point
        ax.plot(sp[-1,1], sp[-1,0], 'ro', markersize=4) # last point
    ax.axis('off')
    ax.set_title('Splines, blue is first spline pt, red is last spline pt')
    if save:
        plt.savefig(os.path.join(save_pth, save_fn))
    plt.show()


def plot_behaviors(rez, p: Params, save_pth=None, save_fn="behaviors.png", save=True):

    if (save_pth is None) and save:
        Warning(f'{save_fn} not saved because save_pth is None')
        save=False


    # =============================================================================
    # 1. SETUP & DATA PREPARATION
    # =============================================================================

    # Extract posture keys and calculate total number of subplots
    posture_keys = list(rez['posture'].keys())
    num_posture = len(posture_keys)

    # Subplots count: 1 (Velocity) + N (Posture components) + 1 (Area) + 1 (eigenworms) + 1 (Body Angle Heatmap)
    num_rows = 1 + num_posture + 1 + 1 + 1

    # Calculate common time array in seconds
    frame_indices = np.array(rez['frame_indices'])
    loco = rez['locomotion']
    time_sec = np.asarray(loco['time_s']) if 'time_s' in loco else frame_indices / p.save_nir_fps

    # Initialize figure and shared-X subplots
    fig, axes = plt.subplots(num_rows, 1, figsize=(13, 1.3 * num_rows), sharex=True)

    # Subplot index tracker
    ax_idx = 0

    # =============================================================================
    # 2. SUBPLOT 1: VELOCITY & REVERSAL MASK
    # =============================================================================
    ax_vel = axes[ax_idx]
    ax_idx += 1

    # Downsample velocity data
    ii_vel = nru.downsample_idx(len(rez["locomotion"]["velocity"]), maxp=4000)
    time_vel = time_sec[ii_vel]
    velocity = rez["locomotion"]["velocity"][ii_vel]
    reversal_mask = rez["locomotion"]["reversal_mask"][ii_vel]

    # Plot velocity trace
    ax_vel.plot(time_vel, velocity, label='Velocity', color='tab:blue', linewidth=1.5)

    # Highlight reversal regions in gray
    ymin, ymax = np.nanmin(velocity), np.nanmax(velocity)
    ax_vel.fill_between(
        time_vel, ymin, ymax,
        where=reversal_mask,
        color='gray', alpha=0.3, edgecolor='none', label='Reversal'
    )

    ax_vel.set_ylabel('Velocity\n(mm/s)')
    # ax_vel.legend(loc='upper right', frameon=True)

    # =============================================================================
    # 3. SUBPLOTS 2 to N+1: POSTURE / EIGENWORMS
    # =============================================================================
    ii_posture = nru.downsample_idx(len(rez['frame_indices']), maxp=1000)
    time_posture = time_sec[ii_posture]
    colors = plt.cm.get_cmap('tab10', num_posture)

    for i, key in enumerate(posture_keys):
        ax = axes[ax_idx]
        ax_idx += 1
        
        # Plot individual posture trace
        ax.plot(time_posture, rez['posture'][key][ii_posture], color=colors(i), linewidth=1.2)
        ax.set_ylabel(key)

    # =============================================================================
    # 4. SUBPLOT N+2: BODY AREA
    # =============================================================================
    ax_area = axes[ax_idx]
    ax_idx += 1

    ii_area = nru.downsample_idx(len(rez['frame_indices']), maxp=3000)
    time_area = time_sec[ii_area]

    ax_area.plot(time_area, rez["areas"][ii_area], color='tab:green', linewidth=1.2)
    ax_area.set_ylabel('Area')

    # =============================================================================
    # 4. SUBPLOT N+3: EIGENWORMS
    # =============================================================================
    ax_eig = axes[ax_idx]
    ax_idx += 1

    ii_eig = nru.downsample_idx(len(rez['frame_indices']), maxp=3000)
    time_eig = time_sec[ii_eig]

    ax_eig.plot(time_eig, rez["pca_scores"][ii_eig,:], linewidth=0.7)
    ax_eig.set_ylabel('eigenworm')

    # =============================================================================
    # 5. SUBPLOT N+3: BODY ANGLE HEATMAP
    # =============================================================================
    ax_angle = axes[ax_idx]

    ii_angle = nru.downsample_idx(len(rez['frame_indices']), maxp=3000)
    time_angle = time_sec[ii_angle]
    spline_point_arr = np.arange(rez['angle_matrix'].shape[1])

    # Plot 2D colormap of body angles over time
    mesh = ax_angle.pcolormesh(
        time_angle, spline_point_arr, rez['angle_matrix'][ii_angle, :].T,
        cmap='coolwarm', shading='auto', vmin=-np.pi, vmax=np.pi
    )
    ax_angle.set_ylabel('Spline Point')

    # Create an inset axis [x, y, width, height] offset to the right of ax_angle.
    # This prevents ax_angle from shrinking and keeps all X-axes perfectly aligned.
    cax = ax_angle.inset_axes([1.01, 0.0, 0.015, 1.0])
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label('Angle (rad)')

    # =============================================================================
    # 6. FINAL FORMATTING & DISPLAY
    # =============================================================================
    # Apply x-label only to the bottom-most subplot
    axes[-1].set_xlabel('Time (sec)')
    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(save_pth, save_fn))

    plt.suptitle('rez', y=1.02)

    plt.show()

def plot_intensity_along_spline(rez, save_pth=None, save_fn="spline_intensity.png", save=True):

    if (save_pth is None) and save:
        Warning(f'{save_fn} not saved because save_pth is None')
        save=False

    splines = rez['splines']
    normals = rez.get('normals')
    endpoints = rez.get('perp_endpoints')
    n_frames = len(splines)

    intensity_mat = _build_intensity_matrix(rez['intensity_profiles'])
    n_points = intensity_mat.shape[1]

    # Colour scale for the intensity plots (ignore NaNs).
    vmin = np.nanpercentile(intensity_mat,1)
    vmax = np.nanpercentile(intensity_mat,99)

    fig, ax_heat = plt.subplots(1, 1, figsize=(18, 3))

    ax_heat.imshow(intensity_mat.T, aspect='auto', cmap='turbo',
                    vmin=vmin, vmax=vmax, origin='upper')
    ax_heat.set_xlabel('frame')
    ax_heat.set_ylabel('spline point (head to tail)')
    cbar = fig.colorbar(ax_heat.images[0], ax=ax_heat, pad=0.01)
    cbar.set_label('intensity')

    if save:
        plt.savefig(os.path.join(save_pth, save_fn))

    plt.show()


def plot_worm_tracking(rez, fps=20.0, traj_cmap='summer', start_skel_frame=0, num_skel_frames=500, skel_cmap='copper',
                       save_pth=None, save_fn="worm_tracking.png", save=True):
    """
    Validates and visualizes 4-point worm tracking data from rez dict in a single figure.
    """
    if (save_pth is None) and save:
        Warning(f'{save_fn} not saved because save_pth is None')
        save=False

    # 1. Extract position arrays shape: (N, 2)
    p_nose = np.array(rez['locomotion']['pos_nose_mm'])
    p_meta = np.array(rez['locomotion']['pos_metacorpus_mm'])
    p_grind = np.array(rez['locomotion']['pos_grinder_mm'])
    p_stage = np.array(rez['pos_stage_mm'])
    
    n_frames = len(p_stage)
    loco = rez['locomotion']
    time = np.asarray(loco['time_s']) if 'time_s' in loco else np.arange(n_frames) / fps
    
    # 2. Compute Inter-Structure Distances
    d_nm = np.linalg.norm(p_nose - p_meta, axis=1)
    d_mg = np.linalg.norm(p_meta - p_grind, axis=1)
    d_gs = np.linalg.norm(p_grind - p_stage, axis=1)
    
    # 3. Compute Speeds (mm/s)
    v_stage = np.linalg.norm(np.diff(p_stage, axis=0, prepend=p_stage[:1]), axis=1) * fps
    v_nose = np.linalg.norm(np.diff(p_nose, axis=0, prepend=p_nose[:1]), axis=1) * fps
    
    # -------------------------------------------------------------
    # COMBINED FIGURE LAYOUT
    # -------------------------------------------------------------
    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.2, 1], hspace=0.2)
    
    # Top Row
    ax1 = fig.add_subplot(gs[0, 0])      # Stage Trajectory
    ax2 = fig.add_subplot(gs[0, 1])      # Skeleton Overlay
    
    # Bottom Row: Create sub-gridspec directly without creating a phantom full-width axis
    gs_bottom = gs[1, :].subgridspec(2, 1, hspace=0.1)
    ax_dist = fig.add_subplot(gs_bottom[0, 0])
    ax_spd = fig.add_subplot(gs_bottom[1, 0], sharex=ax_dist)
    
    # --- Top Left: Stage Trajectory ---
    sc = ax1.scatter(p_stage[:, 0], p_stage[:, 1], s=8, c=time, cmap=traj_cmap, alpha=0.6)
    ax1.set_title("pos_stage")
    ax1.set_xlabel("x (mm)")
    ax1.set_ylabel("y (mm)")
    cbar1 = fig.colorbar(sc, ax=ax1, pad=0.01)
    cbar1.set_label('Time (sec)')
    ax1.axis('equal')
    
    # --- Top Right: Skeleton Overlay ---
    win = slice(start_skel_frame, start_skel_frame + min(num_skel_frames, n_frames))
    cols = plt.get_cmap(skel_cmap)
    win_len = win.stop - win.start
    
    for i in range(win.start, win.stop, 2):  # draw every 2nd frame
        pts = np.vstack([p_nose[i], p_meta[i], p_grind[i]])
        norm_idx = (i - win.start) / max(1, win_len - 1)
        ax2.plot(pts[:, 0], pts[:, 1], color=cols(norm_idx), alpha=0.8, lw=1)
    
    norm_skel = plt.Normalize(vmin=time[win.start], vmax=time[win.stop - 1])
    sm_skel = plt.cm.ScalarMappable(cmap=cols, norm=norm_skel)
    sm_skel.set_array([])
    cbar2 = fig.colorbar(sm_skel, ax=ax2, pad=0.01)
    cbar2.set_label('Time (sec)')
    
    ax2.set_title("pos_feature")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.axis('equal')
    
    # --- Bottom Top: Segment Length Stability ---
    ax_dist.plot(time, d_nm, label='Nose - Metacorpus', color='purple', lw=1)
    ax_dist.plot(time, d_mg, label='Metacorpus - Grinder', color='teal', lw=1)
    ax_dist.plot(time, d_gs, label='Grinder - Stage', color='brown', lw=1)
    ax_dist.set_ylabel("Segment Length (mm)")
    ax_dist.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    plt.setp(ax_dist.get_xticklabels(), visible=False)  # Hide top time-series X ticks
    
    # --- Bottom Bottom: Speeds ---
    ax_spd.plot(time, v_nose, label='Nose Speed', color='red', alpha=0.7, lw=1)
    ax_spd.plot(time, v_stage, label='Stage Speed', color='black', alpha=0.7, lw=1)
    ax_spd.set_xlabel("Time (s)")
    ax_spd.set_ylabel("Speed (mm/s)")
    ax_spd.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)


    if save:
        plt.savefig(os.path.join(save_pth, save_fn))
    
    plt.show()