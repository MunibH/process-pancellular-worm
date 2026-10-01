"""
Orient splines consistently so that index 0 = HEAD.

Pipeline Overview:
1. orient_splines_intensity: Initial orientation using profile intensity correlations.
2. orient_first_frame_consensus: Sets the reference frame (frame 0) using spatial centroids 
   over the first N frames (~2 sec).
3. sequential_matching: Enforces frame-to-frame continuity to correct flips that last 
   single or multiple frames.
4. refit_pca: Recomputes the angle matrix and refits PCA on the final oriented dataset.
"""

from sklearn.decomposition import PCA
import nir.nir_segment as seg
import numpy as np


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def _zncc(a, b):
    """Zero-normalised cross-correlation (Pearson) between two 1D profiles,
    ignoring NaNs. Robust to per-frame intensity scaling/offset."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return 0.0
    a, b = a[m], b[m]
    a = a - a.mean(); b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-8
    return float(a @ b / denom)


def _flip_frame_arrays(rez, k):
    """Return flipped versions of all per-point arrays for frame k so that
    the ordering is reversed (index 0 <-> index -1).
    """
    spl = rez['splines'][k][::-1].copy()
    w = rez['widths'][k][::-1].copy()
    it = rez['intensity_profiles'][k][::-1].copy()
    nrm = -rez['normals'][k][::-1].copy()
    ep = rez['perp_endpoints'][k][::-1][:, ::-1, :].copy()
    ang = seg.compute_tangent_angles(spl)
    return spl, w, it, nrm, ep, ang


def _flip_single_frame(rez, k):
    """In-place flip of all arrays and state flags for a single frame k."""
    spl, wf, it, nrm, ep, ang = _flip_frame_arrays(rez, k)
    rez['splines'][k] = spl
    rez['widths'][k] = wf
    rez['intensity_profiles'][k] = it
    rez['normals'][k] = nrm
    rez['perp_endpoints'][k] = ep
    rez['angles'][k] = ang
    if 'flipped' in rez and rez['flipped'] is not None:
        rez['flipped'][k] = not rez['flipped'][k]


# ==============================================================================
# PIPELINE STAGES
# ==============================================================================

def orient_splines_intensity(rez, n_iter=5, global_frac=0.2, tail_is_brighter=False):
    """Stage 1: Orient every spline using intensity profile correlation and asymmetry."""
    out = dict(rez)
    splines = out['splines']
    n = len(splines)
    valid = np.array([s is not None for s in splines])

    # Stack intensity profiles
    n_points = next((len(p) for p in out['intensity_profiles'] if p is not None), 0)
    prof = np.full((n, n_points), np.nan)
    for k in range(n):
        if out['intensity_profiles'][k] is not None:
            prof[k] = out['intensity_profiles'][k]

    # Stage 1a: Iterative template matching
    flip = np.zeros(n, dtype=bool)
    template = np.nanmean(prof, axis=0)
    score = np.zeros(n)

    for _ in range(n_iter):
        new_flip = flip.copy()
        for k in range(n):
            if not valid[k]:
                continue
            c_fwd = _zncc(prof[k], template)
            c_rev = _zncc(prof[k][::-1], template)
            new_flip[k] = c_rev > c_fwd
            score[k] = abs(c_rev - c_fwd)
        
        aligned = np.where(new_flip[:, None], prof[:, ::-1], prof)
        template = np.nanmean(aligned, axis=0)
        if np.array_equal(new_flip, flip):
            flip = new_flip
            break
        flip = new_flip

    # Stage 1b: Global head/tail sense from asymmetry
    m = max(int(n_points * global_frac), 1)
    front_bright = np.nanmean(template[:m])
    back_bright = np.nanmean(template[-m:])

    front_is_head = (front_bright < back_bright) if tail_is_brighter else (front_bright > back_bright)
    global_flip = not front_is_head

    if global_flip:
        flip = ~flip & valid
        template = template[::-1]

    # Apply intensity flips
    for key in ('splines', 'widths', 'normals', 'perp_endpoints', 'intensity_profiles', 'angles'):
        out[key] = list(rez[key])

    out['flipped'] = flip
    out['orient_score'] = score
    out['intensity_template'] = template

    for k in range(n):
        if valid[k] and flip[k]:
            spl, wf, it, nrm, ep, ang = _flip_frame_arrays(rez, k)
            out['splines'][k] = spl
            out['widths'][k] = wf
            out['intensity_profiles'][k] = it
            out['normals'][k] = nrm
            out['perp_endpoints'][k] = ep
            out['angles'][k] = ang

    print(f"[Stage 1] Intensity: flipped {int(flip.sum())}/{n} frames (global_flip={global_flip}).")
    return out


def orient_first_frame_consensus(rez, n_consensus=40):
    """Stage 2: Align the initial reference frame (frame 0) using spatial consensus 
    over the first N valid frames."""
    out = dict(rez)
    valid_indices = [k for k, sp in enumerate(out['splines']) if sp is not None]
    
    if not valid_indices:
        return out

    # Determine window size
    first_n = valid_indices[:min(n_consensus, len(valid_indices))]
    
    # Calculate median cluster centroids for Head (sp[0]) and Tail (sp[-1])
    init_heads = np.array([out['splines'][k][0] for k in first_n])
    init_tails = np.array([out['splines'][k][-1] for k in first_n])
    
    head_centroid = np.median(init_heads, axis=0)
    tail_centroid = np.median(init_tails, axis=0)

    # Check frame 0 against spatial centroids
    f0_idx = valid_indices[0]
    f0_head = out['splines'][f0_idx][0]
    
    dist_to_head = np.linalg.norm(f0_head - head_centroid)
    dist_to_tail = np.linalg.norm(f0_head - tail_centroid)

    # Flip frame 0 if it disagrees with window consensus
    if dist_to_tail < dist_to_head:
        _flip_single_frame(out, f0_idx)
        print(f"[Stage 2] Consensus: Frame {f0_idx} flipped to align with N={len(first_n)} consensus.")
    else:
        print(f"[Stage 2] Consensus: Frame {f0_idx} aligns with N={len(first_n)} consensus.")

    return out


def sequential_matching(rez):
    """Stage 3: Perform consecutive frame-to-frame matching using mean body distance
    to resolve transient or multi-frame orientation flips."""
    out = dict(rez)
    valid_indices = [k for k, sp in enumerate(out['splines']) if sp is not None]
    
    flips_made = 0
    for idx in range(1, len(valid_indices)):
        prev_k = valid_indices[idx - 1]
        curr_k = valid_indices[idx]
        
        prev_sp = out['splines'][prev_k]
        curr_sp = out['splines'][curr_k]
        
        # Compare full-body mean distances
        dist_normal = np.mean(np.linalg.norm(curr_sp - prev_sp, axis=1))
        dist_flipped = np.mean(np.linalg.norm(curr_sp[::-1] - prev_sp, axis=1))
        
        if dist_flipped < dist_normal:
            _flip_single_frame(out, curr_k)
            flips_made += 1

    print(f"[Stage 3] Sequential: Flipped {flips_made} frames based on consecutive distance.")
    return out


def refit_pca(rez, n_pcs=4):
    """Stage 4: Rebuild angle_matrix and refit PCA on fully oriented angles."""
    out = dict(rez)
    angle_matrix = np.array([a for a in out['angles'] if a is not None])
    out['angle_matrix'] = angle_matrix
    
    n_valid = len(angle_matrix)
    eff = min(n_pcs, n_valid, angle_matrix.shape[1]) if n_valid > 0 else 0
    
    if eff > 0:
        pca = PCA(n_components=eff)
        out['pca_scores'] = pca.fit_transform(angle_matrix)
        out['pca'] = pca
        out['eigenworms'] = pca.components_
        out['explained_var'] = pca.explained_variance_ratio_
        print(f"[Stage 4] PCA refit complete across {n_valid} valid frames ({eff} components).")
    
    return out


# ==============================================================================
# MAIN SCRIPT ENTRYPOINT
# ==============================================================================

def orient_splines(rez, n_iter=5, global_frac=0.2, tail_is_brighter=False,
                   n_consensus=40, refit=True, n_pcs=4):
    """Main function to fully orient splines across intensity, consensus, and 
    sequential continuity, ending with a PCA refit.
    
    Parameters
    ----------
    rez : dict
        Frame processing results containing splines, widths, intensity profiles, etc.
    n_iter : int
        Max iterations for intensity template fitting.
    global_frac : float
        End fraction of template profile used for brightness comparison.
    tail_is_brighter : bool
        If True, head is the dimmer end.
    n_consensus : int
        Number of initial frames (~2 seconds) used for global reference consensus.
    refit : bool
        Whether to re-run PCA on the final oriented angles.
    n_pcs : int
        Number of PCA components to fit.

    Returns
    -------
    dict: Updated copy of `rez` with consistently oriented arrays and updated PCA.
    """
    # 1. Intensity-based orientation
    out = orient_splines_intensity(
        rez, n_iter=n_iter, global_frac=global_frac, tail_is_brighter=tail_is_brighter
    )
    
    # 2. Consensus initialization on initial window
    out = orient_first_frame_consensus(out, n_consensus=n_consensus)
    
    # 3. Sequential frame-to-frame matching
    out = sequential_matching(out)
    
    # 4. Refit PCA on final oriented angles
    if refit:
        out = refit_pca(out, n_pcs=n_pcs)
        
    return out