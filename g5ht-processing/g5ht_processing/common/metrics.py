"""Registration quality metrics for (Z, Y, X) volumes (numpy/scipy/skimage only).

All image metrics are computed on the structural (RFP) channel inside the *fixed* worm mask,
eroded slightly so that the black straightening border does not dominate. Several metrics are
deliberately independent of any elastix cost function (NMI, edge alignment, foreground Dice,
template sharpness) so that comparisons are not circular.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

EPS = 1e-6


def eval_mask(mask_yx, nz, erode_px=3):
    """Broadcast a (Y, X) worm mask to (Z, Y, X), eroded by ``erode_px`` in-plane."""
    m = ndi.binary_erosion(mask_yx, iterations=erode_px) if erode_px else mask_yx
    return np.broadcast_to(m, (nz,) + m.shape)


def ncc(a, b, mask):
    """Global zero-normalized cross-correlation inside ``mask``."""
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + EPS))


def local_ncc_map(a, b, window=(3, 9, 9)):
    """Windowed (box) zero-normalized cross-correlation map, same shape as the inputs."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    f = lambda x: ndi.uniform_filter(x, size=window, mode="reflect")
    ma, mb = f(a), f(b)
    va = np.maximum(f(a * a) - ma * ma, 0)
    vb = np.maximum(f(b * b) - mb * mb, 0)
    cov = f(a * b) - ma * mb
    return cov / (np.sqrt(va * vb) + EPS)


def local_ncc(a, b, mask, window=(3, 9, 9), min_std_frac=0.05):
    """Mean, 10th percentile and fraction<0.5 of local NCC over textured voxels inside ``mask``.

    Voxels whose local fixed-image std is below ``min_std_frac`` of the in-mask intensity range are
    ignored (flat regions have undefined correlation).
    """
    m = local_ncc_map(a, b, window)
    f = lambda x: ndi.uniform_filter(x.astype(np.float32), size=window)
    sd = np.sqrt(np.maximum(f(b * b) - f(b) ** 2, 0))
    lo, hi = np.percentile(b[mask], [1, 99])
    sel = mask & (sd > min_std_frac * (hi - lo))
    v = m[sel]
    return {"lncc_mean": float(v.mean()), "lncc_p10": float(np.percentile(v, 10)),
            "lncc_frac_lt05": float((v < 0.5).mean())}


def nmi(a, b, mask, bins=64):
    """Studholme normalized mutual information (H(A)+H(B))/H(A,B) inside ``mask`` (1..2)."""
    x, y = a[mask], b[mask]
    rx = np.percentile(x, [0.5, 99.5])
    ry = np.percentile(y, [0.5, 99.5])
    h, _, _ = np.histogram2d(np.clip(x, *rx), np.clip(y, *ry), bins=bins, range=[rx, ry])
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    ent = lambda q: -np.sum(q[q > 0] * np.log(q[q > 0]))
    return float((ent(px) + ent(py)) / (ent(p.ravel()) + EPS))


def ssim3d(a, b, mask):
    """Mean 3D SSIM over the mask's bounding box (window 7, data range from the fixed image)."""
    from skimage.metrics import structural_similarity

    zz, yy, xx = np.where(mask)
    sl = (slice(zz.min(), zz.max() + 1), slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    A, B = a[sl].astype(np.float32), b[sl].astype(np.float32)
    dr = float(np.percentile(B[mask[sl]], 99.5) - np.percentile(B[mask[sl]], 0.5))
    _, full = structural_similarity(A, B, data_range=max(dr, EPS), win_size=7, full=True)
    return float(full[mask[sl]].mean())


def edge_alignment(a, b, mask, sigma=1.0):
    """Correlation of Gaussian gradient magnitudes inside ``mask`` (sharp-structure alignment)."""
    s = (sigma / 1.4, sigma, sigma)  # slightly less smoothing along the coarser z axis
    ga = ndi.gaussian_gradient_magnitude(a.astype(np.float32), s)
    gb = ndi.gaussian_gradient_magnitude(b.astype(np.float32), s)
    return ncc(ga, gb, mask)


def foreground_dice(a, b, mask, pct=75):
    """Dice of bright-structure foregrounds (> ``pct`` percentile of each image inside ``mask``)."""
    fa = (a > np.percentile(a[mask], pct)) & mask
    fb = (b > np.percentile(b[mask], pct)) & mask
    return float(2 * (fa & fb).sum() / (fa.sum() + fb.sum() + EPS))


# Blur-equalizing smoothing (z, y, x) in voxels: ~0.36 um isotropic at 0.36 x 0.36 x 1.08 um voxels.
BLUR_SIGMA_ZYX = (1 / 3, 1.0, 1.0)


def blur_fair_lncc(a, b, mask, sigma_zyx=BLUR_SIGMA_ZYX):
    """Local NCC after smoothing *both* images with the same Gaussian (``lncc_s``).

    Linear resampling (WHOLISTIC) blurs its output, and blur alone raises local NCC against a noisy
    fixed frame. Smoothing both images by more than any resampling blur removes most of that
    advantage, so a gain in ``lncc_s`` is closer to a gain in alignment.
    """
    f = lambda x: ndi.gaussian_filter(x.astype(np.float32), sigma_zyx)
    return local_ncc(f(a), f(b), mask)["lncc_mean"]


def mask_metrics(moving_rfp, fixed_mask_yx, warped_mask_zyx=None, pct=75, dilate_px=3):
    """How well a registration "obeys" the worm masks.

    * ``rfp_outside``: fraction of bright registered RFP voxels (> ``pct`` percentile of the
      in-mask intensity) lying outside the fixed mask (dilated by ``dilate_px``). 0 = all worm
      signal lands inside the fixed worm.
    * ``mask_dice``: Dice of the moving mask carried through the registration (``warped_mask_zyx``)
      and the fixed mask, when the warped mask is known.
    """
    nz = moving_rfp.shape[0]
    fm = np.broadcast_to(fixed_mask_yx, (nz,) + fixed_mask_yx.shape)
    fmd = np.broadcast_to(ndi.binary_dilation(fixed_mask_yx, iterations=dilate_px), fm.shape)
    bright = moving_rfp > np.percentile(moving_rfp[fm], pct)
    out = {"rfp_outside": float((bright & ~fmd).sum() / (bright.sum() + EPS))}
    if warped_mask_zyx is not None:
        wm = np.broadcast_to(warped_mask_zyx, fm.shape).astype(bool)
        out["mask_dice"] = float(2 * (wm & fm).sum() / (wm.sum() + fm.sum() + EPS))
    return out


def mask_looseness(rfp_zyx, mask_yx, sigma=2.0):
    """How tightly a (Y, X) worm mask fits the worm signal of one volume.

    The worm signal is the Otsu-thresholded, smoothed z-max projection of RFP. Returns the mask
    and signal areas (px), the fraction of the signal outside the mask (``signal_outside``: the
    mask cuts off worm) and the fraction of the mask without signal (``mask_empty``: the mask is
    loose). Both are ~0 for a tight mask.
    """
    from skimage.filters import threshold_otsu

    mip = ndi.gaussian_filter(rfp_zyx.max(0).astype(np.float32), sigma)
    sig = mip > threshold_otsu(mip)
    sig = ndi.binary_fill_holes(ndi.binary_opening(sig, iterations=2))
    m = mask_yx.astype(bool)
    return {"mask_area": int(m.sum()), "signal_area": int(sig.sum()),
            "signal_outside": float((sig & ~m).sum() / (sig.sum() + EPS)),
            "mask_empty": float((m & ~sig).sum() / (m.sum() + EPS))}


def blur_volume(vol, sigma_px, spacing_xyz=None):
    """Gaussian-smooth a (Z, [C,] Y, X) volume by ``sigma_px`` in-plane and the same um in z.

    Used for the ``blur:`` benchmark control (blur alone, no motion).
    """
    zr = 1.0 if spacing_xyz is None else spacing_xyz[2] / spacing_xyz[0]
    s = (sigma_px / zr, sigma_px, sigma_px) if vol.ndim == 3 else (sigma_px / zr, 0, sigma_px, sigma_px)
    return ndi.gaussian_filter(vol.astype(np.float32), s)


def image_metrics(moving_rfp, fixed_rfp, mask_zyx):
    """All single-pair image metrics as a flat dict (moving vs fixed, RFP, inside ``mask_zyx``)."""
    out = {"lncc_s": blur_fair_lncc(moving_rfp, fixed_rfp, mask_zyx),
           "sharpness": sharpness(moving_rfp, mask_zyx), "ncc": ncc(moving_rfp, fixed_rfp, mask_zyx), "nmi": nmi(moving_rfp, fixed_rfp, mask_zyx),
           "ssim": ssim3d(moving_rfp, fixed_rfp, mask_zyx),
           "edge_ncc": edge_alignment(moving_rfp, fixed_rfp, mask_zyx),
           "fg_dice": foreground_dice(moving_rfp, fixed_rfp, mask_zyx)}
    out.update(local_ncc(moving_rfp, fixed_rfp, mask_zyx))
    return out


def jacobian_stats(det_j, mask_zyx=None):
    """Folding / strain statistics of a Jacobian-determinant volume.

    Returns:
        dict: ``jac_min``, ``jac_max``, ``fold_frac`` (det <= 0), ``logjac_std`` (volume-change
        spread; ~0 for near-rigid), ``extreme_frac`` (det outside [0.5, 2]).
    """
    j = det_j if mask_zyx is None else det_j[mask_zyx]
    lj = np.log(np.clip(j, 1e-3, None))
    return {"jac_min": float(j.min()), "jac_max": float(j.max()), "fold_frac": float((j <= 0).mean()),
            "logjac_std": float(lj.std()), "extreme_frac": float(((j < 0.5) | (j > 2)).mean())}


def displacement_stats(disp_zyx3, mask_zyx=None):
    """Magnitude statistics (voxels) of a (Z, Y, X, 3) displacement field."""
    mag = np.linalg.norm(disp_zyx3, axis=-1)
    v = mag if mask_zyx is None else mag[mask_zyx]
    return {"disp_mean": float(v.mean()), "disp_p99": float(np.percentile(v, 99))}


def sharpness(vol, mask):
    """Mean gradient-magnitude energy inside ``mask`` normalized by mean intensity squared."""
    g = ndi.gaussian_gradient_magnitude(vol.astype(np.float32), 1.0)
    return float(np.mean(g[mask] ** 2) / (np.mean(vol[mask]) ** 2 + EPS))


def temporal_metrics(volumes_rfp, fixed_rfp, mask_zyx):
    """Population metrics over a set of registered RFP volumes (target-independent).

    * ``template_sharpness``: sharpness of the across-frame mean, relative to the fixed frame's
      sharpness. Misregistration blurs the mean (< 1); good registration approaches the
      single-frame value or exceeds it (noise averages out).
    * ``temporal_cv``: median over voxels of std/mean across frames (lower = more stable).
    * ``template_ncc``: NCC of the across-frame mean with the fixed frame.
    """
    V = np.stack(volumes_rfp).astype(np.float32)
    mean = V.mean(0)
    cv = V.std(0)[mask_zyx] / (mean[mask_zyx] + EPS)
    return {"template_sharpness": sharpness(mean, mask_zyx) / (sharpness(fixed_rfp, mask_zyx) + EPS),
            "temporal_cv": float(np.median(cv)), "template_ncc": ncc(mean, fixed_rfp, mask_zyx)}


def composite_score(row, w_p10=0.5, w_edge=0.5, fold_tol=1e-4):
    """Scalar used for automatic preset selection (higher is better).

    ``lncc_mean + w_p10 * lncc_p10 + w_edge * edge_ncc``; returns -inf when the deformation folds
    (``fold_frac > fold_tol``) so non-physical solutions can never win.
    """
    if row.get("fold_frac", 0.0) is not None and row.get("fold_frac", 0.0) > fold_tol:
        return float("-inf")
    return float(row["lncc_mean"] + w_p10 * row["lncc_p10"] + w_edge * row["edge_ncc"])
