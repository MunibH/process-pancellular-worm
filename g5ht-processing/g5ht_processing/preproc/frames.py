"""Frame-level registration QC: per-(t, z) RFP ZNCC and bad-frame flags.

The RFP channel is a static expression marker, so after a good registration every frame's RFP
z-slice should look like the temporal reference. A low ZNCC therefore means that slice of that
frame is mis-registered (or out of focus / out of FOV).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .params import FRAME_BAD
from .temporal import running_median


def zncc_rows(frames_thw: np.ndarray, ref_hw: np.ndarray, region2d: np.ndarray,
              chunk: int = 64) -> np.ndarray:
    """ZNCC of each frame against ``ref_hw`` within ``region2d``; NaN pixels are ignored.

    Args:
        frames_thw: (T, H, W) float with NaN = missing.
        ref_hw: (H, W) reference.
        region2d: (H, W) bool region to compare.

    Returns:
        (T,) float32 ZNCC (NaN if < 50 usable pixels).
    """
    idx = np.flatnonzero(region2d.ravel() & np.isfinite(ref_hw).ravel())
    T = frames_thw.shape[0]
    if idx.size < 50:
        return np.full(T, np.nan, np.float32)
    r = ref_hw.ravel()[idx].astype(np.float32)
    flat = frames_thw.reshape(T, -1)
    out = np.full(T, np.nan, np.float32)
    for t0 in range(0, T, chunk):            # chunked over time to bound memory
        F = flat[t0:t0 + chunk, idx].astype(np.float32)
        ok = np.isfinite(F)
        n = ok.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            fm = np.where(ok, F, 0.0).sum(1) / n
            rm = (ok * r[None]).sum(1) / n
            fc = np.where(ok, F - fm[:, None], 0.0)
            rc = np.where(ok, r[None] - rm[:, None], 0.0)
            z = (fc * rc).sum(1) / np.sqrt((fc ** 2).sum(1) * (rc ** 2).sum(1))
        z[n < 50] = np.nan
        out[t0:t0 + chunk] = z
    return out


def patch_grid(mask2d: np.ndarray, patch_px: int = 48, step_px: int = 24, min_px: int = 200):
    """Overlapping square patches tiling the 2-D anatomical mask.

    Returns:
        bounds (nP, 4) int [y0, y1, x0, x1], centers (nP, 2) float [y, x]; only patches holding
        at least ``min_px`` mask pixels. Same grid for every z (the mask is 2-D).
    """
    H, W = mask2d.shape
    ys = np.flatnonzero(mask2d.any(1))
    xs = np.flatnonzero(mask2d.any(0))
    if ys.size == 0:
        return np.zeros((0, 4), int), np.zeros((0, 2), float)
    y_lo, y_hi = int(ys[0]), int(ys[-1]) + 1
    x_lo, x_hi = int(xs[0]), int(xs[-1]) + 1
    bounds = []
    for y0 in range(y_lo, max(y_lo + 1, y_hi - patch_px // 2), step_px):
        for x0 in range(x_lo, max(x_lo + 1, x_hi - patch_px // 2), step_px):
            y1, x1 = min(y0 + patch_px, H), min(x0 + patch_px, W)
            if mask2d[y0:y1, x0:x1].sum() >= min_px:
                bounds.append((y0, y1, x0, x1))
    bounds = np.asarray(bounds, int).reshape(-1, 4)
    centers = np.stack([(bounds[:, 0] + bounds[:, 1]) / 2.0, (bounds[:, 2] + bounds[:, 3]) / 2.0], 1) \
        if len(bounds) else np.zeros((0, 2))
    return bounds, centers


def zncc_patches(frames_thw: np.ndarray, ref_hw: np.ndarray, region2d: np.ndarray, bounds: np.ndarray,
                 chunk: int = 64, min_px: int = 50) -> np.ndarray:
    """ZNCC of every frame vs ``ref_hw`` inside each patch of ``bounds`` (local registration QC).

    One sparse 0/1 membership matrix maps mask pixels to patches, so the six per-patch sums
    (n, Σf, Σr, Σf², Σr², Σfr) are matrix products in float64 (float32 accumulation loses the
    subtraction precision). NaN where a patch has fewer than ``min_px`` usable pixels.

    Returns:
        (T, nP) float32
    """
    T = frames_thw.shape[0]
    nP = len(bounds)
    out = np.full((T, nP), np.nan, np.float32)
    if nP == 0:
        return out
    H, W = ref_hw.shape
    idx = np.flatnonzero(region2d.ravel() & np.isfinite(ref_hw).ravel())
    if idx.size < min_px:
        return out
    yy, xx = np.divmod(idx, W)
    rows, cols = [], []
    for k, (y0, y1, x0, x1) in enumerate(bounds):
        sel = np.flatnonzero((yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1))
        rows.append(np.full(sel.size, k))
        cols.append(sel)
    r_idx, c_idx = np.concatenate(rows), np.concatenate(cols)
    P = sparse.csr_matrix((np.ones(r_idx.size), (c_idx, r_idx)), shape=(idx.size, nP)).tocsc()   # (M, nP)
    r = ref_hw.ravel()[idx].astype(np.float64)
    flat = frames_thw.reshape(T, -1)
    for t0 in range(0, T, chunk):
        F = flat[t0:t0 + chunk, idx].astype(np.float64)
        ok = np.isfinite(F)
        F[~ok] = 0.0
        okf = ok.astype(np.float64)
        n = okf @ P
        Sf = F @ P
        Sr = (okf * r) @ P
        Sff = (F * F) @ P
        Srr = (okf * (r * r)) @ P
        Sfr = (F * r) @ P
        with np.errstate(all='ignore'):
            z = (Sfr - Sf * Sr / n) / np.sqrt((Sff - Sf ** 2 / n) * (Srr - Sr ** 2 / n))
        z[n < min_px] = np.nan
        out[t0:t0 + chunk] = z.astype(np.float32)
    return out


def voxel_patches(bounds: np.ndarray, centers: np.ndarray, Hb: int, Wb: int, bin_hw: int, max_cover: int = 4):
    """For every binned voxel (y, x): the indices of the patches covering its native centre
    (``covering`` (N, max_cover) int, -1 padded) and the nearest patch centre (``nearest`` (N,) int).
    N = Hb * Wb in C order."""
    yy, xx = np.mgrid[0:Hb, 0:Wb]
    cy = (yy.ravel() * bin_hw + bin_hw / 2.0)
    cx = (xx.ravel() * bin_hw + bin_hw / 2.0)
    N = cy.size
    covering = np.full((N, max_cover), -1, np.int32)
    nearest = np.full(N, -1, np.int32)
    if len(bounds) == 0:
        return covering, nearest
    cnt = np.zeros(N, int)
    for k, (y0, y1, x0, x1) in enumerate(bounds):
        hit = np.flatnonzero((cy >= y0) & (cy < y1) & (cx >= x0) & (cx < x1) & (cnt < max_cover))
        covering[hit, cnt[hit]] = k
        cnt[hit] += 1
    d2 = (cy[:, None] - centers[None, :, 0]) ** 2 + (cx[:, None] - centers[None, :, 1]) ** 2
    nearest[:] = np.argmin(d2, axis=1)
    return covering, nearest


def flag_bad_tz(zncc_tz: np.ndarray, mad_k: float, chronic_floor: float):
    """Transient (t, z) outliers and chronically bad z-planes.

    Returns:
        bad_tz (T, Z) bool, bad_z (Z,) bool
    """
    T, Z = zncc_tz.shape
    with np.errstate(all='ignore'):
        mean_z = np.nanmean(zncc_tz, axis=0)
    bad_z = ~(mean_z >= chronic_floor)
    bad_tz = np.zeros((T, Z), bool)
    for z in range(Z):
        col = zncc_tz[:, z]
        if bad_z[z] or not np.isfinite(col).any():
            continue
        med = np.nanmedian(col)
        mad = 1.4826 * np.nanmedian(np.abs(col - med)) + 1e-4
        bad_tz[:, z] = ~(col >= med - mad_k * mad)     # NaN counts as bad
    return bad_tz, bad_z


def frame_flags(bad_tz: np.ndarray, bad_z: np.ndarray, global_rfp: np.ndarray,
                missing_frac_t: np.ndarray, manual_bad: np.ndarray, p, fps: float = 1.876,
                global_gfp: np.ndarray | None = None):
    """Combine evidence into per-frame bad flags.

    Args:
        bad_tz: (T, Z) transient flags.
        bad_z: (Z,) chronic planes (ignored in the fraction).
        global_rfp: (T,) global in-tissue RFP level (bleach trend is removed internally).
        missing_frac_t: (T,) fraction of tissue bins missing (out of FOV).
        manual_bad: (T,) bool user-marked frames.
        p: PreprocParams.
        global_gfp: (T,) global in-tissue GFP level (startup-transient test).

    Returns:
        frame_ok (T,) bool, bad_reason_t (T,) uint8
    """
    T = bad_tz.shape[0]
    reason = np.zeros(T, np.uint8)
    good_z = ~bad_z
    if good_z.any():
        frac = bad_tz[:, good_z].mean(1)
        reason[frac > p.frame_bad_z_frac] |= FRAME_BAD['zncc']
    g = np.asarray(global_rfp, float)
    if np.isfinite(g).sum() > 10:
        # the RFP is static: a frame whose global level is far from the local running level
        # (focus loss, empty frame, gross misregistration) is unusable. Moderate dips that hit
        # both channels equally are left to the ratio/regression correction.
        level = running_median(g, max(3, int(round(10 * fps))))   # ~10 s window
        with np.errstate(all='ignore'):
            dev = np.abs(g / level - 1.0)
        reason[dev > p.intensity_dev_max] |= FRAME_BAD['intensity']
    reason[np.asarray(missing_frac_t) > p.missing_frac_max] |= FRAME_BAD['missing']
    reason[np.asarray(manual_bad, bool)] |= FRAME_BAD['manual']
    # startup: the first seconds (laser/shutter settling: worm001 has a GFP-only flash in frames
    # 0-1) are always dropped, plus any early frame whose tissue-median GFP or RFP is an outlier
    # against frames 10-60 s
    n_skip = int(round(getattr(p, 'skip_start_s', 0.0) * fps))
    n_chk = int(round(getattr(p, 'startup_check_s', 0.0) * fps))
    start = np.zeros(T, bool)
    start[:min(T, n_skip)] = True
    r0, r1 = int(round(10 * fps)), min(T, int(round(60 * fps)))
    if n_chk > 0 and r1 - r0 >= 10:
        for g_ in (global_rfp, global_gfp):
            if g_ is None:
                continue
            g_ = np.asarray(g_, float)
            ref = g_[r0:r1]
            ref = ref[np.isfinite(ref)]
            if ref.size < 10:
                continue
            med = np.median(ref)
            mad = 1.4826 * np.median(np.abs(ref - med)) + 1e-6
            early = g_[:min(T, n_chk)]
            start[:min(T, n_chk)] |= np.abs(early - med) > p.startup_mad_k * mad
    reason[start] |= FRAME_BAD['startup']
    return reason == 0, reason


def parse_frame_list(spec) -> list:
    """'10-20,300, 305' or [..] -> sorted unique list of ints (ranges inclusive)."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple, np.ndarray)):
        return sorted({int(v) for v in spec})
    out = set()
    for part in str(spec).replace(' ', '').split(','):
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def frames_to_ranges(frames) -> str:
    """[1,2,3,7] -> '1-3,7'."""
    f = sorted({int(x) for x in frames})
    if not f:
        return ''
    out, start, prev = [], f[0], f[0]
    for x in f[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append(f'{start}-{prev}' if prev > start else f'{start}')
        start = prev = x
    out.append(f'{start}-{prev}' if prev > start else f'{start}')
    return ','.join(out)
