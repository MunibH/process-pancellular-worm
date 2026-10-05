"""Frame-level registration QC: per-(t, z) RFP ZNCC and bad-frame flags.

The RFP channel is a static expression marker, so after a good registration every frame's RFP
z-slice should look like the temporal reference. A low ZNCC therefore means that slice of that
frame is mis-registered (or out of focus / out of FOV).
"""
from __future__ import annotations

import numpy as np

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
                missing_frac_t: np.ndarray, manual_bad: np.ndarray, p, fps: float = 1.876):
    """Combine evidence into per-frame bad flags.

    Args:
        bad_tz: (T, Z) transient flags.
        bad_z: (Z,) chronic planes (ignored in the fraction).
        global_rfp: (T,) global in-tissue RFP level (bleach trend is removed internally).
        missing_frac_t: (T,) fraction of tissue bins missing (out of FOV).
        manual_bad: (T,) bool user-marked frames.
        p: PreprocParams.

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
