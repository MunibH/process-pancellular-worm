"""Locomotion in world coordinates (mm, mm/s): position, facing, signed velocity, speed, reversals.

Geometry
--------
The tracking stage keeps the worm's head near the frame centre, so a body point seen at pixel
``feat_px`` sits in the world at::

    world_mm = stage_mm - (feat_px - center_px) * mm_per_px

The image moves *with* the stage: when the worm drifts towards +x in the frame the stage has to
move the other way to re-centre it, so the in-frame offset is **subtracted**. (The original
g5ht-pipeline added it, and then hid half of the error with a compensating minus sign on the
velocity; see ``recompute`` for the repair of old ``nir_rez.h5`` files.)

Velocity is the central difference of the metacorpus position over ``+-half_window_s`` projected
on the facing direction grinder -> nose (> 0 forward, < 0 backward), speed is the magnitude of
that displacement rate, and a reversal is velocity below ``reversal_thresh`` for at least
``reversal_min_s``. The same function serves the NIR clock (20 fps, k = 20 frames) and the
confocal clock (~1.9 vol/s, k = 2 volumes; see ``aggregate.load_behavior``).
"""
from __future__ import annotations

import os

import h5py
import numpy as np

from .params import Params

PARTS = ("nose", "metacorpus", "grinder")
METHOD = "v2_stage_minus_offset"


# ---------------------------------------------------------------------------------------------
# gap filling
# ---------------------------------------------------------------------------------------------
def interpolate_gaps(x, time_s, max_gap_s):
    """Linearly interpolate NaN runs of ``x`` (N, ...) over ``time_s`` when the run is at most ``max_gap_s`` long.

    Longer runs (and leading/trailing NaNs) stay NaN. Needed because the tracking stage position is
    logged slower than the NIR camera, so ``pos_stage`` is NaN on many frames; a central difference
    over +-1 s would otherwise be NaN wherever either endpoint falls in a gap.
    """
    x = np.array(x, float)
    t = np.asarray(time_s, float)
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        bad = ~np.isfinite(col)
        if not bad.any() or bad.all():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        good = np.flatnonzero(~bad)
        for a, b in zip(edges[::2], edges[1::2]):          # NaN run [a, b)
            if a == 0 or b == len(col):
                continue
            if t[b] - t[a - 1] <= max_gap_s + 1e-9:
                col[a:b] = np.interp(t[a:b], t[[a - 1, b]], col[[a - 1, b]])
        flat[:, j] = col
    return flat.reshape(x.shape)


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------
def feat_to_world(feat_px, stage_mm, center_px, mm_per_px):
    """Pixel positions of body points -> world (stage) coordinates in mm.

    Args:
        feat_px: (N, 2) or (N, P, 2) pixel positions as (x, y) = (column, row).
        stage_mm: (N, 2) stage position in mm.
        center_px: (2,) frame centre (x, y) in pixels.
        mm_per_px: pixel size.
    Returns:
        Array of the same shape as ``feat_px``: ``stage - (feat - center) * mm_per_px``.
    """
    feat_px = np.asarray(feat_px, float)
    stage_mm = np.asarray(stage_mm, float)
    center = np.asarray(center_px, float)
    offset_mm = (feat_px - center) * float(mm_per_px)
    if feat_px.ndim == 3:
        stage_mm = stage_mm[:, None, :]
    # minus: the camera rides on the stage, so an offset in the image is the stage *lagging* the worm
    return stage_mm - offset_mm


def split_features(pos_feature, min_conf=0.0):
    """``pos_feature`` (N, [x, y, conf], [nose, metacorpus, grinder]) -> (feat_px (N,3,2), conf (N,3)).

    Positions with confidence below ``min_conf`` are set to NaN.
    """
    pf = np.asarray(pos_feature, float)
    feat = pf[:, 0:2, :].transpose(0, 2, 1).copy()  # (N, 3, [x, y])
    conf = pf[:, 2, :].copy()                         # (N, 3)
    if min_conf > 0:
        feat[conf < min_conf] = np.nan
    return feat, conf


# ---------------------------------------------------------------------------------------------
# kinematics
# ---------------------------------------------------------------------------------------------
def window_frames(time_s, half_window_s):
    """Half window in samples: ``round(half_window_s / median dt)`` (>= 1)."""
    t = np.asarray(time_s, float)
    dt = np.nanmedian(np.diff(t)) if t.size > 1 else np.nan
    if not np.isfinite(dt) or dt <= 0:
        return 1
    return max(1, int(round(float(half_window_s) / dt)))


def unit_vectors(v, eps=1e-9):
    """Row-normalise (N, 2); rows with norm <= eps or NaN become NaN."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.full_like(v, np.nan)
    ok = np.isfinite(n[:, 0]) & (n[:, 0] > eps)
    out[ok] = v[ok] / n[ok]
    return out


def signed_velocity(pos: dict, time_s, half_window_s=1.0):
    """Signed velocity / speed of the metacorpus along the facing direction grinder -> nose.

    Args:
        pos: ``{'nose': (N,2), 'metacorpus': (N,2), 'grinder': (N,2)}`` world positions in mm
            (NaN where a point is missing).
        time_s: (N,) sample times in s (NIR frames or confocal volumes).
        half_window_s: central-difference half window; k = round(half_window_s / dt) samples.
    Returns:
        dict: ``velocity`` (N,) mm/s (NaN at the k edge samples and where undefined),
        ``speed`` (N,) mm/s, ``facing_unit`` (N,2), ``valid`` (N,) bool, ``k`` int.
    """
    t = np.asarray(time_s, float)
    mc = np.asarray(pos["metacorpus"], float)
    n = len(t)
    k = window_frames(t, half_window_s)
    facing = unit_vectors(np.asarray(pos["nose"], float) - np.asarray(pos["grinder"], float))
    velocity = np.full(n, np.nan)
    speed = np.full(n, np.nan)
    if n > 2 * k:
        dt = t[2 * k:] - t[:-2 * k]
        with np.errstate(invalid="ignore", divide="ignore"):
            dxy = (mc[2 * k:] - mc[:-2 * k]) / dt[:, None]
        velocity[k:-k] = np.einsum("ij,ij->i", dxy, facing[k:-k])
        speed[k:-k] = np.linalg.norm(dxy, axis=1)
    valid = np.isfinite(velocity)
    return {"velocity": velocity, "speed": speed, "facing_unit": facing, "valid": valid, "k": k}


def reversal_mask(velocity, time_s, thresh=-0.01, min_s=1.0):
    """True where ``velocity < thresh`` for a run lasting at least ``min_s`` seconds."""
    v = np.asarray(velocity, float)
    t = np.asarray(time_s, float)
    neg = np.isfinite(v) & (v < thresh)
    out = np.zeros(len(v), bool)
    if not neg.any():
        return out
    edges = np.flatnonzero(np.diff(np.r_[0, neg.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):      # runs [a, b)
        dur = t[b - 1] - t[a] + (np.nanmedian(np.diff(t)) if len(t) > 1 else 0)
        if dur >= min_s:
            out[a:b] = True
    return out


# ---------------------------------------------------------------------------------------------
# NIR-clock locomotion
# ---------------------------------------------------------------------------------------------
def nir_frame_times(frame_indices, sync=None, fps=20.0):
    """Seconds of each processed NIR frame: ``sync['nir_time_sec']`` when available, else index / fps."""
    fi = np.asarray(frame_indices, int)
    if sync is not None and sync.get("nir_time_sec") is not None:
        nt = np.asarray(sync["nir_time_sec"], float)
        if fi.size and fi.max() < nt.size:
            return nt[fi]
    return fi / float(fps)


def locomotion_from_raw(pos_stage_mm, pos_feature, time_s, p: Params, frame_indices=None,
                        half_window_s=None, reversal_thresh=None, reversal_min_s=None) -> dict:
    """All locomotion outputs from the raw stage / DLC arrays (the one implementation).

    Args:
        pos_stage_mm: (N_raw, 2) · pos_feature: (N_raw, 3, 3) · time_s: (N,) for the processed frames.
        frame_indices: processed frames (indices into the raw arrays); default all.
    """
    hw = p.half_window_s if half_window_s is None else half_window_s
    thr = p.reversal_thresh if reversal_thresh is None else reversal_thresh
    mins = p.reversal_min_s if reversal_min_s is None else reversal_min_s
    fi = np.arange(len(pos_stage_mm)) if frame_indices is None else np.asarray(frame_indices, int)
    stage = interpolate_gaps(np.asarray(pos_stage_mm, float)[fi], time_s, p.stage_max_gap_s)
    feat_px, conf = split_features(np.asarray(pos_feature)[fi], min_conf=p.min_feat_conf)
    feat_px = interpolate_gaps(feat_px, time_s, p.feat_max_gap_s)
    world = feat_to_world(feat_px, stage, p.center_px, p.mm_per_px)  # (N, 3, 2)
    pos = {part: world[:, i] for i, part in enumerate(PARTS)}
    kin = signed_velocity(pos, time_s, hw)
    rev = reversal_mask(kin["velocity"], time_s, thr, mins)
    return {
        "pos_nose_mm": pos["nose"], "pos_metacorpus_mm": pos["metacorpus"], "pos_grinder_mm": pos["grinder"],
        "facing_unit": kin["facing_unit"], "velocity": kin["velocity"], "speed": kin["speed"],
        "reversal_mask": rev, "valid": kin["valid"], "feat_conf": conf.astype(np.float32),
        "time_s": np.asarray(time_s, float),
        "method": METHOD, "facing": "grinder->nose", "feat_conf_cols": "nose,metacorpus,grinder",
        "half_window_s": float(hw), "k_frames": int(kin["k"]), "reversal_thresh": float(thr),
        "reversal_min_s": float(mins), "min_feat_conf": float(p.min_feat_conf),
        "stage_max_gap_s": float(p.stage_max_gap_s), "feat_max_gap_s": float(p.feat_max_gap_s),
    }


def compute_locomotion(rez: dict, p: Params, h5_path=None, cfg=None, sync=None, verbose=True) -> dict:
    """Locomotion group for the pipeline: uses ``rez['pos_stage_mm']``, ``rez['pos_feature']``,
    ``rez['frame_indices']`` and the sync times (``sync`` or ``rez['sync']``)."""
    sync = sync if sync is not None else rez.get("sync")
    time_s = nir_frame_times(rez["frame_indices"], sync, p.save_nir_fps)
    kw = {}
    if cfg is not None:
        kw = dict(half_window_s=cfg.nir_half_window_s, reversal_thresh=cfg.nir_reversal_thresh,
                  reversal_min_s=cfg.nir_reversal_min_s)
    loco = locomotion_from_raw(rez["pos_stage_mm"], rez["pos_feature"], time_s, p,
                               frame_indices=rez["frame_indices"], **kw)
    if verbose:
        n_bad = int((~loco["valid"]).sum())
        print(f"[locomotion] k={loco['k_frames']} frames (+-{loco['half_window_s']} s); "
              f"{n_bad}/{len(loco['valid'])} frames without velocity; "
              f"reversing {100 * loco['reversal_mask'].mean():.1f}% of frames")
    return loco


# ---------------------------------------------------------------------------------------------
# backfill of existing nir_rez.h5 files
# ---------------------------------------------------------------------------------------------
def recompute(ds, cfg=None, dry_run=False, force=False) -> bool:
    """Replace ``locomotion/*`` of an existing ``nir_rez.h5`` with the corrected computation.

    The old group is kept as ``locomotion_v1_buggy`` and ``format_version`` becomes 2. Prints the
    fraction of frames whose velocity sign changed and the mean |delta v|.
    """
    from .rez import read_group, write_group
    from .sync import load_sync_h5

    rez_path = os.path.join(ds.nir_dir, "nir_rez.h5")
    if not os.path.exists(rez_path):
        print(f"[recompute] {ds.name}: no {rez_path}; skipping")
        return False
    params_path = os.path.join(ds.nir_dir, "nir_params.json")
    p = Params.from_json(params_path) if os.path.exists(params_path) else Params()
    sync_path = os.path.join(ds.nir_dir, "sync_results.h5")
    sync = load_sync_h5(sync_path) if os.path.exists(sync_path) else None

    with h5py.File(rez_path, "r") as f:
        version = int(f.attrs.get("format_version", 1))
        if version >= 2 and not force and "locomotion" in f and f["locomotion"].attrs.get("method") == METHOD:
            print(f"[recompute] {ds.name}: already format {version} ({METHOD}); use --force to redo")
            return True
        frame_indices = f["frame_indices"][:]
        pos_stage = f["pos_stage_mm"][:]
        pos_feature = f["pos_feature"][:]
        old = read_group(f["locomotion"]) if "locomotion" in f else {}
        if sync is None and "sync" in f:
            sync = read_group(f["sync"])

    time_s = nir_frame_times(frame_indices, sync, p.save_nir_fps)
    kw = {}
    if cfg is not None:
        kw = dict(half_window_s=cfg.nir_half_window_s, reversal_thresh=cfg.nir_reversal_thresh,
                  reversal_min_s=cfg.nir_reversal_min_s)
    new = locomotion_from_raw(pos_stage, pos_feature, time_s, p, frame_indices=frame_indices, **kw)

    if "velocity" in old and len(old["velocity"]) == len(new["velocity"]):
        ov, nv = np.asarray(old["velocity"], float), new["velocity"]
        both = np.isfinite(ov) & np.isfinite(nv)
        flipped = float(np.mean(np.sign(ov[both]) != np.sign(nv[both]))) if both.any() else np.nan
        dv = float(np.mean(np.abs(ov[both] - nv[both]))) if both.any() else np.nan
        rev_old = float(np.mean(np.asarray(old.get("reversal_mask", 0), bool)))
        print(f"[recompute] {ds.name}: sign changed on {100 * flipped:.1f}% of frames, mean |dv| = {dv:.4f} mm/s; "
              f"reversing {100 * rev_old:.1f}% -> {100 * new['reversal_mask'].mean():.1f}% of frames")
    else:
        print(f"[recompute] {ds.name}: no comparable old velocity (old group missing or different length)")
    if dry_run:
        print("[recompute] dry run: file not modified")
        return True

    with h5py.File(rez_path, "r+") as f:
        if "locomotion" in f:
            if "locomotion_v1_buggy" in f:
                del f["locomotion"]
            else:
                f.move("locomotion", "locomotion_v1_buggy")
        write_group(f.create_group("locomotion"), new)
        f.attrs["format_version"] = 2
    print(f"[recompute] {ds.name}: wrote locomotion/* ({METHOD}); old group kept as locomotion_v1_buggy")
    return True
