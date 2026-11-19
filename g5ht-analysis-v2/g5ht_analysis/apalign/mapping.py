"""The A-P map: landmarks of one worm matched to the same landmarks of the reference worm.

Coordinates. Everything is a position along the straightened A-P axis, anterior = 0.
    native px   0 .. 500, 0.36 µm each (the registered volumes; landmarks are stored in this unit)
    column      0 .. 165, 1.08 µm each (the preprocessed product / kymographs; one column = 3 native px)
    µm          native px × 0.36  (column c is centred at (3 c + 1) × 0.36 µm)

The map is piecewise linear and monotone: between two neighbouring landmarks the worm is stretched or squeezed
uniformly so that both landmarks land on the reference worm's. Pure numpy; no data access here.
"""
from __future__ import annotations

import numpy as np

BIN = 3                 # native px per product column
PX_UM = 0.36            # µm per native px
COL_UM = BIN * PX_UM    # µm per column (1.08)
N_NATIVE = 500
N_COL = 166


def col_to_px(c):
    """Centre of column ``c`` in native px."""
    return np.asarray(c, float) * BIN + (BIN - 1) / 2.0


def px_to_col(x):
    return (np.asarray(x, float) - (BIN - 1) / 2.0) / BIN


def col_um(n: int = N_COL):
    """µm position of each column centre."""
    return col_to_px(np.arange(n)) * PX_UM


def _piecewise(x, xp, fp, mode: str):
    """Linear interpolation through (xp, fp) with a chosen continuation outside [xp[0], xp[-1]]."""
    x = np.asarray(x, float)
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    if mode == 'edge_slope':
        s0 = (fp[1] - fp[0]) / (xp[1] - xp[0])
        s1 = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    elif mode == 'unit':
        s0 = s1 = 1.0
    elif mode == 'nan':
        return np.where(lo | hi, np.nan, y)
    else:
        raise ValueError(f"extrapolate must be 'edge_slope', 'unit' or 'nan', not {mode!r}")
    y = np.where(lo, fp[0] + (x - xp[0]) * s0, y)
    return np.where(hi, fp[-1] + (x - xp[-1]) * s1, y)


class ApMap:
    """Map between one worm's A-P axis ("target") and the reference worm's, both in native px.

        m = ApMap({'nose': 30, 'mc': 200, 'grinder': 380}, {'nose': 43, 'mc': 234, 'grinder': 414})
        m.to_ref(200) -> 234        m.to_target(414) -> 380

    Only landmarks present in both dicts are used (at least two). They must be in the same anterior -> posterior
    order in both worms, with no two at the same place; otherwise ``ValueError``.
    """

    def __init__(self, target: dict, reference: dict, extrapolate: str = 'edge_slope', worm: str = '',
                 ref: str = '', dv_flip: bool = False):
        names = [n for n in reference if n in target and target[n] is not None and reference[n] is not None]
        names.sort(key=lambda n: reference[n])
        if len(names) < 2:
            raise ValueError(f'{worm or "the worm"} shares {len(names)} landmark(s) with the reference; a map needs '
                             f'at least 2')
        xt = np.array([float(target[n]) for n in names])
        xr = np.array([float(reference[n]) for n in names])
        if np.any(np.diff(xr) <= 0):
            raise ValueError(f'reference landmarks are not strictly ordered: {dict(zip(names, xr))}')
        if np.any(np.diff(xt) <= 0):
            bad = [f'{names[i]} ({xt[i]:.0f}) / {names[i + 1]} ({xt[i + 1]:.0f})'
                   for i in np.flatnonzero(np.diff(xt) <= 0)]
            raise ValueError(f'{worm or "the worm"}: landmarks out of anterior -> posterior order: {", ".join(bad)}')
        self.names, self.xt, self.xr = names, xt, xr
        self.extrapolate, self.worm, self.ref = extrapolate, worm, ref
        self.dv_flip = bool(dv_flip)       # True: this worm's dorso-ventral axis is reversed relative to the reference

    @classmethod
    def identity(cls, reference: dict, worm: str = '', dv_flip: bool = False):
        return cls(reference, reference, worm=worm, ref=worm, dv_flip=dv_flip)

    def to_ref(self, x):
        """Native px on this worm -> native px on the reference worm."""
        return _piecewise(x, self.xt, self.xr, self.extrapolate)

    def to_target(self, x):
        """Native px on the reference worm -> native px on this worm."""
        return _piecewise(x, self.xr, self.xt, self.extrapolate)

    def scales(self) -> np.ndarray:
        """Stretch of each segment: reference length / this worm's length (> 1 = this worm is shorter there)."""
        return np.diff(self.xr) / np.diff(self.xt)

    def segments(self) -> list:
        return [f'{a} → {b}' for a, b in zip(self.names[:-1], self.names[1:])]

    def __repr__(self):
        s = ', '.join(f'{k} ×{v:.2f}' for k, v in zip(self.segments(), self.scales()))
        return (f'ApMap({self.worm or "?"} → {self.ref or "ref"}: {len(self.names)} points; {s}'
                f'{"; D-V flipped" if self.dv_flip else ""})')


def _sample(A, pos):
    """Linear interpolation of ``A`` (..., n) along its last axis at fractional indices ``pos`` (m,).
    NaN where ``pos`` is off the grid or either neighbour is NaN."""
    A = np.asarray(A, float)
    n = A.shape[-1]
    pos = np.asarray(pos, float)
    ok = np.isfinite(pos) & (pos >= 0) & (pos <= n - 1)
    p = np.where(ok, pos, 0.0)
    i0 = np.clip(np.floor(p).astype(int), 0, n - 2) if n > 1 else np.zeros(p.shape, int)
    w = p - i0
    a0, a1 = A[..., i0], A[..., np.minimum(i0 + 1, n - 1)]
    out = np.where(w == 0, a0, a0 * (1 - w) + a1 * w)      # w == 0: an exact sample needs only one neighbour
    return np.where(ok, out, np.nan)


def warp_columns(A, m: ApMap, valid=None, n_out: int | None = None):
    """Put ``A`` (..., n columns on the worm's own grid) onto the reference worm's columns.

    Output column j holds the worm's value at the place that corresponds to reference column j. ``valid`` (n,)
    bool marks usable input columns; unusable or off-grid places are NaN in the output."""
    A = np.array(A, float)
    if valid is not None:
        A[..., ~np.asarray(valid, bool)] = np.nan
    n_out = A.shape[-1] if n_out is None else n_out
    return _sample(A, px_to_col(m.to_target(col_to_px(np.arange(n_out)))))


def warp_native(A, m: ApMap, n_out: int | None = None):
    """As ``warp_columns`` for arrays whose last axis is native px (RFP images (H, 500), profiles (500,))."""
    A = np.asarray(A, float)
    n_out = A.shape[-1] if n_out is None else n_out
    return _sample(A, m.to_target(np.arange(n_out, dtype=float)))


# ----------------------------------------------------------------------------- point sets
# A point has a stable id (a string, never reused; what the files store) and a NUMBER (what the user sees): its rank
# along the reference worm's A-P axis, '1' = most anterior. Adding a reference point between two others therefore
# renumbers the points behind it, while every saved file stays valid.
MIN_GAP = 1.0           # native px: two points of one worm are never closer than this


def order(ref: dict) -> list:
    """Point ids sorted anterior -> posterior on the reference (ties broken by id for determinism)."""
    return sorted(ref, key=lambda i: (float(ref[i]), str(i)))


def numbers(ref: dict) -> dict:
    """{id: number} with number = '1', '2', ... in the reference's anterior -> posterior order."""
    return {i: str(k + 1) for k, i in enumerate(order(ref))}


def renumber(lm: dict, ref: dict) -> dict:
    """``lm`` ({id: px}) keyed by number instead of id, in number order; points the reference lacks are dropped."""
    num = numbers(ref)
    return {num[i]: float(lm[i]) for i in order(ref) if i in lm and lm[i] is not None}


def bounds(lm: dict, ref: dict, pid, gap: float = MIN_GAP, n: int = N_NATIVE) -> tuple:
    """(lo, hi) native px that point ``pid`` may take in ``lm`` so that the worm's points keep the reference's
    order: between its nearest placed neighbours (in reference order), ``gap`` away from each, inside the image.
    For a point of the reference itself pass ``lm = ref``. lo > hi means there is no room."""
    ids = order(ref) if pid in ref else order({**ref, pid: lm.get(pid, 0.0)})
    k = ids.index(pid)
    prev = [lm[i] for i in ids[:k] if i in lm]
    nxt = [lm[i] for i in ids[k + 1:] if i in lm]
    return (max(prev) + gap if prev else 0.0), (min(nxt) - gap if nxt else float(n - 1))


def in_order(lm: dict, ref: dict) -> bool:
    """True when the worm's points (those the reference has) are strictly in the reference's order."""
    x = [lm[i] for i in order(ref) if i in lm]
    return all(b > a for a, b in zip(x[:-1], x[1:]))


def spread(lm: dict, ref: dict, gap: float = MIN_GAP, n: int = N_NATIVE) -> dict:
    """``lm`` clipped into the image and nudged so that it is strictly in the reference's order (starting guesses)."""
    out, last = {}, -gap
    ids = [i for i in order(ref) if i in lm]
    for k, i in enumerate(ids):
        hi = n - 1 - gap * (len(ids) - 1 - k)
        out[i] = last = float(min(max(lm[i], last + gap, 0.0), hi))
    return out


def review(lm: dict, ref: dict, snapshot: dict | None, tol: float = 0.5) -> list:
    """Reasons a saved worm should be looked at again, [] when it is up to date.

    ``lm`` the worm's points, ``ref`` the reference's current points, ``snapshot`` the reference's points as they
    were when the worm was saved (None = unknown, e.g. an old file)."""
    num, out = numbers(ref), []
    shared = [i for i in order(ref) if i in lm]
    if len(shared) < 2:
        out.append(f'only {len(shared)} point(s) shared with the reference')
    elif not in_order(lm, ref):
        out.append('points not in the reference\'s order')
    missing = [num[i] for i in order(ref) if i not in lm]
    if missing:
        out.append(f"point {', '.join(missing)} not placed")
    if snapshot:
        moved = [num[i] for i in shared if i in snapshot and abs(snapshot[i] - ref[i]) > tol]
        if moved:
            out.append(f"reference point {', '.join(moved)} moved since this worm was saved")
    return out


def flip_dv(A, m, axis: int = -2):
    """``A`` with its dorso-ventral axis reversed when the worm's saved D-V flip is on (``m`` = ApMap or bool);
    unchanged otherwise. ``axis`` = the D-V (image row) axis of ``A``: -2 for (..., H, W) images and volumes.

    The straightened grid is centred on the worm's centreline, so reversing the rows mirrors the worm about its
    midline. Valid for the native grid (200 rows) and the product grid (66 rows = 198 native px: the two differ
    by under one product row)."""
    flip = m.dv_flip if isinstance(m, ApMap) else bool(m)
    return np.flip(A, axis=axis) if flip else np.asarray(A)


def warp_image(A, m: ApMap, native: bool = True):
    """Both steps for arrays (..., D-V, A-P): the A-P map (``warp_native`` or ``warp_columns``) and the saved
    D-V flip. This is the call for 3-D work (A-P, D-V, time): e.g. ``warp_image(X, m, native=False)`` for a
    product array X (T, 66, 166)."""
    return flip_dv(warp_native(A, m) if native else warp_columns(A, m), m, axis=-2)


def leave_one_out(target: dict, reference: dict, extrapolate: str = 'edge_slope') -> dict:
    """{landmark: error in µm} when that landmark is left out of the map and predicted from the others.

    After mapping, the landmarks used coincide with the reference by construction, so they say nothing about
    accuracy. This does: positive = the held-out landmark lands posterior of the reference's. Interior landmarks
    test interpolation; the first and last test extrapolation (usually worse). Needs >= 3 shared landmarks."""
    names = [n for n in reference if target.get(n) is not None and reference.get(n) is not None]
    out = {}
    if len(names) < 3:
        return out
    for k in names:
        t = {n: target[n] for n in names if n != k}
        r = {n: reference[n] for n in names if n != k}
        out[k] = float((ApMap(t, r, extrapolate).to_ref(target[k]) - reference[k]) * PX_UM)
    return out


def segment_table(maps: dict):
    """Per worm and segment: length on the worm (µm), on the reference (µm) and the stretch factor."""
    import pandas as pd
    rows = []
    for w, m in maps.items():
        for seg, lt, lr in zip(m.segments(), np.diff(m.xt), np.diff(m.xr)):
            rows.append({'worm': w, 'segment': seg, 'length_um': lt * PX_UM, 'reference_um': lr * PX_UM,
                         'stretch': lr / lt})
    return pd.DataFrame(rows)
