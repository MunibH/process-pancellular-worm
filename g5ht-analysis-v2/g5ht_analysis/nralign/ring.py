"""The donut model of the nerve-ring cross-section, and the map between two worms' rings. Pure numpy.

The section plane has two axes, both in µm:
    M-L  medio-lateral = imaging depth z (39 slices x 1.08 µm; 0 = first slice)
    D-V  dorso-ventral = image rows (200 native rows x 0.36 µm, or 66 product rows x 1.08 µm; 0 = first row)
Sections are stored as arrays ``[..., M-L, D-V]`` (the order of the product volume ``[z, row]``) with pixel
centres at ``(i + 0.5) * spacing``.

Frames. The RAW frame is the image as stored. The ALIGNED frame is the raw frame with the D-V axis reversed
(dv -> DV_MAX - dv) when the worm's saved D-V flip (notebook 22) is on; in the aligned frame every worm has the
same D-V orientation as the reference. Rings are saved in the raw frame (``Ring.flipped`` converts) and everything
below that compares worms works in the aligned frame.

A ``Ring`` is a centre and, for the inner and the outer edge, one radius per side (right, bottom, left, top =
0, 90, 180, 270 degrees; "bottom" = larger D-V, drawn downward as in the images). Between sides the radius follows
a quarter ellipse, so 4 equal radii give a circle and unequal ones a smooth egg shape. Every point of the plane
then has ring coordinates
    theta   angle about the centre (radians, 0 = right, increasing towards bottom)
    rho     normalised radius: 0 centre, 1 inner edge, 2 outer edge; beyond the outer edge rho = 1 + r / r_outer
Two worms are matched by giving the same (theta, rho) the same place: ``RingMap``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ML_UM = 1.08            # µm per z slice
DV_UM = 0.36            # µm per native row
DVP_UM = 1.08           # µm per product row
N_ML, N_DV, N_DVP = 39, 200, 66
ML_MAX = N_ML * ML_UM   # 42.12 µm
DV_MAX = N_DV * DV_UM   # 72.0 µm (the product grid covers 71.28 of it)
MARGIN = 12.0           # µm: an outer-edge handle may sit this far outside the image (ring cut by the image edge)
MIN_R = 1.0             # µm: smallest inner radius
MIN_GAP = 1.0           # µm: smallest ring thickness (outer - inner)

SIDES = ('right', 'bottom', 'left', 'top')
EDGES = ('in', 'out')
HANDLES = ('centre',) + tuple(f'{e}_{s}' for e in EDGES for s in SIDES)
_AXIS = {'right': (0, +1), 'left': (0, -1), 'bottom': (1, +1), 'top': (1, -1)}      # (0 = M-L | 1 = D-V, sign)


def _four(r) -> tuple:
    if isinstance(r, dict):
        r = [r[s] for s in SIDES]
    r = np.broadcast_to(np.asarray(r, float), (4,))
    return tuple(float(v) for v in r)


@dataclass(frozen=True)
class Ring:
    """Centre (µm) and inner / outer radii (µm) at the 4 sides, in SIDES order. Immutable: edits return a copy."""
    c_ml: float
    c_dv: float
    r_in: tuple
    r_out: tuple

    def __post_init__(self):
        object.__setattr__(self, 'c_ml', float(self.c_ml))
        object.__setattr__(self, 'c_dv', float(self.c_dv))
        object.__setattr__(self, 'r_in', _four(self.r_in))
        object.__setattr__(self, 'r_out', _four(self.r_out))

    # ------------------------------------------------------------- construction / storage
    @classmethod
    def from_dict(cls, d: dict) -> 'Ring':
        return cls(d['c_ml'], d['c_dv'], d['r_in'], d['r_out'])

    def as_dict(self) -> dict:
        return {'c_ml': round(self.c_ml, 3), 'c_dv': round(self.c_dv, 3),
                'r_in': {s: round(v, 3) for s, v in zip(SIDES, self.r_in)},
                'r_out': {s: round(v, 3) for s, v in zip(SIDES, self.r_out)}}

    def problems(self) -> list:
        """Why this ring cannot be used ([] = fine)."""
        out = []
        vals = self.r_in + self.r_out + (self.c_ml, self.c_dv)
        if not all(np.isfinite(vals)):
            return ['a value is not finite']
        for s, a, b in zip(SIDES, self.r_in, self.r_out):
            if a < MIN_R - 1e-9:
                out.append(f'inner {s} radius below {MIN_R:g} µm')
            if b < a + MIN_GAP - 1e-9:
                out.append(f'outer {s} edge not outside the inner one')
        return out

    def flipped(self) -> 'Ring':
        """The same ring with the D-V axis reversed (raw frame <-> aligned frame of a D-V-flipped worm)."""
        sw = lambda r: (r[0], r[3], r[2], r[1])                             # noqa: E731  swap bottom and top
        return Ring(self.c_ml, DV_MAX - self.c_dv, sw(self.r_in), sw(self.r_out))

    def aligned(self, dv_flip: bool) -> 'Ring':
        return self.flipped() if dv_flip else self

    def recentred(self) -> 'Ring':
        """Centre moved to the middle of the inner edge, every handle staying where it is (radii recomputed)."""
        dm = (self.r_in[0] - self.r_in[2]) / 2
        dd = (self.r_in[1] - self.r_in[3]) / 2
        sh = lambda r: (r[0] - dm, r[1] - dd, r[2] + dm, r[3] + dd)        # noqa: E731
        return Ring(self.c_ml + dm, self.c_dv + dd, sh(self.r_in), sh(self.r_out))

    # ------------------------------------------------------------- geometry
    def r(self, name: str) -> float:
        """Radius of handle ``name`` ('in_top', 'out_left', ...)."""
        e, s = name.split('_')
        return (self.r_in if e == 'in' else self.r_out)[SIDES.index(s)]

    def radius(self, theta, edge: str = 'in'):
        """Radius of the inner / outer edge at angle(s) ``theta`` (radians)."""
        r = self.r_in if edge == 'in' else self.r_out
        c, s = np.cos(theta), np.sin(theta)
        a = np.where(c >= 0, r[0], r[2])
        b = np.where(s >= 0, r[1], r[3])
        return a * b / np.sqrt((b * c) ** 2 + (a * s) ** 2)

    def to_polar(self, ml, dv):
        """(theta, rho) of points (ml, dv) in µm."""
        dx, dy = np.asarray(ml, float) - self.c_ml, np.asarray(dv, float) - self.c_dv
        r = np.hypot(dx, dy)
        th = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        ri, ro = self.radius(th, 'in'), self.radius(th, 'out')
        rho = np.where(r <= ri, r / ri, np.where(r <= ro, 1 + (r - ri) / (ro - ri), 1 + r / ro))
        return th, rho

    def from_polar(self, theta, rho):
        """(ml, dv) in µm of ring coordinates (theta, rho)."""
        theta, rho = np.asarray(theta, float), np.asarray(rho, float)
        ri, ro = self.radius(theta, 'in'), self.radius(theta, 'out')
        r = np.where(rho <= 1, rho * ri, np.where(rho <= 2, ri + (rho - 1) * (ro - ri), (rho - 1) * ro))
        return self.c_ml + r * np.cos(theta), self.c_dv + r * np.sin(theta)

    def curve(self, edge: str = 'in', n: int = 181):
        """(ml, dv) of the closed inner / outer edge, for drawing."""
        th = np.linspace(0, 2 * np.pi, n)
        r = self.radius(th, edge)
        return self.c_ml + r * np.cos(th), self.c_dv + r * np.sin(th)

    def handle_xy(self, name: str) -> tuple:
        """(ml, dv) of a handle: 'centre' or '<in|out>_<side>'."""
        if name == 'centre':
            return self.c_ml, self.c_dv
        ax, sg = _AXIS[name.split('_')[1]]
        r = self.r(name)
        return (self.c_ml + sg * r, self.c_dv) if ax == 0 else (self.c_ml, self.c_dv + sg * r)

    def limits(self, name: str) -> tuple:
        """(lo, hi) radius a handle may take: inner between MIN_R and the outer edge, outer between the inner edge
        and MARGIN outside the image. For 'centre': ((ml lo, ml hi), (dv lo, dv hi))."""
        if name == 'centre':
            return (0.0, ML_MAX), (0.0, DV_MAX)
        e, s = name.split('_')
        k = SIDES.index(s)
        if e == 'in':
            return MIN_R, self.r_out[k] - MIN_GAP
        ax, sg = _AXIS[s]
        c, top = (self.c_ml, ML_MAX) if ax == 0 else (self.c_dv, DV_MAX)
        room = (top - c if sg > 0 else c) + MARGIN
        return self.r_in[k] + MIN_GAP, max(room, self.r_in[k] + MIN_GAP)

    def moved(self, name: str, ml: float, dv: float) -> 'Ring':
        """The ring with handle ``name`` dragged to (ml, dv). A side handle only moves along its own axis and stops
        at its limits; 'centre' moves the whole ring and stays inside the image."""
        if name == 'centre':
            (a, b), (c, d) = self.limits('centre')
            return Ring(min(max(ml, a), b), min(max(dv, c), d), self.r_in, self.r_out)
        e, s = name.split('_')
        ax, sg = _AXIS[s]
        r = sg * ((ml - self.c_ml) if ax == 0 else (dv - self.c_dv))
        lo, hi = self.limits(name)
        r = float(min(max(r, lo), hi))
        k = SIDES.index(s)
        rin, rout = list(self.r_in), list(self.r_out)
        (rin if e == 'in' else rout)[k] = r
        return Ring(self.c_ml, self.c_dv, rin, rout)

    def nudged(self, name: str, d_ml: float = 0.0, d_dv: float = 0.0) -> 'Ring':
        x, y = self.handle_xy(name)
        return self.moved(name, x + d_ml, y + d_dv)

    def at(self, c_ml: float, c_dv: float) -> 'Ring':
        return Ring(c_ml, c_dv, self.r_in, self.r_out).moved('centre', c_ml, c_dv)


class RingMap:
    """Map between a worm's ring and the reference worm's ring, both given in the ALIGNED frame.

        m.to_ref(ml, dv)      where a place of this worm lies in the reference worm's section
        m.to_target(ml, dv)   the inverse
        m.dv_flip             this worm's D-V flip (needed to read its raw arrays: ``warp_section`` does that)
        m.target, m.reference the two rings (aligned frame)
    Same (theta, rho) = same place. The map is continuous and one-to-one."""

    def __init__(self, target: Ring, reference: Ring, worm: str = '', ref: str = '', dv_flip: bool = False):
        for who, r in ((worm or 'worm', target), (ref or 'reference', reference)):
            bad = r.problems()
            if bad:
                raise ValueError(f'{who}: {"; ".join(bad)}')
        self.target, self.reference, self.worm, self.ref, self.dv_flip = target, reference, worm, ref, bool(dv_flip)

    @classmethod
    def identity(cls, reference: Ring, worm: str = '', dv_flip: bool = False):
        return cls(reference, reference, worm, worm, dv_flip)

    def to_ref(self, ml, dv):
        return self.reference.from_polar(*self.target.to_polar(ml, dv))

    def to_target(self, ml, dv):
        return self.target.from_polar(*self.reference.to_polar(ml, dv))

    def scales(self) -> dict:
        """{handle: reference / worm}: inner radius for 'in_*', ring thickness for 'out_*' (1 = same size)."""
        out = {}
        for k, s in enumerate(SIDES):
            out[f'in_{s}'] = self.reference.r_in[k] / self.target.r_in[k]
            out[f'out_{s}'] = (self.reference.r_out[k] - self.reference.r_in[k]) / (self.target.r_out[k] - self.target.r_in[k])
        return out

    def __repr__(self):
        return (f'RingMap({self.worm or "?"} -> {self.ref or "?"}, dv_flip={self.dv_flip}, '
                f'inner x{np.mean([v for k, v in self.scales().items() if k.startswith("in")]):.2f}, '
                f'thickness x{np.mean([v for k, v in self.scales().items() if k.startswith("out")]):.2f})')


# ----------------------------------------------------------------------------- grids and resampling
def centres(n: int, d: float) -> np.ndarray:
    return (np.arange(n) + 0.5) * d


def grid(n_ml: int = N_ML, n_dv: int = N_DVP, d_ml: float = ML_UM, d_dv: float = DVP_UM):
    """Pixel-centre coordinates (ML, DV), each of shape (n_ml, n_dv), µm."""
    return np.meshgrid(centres(n_ml, d_ml), centres(n_dv, d_dv), indexing='ij')


def sample(A, ml, dv, d_ml: float = ML_UM, d_dv: float = DVP_UM, flip: bool = False):
    """Values of the RAW-frame section(s) ``A[..., M-L, D-V]`` at ALIGNED-frame points (ml, dv) in µm (arrays of
    one shape S) -> ``[..., *S]``. Bilinear between pixel centres, ignoring NaN pixels; NaN where less than half
    of the interpolation weight falls on finite pixels inside the grid. ``flip`` = the worm's D-V flip."""
    A = np.asarray(A)
    ml, dv = np.broadcast_arrays(np.asarray(ml, float), np.asarray(dv, float))
    if flip:
        dv = DV_MAX - dv
    shape = ml.shape
    x, y = ml.ravel() / d_ml - 0.5, dv.ravel() / d_dv - 0.5
    n_ml, n_dv = A.shape[-2:]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    num = np.zeros(A.shape[:-2] + x.shape)
    den = np.zeros(A.shape[:-2] + x.shape)
    for ix, wx in ((x0, 1 - fx), (x0 + 1, fx)):
        for iy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            inside = (ix >= 0) & (ix < n_ml) & (iy >= 0) & (iy < n_dv)
            v = A[..., np.clip(ix, 0, n_ml - 1).astype(int), np.clip(iy, 0, n_dv - 1).astype(int)]
            good = np.isfinite(v) & inside
            w = wx * wy
            num += np.where(good, v, 0.0) * w
            den += good * w
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(den >= 0.5, num / den, np.nan)
    return out.reshape(A.shape[:-2] + shape)


def warp_section(A, m: RingMap, d_in: tuple = (ML_UM, DVP_UM), out: tuple | None = None):
    """Section(s) ``A[..., M-L, D-V]`` of worm ``m.worm`` (RAW frame, pixel sizes ``d_in``) resampled onto the
    reference worm's section (ALIGNED frame). ``out`` = (n_ml, n_dv, d_ml, d_dv) of the output grid; default: the
    grid of ``A``. After this, pixel [i, j] is the same place of the ring in every worm."""
    A = np.asarray(A)
    out = out or (A.shape[-2], A.shape[-1], d_in[0], d_in[1])
    ML, DV = grid(*out)
    return sample(A, *m.to_target(ML, DV), d_in[0], d_in[1], m.dv_flip)


def polar_grid(n_theta: int = 36, n_rho: int = 24, rho_max: float = 3.0):
    """Bin centres (theta in radians, rho) of the unrolled ring."""
    return (np.arange(n_theta) + 0.5) * 2 * np.pi / n_theta, (np.arange(n_rho) + 0.5) * rho_max / n_rho


def unroll(A, ring: Ring, flip: bool = False, d_in: tuple = (ML_UM, DVP_UM), n_theta: int = 36, n_rho: int = 24,
           rho_max: float = 3.0):
    """Section(s) ``A[..., M-L, D-V]`` (RAW frame) sampled on the worm's own ring coordinates ->
    ``[..., theta, rho]``. ``ring`` is the worm's ring in the ALIGNED frame, ``flip`` its D-V flip. Because theta
    and rho are anatomical, unrolled sections of different worms can be averaged directly."""
    th, rho = polar_grid(n_theta, n_rho, rho_max)
    TH, RHO = np.meshgrid(th, rho, indexing='ij')
    return sample(A, *ring.from_polar(TH, RHO), d_in[0], d_in[1], flip)


def ring_coords(ring: Ring, flip: bool = False, n_ml: int = N_ML, n_dv: int = N_DVP, d_ml: float = ML_UM,
                d_dv: float = DVP_UM):
    """(theta, rho) of every pixel of a RAW-frame grid, for a worm whose ALIGNED-frame ring is ``ring``."""
    ML, DV = grid(n_ml, n_dv, d_ml, d_dv)
    return ring.to_polar(ML, DV_MAX - DV if flip else DV)


ZONES = ('inside', 'ring', 'outside')          # rho 0-1 (within the inner edge), 1-2 (the ring), 2-2.5 (just beyond)


def zone_means(A, ring: Ring, flip: bool = False, d_in: tuple = (ML_UM, DVP_UM), edges=(0.0, 1.0, 2.0, 2.5)):
    """Mean of ``A[..., M-L, D-V]`` (RAW frame) over the pixels of each rho zone -> ``[..., n_zones]``. NaN pixels
    are ignored; a zone without finite pixels is NaN."""
    A = np.asarray(A, float)
    _, rho = ring_coords(ring, flip, A.shape[-2], A.shape[-1], d_in[0], d_in[1])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (rho >= a) & (rho < b)
        v = A[..., sel]
        n = np.isfinite(v).sum(-1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out.append(np.where(n > 0, np.nansum(v, -1) / n, np.nan))
    return np.stack(out, -1)


def leave_one_out(target: Ring, reference: Ring) -> dict:
    """{handle: error in µm} when one radius is left out and predicted from the other three of the same edge
    (reference radius divided by the mean stretch of the other three). After mapping, the 8 handles coincide
    with the reference's by construction; this is the number that says how well a ring is predicted where no
    handle was placed. Positive = the predicted edge lies further from the centre than the placed one."""
    out = {}
    for e, rt, rr in (('in', target.r_in, reference.r_in), ('out', target.r_out, reference.r_out)):
        for k, s in enumerate(SIDES):
            others = [j for j in range(4) if j != k]
            scale = np.mean([rt[j] / rr[j] for j in others])
            out[f'{e}_{s}'] = float(rr[k] * scale - rt[k])
    return out


def centroid(img, d_ml: float = ML_UM, d_dv: float = DV_UM) -> tuple:
    """Intensity-weighted centre (ml, dv in µm) of a section ``img[M-L, D-V]`` (above its median)."""
    a = np.nan_to_num(np.asarray(img, float))
    w = np.clip(a - np.median(a), 0, None)
    if w.sum() <= 0:
        return a.shape[0] * d_ml / 2, a.shape[1] * d_dv / 2
    ML, DV = grid(a.shape[0], a.shape[1], d_ml, d_dv)
    return float((w * ML).sum() / w.sum()), float((w * DV).sum() / w.sum())
