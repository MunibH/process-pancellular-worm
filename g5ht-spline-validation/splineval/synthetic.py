"""Synthetic worms with a known centerline: ground truth for the end/tip behaviour of every method.

A smooth random heading curve is integrated at 1 px, given a width profile (constant body, cosine
taper to a blunt nose at the head, rounded cap at the tail; asymmetric so the ends are
distinguishable), optionally pushed through the image border at one or both ends (the worm leaves
the 512 frame often in real data) and rasterised. ``noise=True`` perturbs the boundary and punches
holes to mimic DeepLab masks. :class:`SyntheticDataset` exposes the :class:`~splineval.io.SplineDataset`
interface so every notebook/batch function runs without real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import morphology

from . import curves
from .methods import list_methods, run_method

SHAPE = (512, 512)


@dataclass
class Truth:
    curve: np.ndarray        # (N, 2) (y, x) head -> tail, in-frame part, 1 px spacing, reaching the mask tips
    mask: np.ndarray         # (H, W) bool
    tip_head: np.ndarray
    tip_tail: np.ndarray
    head_dir: np.ndarray     # outward unit direction at the head tip
    tail_dir: np.ndarray
    clipped_head: bool
    clipped_tail: bool
    seed: int
    noise: bool

    @property
    def length(self) -> float:
        return curves.total_length(self.curve)


def random_centerline(rng, length=(500, 750), amp_rad=0.9, n_modes=3):
    """Arc-length parametrised smooth curve (1 px steps) with heading = sum of sinusoidal modes."""
    L = int(rng.uniform(*length))
    s = np.arange(L + 1, dtype=float)
    phi = rng.uniform(0, 2 * np.pi) * np.ones_like(s)
    for k in range(1, n_modes + 1):
        a = amp_rad * rng.uniform(0.3, 1.0) / k
        phi += a * np.sin(2 * np.pi * k * s / L + rng.uniform(0, 2 * np.pi))
    y = np.concatenate([[0.0], np.cumsum(np.sin(phi[:-1]))])
    x = np.concatenate([[0.0], np.cumsum(np.cos(phi[:-1]))])
    return np.column_stack([y, x])


def width_profile(s, L, w0=110.0, head_len=90.0, head_tip=0.35, tail_len=160.0):
    """Body width at arc position ``s`` (0 = head tip, ``L`` = tail tip)."""
    s = np.asarray(s, float)
    w = np.full_like(s, w0)
    h = s < head_len
    w[h] = w0 * (head_tip + (1 - head_tip) * 0.5 * (1 - np.cos(np.pi * s[h] / head_len)))
    tl = s > L - tail_len
    u = np.clip((L - s[tl]) / tail_len, 0, 1)           # 1 at the start of the cap, 0 at the tail tip
    w[tl] = np.minimum(w[tl], w0 * np.sqrt(np.clip(1 - (u - 1) ** 2, 0, 1)))
    return w


def rasterize(curve, widths, shape=SHAPE):
    """Mask of pixels within ``widths/2`` of their nearest curve sample (round caps appear naturally)."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    d, idx = cKDTree(curve).query(pts, workers=1)
    return (d <= widths[idx] / 2).reshape(H, W)


def deeplab_noise(mask, rng, sigma=6.0, amp=4.0, holes=3, hole_r=(3, 8)):
    """Displace the boundary by a smooth random field (±amp px) and punch a few small holes."""
    sd = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
    field = ndimage.gaussian_filter(rng.standard_normal(mask.shape), sigma)
    field *= amp / max(field.std(), 1e-9)
    out = sd + field > 0
    out = morphology.opening(out, morphology.disk(2))
    ys, xs = np.argwhere(mask).T
    for _ in range(holes):
        if len(ys) == 0:
            break
        j = rng.integers(len(ys))
        r = rng.integers(*hole_r)
        yy, xx = np.ogrid[0:mask.shape[0], 0:mask.shape[1]]
        out &= (yy - ys[j]) ** 2 + (xx - xs[j]) ** 2 > r ** 2
    return out


def _outside(p, shape):
    H, W = shape
    return not (0 <= p[0] < H and 0 <= p[1] < W)


def _push_out(c, end, d, shape):
    """Translate ``c`` along the outward direction of end ``end`` so that tip lies ``d`` px past the border."""
    H, W = shape
    e = c[end]
    u = curves.unit(c[0] - c[20]) if end == 0 else curves.unit(c[-1] - c[-21])
    ks = []
    for ax, lim in ((0, H - 1), (1, W - 1)):
        if u[ax] > 1e-9:
            ks.append((lim - e[ax]) / u[ax])
        elif u[ax] < -1e-9:
            ks.append((0 - e[ax]) / u[ax])
    k = max(min(ks), 0.0)
    return c + (k + d) * u


def _longest_run(inside):
    """(a, b) inclusive index bounds of the longest True run."""
    best, a = (0, -1), None
    for i, v in enumerate(list(inside) + [False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            if i - a > best[1] - best[0] + 1:
                best = (a, i - 1)
            a = None
    return best


def _place(c, margin, rng, shape, clip, out_px):
    """Random rotation + position by clip type (see :func:`make_worm`); None if no try satisfied it."""
    H, W = shape
    c0 = c - c.mean(axis=0)
    want_h, want_t = clip in ("head", "both"), clip in ("tail", "both")
    for _ in range(30):
        th = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        cc = c0 @ R.T
        if clip == "none":
            cc = cc + np.array([H / 2, W / 2]) + rng.uniform(-40, 40, 2)
        elif clip == "head":                         # tail tip inside, head pushed out
            cc = cc - cc[-1] + rng.uniform(margin + 40, np.array([H, W]) - margin - 40, 2)
            cc = _push_out(cc, 0, rng.uniform(*out_px), shape)
        else:                                        # "tail" / "both": head tip inside, long worm
            cc = cc - cc[0] + rng.uniform(margin + 40, np.array([H, W]) - margin - 40, 2)
            if clip == "both":
                cc = _push_out(cc, 0, rng.uniform(*out_px), shape)
        inside = (cc[:, 0] >= 0) & (cc[:, 0] < H) & (cc[:, 1] >= 0) & (cc[:, 1] < W)
        fits = ((cc[:, 0] >= margin) & (cc[:, 0] <= H - 1 - margin) & (cc[:, 1] >= margin)
                & (cc[:, 1] <= W - 1 - margin))
        a, b = _longest_run(inside)
        ok = (_outside(cc[0], shape) == want_h and _outside(cc[-1], shape) == want_t and b - a + 1 >= 250)
        if clip == "none":
            ok = fits.all()
        elif not want_h:
            ok = ok and fits[0]                      # an in-frame head keeps its whole cap in the frame
        if ok:
            return cc
    return None


def make_worm(seed=0, clip="tail", noise=False, shape=SHAPE, out_px=(50, 150), **kw) -> Truth:
    """One synthetic worm. The confocal field of view (184 um) holds only the anterior part of the
    worm, so in real data the posterior end is always cut by the frame and the head usually is not:
    ``clip="tail"`` (default) models that with a long worm whose head tip is inside the frame;
    ``"both"`` also pushes the head 50-150 px out; ``"none"`` is a short worm entirely in the frame
    (sanity check); ``"head"`` is the mirror case (tail in, head out)."""
    rng = np.random.default_rng(seed)
    H, W = shape
    ckw = {k: v for k, v in kw.items() if k in ("length", "amp_rad", "n_modes")}
    if "length" not in ckw:
        ckw["length"] = (900, 1400) if clip in ("tail", "both") else (450, 700)
    wkw = {k: v for k, v in kw.items() if k in ("w0", "head_len", "head_tip", "tail_len")}
    c = random_centerline(rng, **ckw)
    L = curves.total_length(c)
    s = curves.arc_lengths(c)
    widths = width_profile(s, L, **wkw)
    placed = None
    while placed is None:
        placed = _place(c, widths.max() / 2 + 2, rng, shape, clip, out_px)
        if placed is None:                     # too long to fit: shrink from the tail and retry
            keep = int(0.9 * len(c))
            if keep < 200:
                raise RuntimeError("cannot place synthetic worm")
            c = c[:keep]                       # recompute the taper for the new length (no blunt tail)
            widths = width_profile(curves.arc_lengths(c), curves.total_length(c), **wkw)
    c = placed
    full_mask = rasterize(c, widths, shape)   # the nearest-sample rule gives the head a round cap
    mask = deeplab_noise(full_mask, rng) if noise else full_mask
    # the truth continues straight through the cap to its apex (medial axis of a half-disk)
    cap = widths[0] / 2
    tip = c[0] + cap * curves.unit(c[0] - c[1])
    ext = np.linspace(tip, c[0], int(round(cap)) + 1)[:-1]
    c = np.vstack([ext, c]) if len(ext) else c
    inside = (c[:, 0] >= 0) & (c[:, 0] < H) & (c[:, 1] >= 0) & (c[:, 1] < W)
    a, b = _longest_run(inside)
    cur = c[a:b + 1]
    return Truth(curve=cur, mask=mask, tip_head=cur[0].copy(), tip_tail=cur[-1].copy(),
                 head_dir=curves.unit(cur[0] - cur[min(20, len(cur) - 1)]),
                 tail_dir=curves.unit(cur[-1] - cur[max(0, len(cur) - 21)]),
                 clipped_head=a > 0, clipped_tail=b < len(c) - 1, seed=seed, noise=noise)


# ---------------------------------------------------------------------------------------------
# errors vs truth
# ---------------------------------------------------------------------------------------------
def truth_error(est, truth: Truth) -> dict:
    """Distance/tip/tangent errors of an estimated centerline against the truth (orientation matched
    by endpoint proximity). All in px / deg; NaN if the estimate is empty."""
    out = dict(mean_dist=np.nan, hausdorff=np.nan, mean_dist_head50=np.nan, max_dist_head50=np.nan,
               mean_dist_tail50=np.nan, max_dist_tail50=np.nan, tip_err_head=np.nan, tip_err_tail=np.nan,
               end_tangent_err_head=np.nan, end_tangent_err_tail=np.nan, length_ratio=np.nan, flipped=False)
    est = np.asarray(est, float).reshape(-1, 2)
    if len(est) < 2:
        return out
    E = curves.resample(est, 1.0)
    T = truth.curve
    if np.linalg.norm(E[0] - T[0]) + np.linalg.norm(E[-1] - T[-1]) > np.linalg.norm(E[0] - T[-1]) + np.linalg.norm(E[-1] - T[0]):
        E = E[::-1]
        out["flipped"] = True
    dE, _ = cKDTree(T).query(E, workers=1)        # est -> truth
    dT, _ = cKDTree(E).query(T, workers=1)        # truth -> est
    out["mean_dist"] = float(0.5 * (dE.mean() + dT.mean()))
    out["hausdorff"] = float(max(dE.max(), dT.max()))
    out["mean_dist_head50"] = float(0.5 * (dE[:50].mean() + dT[:50].mean()))
    out["max_dist_head50"] = float(max(dE[:50].max(), dT[:50].max()))
    out["mean_dist_tail50"] = float(0.5 * (dE[-50:].mean() + dT[-50:].mean()))
    out["max_dist_tail50"] = float(max(dE[-50:].max(), dT[-50:].max()))
    out["tip_err_head"] = float(np.linalg.norm(E[0] - truth.tip_head))
    out["tip_err_tail"] = float(np.linalg.norm(E[-1] - truth.tip_tail))
    out["end_tangent_err_head"] = curves.angle_deg(curves.end_direction(E, 20, 0), truth.head_dir)
    out["end_tangent_err_tail"] = curves.angle_deg(curves.end_direction(E, 20, -1), truth.tail_dir)
    out["length_ratio"] = float(curves.total_length(E) / max(truth.length, 1e-9))
    return out


def benchmark(methods=None, n_worms=30, clips=("tail", "both", "none"), noise=(False, True), seed0=0,
              method_kw=None, progress=False) -> pd.DataFrame:
    """Run every method on ``n_worms`` worms per (clip, noise) condition; one row per worm x method."""
    methods = list(methods or list_methods())
    method_kw = method_kw or {}
    rows = []
    it = [(clip, nz, seed0 + i) for clip in clips for nz in noise for i in range(n_worms)]
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="synthetic")
    for clip, nz, seed in it:
        tr = make_worm(seed, clip, nz)
        for name in methods:
            r = run_method(name, tr.mask, **method_kw.get(name, {}))
            row = dict(method=name, seed=seed, clip=clip, noise=nz, clipped_head=tr.clipped_head,
                       clipped_tail=tr.clipped_tail, runtime_s=r.runtime_s, **truth_error(r.pts, tr))
            row.update({k: v for k, v in r.diag.items() if k != "reason"})
            row["reason"] = r.diag.get("reason", "")
            rows.append(row)
    return pd.DataFrame(rows)


class SyntheticDataset:
    """Drop-in for :class:`splineval.io.SplineDataset` built from synthetic worms (tests, smoke runs)."""

    def __init__(self, n_frames=5, seed0=100, clip="tail", noise=False, name="synthetic"):
        self.name = name
        self.dir = None
        self.truths = [make_worm(seed0 + i, clip, noise) for i in range(n_frames)]
        self.n_frames = n_frames
        self.volume_numbers = list(range(n_frames))
        self._stored = {}

    def __repr__(self):
        return f"SyntheticDataset(n_frames={self.n_frames})"

    def has(self, *_):
        return False

    def pos_to_vol(self, i):
        return int(i)

    def vol_to_pos(self, v):
        return int(v)

    def truth(self, i) -> Truth:
        return self.truths[i]

    def label(self, i):
        return self.truths[i].mask.copy()

    def dilated(self, i):
        return morphology.isotropic_dilation(self.truths[i].mask, 8)

    def rfp(self, i, channel=1):
        return (self.truths[i].mask * 1000 + 100).astype(np.uint16)

    def stored_spline(self, i):
        if i not in self._stored:
            self._stored[i] = run_method("m0_baseline", self.truths[i].mask).pts.astype(int)
        return self._stored[i]

    def oriented_head(self, i):
        return self.truths[i].tip_head

    def nose_clicks(self):
        return pd.DataFrame([dict(frame=i, nose_y=int(t.tip_head[0]), nose_x=int(t.tip_head[1]))
                             for i, t in enumerate(self.truths)])

    def nose_click(self, i):
        return self.truths[i].tip_head.copy()

    def nonempty_frames(self):
        return list(range(self.n_frames))

    def summary(self):
        return dict(name=self.name, n_frames=self.n_frames, n_empty=0, median_pts=0,
                    n_nose_clicks=self.n_frames, oriented=False)
