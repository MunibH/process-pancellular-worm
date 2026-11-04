"""Neural reaction-diffusion PDE (universal differential equation) for 5-HT release, uptake and diffusion, fitted by
autodiff to the z-projected g5HT movie of one worm in the straightened frame (2-D space + time).

Model (concentration proxy C on the worm domain, zero flux at its edge, dt = one volume):

    ∂C/∂t = D ∇²C − k(x,y)·C + R(x,y,t),        S_obs(t) − b(x,y) = C(t)

    D        diffusion coefficient (µm²/s), scalar, free or fixed (profile likelihood)
    k        first-order uptake / clearance rate (1/s), scalar or a smooth map (``k_map``)
    R        release source (ΔR/R₀ per s), ≥ 0: none (decay), low-rank Σ_j a_j(x,y) b_j(t) (source0 / lowrank /
             closure) or a neural field softplus(Σ_m f_m(x,y) g_m(t)) with band-limited Fourier features (neural)
    b        fixed per-pixel offset = pre-encounter mean (≈ 0 for the mean projection, ≈ +1 for the max)

Input: the flow pipeline's smoothed physical frames (``flow_cache/flow_<worm>_<signal>.npz`` → ``prep.Ss``,
σ_xy = 2 px, 1.08 µm pixels, 0.3 Hz low-passed ΔR/R₀). Primary signal ``dRR0_mean`` (valid-voxel z-mean: the
column integral, for which the 2-D equation is exact when D is uniform and there is no z flux); ``dRR0`` (z-max) is a
non-linear projection and only a robustness check. The σ = 2 px smoothing and the 0.3 Hz low-pass are linear and
commute with the uniform-D / scalar-k operator, so the fitted R is the smoothed, low-passed release rate and a sensor
time constant is not identifiable (not fitted).

Solver: exact exponential integrator in the eigenbasis of the masked 5-point Neumann Laplacian L = V Λ Vᵀ (one
``eigh`` per domain, D-independent). With μ = Dλ − k the frame step is c̃ ← e^{μ dt} c̃ + (e^{μ dt} − 1)/μ · r̃: exact
for a frame-constant source, mass-conserving, stable for every D ≥ 0 (explicit Euler would need ≈ 700 substeps per
frame at D = 400 µm²/s and dx = 1.08 µm). A k map and the closure CNN are Strang-split around the exact linear step.

Fitting: multiple shooting — windows of WIN_L frames every WIN_STRIDE frames, initial state = a free parameter
initialised at the observed frame and tied to it by the data term,
all windows in one batch, weighted MSE (per-pixel weight 1/σ² from the lag-1 noise map, bad frames weight 0),
penalties (smooth non-negative maps, total variation of the time courses, a source budget λ₁ ∫∫R), Adam + cosine for a fixed number of steps (an interleaved tenth of the windows is monitored, not used to stop).
Held-out scoring: blocked CV (N_FOLDS blocks of BLOCK frames with GAP-frame guards); inside a held-out block the
fitted operator forecasts from every observed frame under explicit source rules — R0 (R = 0: D and k alone),
Rf (R frozen at the last training-side value), Rt (lowrank: b_j refit on the block by NNLS with a_j fixed: basis
generalisation), Rn (neural: the field evaluated at held-out t) — scored as the increment R² against persistence
(1 − Σ(S_{t+h} − Ĉ_{t+h|t})² / Σ(S_{t+h} − S_t)²) at HORIZONS, CI by moving-block bootstrap. Nulls through the
identical code: ``rfp`` / ``gfp`` projections, an AR(1) noise sequence, pixel-shuffled and time-reversed data.

Heavy work runs under Slurm (run_neural_pde.py / batch/launch_neural_pde_slurm.py, one H100 per task); the
notebook neural_pde_<date>.ipynb only reads the caches in ``neural_pde_cache/``.
"""
from __future__ import annotations

import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage, sparse

from ..common import io as cio
from ..common.paths import cache_dir
from ..flow import flow as fl
from ..flow import methods as fm
from ..spatial import spatiotemporal as st

# ----------------------------------------------------------------------------- constants
CACHE_DIR = cache_dir('neural_pde')           # cache/neural_pde (or $NPDE_CACHE_DIR)
PX_UM = fl.PX_UM
PRIMARY_WORM, PRIMARY_SIGNAL = 'worm001', 'dRR0_mean'
SIGNALS = ('dRR0_mean', 'dRR0', 'rfp', 'gfp', 'noise', 'shuffle', 'reverse')
NULL_SIGNALS = ('rfp', 'gfp', 'noise', 'shuffle', 'reverse')
DERIVED = {'noise': 'dRR0_mean', 'shuffle': 'dRR0_mean', 'reverse': 'dRR0_mean'}   # nulls built from the primary signal
SIGNAL_LABELS = {'dRR0_mean': 'ΔR/R₀ (mean z)', 'dRR0': 'ΔR/R₀ (max z)', 'rfp': 'RFP intensity (registration null)',
                 'gfp': 'GFP intensity (ratio null)', 'noise': 'AR(1) noise sequence', 'shuffle': 'pixel-shuffled',
                 'reverse': 'time-reversed'}
SIGNAL_COLORS = {'dRR0_mean': '#00441b', 'dRR0': '#5aae61', 'rfp': '#b2182b', 'gfp': '#e08214', 'noise': '0.45',
                 'shuffle': '#7570b3', 'reverse': '#1f78b4'}
MODELS = ('decay', 'source0', 'lowrank', 'neural', 'closure')
MODEL_LABELS = {'decay': 'M0 decay only (D = 0, R = 0)', 'source0': 'M0b source, no diffusion (D = 0)',
                'lowrank': 'M1 low-rank UDE (D, k, Σ a_j b_j)', 'neural': 'M2 neural-field source (D, k, NN)',
                'closure': 'M3 closure (M1 + CNN residual)'}
MODEL_COLORS = {'decay': '0.4', 'source0': '#8c6bb1', 'lowrank': '#1b7837', 'neural': '#d95f02', 'closure': '#1f78b4'}
D_GRID = (0.0, 10.0, 30.0, 60.0, 100.0, 150.0, 220.0, 300.0, 500.0, 800.0)   # µm²/s profile grid
K_GRID = (0.002, 0.005, 0.01, 0.02, 0.05)                                     # 1/s profile grid (D free)
HORIZONS = (1, 5, 10, 20, 40)                                                 # frames (0.5 … 21 s)
RULES = ('R0', 'Rf', 'Rt', 'Rn')
RULE_LABELS = {'R0': 'R = 0 (D, k alone)', 'Rf': 'R frozen at the block edge', 'Rt': 'b_j refit on the block (basis)',
               'Rn': 'neural field at held-out t'}
WIN_L, WIN_STRIDE = 40, 10                    # frames predicted per window (21 s), window stride
N_FOLDS, BLOCK, GAP = 5, 240, 20              # blocked CV: 5 × 126-s held-out blocks, 10.5-s guards
VAL_FRAC = 0.1                                # inner validation share of the training windows (early stopping)
D_INIT, K_INIT = 150.0, 0.006                 # literature tissue D; k from the global post-peak fall
D_LIM, K_LIM = (1e-2, 2000.0), (1e-4, 1.0)
RANK = 4                                      # low-rank source components
KNOT_FRAMES = 4                               # b_j(t) lives on linear-interpolation knots every 4 frames (2.1 s; lossless at 0.3 Hz):
                                              #   a per-frame b_j absorbs frame-to-frame noise and lets a wrong k hide (measured)
NEURAL_M, NEURAL_HID, F_MAX_HZ, SPATIAL_FREQ = 16, 64, 0.3, 32   # neural field: separable features, hidden width, temporal band, # spatial Fourier features
CNN_CH = 16
STEPS = 4000
LR = dict(phys=0.02, maps=0.01, net=0.01, cnn=1e-3)
LAM = dict(smooth=1e-2, tv=1e-2, l1=1e-3, kmap=1.0)   # relative to the data loss (which is O(1) in noise units)
EVAL_EVERY = 50                               # steps between loss / D / k records and the monitoring-window loss
BASE_FRAMES, BASE_GUARD = (10, 125), 7         # offset b: ok frames in [10, enc − 7) (fallback: BASE_FRAMES)
W_CLIP_PCT = (5.0, 95.0)                      # per-pixel weights clipped to this percentile range
ROI_ORDER = ('nerve_ring', 'metacorpus', 'isthmus', 'terminal_bulb', 'procorpus', 'dorsal_nerve_cord', 'ventral_nerve_cord')
NULL_FRAMES, NULL_BASES = 600, 2             # AR(1) noise sequence: 2 × 600 frames (as long as the data; blocked CV works)
SNAP_REL_S = (-30.0, 0.0, 10.0, 30.0, 60.0, 180.0)   # snapshot times relative to the encounter
BOOT_BLOCK_S, N_BOOT = 60.0, 400

PARAMS = dict(win_l=WIN_L, win_stride=WIN_STRIDE, n_folds=N_FOLDS, block=BLOCK, gap=GAP, rank=RANK, knot_frames=KNOT_FRAMES, steps=STEPS,
              horizons=list(HORIZONS), d_init=D_INIT, k_init=K_INIT, neural_m=NEURAL_M, neural_hid=NEURAL_HID,
              f_max_hz=F_MAX_HZ, cnn_ch=CNN_CH, **{f'lam_{k}': v for k, v in LAM.items()}, **{f'lr_{k}': v for k, v in LR.items()})

git_hash, save_npz, load_npz = fl.git_hash, cio.save_npz, cio.load_npz


# ----------------------------------------------------------------------------- input
def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask.copy()
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _bin2(S: np.ndarray, b: int) -> np.ndarray:
    """Block nan-mean of the last two axes by ``b`` (frames × H × W or H × W)."""
    if b == 1:
        return S
    H, W = S.shape[-2:]
    Hb, Wb = H // b, W // b
    X = S[..., :Hb * b, :Wb * b].reshape(S.shape[:-2] + (Hb, b, Wb, b))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(X, axis=(-3, -1))


def _bin_mask(m: np.ndarray, b: int, frac: float = 0.5) -> np.ndarray:
    return m if b == 1 else _bin2(m.astype(np.float32), b) >= frac


def noise_map(S: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """(H,W) per-pixel noise SD from the lag-1 difference of consecutive ok frames: MAD / 0.6745 / √2."""
    pair = ok[1:] & ok[:-1]
    d = (S[1:] - S[:-1])[pair]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(d, 0)
        mad = np.nanmedian(np.abs(d - med[None]), 0)
    return (mad / 0.6745 / np.sqrt(2)).astype(np.float32)


def _offset(S: np.ndarray, ok: np.ndarray, enc) -> np.ndarray:
    lo, hi = BASE_FRAMES
    if enc is not None and enc - BASE_GUARD - lo >= 20:
        hi = int(enc) - BASE_GUARD
    sel = np.zeros(S.shape[0], bool)
    sel[lo:hi] = True
    sel &= ok
    if sel.sum() < 10:
        sel = ok.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        b = np.nanmean(S[sel], 0)
    return np.where(np.isfinite(b), b, 0.0).astype(np.float32)


def load_input(worm: str = PRIMARY_WORM, signal: str = PRIMARY_SIGNAL, bin: int = 1, seed: int = 0,
               cache_dir: str = fl.CACHE_DIR) -> dict:
    """Solver input of one worm × signal from the flow cache (``prep.Ss`` smoothed physical frames).

    Returns dict(worm, signal, base, S (T,H,W) float32 offset-subtracted, NaN outside the domain, ok (T,) bool,
    dt, enc, T, H, W, dx (µm), bin, dom (H,W) largest connected component of the support, er (H,W) eroded support
    ∩ dom (scored pixels), w (H,W) per-pixel weights 1/σ² (clipped, 0 outside er), sigma_map (H,W), noise (scalar
    lag-1 noise SD), b (H,W) offset, rois {name: (H,W) bool}, D (behaviour DataFrame or None), t (s from the
    encounter), support). ``noise`` / ``shuffle`` / ``reverse`` are built from the primary signal."""
    base = DERIVED.get(signal, signal)
    d = fl.load_flow(worm, base, cache_dir, check=False, lags=())
    S = np.asarray(d['prep']['Ss'] if 'prep' in d and 'Ss' in d['prep'] else d['Ss'], np.float32)
    ok = np.asarray(d['prep']['ok_frame'], bool)
    support, er0 = np.asarray(d['support'], bool), np.asarray(d['support_er'], bool)
    dt, enc = float(d['dt']), (None if d.get('enc') is None else int(d['enc']))
    rois = {k: np.asarray(v, bool) for k, v in d.get('rois', {}).items()}
    D = d.get('D')
    T = S.shape[0]
    rng = np.random.default_rng(seed)
    if signal == 'noise':
        inp = dict(X=S, support=support, ok=ok, sigma_xy=fl.SIGMA_XY, name=worm, mask=er0, dt=dt, T=T,
                   H=S.shape[1], W=S.shape[2], D=D, t=None, enc=enc)
        fm.add_gate(inp)
        nz = fm.noise_input(inp, n_frames=NULL_FRAMES, n_base=NULL_BASES, seed=seed)
        S, ok, enc, D, T = nz['X'].astype(np.float32), np.asarray(nz['ok'], bool), None, None, nz['X'].shape[0]
    elif signal == 'reverse':
        S, ok = S[::-1].copy(), ok[::-1].copy()
        enc = None if enc is None else T - 1 - enc
        D = None
    dom = _largest_component(support)
    if signal == 'shuffle':
        perm = rng.permutation(int(dom.sum()))
        S = S.copy()
        S[:, dom] = S[:, dom][:, perm]
    b = _offset(S, ok, enc)
    S = S - b[None]
    S[:, ~dom] = np.nan
    if bin > 1:
        S, b = _bin2(S, bin), _bin2(b, bin)
        dom, er0, support = _bin_mask(dom, bin), _bin_mask(er0, bin), _bin_mask(support, bin)
        rois = {k: _bin_mask(v, bin, 0.25) for k, v in rois.items()}
        dom = _largest_component(dom)
        S[:, ~dom] = np.nan
    er = er0 & dom
    smap = noise_map(S, ok)
    sig = np.where(np.isfinite(smap) & (smap > 0), smap, np.nan)
    noise = float(np.nanmedian(sig[er])) if er.any() else float('nan')
    w = np.where(np.isfinite(sig), 1.0 / np.maximum(sig, 1e-6) ** 2, np.nan)
    lo, hi = np.nanpercentile(w[er], W_CLIP_PCT) if er.any() else (1.0, 1.0)
    w = np.clip(np.where(np.isfinite(w), w, lo), lo, hi).astype(np.float32)
    w[~er] = 0.0
    w = w / max(float(w[er].mean()), 1e-12) if er.any() else w
    t = (np.arange(T) - (enc if enc is not None else 0)) * dt
    return dict(worm=worm, signal=signal, base=base, S=S.astype(np.float32), ok=ok, dt=dt, enc=enc, T=T, H=S.shape[1],
                W=S.shape[2], dx=PX_UM * bin, bin=bin, dom=dom, er=er, w=w, sigma_map=smap, noise=noise, b=b, rois=rois,
                D=D, t=t, support=support, seed=seed)


# ----------------------------------------------------------------------------- Laplacian and its eigenbasis
def masked_laplacian(dom: np.ndarray, dx: float) -> tuple:
    """Sparse symmetric 5-point Laplacian with zero-flux (Neumann) edges on the irregular domain ``dom``:
    L_ij = 1/dx² for in-domain 4-neighbours, L_ii = −(number of in-domain neighbours)/dx². Returns (L csr (N,N),
    idx (H,W) int32 with −1 outside, pix (N,) flat pixel indices)."""
    dom = np.asarray(dom, bool)
    H, W = dom.shape
    idx = np.full((H, W), -1, np.int32)
    pix = np.flatnonzero(dom.ravel())
    idx.ravel()[pix] = np.arange(pix.size, dtype=np.int32)
    rows, cols = [], []
    for dy, dx_ in ((0, 1), (1, 0)):
        a = idx[:H - dy, :W - dx_]
        b = idx[dy:, dx_:]
        m = (a >= 0) & (b >= 0)
        rows += [a[m], b[m]]
        cols += [b[m], a[m]]
    r = np.concatenate(rows) if rows else np.zeros(0, np.int32)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int32)
    N = pix.size
    off = sparse.coo_matrix((np.ones(r.size) / dx ** 2, (r, c)), shape=(N, N)).tocsr()
    deg = np.asarray(off.sum(1)).ravel()
    L = off - sparse.diags(deg)
    return L.tocsr(), idx, pix


def laplacian_eig(dom: np.ndarray, dx: float, path: str | None = None) -> dict:
    """Eigendecomposition L = V diag(lam) Vᵀ (float64 ``eigh``, stored float32) with an on-disk cache keyed by the
    domain. Returns dict(lam (N,), V (N,N), idx, pix, dom, dx, N)."""
    L, idx, pix = masked_laplacian(dom, dx)
    N = pix.size
    key = f'{N}_{int(dom.sum())}_{abs(hash(dom.tobytes())) % 10 ** 8}_{dx:.4f}'
    if path and os.path.exists(path):
        z = np.load(path)
        if str(z['key']) == key:
            return dict(lam=z['lam'].astype(np.float32), V=z['V'].astype(np.float32), idx=idx, pix=pix, dom=dom, dx=dx, N=N)
    t0 = time.time()
    lam, V = np.linalg.eigh(L.toarray().astype(np.float64))
    lam = np.minimum(lam, 0.0)
    out = dict(lam=lam.astype(np.float32), V=V.astype(np.float32), idx=idx, pix=pix, dom=dom, dx=dx, N=N)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, key=key, lam=out['lam'], V=out['V'])
    out['seconds'] = time.time() - t0
    return out


def eig_path(worm: str, bin: int = 1, signal: str = PRIMARY_SIGNAL, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'lap_{worm}_{DERIVED.get(signal, signal)}_b{bin}.npz')


# ----------------------------------------------------------------------------- torch core
def _torch():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False      # the exponential integrator is verified in true float32 only
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision('highest')
    except Exception:  # noqa: BLE001
        pass
    return torch


def pick_device(device: str = 'auto') -> str:
    torch = _torch()
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


class Spectral:
    """The domain's eigenbasis on a torch device: ``lam`` (N,), ``V`` (N,N), pixel index maps and the neighbour
    pairs for gradient penalties. ``gather`` (H,W) → (N,), ``image`` (…,N) → (…,H,W) with NaN outside."""

    def __init__(self, eig: dict, device: str = 'cpu'):
        torch = _torch()
        self.torch, self.device = torch, device
        self.lam = torch.as_tensor(eig['lam'], dtype=torch.float32, device=device)
        self.V = torch.as_tensor(eig['V'], dtype=torch.float32, device=device)
        self.idx, self.pix, self.dom, self.dx = eig['idx'], eig['pix'], eig['dom'], float(eig['dx'])
        self.N = int(self.pix.size)
        self.H, self.W = self.dom.shape
        L, _, _ = masked_laplacian(self.dom, self.dx)
        coo = sparse.triu(L, k=1).tocoo()
        self.pairs = torch.as_tensor(np.stack([coo.row, coo.col]), dtype=torch.long, device=device)
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        self.xy_um = np.stack([st.ap_um(xx.ravel()[self.pix] * (self.dx / PX_UM)) if self.dx == PX_UM else xx.ravel()[self.pix] * self.dx,
                               yy.ravel()[self.pix] * self.dx], 1).astype(np.float32)

    def gather(self, img: np.ndarray) -> np.ndarray:
        return np.asarray(img).reshape(img.shape[:-2] + (-1,))[..., self.pix]

    def image(self, c, fill=np.nan) -> np.ndarray:
        c = c.detach().cpu().numpy() if hasattr(c, 'detach') else np.asarray(c)
        out = np.full(c.shape[:-1] + (self.H * self.W,), fill, np.float32)
        out[..., self.pix] = c
        return out.reshape(c.shape[:-1] + (self.H, self.W))

    def to_modes(self, c):
        return c @ self.V

    def to_pix(self, cm):
        return cm @ self.V.T

    def grad2(self, a):
        """Mean squared 4-neighbour difference of (…,N) pixel maps (zero-flux edges)."""
        return ((a[..., self.pairs[0]] - a[..., self.pairs[1]]) ** 2).mean(-1)


def _inv_softplus(x):
    x = np.asarray(x, np.float64)
    return np.where(x > 20, x, np.log(np.expm1(np.clip(x, 1e-8, None)))).astype(np.float32)


def knot_matrix(T: int, every: int = KNOT_FRAMES) -> np.ndarray:
    """(T, K) linear interpolation from K knots every ``every`` frames (first knot at 0, last at or after T − 1)."""
    K = int(np.ceil((T - 1) / every)) + 1
    knots = np.arange(K) * every
    M = np.zeros((T, K), np.float32)
    for t in range(T):
        i = min(int(t // every), K - 2)
        w = (t - knots[i]) / every
        M[t, i], M[t, i + 1] = 1 - w, w
    return M


def _fourier_t(T: int, dt: float, f_max: float):
    """Band-limited temporal features (T, 2 n_f + 1): sin / cos at f_i = i / (T dt) ≤ f_max and a linear ramp."""
    n_f = max(1, int(np.floor(f_max * T * dt)))
    t = np.arange(T) * dt
    f = np.arange(1, n_f + 1) / (T * dt)
    ph = 2 * np.pi * t[:, None] * f[None]
    return np.concatenate([np.sin(ph), np.cos(ph), (t / (T * dt))[:, None]], 1).astype(np.float32)


def _fourier_xy(xy: np.ndarray, n: int, seed: int):
    """Random Fourier features of (N, 2) positions (µm) at length scales 5, 10, 20, 40 µm: (N, 2 n)."""
    rng = np.random.default_rng(seed)
    scales = np.repeat(np.array([5.0, 10.0, 20.0, 40.0]), int(np.ceil(n / 4)))[:n]
    B = rng.normal(size=(n, 2)) / scales[:, None]
    ph = 2 * np.pi * xy @ B.T
    return np.concatenate([np.sin(ph), np.cos(ph)], 1).astype(np.float32)


def build_model(spec: Spectral, T: int, dt: float, model: str = 'lowrank', rank: int = RANK, D_fixed=None, k_fixed=None,
                k_map: bool = False, seed: int = 0, hyper: dict | None = None):
    """One reaction-diffusion model as an ``nn.Module`` (see MODELS). ``D_fixed`` / ``k_fixed`` make the parameter a
    constant (profile likelihood); ``decay`` and ``source0`` fix D = 0."""
    torch = _torch()
    nn = torch.nn
    hyper = dict(LAM, **(hyper or {}))
    if model not in MODELS:
        raise ValueError(f'unknown model {model}; choose from {MODELS}')
    if model in ('decay', 'source0'):
        D_fixed = 0.0
    torch.manual_seed(seed)

    class RD(nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.T, self.dt, self.hyper, self.k_map = model, T, float(dt), hyper, bool(k_map)
            self.spec = spec
            self.N = spec.N
            self.rank = int(rank)
            self.has_source = model != 'decay'
            self.neural = model == 'neural'
            self.closure = model == 'closure'
            self.D_fixed, self.k_fixed = D_fixed, k_fixed
            if D_fixed is None:
                self.log_D = nn.Parameter(torch.tensor(math.log(D_INIT)))
            else:
                self.register_buffer('log_D', torch.tensor(math.log(max(float(D_fixed), 1e-12))))
            if k_fixed is None:
                self.log_k = nn.Parameter(torch.tensor(math.log(K_INIT)))
            else:
                self.register_buffer('log_k', torch.tensor(math.log(float(k_fixed))))
            if self.k_map:
                self.kappa = nn.Parameter(torch.zeros(self.N))
            if self.has_source and not self.neural:
                self.register_buffer('Mk', torch.as_tensor(knot_matrix(T), device=spec.device))        # (T,K)
                K = self.Mk.shape[1]
                self.alpha = nn.Parameter(torch.full((self.rank, self.N), -4.0) + 0.1 * torch.randn(self.rank, self.N))
                self.beta = nn.Parameter(torch.full((self.rank, K), -4.0) + 0.1 * torch.randn(self.rank, K))
            if self.neural:
                self.register_buffer('Bt', torch.as_tensor(_fourier_t(T, dt, F_MAX_HZ), device=spec.device))
                self.register_buffer('Bx', torch.as_tensor(_fourier_xy(spec.xy_um, SPATIAL_FREQ, seed), device=spec.device))
                self.net_t = nn.Sequential(nn.Linear(self.Bt.shape[1], NEURAL_HID), nn.GELU(), nn.Linear(NEURAL_HID, NEURAL_HID),
                                           nn.GELU(), nn.Linear(NEURAL_HID, NEURAL_M))
                self.net_x = nn.Sequential(nn.Linear(self.Bx.shape[1], NEURAL_HID), nn.GELU(), nn.Linear(NEURAL_HID, NEURAL_HID),
                                           nn.GELU(), nn.Linear(NEURAL_HID, NEURAL_M))
                self.c0 = nn.Parameter(torch.tensor(-4.0))
            if self.closure:
                self.cnn = nn.Sequential(nn.Conv2d(3, CNN_CH, 3, padding=1), nn.GELU(), nn.Conv2d(CNN_CH, CNN_CH, 3, padding=1),
                                         nn.GELU(), nn.Conv2d(CNN_CH, 1, 3, padding=1))
                with torch.no_grad():
                    self.cnn[-1].weight.mul_(0.01)
                    self.cnn[-1].bias.zero_()
                self.register_buffer('dom_img', torch.as_tensor(spec.dom.astype(np.float32), device=spec.device))
                self.register_buffer('pix_t', torch.as_tensor(spec.pix, dtype=torch.long, device=spec.device))

        # -- parameters -------------------------------------------------------------------------------------
        @property
        def D(self):
            if self.D_fixed is not None:
                return self.log_D.exp() if self.D_fixed > 0 else self.log_D.new_zeros(())
            return self.log_D.clamp(math.log(D_LIM[0]), math.log(D_LIM[1])).exp()

        @property
        def k(self):
            if self.k_fixed is not None:
                return self.log_k.exp()
            return self.log_k.clamp(math.log(K_LIM[0]), math.log(K_LIM[1])).exp()

        def k_pix(self):
            """(N,) uptake map (scalar k broadcast when there is no map)."""
            k = self.k
            return k * self.kappa.clamp(-4, 4).exp() if self.k_map else k.expand(self.N)

        def lam_um(self):
            k = float(self.k_pix().mean())
            return float(np.sqrt(float(self.D) / k)) if k > 0 else float('inf')

        # -- source -----------------------------------------------------------------------------------------
        def a_maps(self):
            return torch.nn.functional.softplus(self.alpha)      # (J,N)

        def b_t(self):
            return torch.nn.functional.softplus(self.beta) @ self.Mk.T      # (J,T): non-negative knots, linear in between

        def neural_factors(self):
            return self.net_t(self.Bt), self.net_x(self.Bx)      # (T,M), (N,M)

        def source_all(self):
            """(T,N) source on every frame (pixel space)."""
            if not self.has_source:
                return None
            if self.neural:
                G, Fx = self.neural_factors()
                return torch.nn.functional.softplus(G @ Fx.T + self.c0)
            return self.b_t().T @ self.a_maps()

        def source_pix(self, tsrc):
            """(B,L,N) source at the frames ``tsrc`` (B,L) (pixel space)."""
            if not self.has_source:
                return None
            if self.neural:
                G, Fx = self.neural_factors()
                return torch.nn.functional.softplus(G[tsrc] @ Fx.T + self.c0)
            b = self.b_t()[:, tsrc]                               # (J,B,L)
            return torch.einsum('jbl,jn->bln', b, self.a_maps())

        # -- stepping ---------------------------------------------------------------------------------------
        def _EPhi(self, mu):
            x = mu * self.dt
            E = torch.exp(x)
            Phi = torch.where(x.abs() > 1e-6, torch.special.expm1(x) / torch.where(mu == 0, torch.ones_like(mu), mu), torch.full_like(x, self.dt))
            return E, Phi

        def closure_term(self, c):
            """CNN residual source from the pixel state (B,N) → (B,N)."""
            B = c.shape[0]
            img = c.new_zeros(B, self.spec.H * self.spec.W)
            img[:, self.pix_t] = c
            img = img.view(B, 1, self.spec.H, self.spec.W)
            lap = c.new_zeros(B, self.spec.H * self.spec.W)
            lap[:, self.pix_t] = self.spec.to_pix(self.spec.lam * self.spec.to_modes(c))
            lap = lap.view(B, 1, self.spec.H, self.spec.W)
            x = torch.cat([img, lap * (self.spec.dx ** 2), self.dom_img.expand(B, 1, -1, -1)], 1)
            out = self.cnn(x).view(B, -1)[:, self.pix_t]
            return out / self.dt

        def step(self, c, r=None, use_closure=True):
            """One frame in pixel space: c (B,N) → (B,N); r (B,N) source over the frame (pixel space) or None."""
            if self.closure and use_closure:
                f = self.closure_term(c)
                r = f if r is None else r + f
            if self.k_map:
                half = torch.exp(-0.5 * self.k_pix() * self.dt)
                c = c * half
                E, Phi = self._EPhi(self.D * self.spec.lam)
            else:
                E, Phi = self._EPhi(self.D * self.spec.lam - self.k)
            cm = E * self.spec.to_modes(c)
            if r is not None:
                cm = cm + Phi * self.spec.to_modes(r)
            c = self.spec.to_pix(cm)
            if self.k_map:
                c = c * half
            return c

        def forward(self, c0, tidx, source='fit'):
            """Predict frames ``tidx`` (B,L) from the pixel states ``c0`` (B,N) at tidx[:, 0] − 1. ``source``: 'fit'
            (the model's own source at each frame), None (R = 0) or a (B,L,N) / (B,N) tensor of sources."""
            B, L = tidx.shape
            if source == 'fit':
                src = self.source_pix(tidx - 1)
            elif source is None:
                src = None
            else:
                src = source if source.dim() == 3 else source[:, None].expand(B, L, -1)
            fast = (not self.k_map) and (not self.closure)
            if fast:
                E, Phi = self._EPhi(self.D * self.spec.lam - self.k)
                cm = self.spec.to_modes(c0)
                rm = None if src is None else self.spec.to_modes(src)
                out = []
                for l in range(L):
                    cm = E * cm + (Phi * rm[:, l] if rm is not None else 0.0)
                    out.append(cm)
                return self.spec.to_pix(torch.stack(out, 1))
            c, out = c0, []
            for l in range(L):
                c = self.step(c, None if src is None else src[:, l])
                out.append(c)
            return torch.stack(out, 1)

        # -- penalties --------------------------------------------------------------------------------------
        def penalty(self, rate_scale: float):
            h = self.hyper
            pen = self.log_D.new_zeros(())
            if self.has_source and not self.neural:
                a, b = self.a_maps(), self.b_t()
                pen = pen + h['smooth'] * (self.spec.grad2(a).sum() / (a.pow(2).mean(1).sum() + 1e-12))
                bk = torch.nn.functional.softplus(self.beta)
                pen = pen + h['tv'] * ((bk[:, 1:] - bk[:, :-1]).abs().mean(1).sum() / (bk.mean(1).sum() + 1e-12))
                pen = pen + h['l1'] * (a.mean(1) * b.mean(1)).sum() / rate_scale
            if self.neural:
                pen = pen + h['l1'] * self.source_all().mean() / rate_scale
            if self.k_map:
                pen = pen + h['kmap'] * self.spec.grad2(self.kappa)
            return pen

        def params_table(self):
            kp = self.k_pix().detach().cpu().numpy()
            return dict(D=float(self.D), k=float(kp.mean()), k_min=float(kp.min()), k_max=float(kp.max()), lam_um=self.lam_um(),
                        model=self.model, rank=self.rank if (self.has_source and not self.neural) else 0, k_map=self.k_map,
                        D_fixed=self.D_fixed, k_fixed=self.k_fixed)

    return RD().to(spec.device)


# ----------------------------------------------------------------------------- windows, folds
def folds(T: int, n: int = N_FOLDS, block: int = BLOCK, gap: int = GAP) -> list:
    """Blocked CV: fold f holds out frames [f·block, (f+1)·block) (the last fold runs to T); training excludes the
    block and ``gap`` frames on each side. Returns [(train_mask, test_mask)]."""
    block = min(block, max(T // n, 1))
    out = []
    for f in range(n):
        lo, hi = f * block, (f + 1) * block if f < n - 1 else T
        test = np.zeros(T, bool)
        test[lo:hi] = True
        train = np.ones(T, bool)
        train[max(lo - gap, 0):min(hi + gap, T)] = False
        out.append((train, test))
    return out


def make_windows(ok: np.ndarray, mask: np.ndarray | None = None, L: int = WIN_L, stride: int = WIN_STRIDE) -> np.ndarray:
    """Window starts s: ok[s] (teacher-forced initial frame) and frames s … s+L inside ``mask``; every ``stride``."""
    T = ok.size
    mask = np.ones(T, bool) if mask is None else np.asarray(mask, bool)
    cm = np.concatenate([[0], np.cumsum(mask)])
    starts = [s for s in range(0, T - L, stride) if ok[s] and cm[s + L + 1] - cm[s] == L + 1]
    return np.asarray(starts, int)


class Ctx:
    """Tensors shared by fitting and scoring: S (T,N) with NaN → 0, W (T,N) weights (0 for bad frames / NaNs),
    the spectral basis and the input dict."""

    def __init__(self, inp: dict, device: str = 'auto', eig: dict | None = None, cache_dir: str = CACHE_DIR):
        torch = _torch()
        self.device = pick_device(device)
        self.inp = inp
        if eig is None:
            eig = laplacian_eig(inp['dom'], inp['dx'], eig_path(inp['worm'], inp['bin'], inp['signal'], cache_dir))
        self.eig = eig
        self.spec = Spectral(eig, self.device)
        Sp = self.spec.gather(inp['S']).astype(np.float32)                                   # (T,N)
        fin = np.isfinite(Sp)
        Wp = self.spec.gather(inp['w'])[None] * fin * inp['ok'][:, None]
        self.S = torch.as_tensor(np.where(fin, Sp, 0.0), device=self.device)
        self.W = torch.as_tensor(Wp.astype(np.float32), device=self.device)
        self.T, self.N, self.dt, self.ok = inp['T'], self.spec.N, float(inp['dt']), np.asarray(inp['ok'], bool)
        self.noise = float(inp['noise']) if np.isfinite(inp['noise']) else 1.0
        self.rate_scale = self.noise / self.dt

    def windows(self, starts: np.ndarray, L: int = WIN_L):
        torch = _torch()
        s = torch.as_tensor(starts, dtype=torch.long, device=self.device)
        tidx = s[:, None] + torch.arange(1, L + 1, device=self.device)[None]
        return self.S[s], tidx, self.S[tidx], self.W[tidx]

    def loss(self, pred, Sw, Ww):
        return (Ww * (pred - Sw) ** 2).sum() / Ww.sum().clamp_min(1.0) / self.noise ** 2


def _init_lowrank(model, ctx: Ctx, seed: int = 0):
    """Small smooth random init of the low-rank source, scaled to the data: a_j ∈ (0, 1] smooth blobs (σ = 4 px),
    b_j ≈ 0.1 × the typical observed rate of change (noise / dt). No data-driven factorisation: the optimiser finds
    the components."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    spec = ctx.spec
    a = np.stack([ndimage.gaussian_filter(rng.random((spec.H, spec.W)).astype(np.float32), 4.0) for _ in range(model.rank)])
    a = spec.gather(a)
    a = a - a.min(1, keepdims=True)
    a = a / (a.max(1, keepdims=True) + 1e-9)
    b = np.full((model.rank, model.beta.shape[1]), 0.1 * ctx.rate_scale / max(model.rank, 1), np.float32)
    with torch.no_grad():
        model.alpha.copy_(torch.as_tensor(_inv_softplus(np.maximum(a, 1e-3)), device=ctx.device))
        model.beta.copy_(torch.as_tensor(_inv_softplus(np.maximum(b, 1e-6)), device=ctx.device))


def fit(ctx: Ctx, model_name: str = 'lowrank', train_mask=None, D_fixed=None, k_fixed=None, k_map: bool = False,
        rank: int = RANK, seed: int = 0, steps: int = STEPS, hyper: dict | None = None, log=print, tag: str = ''):
    """Fit one model on the windows inside ``train_mask`` (all frames when None). Returns (result dict, model)."""
    torch = _torch()
    t0 = time.time()
    starts_all = make_windows(ctx.ok, train_mask)
    if starts_all.size < 4:
        raise ValueError(f'only {starts_all.size} training windows')
    # monitoring windows: every (1 / VAL_FRAC)-th window, interleaved so that every frame they cover is also inside
    # training windows (a time-indexed source b_j(t) only receives gradients from training windows; a validation block
    # at the end of the recording could never improve and early stopping cut the fits at ~1000 steps — measured).
    # They are reported (val_curve) but do not stop or select the fit: the cosine schedule runs to the end.
    every = max(int(round(1 / VAL_FRAC)), 2)
    if starts_all.size >= 3 * every:
        val = starts_all[every // 2::every]
        starts = np.setdiff1d(starts_all, val)
    else:
        starts, val = starts_all, np.zeros(0, int)
    model = build_model(ctx.spec, ctx.T, ctx.dt, model_name, rank, D_fixed, k_fixed, k_map, seed, hyper)
    if model.has_source and not model.neural:
        _init_lowrank(model, ctx, seed)
    groups = []
    phys = [p for n, p in model.named_parameters() if n in ('log_D', 'log_k', 'c0')]
    maps = [p for n, p in model.named_parameters() if n in ('alpha', 'beta', 'kappa')]
    net = [p for n, p in model.named_parameters() if n.startswith('net_')]
    cnn = [p for n, p in model.named_parameters() if n.startswith('cnn')]
    for ps, lr in ((phys, LR['phys']), (maps, LR['maps']), (net, LR['net']), (cnn, LR['cnn'])):
        if ps:
            groups.append(dict(params=ps, lr=lr))
    if not groups:
        groups = [dict(params=[torch.zeros(1, device=ctx.device, requires_grad=True)], lr=0.0)]
    opt = torch.optim.Adam(groups)
    c0, tidx, Sw, Ww = ctx.windows(starts)
    # multiple shooting: the initial state of every window is a free parameter tied to the observed frame by the same
    # weighted data term as the predicted frames (a window started from the noisy frame itself biases k upward: a
    # larger k damps the initial noise faster while the source restores the signal — measured on synthetic data)
    c0p = torch.nn.Parameter(c0.clone())
    W0 = ctx.W[torch.as_tensor(starts, dtype=torch.long, device=ctx.device)]
    S_all, W_all = torch.cat([c0[:, None], Sw], 1), torch.cat([W0[:, None], Ww], 1)
    opt.add_param_group(dict(params=[c0p], lr=LR['maps']))
    if val.size:
        c0v, tidxv, Swv, Wwv = ctx.windows(val)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=0.05 * LR['phys'])
    best_val, best_step = np.inf, 0
    curve, vcurve, Dtr, ktr = [], [], [], []
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = model(c0p, tidx)
        data = ctx.loss(torch.cat([c0p[:, None], pred], 1), S_all, W_all)
        loss = data + model.penalty(ctx.rate_scale)
        if n_param or True:
            loss.backward()
            if cnn:
                torch.nn.utils.clip_grad_norm_(cnn, 1.0)
            opt.step()
            sched.step()
        if it % EVAL_EVERY == 0 or it == steps - 1:
            curve.append(float(data))
            Dtr.append(float(model.D))
            ktr.append(float(model.k_pix().mean()))
            if val.size:
                with torch.no_grad():
                    v = float(ctx.loss(model(c0v, tidxv), Swv, Wwv))
                vcurve.append(v)
                if v < best_val:
                    best_val, best_step = v, it
            if log and it % (EVAL_EVERY * 10) == 0:
                log(f'[fit{tag}] {it:5d}  data {float(data):.4f}  val {vcurve[-1] if vcurve else float("nan"):.4f}  '
                    f'D {float(model.D):8.2f}  k {float(model.k_pix().mean()):.4f}  {time.time() - t0:.0f}s')
    res = dict(model=model_name, params=model.params_table(), n_windows=int(starts.size), n_val=int(val.size),
               loss_curve=np.array(curve, np.float32), val_curve=np.array(vcurve, np.float32), D_traj=np.array(Dtr, np.float32),
               k_traj=np.array(ktr, np.float32), best_val=float(best_val) if val.size else float('nan'), best_step=int(best_step), steps=int(it + 1),
               n_param=int(n_param), seconds=float(time.time() - t0), train_loss=float(curve[-1]) if curve else float('nan'))
    return res, model


# ----------------------------------------------------------------------------- held-out forecasts
def _nnls_b(model, ctx: Ctx, frames: np.ndarray):
    """Rt rule: for every frame t in ``frames`` solve min_{b ≥ 0} ‖S_{t+1} − step(S_t, Σ_j a_j b_j)‖²_W with the
    spatial maps, D and k fixed (one small NNLS per frame; linear in b). Returns (J, T) with the fitted values on
    ``frames`` and the nearest fitted value elsewhere."""
    from scipy.optimize import nnls
    torch = _torch()
    J = model.rank
    with torch.no_grad():
        A = model.a_maps()
        cols = torch.stack([model.step(torch.zeros(1, ctx.N, device=ctx.device), A[j][None], use_closure=False)[0] for j in range(J)], 1)
        cols = cols.cpu().numpy()                                                 # (N,J)
    b = np.full((J, ctx.T), np.nan, np.float32)
    done = []
    for t in frames:
        if t + 1 >= ctx.T or not (ctx.ok[t] and ctx.ok[t + 1]):
            continue
        with torch.no_grad():
            base = model.step(ctx.S[t][None], None)[0]
            y = (ctx.S[t + 1] - base).cpu().numpy()
            w = np.sqrt(ctx.W[t + 1].cpu().numpy())
        sol, _ = nnls(cols * w[:, None], y * w)
        b[:, t] = sol
        done.append(t)
    done = np.asarray(done)
    if done.size == 0:
        return np.zeros((J, ctx.T), np.float32)
    for j in range(J):
        b[j] = np.interp(np.arange(ctx.T), done, b[j, done])
    return b


def score(ctx: Ctx, model, test_mask: np.ndarray, train_mask: np.ndarray | None = None, horizons=HORIZONS, rules=None,
          n_boot: int = N_BOOT) -> dict:
    """Forecasts from every ok frame inside the held-out block(s) under the source rules (see RULES): increment R²
    per horizon with the persistence denominator, block-bootstrap CI, and the per-start numerator / denominator
    series (T,) for pooling across folds. Returns dict(rule → dict(h → dict(r2, lo, hi, sd, n)), num {rule: {h: (T,)}},
    den {h: (T,)})."""
    torch = _torch()
    test = np.asarray(test_mask, bool)
    T, Hmax = ctx.T, max(horizons)
    if rules is None:
        rules = ['R0'] + (['Rf'] if model.has_source else []) + (['Rt'] if (model.has_source and not model.neural) else []) + (['Rn'] if model.neural else [])
    starts = np.array([s for s in np.flatnonzero(test) if ctx.ok[s] and s + 1 < T and test[min(s + 1, T - 1)]], int)
    out = dict(rules=list(rules), horizons=list(horizons), num={}, den={}, starts=starts)
    if starts.size == 0:
        return out
    blocks = np.flatnonzero(np.diff(np.r_[0, test.astype(int)]) == 1)
    train = np.ones(T, bool) if train_mask is None else np.asarray(train_mask, bool)
    edge = {}
    for b0 in blocks:
        before = np.flatnonzero(train[:b0] & ctx.ok[:b0])
        after = np.flatnonzero(train & ctx.ok)
        after = after[after > b0]
        edge[b0] = int(before[-1]) if before.size else (int(after[0]) if after.size else int(b0))
    s_t = torch.as_tensor(starts, dtype=torch.long, device=ctx.device)
    tidx = s_t[:, None] + torch.arange(1, Hmax + 1, device=ctx.device)[None]
    tcl = tidx.clamp(max=T - 1)
    valid = (tidx <= T - 1).cpu().numpy() & test[tcl.cpu().numpy()] & ctx.ok[tcl.cpu().numpy()]
    with torch.no_grad():
        c0 = ctx.S[s_t]
        Sw, Ww = ctx.S[tcl], ctx.W[tcl]
        den = {h: np.full(T, np.nan, np.float32) for h in horizons}
        for h in horizons:
            d = (Ww[:, h - 1] * (Sw[:, h - 1] - c0) ** 2).sum(1).cpu().numpy()
            den[h][starts] = np.where(valid[:, h - 1], d, np.nan)
        out['den'] = den
        b_rt = None
        for rule in rules:
            if rule == 'R0':
                src = None
            elif rule == 'Rf':
                blk = np.array([blocks[np.searchsorted(blocks, s, side='right') - 1] for s in starts])
                tf = torch.as_tensor([edge[b] for b in blk], dtype=torch.long, device=ctx.device)
                src = model.source_pix(tf[:, None])[:, 0]                              # (B,N) held constant
            elif rule == 'Rt':
                frames = np.flatnonzero(test)
                b_rt = _nnls_b(model, ctx, frames) if b_rt is None else b_rt
                bt = torch.as_tensor(b_rt, device=ctx.device)[:, tidx.clamp(max=T - 1) - 1]      # (J,B,H)
                src = torch.einsum('jbl,jn->bln', bt, model.a_maps())
            elif rule == 'Rn':
                src = 'fit'
            else:
                raise ValueError(rule)
            pred = model(c0, tcl, source=src)
            num = {}
            for h in horizons:
                e = (Ww[:, h - 1] * (pred[:, h - 1] - Sw[:, h - 1]) ** 2).sum(1).cpu().numpy()
                arr = np.full(T, np.nan, np.float32)
                arr[starts] = np.where(valid[:, h - 1], e, np.nan)
                num[h] = arr
            out['num'][rule] = num
            out[rule] = {h: r2_stats(num[h], den[h], ctx.dt, n_boot) for h in horizons}
    return out


def r2_stats(num: np.ndarray, den: np.ndarray, dt: float, n_boot: int = N_BOOT) -> dict:
    good = np.isfinite(num) & np.isfinite(den) & (den > 0)
    if good.sum() < 5:
        return dict(r2=np.nan, lo=np.nan, hi=np.nan, sd=np.nan, n=int(good.sum()))
    r2 = 1.0 - float(num[good].sum() / den[good].sum())
    ci = fm.block_bootstrap(num, den, dt, block_s=BOOT_BLOCK_S, n_boot=n_boot)
    return dict(r2=r2, lo=ci['lo'], hi=ci['hi'], sd=ci['sd'], n=int(good.sum()))


def pool_scores(scores: list, dt: float, n_boot: int = N_BOOT) -> dict:
    """Pool the per-fold numerator / denominator series into one R² per rule × horizon."""
    rules = sorted({r for s in scores for r in s.get('rules', [])})
    hs = scores[0]['horizons'] if scores else list(HORIZONS)
    out = {}
    for r in rules:
        out[r] = {}
        for h in hs:
            num = np.nansum([s['num'][r][h] for s in scores if r in s['num']], 0)
            den = np.nansum([s['den'][h] for s in scores if r in s['num']], 0)
            any_ = np.any([np.isfinite(s['num'][r][h]) for s in scores if r in s['num']], 0)
            num, den = np.where(any_, num, np.nan), np.where(any_, den, np.nan)
            out[r][h] = r2_stats(num, den, dt, n_boot)
    return out


# ----------------------------------------------------------------------------- full-fit products
def rolling_prediction(ctx: Ctx, model, stride: int = WIN_STRIDE, L: int = WIN_L) -> np.ndarray:
    """(T,N) in-sample model movie: frame t is predicted from the most recent window start < t (lead 1 … stride
    frames, teacher-forced at the start, the model's own source). NaN where no window covers a frame."""
    torch = _torch()
    starts = make_windows(ctx.ok, None, L, stride)
    out = np.full((ctx.T, ctx.N), np.nan, np.float32)
    with torch.no_grad():
        for i in range(0, starts.size, 64):
            s = starts[i:i + 64]
            c0, tidx, _, _ = ctx.windows(s, stride)
            pred = model(c0, tidx).cpu().numpy()
            for j, s0 in enumerate(s):
                out[s0 + 1:s0 + 1 + stride] = pred[j]
    return out


def fit_products(ctx: Ctx, model, inp: dict) -> dict:
    """Everything the notebook draws from the full-data fit: source maps / time courses, k map, the mean source and
    its ROI time courses, the rolling prediction movie (float16, (T,H,W)), per-pixel R², the budget of ∂S/∂t
    (shares of diffusion / uptake / source / residual) and the procorpus source fraction f_pro."""
    torch = _torch()
    spec, T = ctx.spec, ctx.T
    out = {}
    with torch.no_grad():
        kp = model.k_pix().cpu().numpy()
        out['kmap'] = spec.image(kp)
        R = model.source_all()
        if R is not None:
            Rn = R.cpu().numpy()                                           # (T,N)
            out['R_mean'] = spec.image(Rn.mean(0))
            out['R_roi'] = {k: Rn[:, spec.gather(v & spec.dom)].mean(1).astype(np.float32) for k, v in inp['rois'].items() if (v & spec.dom).any()}
            out['R_total'] = Rn.sum(1).astype(np.float32)
            tot = float(Rn.sum())
            pro = inp['rois'].get('procorpus')
            out['f_pro'] = float(Rn[:, spec.gather(pro & spec.dom)].sum() / tot) if (pro is not None and tot > 0) else np.nan
            if not model.neural:
                out['a_maps'] = spec.image(model.a_maps().cpu().numpy()).astype(np.float16)
                out['b'] = model.b_t().cpu().numpy().astype(np.float32)
        else:
            Rn = None
        pm = rolling_prediction(ctx, model)
        Sn, Wn = ctx.S.cpu().numpy(), ctx.W.cpu().numpy()
        have = np.isfinite(pm).all(1) & ctx.ok
        res = Wn[have] * (pm[have] - Sn[have]) ** 2
        mean = (Wn[have] * Sn[have]).sum(0) / np.maximum(Wn[have].sum(0), 1e-9)
        tot = Wn[have] * (Sn[have] - mean[None]) ** 2
        with np.errstate(invalid='ignore', divide='ignore'):
            out['r2_map'] = spec.image(1 - res.sum(0) / np.maximum(tot.sum(0), 1e-9))
            out['train_r2'] = float(1 - res.sum() / max(tot.sum(), 1e-9))
        out['pred_movie'] = spec.image(pm).astype(np.float16)
        out['pred_roi'] = {k: np.nanmean(pm[:, spec.gather(v & spec.dom)], 1).astype(np.float32) for k, v in inp['rois'].items() if (v & spec.dom).any()}
        out['obs_roi'] = {k: np.nanmean(np.where(Wn > 0, Sn, np.nan)[:, spec.gather(v & spec.dom)], 1).astype(np.float32)
                          for k, v in inp['rois'].items() if (v & spec.dom).any()}
        # budget of the observed rate of change over ok pairs (eroded pixels): ‖term‖² / ‖∂S/∂t‖². The operator terms
        # are evaluated on the model's (smooth) rolling state, not on the observation: the Laplacian of pixel noise
        # is huge (measured: a 'diffusion share' of 4.7 at D = 7 on the raw frames).
        pair = np.flatnonzero(ctx.ok[1:] & ctx.ok[:-1] & have[:-1])
        St = torch.as_tensor(pm[pair], device=ctx.device)
        dS = (ctx.S[pair + 1] - ctx.S[pair]) / ctx.dt
        w = ctx.W[pair + 1] > 0
        diff = spec.to_pix(float(model.D) * spec.lam * spec.to_modes(St))
        dec = -model.k_pix()[None] * St
        src = R[pair] if R is not None else torch.zeros_like(St)
        if model.closure:
            src = src + model.closure_term(St)
        tot = float((dS[w] ** 2).sum())
        resid = dS - diff - dec - src
        out['budget'] = {k: float((v[w] ** 2).sum() / max(tot, 1e-12)) for k, v in
                         (('diffusion', diff), ('uptake', dec), ('source', src), ('residual', resid))}
        out['budget']['explained'] = 1.0 - out['budget']['residual']
    return out


# ----------------------------------------------------------------------------- model-free spectral rates
def spectral_rates(ctx: Ctx, lags=(1, 2, 5), window=None, n_bins: int = 24, min_energy_frac: float = 1e-4, min_modes: int = 3) -> dict:
    """Model-free D̂, k̂ from the decay of each Laplacian mode. In eigen coordinates s̃_i(t) the operator D∇² − k acts
    as the rate Dλ_i − k, so with R ≈ 0 each mode obeys s̃_i(t+h) ≈ e^{(Dλ_i − k) h dt} s̃_i(t). Measurement noise
    attenuates the lag correlation ρ_i(h) = ⟨s̃_i(t+h) s̃_i(t)⟩ / ⟨s̃_i(t)²⟩ by a mode-dependent factor that cancels in
    the two-lag ratio: rate_i = log(ρ_i(2h) / ρ_i(h)) / (h dt). Regressing rate_i on λ_i (energy-weighted, λ-binned)
    gives slope D̂ and intercept −k̂. ``window``: (lo, hi) frames (default: from 60 s after the encounter to the end,
    where releases are sparser). Returns dict(lags → dict(rate, energy, rho, lam_c, rate_c, n, D_hat, k_hat, r2),
    lam, window). Resolution: a mode is measurable only while e^{Dλ h dt} is not ≈ 0, i.e. |λ| ≲ 1/(D h dt); by Weyl's law
    a domain of area A has ≈ A|λ|/(4π) such modes, so at D = 150 µm²/s and one frame only ≈ 5–10 modes are usable (a large
    D leaves almost nothing to measure at this frame rate; a small D leaves tens of modes). ``n_good`` is reported for that
    reason."""
    torch = _torch()
    T, dt = ctx.T, ctx.dt
    enc = ctx.inp.get('enc')
    if window is None:
        lo = int(enc + 60 / dt) if enc is not None else T // 4
        window = (min(lo, T - 100), T)
    sel = np.zeros(T, bool)
    sel[window[0]:window[1]] = True
    with torch.no_grad():
        # the full domain field (NaN holes are already 0): zeroing the eroded edge would leak the smooth cloud into
        # every fine mode (measured: the fine-mode rates then collapse to −k)
        sm = ctx.spec.to_modes(ctx.S).cpu().numpy()                             # (T,N)
    lam = ctx.spec.lam.cpu().numpy()
    out = dict(lam=lam, window=window, lags={})

    def rho_at(h):
        t = np.flatnonzero(sel[:-h] & sel[h:] & ctx.ok[:-h] & ctx.ok[h:])
        a, b = sm[t], sm[t + h]
        e = (a ** 2).mean(0)
        return (a * b).mean(0) / np.maximum(e, 1e-12), e, t.size
    for h in lags:
        r1, e, n1 = rho_at(h)
        r2, _, _ = rho_at(2 * h)
        cov = np.clip(r1 * e, 0, None)                                          # lag-h covariance ≈ the signal energy of the mode
        good = (r1 > 0.1) & (r2 > 0.02) & (e > min_energy_frac * e.max())
        rate = np.where(good, np.log(np.clip(r2, 1e-6, None) / np.clip(r1, 1e-6, None)) / (h * dt), np.nan)
        if good.sum() > n_bins:
            edges = np.quantile(lam[good], np.linspace(0, 1, n_bins + 1))
        else:
            edges = np.linspace(lam.min(), 0, n_bins + 1)
        lam_c, rate_c, n = [], [], []
        for i in range(n_bins):
            m = good & (lam >= edges[i]) & (lam <= edges[i + 1])
            if m.sum() >= 3:
                wgt = cov[m] / max(cov[m].sum(), 1e-12)
                lam_c.append(float((lam[m] * wgt).sum()))
                rate_c.append(float((rate[m] * wgt).sum()))
                n.append(int(m.sum()))
        lam_c, rate_c = np.asarray(lam_c), np.asarray(rate_c)
        if good.sum() >= min_modes:
            # covariance-weighted least squares over the modes themselves (the bins are for display)
            wgt = np.sqrt(cov[good] / cov[good].max())
            A = np.stack([lam[good], np.ones(int(good.sum()))], 1) * wgt[:, None]
            coef, *_ = np.linalg.lstsq(A, rate[good] * wgt, rcond=None)
            D_hat, k_hat = float(coef[0]), float(-coef[1])
            pred = lam[good] * coef[0] + coef[1]
            r2s = float(1 - (wgt ** 2 * (rate[good] - pred) ** 2).sum() / max((wgt ** 2 * (rate[good] - np.average(rate[good], weights=wgt ** 2)) ** 2).sum(), 1e-12))
        else:
            D_hat = k_hat = r2s = np.nan
        out['lags'][h] = dict(rate=rate.astype(np.float32), energy=e.astype(np.float32), rho=r1.astype(np.float32), cov=cov.astype(np.float32),
                              lam_c=lam_c.astype(np.float32), rate_c=rate_c.astype(np.float32), n=np.asarray(n),
                              D_hat=D_hat, k_hat=k_hat, r2=r2s, n_frames=int(n1), n_good=int(good.sum()))
    return out


# ----------------------------------------------------------------------------- synthetic truths
SYNTH_CASES = {
    'S1_compact_D150': dict(D=150.0, k=0.1, sigma_um=5.0, label='compact nerve-ring source, D = 150, k = 0.1'),
    'S2_broad_D0': dict(D=0.0, k=0.1, sigma_um=30.0, label='broad source, D = 0, k = 0.1 (must not prefer D > 0)'),
    'S3_compact_D30': dict(D=30.0, k=0.02, sigma_um=5.0, label='compact source, D = 30, k = 0.02 (λ = 39 µm)'),
}


def synth_source_time(T: int, dt: float, enc: int, rng) -> np.ndarray:
    """(T,) release time course: a 20-s ramp at the encounter plus five 4-s pulses, in ΔR/R₀ per s."""
    t = np.arange(T) * dt
    te = enc * dt
    g = np.zeros(T, np.float32)
    g += 0.12 * np.clip((t - te) / 20.0, 0, 1) * np.exp(-np.clip(t - te, 0, None) / 150.0)
    for tp in te + np.array([40, 110, 190, 280, 380]):
        g += 0.25 * np.exp(-0.5 * ((t - tp) / 2.0) ** 2) * (t >= tp - 6)
    return g


def simulate_synthetic(inp: dict, case: str, ctx: Ctx | None = None, device: str = 'auto', seed: int = 0, substeps: int = 5) -> dict:
    """A known truth on the real worm domain through the identical pipeline: the exact solver at dt/substeps with a
    Gaussian source centred on the nerve-ring ROI (σ = sigma_um) × ``synth_source_time`` → σ_xy = 2 px smoothing →
    0.3 Hz low-pass → AR(1) noise with the measured per-pixel σ map and ρ = 0.83. Returns an input dict like
    ``load_input`` plus ``truth`` (D, k, sigma_um, R (T,H,W) float16, C (T,H,W) float16)."""
    from g5ht_processing.preproc.spatial import nan_gaussian
    from g5ht_processing.preproc.temporal import lowpass
    torch = _torch()
    p = SYNTH_CASES[case]
    ctx = ctx or Ctx(inp, device)
    spec, T, dt = ctx.spec, inp['T'], inp['dt']
    enc = inp['enc'] if inp['enc'] is not None else T // 5
    rng = np.random.default_rng(seed)
    nr = inp['rois'].get('nerve_ring')
    yy, xx = np.mgrid[0:inp['H'], 0:inp['W']]
    if nr is not None and nr.any():
        cy, cx = ndimage.center_of_mass(nr)
    else:
        cy, cx = inp['H'] / 2, inp['W'] * 0.6
    sp = np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) * inp['dx'] ** 2) / p['sigma_um'] ** 2).astype(np.float32)
    sp = spec.gather(sp)
    sp = sp / sp.max()
    g = synth_source_time(T, dt, enc, rng)
    R = g[:, None] * sp[None]                                                # (T,N) ΔR/R₀ per s
    model = build_model(spec, T, dt / substeps, 'lowrank', D_fixed=float(p['D']), k_fixed=p['k'], seed=seed)   # source given explicitly
    C = np.zeros((T, spec.N), np.float32)
    with torch.no_grad():
        c = torch.zeros(1, spec.N, device=ctx.device)
        for t in range(1, T):
            r = torch.as_tensor(R[t - 1][None], device=ctx.device)
            for _ in range(substeps):
                c = model.step(c, r)
            C[t] = c[0].cpu().numpy()
    Cimg = spec.image(C)
    Cimg = nan_gaussian(Cimg, (0, fl.SIGMA_XY, fl.SIGMA_XY), min_weight=0.3, keep_nan=False)
    Cimg[:, ~spec.dom] = np.nan
    flat = Cimg.reshape(T, -1)
    flat = lowpass(flat, 1.0 / dt, 0.3)
    Cimg = flat.reshape(T, inp['H'], inp['W'])
    rho = 0.83
    sig = np.where(np.isfinite(inp['sigma_map']), inp['sigma_map'], np.nanmedian(inp['sigma_map']))
    e = rng.normal(size=(inp['H'], inp['W'])).astype(np.float32)
    noise = np.empty_like(Cimg)
    for t in range(T):
        e = rho * e + np.sqrt(1 - rho ** 2) * rng.normal(size=e.shape).astype(np.float32)
        noise[t] = e
    noise = ndimage.gaussian_filter(noise, (0, 1.0, 1.0))
    noise /= max(float(noise[:, spec.dom].std()), 1e-9)
    S = (Cimg + sig[None] * noise).astype(np.float32)
    S[:, ~spec.dom] = np.nan
    out = dict(inp)
    out.update(S=S, signal=f'synth_{case}', base=inp['signal'], seed=seed,
               truth=dict(case=case, D=p['D'], k=p['k'], sigma_um=p['sigma_um'], label=p['label'], g=g.astype(np.float32),
                          R=spec.image(R).astype(np.float16), C=Cimg.astype(np.float16), centre=(float(cy), float(cx))))
    return out


# ----------------------------------------------------------------------------- onset lag vs distance (data facts)
def onset_lags(inp: dict, window_s=(-10.0, 90.0), smooth_s: float = 3.0, coarse: int = st.COARSE, min_rise: float = 0.1) -> pd.DataFrame | None:
    """Half-max onset time of the post-encounter rise per coarse A-P bin vs distance from the earliest-rising bin
    (the dimred 'spread' test on the 2-D input): columns bin, ap_um, onset_s, rise, dist_um."""
    enc, dt = inp['enc'], inp['dt']
    if enc is None:
        return None
    T, H, W = inp['S'].shape
    t = (np.arange(T) - enc) * dt
    sel = (t >= window_s[0]) & (t <= window_s[1]) & inp['ok']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        K = np.nanmean(np.where(inp['er'][None], inp['S'], np.nan), 1)          # (T,W)
        nb = W // coarse
        Kc = np.nanmean(K[:, :nb * coarse].reshape(T, nb, coarse), 2)
    w = max(1, int(round(smooth_s / dt)))
    Ks = ndimage.uniform_filter1d(np.nan_to_num(Kc[sel]), w, axis=0)
    tt = t[sel]
    base = np.nanmedian(Ks[tt < 0], 0) if (tt < 0).any() else Ks[0]
    peak = np.nanmax(Ks[tt >= 0], 0)
    rows = []
    for j in range(nb):
        rise = peak[j] - base[j]
        if not np.isfinite(rise) or rise < min_rise or np.isnan(Kc[sel, j]).mean() > 0.5:
            continue
        post = np.flatnonzero((tt >= 0) & (Ks[:, j] >= base[j] + rise / 2))
        if post.size:
            rows.append(dict(bin=j, ap_um=float(st.ap_um(j * coarse + coarse / 2 - 0.5) * (inp['dx'] / PX_UM)),
                             onset_s=float(tt[post[0]]), rise=float(rise)))
    if len(rows) < 3:
        return None
    df = pd.DataFrame(rows)
    first = df.loc[df['onset_s'].idxmin()]
    df['dist_um'] = np.abs(df['ap_um'] - first['ap_um'])
    return df


def onset_fit(df: pd.DataFrame | None) -> dict:
    """Wave (onset ∝ dist) vs diffusion (onset ∝ dist²: t = x² / 2D) fits of ``onset_lags``."""
    if df is None or len(df) < 5:
        return {}
    t = df['onset_s'].to_numpy() - df['onset_s'].min()
    x = df['dist_um'].to_numpy()
    ss = ((t - t.mean()) ** 2).sum() + 1e-12
    a = (x @ t) / max(x @ x, 1e-12)
    b = ((x ** 2) @ t) / max((x ** 2) @ (x ** 2), 1e-12)
    return dict(wave_speed_um_s=float(1 / a) if a > 1e-12 else np.inf, wave_r2=float(1 - ((t - a * x) ** 2).sum() / ss),
                apparent_D_um2_s=float(1 / (2 * b)) if b > 1e-12 else np.inf, diff_r2=float(1 - ((t - b * x ** 2) ** 2).sum() / ss),
                n=int(len(df)))


# ----------------------------------------------------------------------------- per-job driver
def _d_tag(D_fixed) -> str:
    return 'free' if D_fixed is None else f'{float(D_fixed):g}'


def fit_path(worm: str, signal: str, model: str, D_fixed=None, k_fixed=None, seed: int = 0, bin: int = 1, k_map: bool = False,
             cache_dir: str = CACHE_DIR) -> str:
    kt = '' if k_fixed is None else f'_k{float(k_fixed):g}'
    km = '_kmap' if k_map else ''
    return os.path.join(cache_dir, f'fit_{worm}_{signal}_{model}{km}_D{_d_tag(D_fixed)}{kt}_s{seed}_b{bin}.npz')


def spectral_path(worm: str, signal: str, bin: int = 1, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'spectral_{worm}_{signal}_b{bin}.npz')


def pool_path(worm: str, cache_dir: str = CACHE_DIR) -> str:
    return os.path.join(cache_dir, f'pool_{worm}.npz')


def run_fit_job(inp: dict, model_name: str, D_fixed=None, k_fixed=None, k_map: bool = False, rank: int = RANK, seed: int = 0,
                steps: int = STEPS, device: str = 'auto', hyper: dict | None = None, n_folds: int = N_FOLDS, do_folds: bool = True,
                log=print, cache_dir: str = CACHE_DIR, ctx: Ctx | None = None, extra: dict | None = None) -> dict:
    """One cache file: the full-data fit with its products and (optionally) the blocked-CV fits with held-out scores
    pooled across folds. Returns the saved dict."""
    t0 = time.time()
    ctx = ctx or Ctx(inp, device, cache_dir=cache_dir)
    tag = f' {inp["signal"]}/{model_name}/D{_d_tag(D_fixed)}'
    res, model = fit(ctx, model_name, None, D_fixed, k_fixed, k_map, rank, seed, steps, hyper, log, tag + '/full')
    full = dict(res, **fit_products(ctx, model, inp))
    if log:
        p = full['params']
        log(f'[full{tag}] D {p["D"]:.2f} µm²/s  k {p["k"]:.4f} 1/s  λ {p["lam_um"]:.1f} µm  train R² {full["train_r2"]:.3f}  '
            f'budget {({k: round(v, 3) for k, v in full["budget"].items()})}  f_pro {full.get("f_pro", np.nan):.3f}  {res["seconds"]:.0f}s')
    fold_res, fold_scores = [], []
    if do_folds:
        for f, (train, test) in enumerate(folds(ctx.T, n_folds)):
            try:
                r, m = fit(ctx, model_name, train, D_fixed, k_fixed, k_map, rank, seed, steps, hyper, log, f'{tag}/f{f}')
            except ValueError as e:
                if log:
                    log(f'[fold {f}] skipped: {e}')
                continue
            sc = score(ctx, m, test, train)
            r.update(fold=f, scores={ru: sc[ru] for ru in sc['rules']}, test_frames=[int(np.flatnonzero(test)[0]), int(np.flatnonzero(test)[-1] + 1)],
                     has_encounter=bool(inp['enc'] is not None and test[inp['enc']]))
            fold_res.append(r)
            fold_scores.append(sc)
            if log:
                head = {ru: round(sc[ru][HORIZONS[1]]['r2'], 3) for ru in sc['rules']}
                log(f'[fold {f}{tag}] D {r["params"]["D"]:.1f} k {r["params"]["k"]:.4f}  R²(h={HORIZONS[1]}) {head}  {r["seconds"]:.0f}s')
    pooled = pool_scores(fold_scores, ctx.dt) if fold_scores else {}
    out = dict(worm=inp['worm'], signal=inp['signal'], base=inp.get('base', inp['signal']), model=model_name, D_fixed=D_fixed, k_fixed=k_fixed,
               k_map=k_map, rank=rank, seed=seed, bin=inp['bin'], params=dict(PARAMS, **(hyper or {})), git=git_hash(), dt=ctx.dt, T=ctx.T,
               enc=inp['enc'], noise=ctx.noise, full=full, folds={str(r['fold']): r for r in fold_res}, pooled=pooled,
               seconds=float(time.time() - t0),
               score_table=score_table(fold_res, pooled, inp, model_name, D_fixed, k_fixed, k_map, seed), **(extra or {}))
    path = fit_path(inp['worm'], inp['signal'], model_name, D_fixed, k_fixed, seed, inp['bin'], k_map, cache_dir)
    save_npz(out, path)
    if log:
        log(f'saved {path} ({os.path.getsize(path) / 1e6:.1f} MB, {out["seconds"]:.0f}s)')
    return out


def score_table(fold_res: list, pooled: dict, inp: dict, model_name: str, D_fixed, k_fixed, k_map, seed) -> pd.DataFrame:
    rows = []
    for r in fold_res:
        for ru, hs in r['scores'].items():
            for h, s in hs.items():
                rows.append(dict(worm=inp['worm'], signal=inp['signal'], model=model_name, D_fixed=_d_tag(D_fixed), k_fixed=k_fixed, k_map=k_map,
                                 seed=seed, fold=r['fold'], has_encounter=r['has_encounter'], rule=ru, h=int(h), D=r['params']['D'],
                                 k=r['params']['k'], **s))
    for ru, hs in pooled.items():
        for h, s in hs.items():
            rows.append(dict(worm=inp['worm'], signal=inp['signal'], model=model_name, D_fixed=_d_tag(D_fixed), k_fixed=k_fixed, k_map=k_map,
                             seed=seed, fold=-1, has_encounter=False, rule=ru, h=int(h), D=np.nan, k=np.nan, **s))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- cache I/O and pooling
def load_fit(path: str) -> dict:
    d = load_npz(path)
    if isinstance(d.get('folds'), dict):                       # list saved as a dict with string keys
        d['folds'] = [d['folds'][k] for k in sorted(d['folds'], key=lambda s: int(s))]
    for blk in [d.get('pooled', {})] + [r.get('scores', {}) for r in d.get('folds', [])]:
        for ru in list(blk):
            blk[ru] = {int(h): v for h, v in blk[ru].items()}
    return d


def load_fits(worm: str = PRIMARY_WORM, cache_dir: str = CACHE_DIR, pattern: str = '') -> dict:
    """{file stem: fit dict} for every ``fit_<worm>_*.npz`` in the cache (``pattern``: substring filter)."""
    import glob
    out = {}
    for p in sorted(glob.glob(os.path.join(cache_dir, f'fit_{worm}_*{pattern}*.npz'))):
        try:
            out[os.path.basename(p)[:-4]] = load_fit(p)
        except Exception as e:  # noqa: BLE001
            print(f'[load_fits] skipping {p}: {e}')
    return out


def fit_row(d: dict) -> dict:
    """One summary row per cache file (the ladder / profile / null tables)."""
    p = d['full']['params']
    row = dict(worm=d['worm'], signal=d['signal'], model=d['model'], k_map=bool(d.get('k_map', False)), D_fixed=_d_tag(d.get('D_fixed')),
               k_fixed=d.get('k_fixed'), seed=int(d.get('seed', 0)), D=p['D'], k=p['k'], lam_um=p['lam_um'], train_loss=d['full']['train_loss'],
               train_r2=d['full'].get('train_r2', np.nan), best_val=d['full'].get('best_val', np.nan), f_pro=d['full'].get('f_pro', np.nan),
               steps=d['full'].get('steps'), seconds=d.get('seconds'), n_folds=len(d.get('folds', [])))
    for k, v in d['full'].get('budget', {}).items():
        row[f'budget_{k}'] = v
    fr = d.get('folds', [])
    if fr:
        row['D_fold_sd'] = float(np.std([r['params']['D'] for r in fr]))
        row['k_fold_sd'] = float(np.std([r['params']['k'] for r in fr]))
    for ru, hs in d.get('pooled', {}).items():
        for h, s in hs.items():
            row[f'{ru}_h{h}'] = s['r2']
            row[f'{ru}_h{h}_lo'], row[f'{ru}_h{h}_hi'] = s['lo'], s['hi']
    return row


def pool(worm: str = PRIMARY_WORM, cache_dir: str = CACHE_DIR, log=print) -> dict:
    """Tables over every fit cache of one worm: ``table`` (one row per fit), ``scores`` (every fold × rule × horizon),
    plus the spectral and synthetic caches when present. Saved to ``pool_<worm>.npz``."""
    import glob
    fits = load_fits(worm, cache_dir)
    rows, scores = [], []
    for name, d in fits.items():
        r = fit_row(d)
        r['file'] = name
        rows.append(r)
        if isinstance(d.get('score_table'), pd.DataFrame):
            scores.append(d['score_table'])
    table = pd.DataFrame(rows)
    sc = pd.concat(scores, ignore_index=True) if scores else pd.DataFrame()
    spectral = {}
    for p in sorted(glob.glob(os.path.join(cache_dir, f'spectral_{worm}_*.npz'))):
        spectral[os.path.basename(p)[len(f'spectral_{worm}_'):-4]] = load_npz(p)
    out = dict(worm=worm, table=table, scores=sc, spectral=spectral, git=git_hash(), files=list(fits))
    save_npz(out, pool_path(worm, cache_dir))
    if log and len(table):
        cols = [c for c in ('signal', 'model', 'D_fixed', 'D', 'k', 'lam_um', 'train_r2', 'f_pro', 'R0_h5', 'Rf_h5', 'Rt_h5', 'Rn_h5', 'R0_h20', 'Rf_h20') if c in table]
        with pd.option_context('display.width', 250, 'display.max_rows', 200):
            log(table[cols].round(4).to_string())
    return out


def load_pool(worm: str = PRIMARY_WORM, cache_dir: str = CACHE_DIR) -> dict:
    return load_npz(pool_path(worm, cache_dir))


# ----------------------------------------------------------------------------- notebook helpers (were notebook 11, cells 2 / 8 / 10 / 14 / 18)
def fit_of(table: pd.DataFrame, fits: dict, signal: str = PRIMARY_SIGNAL, model: str = 'lowrank', D_fixed='free',
           k_map: bool = False):
    """The cached fit (``load_fits`` dict) matching signal / model / D_fixed (``'free'`` or a number) / k_map, or None."""
    sel = table[(table.signal == signal) & (table.model == model) & (table.D_fixed == str(D_fixed)) & (table.k_fixed.isna())
                & (table.k_map == k_map)]
    return fits[sel.iloc[0]['file']] if len(sel) else None


def spectral_table(sp: dict) -> pd.DataFrame:
    """Per signal and lag: (D̂, k̂, R²) of the model-free spectral-rate fit."""
    return pd.DataFrame({k: {h: (L['D_hat'], L['k_hat'], L['r2']) for h, L in v['lags'].items()} for k, v in sp.items()}).T \
        .rename(columns=lambda h: f'lag {h}: (D̂, k̂, R²)')


def synth_table(table: pd.DataFrame) -> pd.DataFrame:
    """The free fits of the synthetic cases: fitted D, k, λ and the held-out scores."""
    syn = table[table.signal.str.startswith('synth_') & (table.D_fixed == 'free')]
    cols = [c for c in ('signal', 'model', 'D', 'k', 'lam_um', 'train_r2', 'R0_h10', 'Rt_h10') if c in syn]
    return syn[cols].round(3)


def profile_table(table: pd.DataFrame, signal: str = PRIMARY_SIGNAL, model: str = 'lowrank') -> pd.DataFrame:
    """The D profile: fitted k, λ, training loss / R² and held-out scores at every fixed D (index = D)."""
    prof = table[(table.signal == signal) & (table.model == model) & (table.D_fixed != 'free') & table.k_fixed.isna()].copy()
    if not len(prof):
        return prof
    prof['Dv'] = prof.D_fixed.astype(float)
    cols = ['Dv', 'k', 'lam_um', 'train_loss', 'train_r2'] + [c for c in ('R0_h5', 'Rf_h5', 'Rt_h5', 'R0_h20', 'Rt_h20') if c in prof]
    return prof.sort_values('Dv')[cols].round(4).set_index('Dv')


def null_table(table: pd.DataFrame, signal: str = PRIMARY_SIGNAL) -> pd.DataFrame:
    """Free fits on the primary signal and on the null signals: D, k, λ, in-sample R², f_pro and held-out scores."""
    nulls = table[(table.signal.isin(NULL_SIGNALS) | (table.signal == signal)) & (table.D_fixed == 'free') & table.k_fixed.isna()]
    cols = ['signal', 'model', 'D', 'k', 'lam_um', 'train_r2', 'f_pro'] + [c for c in ('R0_h5', 'Rt_h5', 'R0_h20') if c in nulls]
    return nulls[cols].round(4).sort_values(['model', 'signal'])
