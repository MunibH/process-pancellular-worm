"""
reaction_diffusion_1d.py — geometry-constrained 1D reaction-diffusion forward
model for extracellular serotonin (5-HT) imaged with a GRAB-5HT sensor.

This is the 1D stepping-stone toward the eventual 3D model. The worm-head data
(C, Z, Y, X per volume, ~500 ms per volume) is collapsed to a 1D anterior-
posterior (AP) line by taking the max over Z and summing over Y for each X,
giving an array of shape (T, X) per channel.

Physics (free extracellular 5-HT concentration C, bound sensor B):

    ∂C/∂t = ∂/∂x( D(x) ∂C/∂x )  +  R(x, t)  -  U(x)·C  -  ∂B/∂t|_bind
    ∂B/∂t = k_on · C · (S_tot(x) - B)  -  k_off · B

where:
    D(x)      spatially varying diffusion coefficient (μm²/s):
                D_free in fluid cavities, D_eff in tissue.
    R(x, t)   release-site source map (concentration / s).
    U(x)      reuptake (SERT) rate map (1/s); first-order sink U·C.
    S_tot(x)  total sensor density: > 0 in tissue, 0 in fluid.
    B(x, t)   bound (fluorescent) sensor state — this is what the data tracks.

Geometry constraint ("dark ventricle"): a structural (red) channel cutoff
classifies each AP position as tissue or fluid.
    Fluid  : D = D_free, S_tot = 0, U = 0   (5-HT diffuses fast & invisibly)
    Tissue : D = D_eff,  S_tot > 0, U ≥ 0   (5-HT diffuses slower & binds)

Because 500 ms is too coarse to resolve free diffusion, D and the sensor
kinetics are FIXED to literature values; only the spatial release/reuptake
maps R(x) and U(x) are fit to the data.

Design
------
    Geometry1D        grid + tissue/fluid masking, builds D(x) and S_tot(x).
    ForwardModel1D    explicit finite-difference PDE solver + sensor ODE,
                      returns simulated sensor fluorescence at 500 ms frames.
    Fitter1D          MSE objective between simulated and observed (T, X).

Plus light-weight loaders that mirror notebooks/diffusion_1d.ipynb for getting
the (T, X) data and the structural mask out of the registered .tif stacks.

Dependencies: numpy, scipy, tifffile, pandas (optional, for interpolation).
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import numpy as np

# ----------------------------------------------------------------------------
# Physical constants / literature values (FIXED — not fit from data)
# ----------------------------------------------------------------------------

DX_UM = 0.36            # μm per pixel along X (AP axis)
DZ_UM = 1.08            # μm per pixel along Z
FRAME_INTERVAL_S = 0.5  # seconds per imaging volume/frame

D_FREE = 400.0          # μm²/s — free 5-HT diffusion in fluid cavities
D_EFF = 150.0           # μm²/s — effective diffusion in tissue (tortuosity ~1.6)

# GRAB-5HT sensor binding kinetics (placeholders — override with measured values)
K_ON = 0.1              # 1/(concentration·s) — association rate
K_OFF = 1.0             # 1/s                  — dissociation rate
SENSOR_TOTAL = 1.0      # a.u.                 — total sensor density in tissue

# A release/source map and a reuptake map may each be supplied as:
#   - a 1-D array (nx,)            : static spatial map, constant in time
#   - a 2-D array (n_frames, nx)   : time-varying map, one row per output frame
#   - a callable t -> (nx,) array  : evaluated at the simulation time (s)
SpatialMap = Union[np.ndarray, Callable[[float], np.ndarray]]


# ============================================================================
# DATA LOADING / 1D COLLAPSE
# ============================================================================

def collapse_to_line(stack: np.ndarray, z_axis: int = 0, y_axis: int = 1) -> np.ndarray:
    """Collapse a single-channel volume to a 1-D AP line.

    Takes the maximum intensity over Z, then sums over Y for each X, as
    specified in the request: ``(Z, Y, X) -> (X,)``.

    Parameters
    ----------
    stack : ndarray
        Single-channel volume. Default axis convention is (Z, Y, X).
    z_axis, y_axis : int
        Axes to max over (Z) and sum over (Y). The remaining axis is X.

    Returns
    -------
    line : (X,) float64 array
    """
    mip = np.max(stack, axis=z_axis)            # max over Z -> (Y, X)
    # After removing z_axis, the y_axis index may shift; recompute it.
    y_axis_after = y_axis - 1 if y_axis > z_axis else y_axis
    line = np.sum(mip, axis=y_axis_after)       # sum over Y -> (X,)
    return line.astype(np.float64)


def load_line_series(
    files: Sequence[str],
    frames: Sequence[int],
    *,
    sensor_channel: int = 0,
    structural_channel: int = 1,
    channel_axis: int = 1,
    z_axis: int = 0,
    y_axis: int = 2,
    imread: Optional[Callable[[str], np.ndarray]] = None,
) -> dict:
    """Load registered .tif stacks and collapse them to per-frame AP lines.

    Mirrors notebooks/diffusion_1d.ipynb: each file is a (Z, C, Y, X) stack.
    For every requested frame the sensor (green) and structural (red) channels
    are collapsed to 1-D via :func:`collapse_to_line` (max-Z, sum-Y).

    Parameters
    ----------
    files : sequence of str
        Sorted list of per-frame .tif paths.
    frames : sequence of int
        Indices into *files* to load.
    sensor_channel, structural_channel : int
        Channel indices for the green (sensor) and red (structural) channels.
    channel_axis : int
        Axis of the channel dimension in each stack (default 1 -> (Z, C, Y, X)).
    z_axis, y_axis : int
        Axes of Z and Y in the *full* stack (default Z=0, Y=2).
    imread : callable, optional
        Reader returning a stack array. Defaults to ``tifffile.imread``.

    Returns
    -------
    dict with:
        green : (T, X) float64 — collapsed sensor line per frame.
        red   : (T, X) float64 — collapsed structural line per frame.
    """
    if imread is None:
        import tifffile
        imread = tifffile.imread

    # Axes of Z and Y *within a single channel slice* (channel removed).
    z_in_chan = z_axis - 1 if z_axis > channel_axis else z_axis
    y_in_chan = y_axis - 1 if y_axis > channel_axis else y_axis

    green_rows, red_rows = [], []
    for i in frames:
        stack = imread(files[i])
        green_vol = np.take(stack, sensor_channel, axis=channel_axis)
        red_vol = np.take(stack, structural_channel, axis=channel_axis)
        green_rows.append(collapse_to_line(green_vol, z_axis=z_in_chan, y_axis=y_in_chan))
        red_rows.append(collapse_to_line(red_vol, z_axis=z_in_chan, y_axis=y_in_chan))

    return {
        'green': np.stack(green_rows, axis=0),
        'red': np.stack(red_rows, axis=0),
    }


def zscore_baseline(
    line_series: np.ndarray,
    baseline_series: np.ndarray,
) -> np.ndarray:
    """Z-score a (T, X) series against a baseline series, per X column."""
    mean = np.nanmean(baseline_series, axis=0)
    std = np.nanstd(baseline_series, axis=0)
    std = np.where(std > 0, std, 1.0)
    return (line_series - mean) / std


# ============================================================================
# GEOMETRY + MASKING
# ============================================================================

@dataclass
class Geometry1D:
    """1-D spatial grid with tissue/fluid geometry constraints.

    Assigns a spatially varying diffusion coefficient D(x) and total sensor
    density S_tot(x) from a binary tissue mask (the "dark ventricle" geometry).

    Attributes
    ----------
    tissue_mask : (nx,) bool
        True where the AP position is sensor-expressing tissue, False in fluid.
    dx : float
        Grid spacing (μm).
    D : (nx,) float
        Diffusion coefficient at each node: D_eff in tissue, D_free in fluid.
    sensor_total : (nx,) float
        Total sensor density at each node: ``sensor_density`` in tissue, 0 in fluid.
    D_iface : (nx-1,) float
        Diffusion coefficient at cell interfaces (mean of neighbouring nodes),
        used by the conservative flux-form Laplacian.
    """

    tissue_mask: np.ndarray
    dx: float = DX_UM
    D_free: float = D_FREE
    D_eff: float = D_EFF
    sensor_density: float = SENSOR_TOTAL
    iface_mean: str = 'harmonic'  # 'harmonic' or 'arithmetic' interface averaging

    D: np.ndarray = field(init=False)
    sensor_total: np.ndarray = field(init=False)
    D_iface: np.ndarray = field(init=False)

    def __post_init__(self):
        self.tissue_mask = np.asarray(self.tissue_mask, dtype=bool)
        self.nx = int(self.tissue_mask.size)
        self.D = np.where(self.tissue_mask, self.D_eff, self.D_free).astype(np.float64)
        self.sensor_total = np.where(
            self.tissue_mask, self.sensor_density, 0.0
        ).astype(np.float64)

        if self.iface_mean == 'harmonic':
            # Harmonic mean conserves flux across sharp D discontinuities
            # (tissue/fluid boundaries) — physically preferred here.
            self.D_iface = 2.0 * self.D[:-1] * self.D[1:] / (self.D[:-1] + self.D[1:])
        elif self.iface_mean == 'arithmetic':
            self.D_iface = 0.5 * (self.D[:-1] + self.D[1:])
        else:
            raise ValueError("iface_mean must be 'harmonic' or 'arithmetic'")

    # -- constructors ---------------------------------------------------------

    @classmethod
    def from_structural_line(
        cls,
        red_line: np.ndarray,
        cutoff: float,
        bin_factor: int = 1,
        dx: float = DX_UM,
        **kwargs,
    ) -> "Geometry1D":
        """Build geometry from a 1-D structural (red) intensity profile.

        Positions with structural signal at or above *cutoff* are tissue.

        Parameters
        ----------
        red_line : (nx,) array
            Collapsed structural-channel intensity along the AP axis. Typically
            the time-average of the red line (more robust than a single frame).
        cutoff : float
            Threshold separating tissue (>= cutoff) from fluid (< cutoff).
        bin_factor : int
            Coarsen the AP axis by this factor (block-mean of *red_line*) and
            scale ``dx`` accordingly. The explicit-diffusion stability limit
            scales as ``dx²``, so binning is the cheapest way to speed up
            fitting. ``bin_factor=1`` keeps native resolution.
        dx : float
            Native grid spacing (μm); the returned geometry uses ``dx*bin_factor``.
        """
        red_line = np.asarray(red_line, dtype=np.float64)
        if bin_factor > 1:
            n = (red_line.size // bin_factor) * bin_factor
            red_line = red_line[:n].reshape(-1, bin_factor).mean(axis=1)
            dx = dx * bin_factor
        tissue_mask = red_line >= cutoff
        return cls(tissue_mask=tissue_mask, dx=dx, **kwargs)

    @property
    def x_um(self) -> np.ndarray:
        """Physical AP coordinate of each node (μm)."""
        return np.arange(self.nx) * self.dx


# ============================================================================
# SOURCE / REUPTAKE MAP HELPERS
# ============================================================================

def gaussian_release(
    geometry: Geometry1D,
    x0_um: float,
    sigma_um: float,
    amplitude: float,
    t_on: float = 0.0,
    tau_on: float = 1.0,
    tau_off: float = 10.0,
) -> Callable[[float], np.ndarray]:
    """Build a callable release map R(x, t): a spatial Gaussian gated in time.

    Spatial profile is a normalized Gaussian centred at *x0_um* (μm). The
    temporal gate is a rise/decay envelope
    ``(1 - exp(-Δt/tau_on)) · exp(-Δt/tau_off)`` for ``t >= t_on``.

    Returns a function ``R(t) -> (nx,)`` suitable for ForwardModel1D.simulate.
    """
    x = geometry.x_um
    spatial = np.exp(-(x - x0_um) ** 2 / (2.0 * max(sigma_um, 1e-6) ** 2))
    spatial /= np.sqrt(2.0 * np.pi) * max(sigma_um, 1e-6)  # ∫ spatial dx = 1

    def R(t: float) -> np.ndarray:
        if t < t_on:
            return np.zeros_like(spatial)
        dt = t - t_on
        env = (1.0 - np.exp(-dt / max(tau_on, 1e-9))) * np.exp(-dt / max(tau_off, 1e-9))
        return amplitude * env * spatial

    return R


def uniform_tissue_uptake(geometry: Geometry1D, rate: float) -> np.ndarray:
    """Build a reuptake map U(x): a uniform first-order rate inside tissue only."""
    return np.where(geometry.tissue_mask, rate, 0.0).astype(np.float64)


# ============================================================================
# FORWARD MODEL
# ============================================================================

class ForwardModel1D:
    """Explicit finite-difference solver for the 1D reaction-diffusion + sensor.

    Solves, on the geometry's grid, with zero-flux (Neumann) boundaries::

        ∂C/∂t = ∂/∂x(D(x) ∂C/∂x) + R(x,t) - U(x)·C - (∂B/∂t)_bind
        ∂B/∂t = k_on·C·(S_tot - B) - k_off·B

    Diffusion uses a conservative flux form so that the sharp D jump at the
    tissue/fluid boundary is handled correctly. Time is advanced with a small
    internal step ``dt`` (chosen for explicit-scheme stability) and the bound
    sensor B is reported once per 500 ms imaging frame.

    The observed fluorescence tracks B (not free C), so ``simulate`` returns B.
    """

    def __init__(
        self,
        geometry: Geometry1D,
        k_on: float = K_ON,
        k_off: float = K_OFF,
        frame_interval: float = FRAME_INTERVAL_S,
        dt: Optional[float] = None,
        cfl_safety: float = 0.4,
    ):
        """
        Parameters
        ----------
        geometry : Geometry1D
            Spatial grid, D(x) and S_tot(x).
        k_on, k_off : float
            Fixed sensor binding kinetics.
        frame_interval : float
            Output cadence (s) — one simulated frame per imaging volume.
        dt : float, optional
            Internal time step (s). Defaults to a stability-limited value.
        cfl_safety : float
            Safety factor (<1) applied to the explicit diffusion stability limit.
        """
        self.geom = geometry
        self.k_on = float(k_on)
        self.k_off = float(k_off)
        self.frame_interval = float(frame_interval)

        # Explicit-diffusion stability limit: dt <= dx² / (2 D_max).
        d_max = float(geometry.D.max())
        dt_stable = cfl_safety * geometry.dx ** 2 / (2.0 * d_max)
        dt_use = dt_stable if dt is None else float(dt)
        if dt_use > dt_stable:
            raise ValueError(
                f"dt={dt_use:.3e}s exceeds stability limit {dt_stable:.3e}s "
                f"(D_max={d_max:g} μm²/s, dx={geometry.dx:g} μm)."
            )

        # Snap dt so an integer number of substeps fills one frame interval.
        self.substeps = max(int(np.ceil(self.frame_interval / dt_use)), 1)
        self.dt = self.frame_interval / self.substeps

    # -- internal map evaluation ---------------------------------------------

    @staticmethod
    def _eval_map(m: SpatialMap, t: float, frame_idx: int, nx: int) -> np.ndarray:
        """Resolve a spatial map (array / 2-D series / callable) at time *t*."""
        if callable(m):
            return np.asarray(m(t), dtype=np.float64)
        m = np.asarray(m, dtype=np.float64)
        if m.ndim == 1:
            return m
        if m.ndim == 2:
            return m[min(frame_idx, m.shape[0] - 1)]
        raise ValueError("spatial map must be 1-D, 2-D (frames, nx), or callable")

    # -- forward simulation ---------------------------------------------------

    def simulate(
        self,
        R: SpatialMap,
        U: SpatialMap,
        n_frames: int,
        *,
        C0: Optional[np.ndarray] = None,
        B0: Optional[np.ndarray] = None,
        return_free: bool = False,
    ):
        """Run the forward simulation.

        Parameters
        ----------
        R : spatial map
            Release-site source map R(x, t) (concentration / s).
        U : spatial map
            Reuptake rate map U(x) (1/s); applied as a first-order sink U·C.
            (Restrict to tissue, e.g. via :func:`uniform_tissue_uptake`.)
        n_frames : int
            Number of 500 ms output frames to simulate.
        C0, B0 : (nx,) array, optional
            Initial free-5-HT and bound-sensor fields (default zeros).
        return_free : bool
            If True, also return the free-5-HT history.

        Returns
        -------
        B_frames : (n_frames, nx) float32
            Simulated bound-sensor fluorescence at each frame.
        C_frames : (n_frames, nx) float32, optional
            Free-5-HT field at each frame (only if ``return_free``).
        """
        geom = self.geom
        nx, dx, dt = geom.nx, geom.dx, self.dt
        D_iface = geom.D_iface
        S_tot = geom.sensor_total
        k_on, k_off = self.k_on, self.k_off
        inv_dx = 1.0 / dx

        C = np.zeros(nx) if C0 is None else np.asarray(C0, float).copy()
        B = np.zeros(nx) if B0 is None else np.asarray(B0, float).copy()

        B_frames = np.empty((n_frames, nx), dtype=np.float32)
        C_frames = np.empty((n_frames, nx), dtype=np.float32) if return_free else None

        t = 0.0
        for f in range(n_frames):
            for _ in range(self.substeps):
                R_x = self._eval_map(R, t, f, nx)
                U_x = self._eval_map(U, t, f, nx)

                # Conservative flux-form diffusion with zero-flux boundaries.
                flux = D_iface * (C[1:] - C[:-1]) * inv_dx       # (nx-1,)
                div = np.empty(nx)
                div[1:-1] = (flux[1:] - flux[:-1]) * inv_dx
                div[0] = flux[0] * inv_dx                          # left wall: F_{-1/2}=0
                div[-1] = -flux[-1] * inv_dx                       # right wall: F_{+1/2}=0

                # Sensor binding (zero in fluid since S_tot = 0 keeps B = 0).
                binding = k_on * C * (S_tot - B) - k_off * B

                C = C + dt * (div + R_x - U_x * C - binding)
                B = B + dt * binding

                np.clip(C, 0.0, None, out=C)
                np.clip(B, 0.0, S_tot, out=B)
                t += dt

            B_frames[f] = B
            if return_free:
                C_frames[f] = C

        if return_free:
            return B_frames, C_frames
        return B_frames


# ============================================================================
# LOSS / FITTING
# ============================================================================

def fit_linear_gain(
    sim: np.ndarray,
    obs: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Least-squares gain & offset mapping ``sim -> obs`` (a·sim + b ≈ obs).

    The simulated bound-sensor signal is in arbitrary units, while the observed
    data is z-scored / ratiometric. Fitting a global linear map removes that
    unit ambiguity before computing MSE. NaNs in *obs* are ignored.
    """
    s = sim.ravel()
    o = obs.ravel()
    valid = np.isfinite(s) & np.isfinite(o)
    if mask is not None:
        valid &= np.broadcast_to(mask, obs.shape).ravel().astype(bool)
    if valid.sum() < 2:
        return 1.0, 0.0
    A = np.column_stack([s[valid], np.ones(valid.sum())])
    coef, *_ = np.linalg.lstsq(A, o[valid], rcond=None)
    return float(coef[0]), float(coef[1])


def mse_loss(
    sim: np.ndarray,
    obs: np.ndarray,
    mask: Optional[np.ndarray] = None,
    fit_gain: bool = True,
) -> float:
    """Mean squared error between simulated and observed (T, X) arrays.

    Parameters
    ----------
    sim, obs : (T, X) arrays
        Simulated bound-sensor and observed fluorescence.
    mask : (X,) or (T, X) bool, optional
        Restrict the error to these positions (e.g. the tissue mask).
    fit_gain : bool
        If True, optimally rescale *sim* to *obs* (gain + offset) first.
    """
    if fit_gain:
        a, b = fit_linear_gain(sim, obs, mask)
        sim = a * sim + b
    diff = sim - obs
    valid = np.isfinite(diff)
    if mask is not None:
        valid &= np.broadcast_to(mask, obs.shape).astype(bool)
    if valid.sum() == 0:
        return np.inf
    return float(np.mean(diff[valid] ** 2))


class Fitter1D:
    """Fit release/reuptake parameters by minimizing MSE to observed data.

    The model's diffusion coefficients and sensor kinetics are fixed; only the
    spatial release map R(x) and reuptake map U(x) (via a user-supplied
    parametrization) are optimized.

    Provide a ``build_maps`` callback that turns a parameter vector into
    ``(R, U)`` maps accepted by :meth:`ForwardModel1D.simulate`. This keeps the
    fitter agnostic to how R and U are parametrized (Gaussian sources, free
    per-pixel weights, etc.).
    """

    def __init__(
        self,
        model: ForwardModel1D,
        observed: np.ndarray,
        build_maps: Callable[[np.ndarray], tuple[SpatialMap, SpatialMap]],
        mask: Optional[np.ndarray] = None,
        fit_gain: bool = True,
    ):
        """
        Parameters
        ----------
        model : ForwardModel1D
            Configured forward model (geometry + fixed kinetics).
        observed : (T, X) array
            Observed sensor fluorescence to fit (e.g. z-scored ratio).
        build_maps : callable
            ``params -> (R, U)``. R and U may be arrays/series/callables.
        mask : (X,) or (T, X) bool, optional
            Positions to include in the loss (defaults to tissue mask).
        fit_gain : bool
            Optimally rescale the simulation before computing MSE.
        """
        self.model = model
        self.observed = np.asarray(observed, dtype=np.float64)
        self.build_maps = build_maps
        self.n_frames = self.observed.shape[0]
        self.mask = mask if mask is not None else model.geom.tissue_mask
        self.fit_gain = fit_gain

    def loss(self, params: np.ndarray) -> float:
        """MSE between the simulation for *params* and the observed data."""
        R, U = self.build_maps(np.asarray(params, dtype=np.float64))
        sim = self.model.simulate(R, U, self.n_frames)
        return mse_loss(sim, self.observed, self.mask, fit_gain=self.fit_gain)

    def fit(
        self,
        p0: np.ndarray,
        bounds: Optional[Sequence[tuple]] = None,
        method: str = 'L-BFGS-B',
        **kwargs,
    ):
        """Minimize the MSE loss with ``scipy.optimize.minimize``.

        Returns the scipy ``OptimizeResult``.
        """
        from scipy.optimize import minimize

        return minimize(
            self.loss,
            np.asarray(p0, dtype=np.float64),
            method=method,
            bounds=bounds,
            **kwargs,
        )


# ----------------------------------------------------------------------------- demo helpers (were inline in reaction_diffusion_1d_demo.ipynb)
def bin_columns(arr, factor: int):
    """Block-mean an (..., X) array along its last axis by ``factor``."""
    n = (arr.shape[-1] // factor) * factor
    return arr[..., :n].reshape(*arr.shape[:-1], n // factor, factor).mean(axis=-1)


def make_build_maps(geom):
    """``build_maps(p)`` for :class:`Fitter1D`: one Gaussian release site inside tissue plus a uniform tissue-wide
    reuptake rate; p = [amplitude, x0_um, sigma_um, t_on, tau_off, uptake_rate]."""
    def build_maps(p):
        amp, x0_um, sigma_um, t_on, tau_off, uptake = p
        R = gaussian_release(geom, x0_um=x0_um, sigma_um=sigma_um, amplitude=amp, t_on=t_on, tau_on=1.0, tau_off=tau_off)
        U = uniform_tissue_uptake(geom, rate=uptake)
        return R, U
    return build_maps
