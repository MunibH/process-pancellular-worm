# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/notebooks/diffusion_utils.py
# Verbatim legacy code; reads processed_data.h5 (old pipeline). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
"""
diffusion_utils.py — 2D reaction-diffusion modeling for extracellular serotonin dynamics.

Solves the reaction-diffusion PDE:

    ∂C/∂t = D ∇²C + S(x, t) - k_uptake · C

where:
    C(x, t)      = extracellular 5-HT concentration (proxy: GFP/RFP ratio)
    D             = diffusion coefficient (μm²/s)
    S(x, t)       = source term (neuronal release)
    k_uptake      = first-order reuptake rate (1/s)

Solver uses ADI (Alternating Direction Implicit) for unconditional stability.
Parameter estimation via scipy L-BFGS-B.

Literature reference ranges:
    D:        200–800 μm²/s  (small molecules in brain ECF)
    k_uptake: 0.01–10 /s     (SERT-mediated uptake)
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize, differential_evolution
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

pixel_size_um_x = 0.36  # μm per pixel in x (before binning)
pixel_size_um_y = 0.36  # μm per pixel in y (before binning)
pixel_size_um_z = 1.08 # μm per pixel in z (before binning)


# ============================================================================
# LITERATURE REFERENCE VALUES (for validation)
# ============================================================================

LITERATURE = {
    'D': {'min': 50.0, 'max': 1000.0, 'typical': 400.0,
           'unit': 'μm²/s', 'note': 'small molecule in brain ECF'},
    'k_uptake': {'min': 0.01, 'max': 10.0, 'typical': 1.0,
                  'unit': '1/s', 'note': 'SERT-mediated first-order uptake'},
    'q0': {'min': 0.0, 'max': 100.0, 'typical': 1.0,
            'unit': 'a.u./s', 'note': 'source release amplitude'},
    'sigma_s': {'min': 1.0, 'max': 50.0, 'typical': 10.0,
                 'unit': 'μm', 'note': 'source spatial width'},
}


# ============================================================================
# SOURCE MODEL
# ============================================================================

class SourceModel:
    """Configurable source term S(x, y, t) for neuronal 5-HT release.

    Each source has:
      - Spatial profile: 2D Gaussian centered at (xs, ys) with width sigma_s
      - Temporal profile: exponential onset and decay
            q(t) = q0 * (1 - exp(-(t - t_on) / tau_on)) * exp(-(t - t_on) / tau_off)
            for t >= t_on, else 0

    Multiple sources are summed.
    """

    def __init__(self, ny: int, nx: int, dy: float, dx: float):
        self.ny, self.nx = ny, nx
        self.dy, self.dx = dy, dx
        # Precompute coordinate grids (physical units, μm)
        self.yy, self.xx = np.meshgrid(
            np.arange(ny) * dy, np.arange(nx) * dx, indexing='ij'
        )

    def evaluate(self, t: float, params_list: list[dict]) -> np.ndarray:
        """Compute total source field at time t.

        Parameters
        ----------
        t : float
            Current time (seconds).
        params_list : list of dict
            Each dict has keys: xs, ys, q0, sigma_s, t_on, tau_on, tau_off

        Returns
        -------
        S : (ny, nx) array, source rate at each grid point.
        """
        S = np.zeros((self.ny, self.nx))
        for p in params_list:
            xs, ys = p['xs'], p['ys']
            q0 = p['q0']
            sigma_s = max(p['sigma_s'], 1e-6)
            t_on = p['t_on']
            tau_on = max(p['tau_on'], 1e-6)
            tau_off = max(p['tau_off'], 1e-6)

            # Temporal profile
            if t < t_on:
                q_t = 0.0
            else:
                dt = t - t_on
                q_t = q0 * (1.0 - np.exp(-dt / tau_on)) * np.exp(-dt / tau_off)

            if q_t > 0:
                # Spatial profile: 2D Gaussian
                spatial = np.exp(
                    -((self.xx - xs) ** 2 + (self.yy - ys) ** 2)
                    / (2.0 * sigma_s ** 2)
                )
                # Normalize so that ∫∫ spatial dx dy = 1
                # (total release rate integrated over space = q_t)
                spatial /= (2.0 * np.pi * sigma_s ** 2)
                S += q_t * spatial

        return S


# ============================================================================
# ADI SOLVER
# ============================================================================

def _build_tridiag_neumann(n: int, r: float) -> sparse.csc_matrix:
    """Build tridiagonal matrix for implicit ADI half-step with Neumann BCs.

    The system solves:  (I + r * A) u^{n+1} = rhs
    where A is the 1D second-derivative operator with Neumann BCs.

    Parameters
    ----------
    n : int
        Number of grid points along this dimension.
    r : float
        D * dt / (2 * dh^2), where dh is the grid spacing.

    Returns
    -------
    M : sparse matrix (n, n) = I + r * (-A), i.e. the LHS operator.
    """
    diag_main = np.full(n, 1.0 + 2.0 * r)
    diag_off = np.full(n - 1, -r)

    # Neumann BCs: at boundaries, the ghost-point condition gives
    # u[0] = u[1] and u[n-1] = u[n-2], so the boundary row has only 1+r
    diag_main[0] = 1.0 + r
    diag_main[-1] = 1.0 + r

    M = sparse.diags([diag_off, diag_main, diag_off], [-1, 0, 1],
                      shape=(n, n), format='csc')
    return M


def _apply_laplacian_x(C: np.ndarray, r: float) -> np.ndarray:
    """Explicit half-step: apply (I - r * Axx) to C, Neumann BCs along x (axis=1)."""
    ny, nx = C.shape
    out = C.copy()
    # Interior
    out[:, 1:-1] += r * (C[:, 2:] - 2 * C[:, 1:-1] + C[:, :-2])
    # Neumann boundaries
    out[:, 0] += r * (C[:, 1] - C[:, 0])
    out[:, -1] += r * (C[:, -2] - C[:, -1])
    return out


def _apply_laplacian_y(C: np.ndarray, r: float) -> np.ndarray:
    """Explicit half-step: apply (I - r * Ayy) to C, Neumann BCs along y (axis=0)."""
    ny, nx = C.shape
    out = C.copy()
    # Interior
    out[1:-1, :] += r * (C[2:, :] - 2 * C[1:-1, :] + C[:-2, :])
    # Neumann boundaries
    out[0, :] += r * (C[1, :] - C[0, :])
    out[-1, :] += r * (C[-2, :] - C[-1, :])
    return out


class ReactionDiffusionSolver2D:
    """2D reaction-diffusion solver using Strang splitting.

    Solves: ∂C/∂t = D ∇²C + S(x,t) - k_uptake * C

    Each timestep uses Strang operator splitting (2nd-order accurate):
      1. Reaction + source for dt/2  (analytical: dC/dt = S - k*C)
      2. Pure diffusion for dt       (ADI / Peaceman-Rachford)
      3. Reaction + source for dt/2  (analytical: dC/dt = S - k*C)

    Boundary conditions: Neumann (zero-flux) on all edges.
    Optionally applies a mask (zero-flux at mask boundary, C=0 outside).
    """

    def __init__(self, ny: int, nx: int, dy: float, dx: float, dt: float,
                 mask: Optional[np.ndarray] = None):
        """
        Parameters
        ----------
        ny, nx : int
            Grid dimensions (pixels).
        dy, dx : float
            Grid spacing (μm).
        dt : float
            Time step (seconds).
        mask : (ny, nx) bool array or None
            If provided, concentration is forced to 0 outside the mask.
        """
        self.ny, self.nx = ny, nx
        self.dy, self.dx = dy, dx
        self.dt = dt
        self.mask = mask

        self.source_model = SourceModel(ny, nx, dy, dx)

    @staticmethod
    def _reaction_step(C: np.ndarray, S: np.ndarray, k: float,
                       dt_react: float) -> np.ndarray:
        """Exact solution of dC/dt = S - k*C over time dt_react."""
        if k > 1e-12:
            decay = np.exp(-k * dt_react)
            return C * decay + (S / k) * (1.0 - decay)
        else:
            return C + S * dt_react

    def simulate(
        self,
        D: float,
        k_uptake: float,
        source_params_list: list[dict],
        n_steps: int,
        C0: Optional[np.ndarray] = None,
        save_every: int = 1,
    ) -> np.ndarray:
        """Run the forward simulation using Strang splitting.

        Each time step is split as:
          1. Reaction + source for dt/2  (analytical)
          2. Pure diffusion for dt       (ADI / Peaceman-Rachford)
          3. Reaction + source for dt/2  (analytical)

        This is second-order accurate in time.

        Parameters
        ----------
        D : float
            Diffusion coefficient (μm²/s).
        k_uptake : float
            First-order reuptake rate (1/s).
        source_params_list : list of dict
            Source parameters (see SourceModel.evaluate).
        n_steps : int
            Number of time steps to simulate.
        C0 : (ny, nx) array or None
            Initial concentration field. Defaults to zeros.
        save_every : int
            Save every N-th frame to output.

        Returns
        -------
        C_history : (n_saved, ny, nx) array of concentration snapshots.
        """
        ny, nx, dt = self.ny, self.nx, self.dt
        dx, dy = self.dx, self.dy

        rx = D * dt / (2.0 * dx ** 2)
        ry = D * dt / (2.0 * dy ** 2)

        # Build implicit matrices for ADI
        My = _build_tridiag_neumann(ny, ry)
        Mx = _build_tridiag_neumann(nx, rx)

        from scipy.sparse.linalg import splu
        My_lu = splu(My.tocsc())
        Mx_lu = splu(Mx.tocsc())

        C = np.zeros((ny, nx), dtype=np.float64) if C0 is None else C0.astype(np.float64)
        if self.mask is not None:
            C[~self.mask] = 0.0

        n_saved = (n_steps + save_every - 1) // save_every
        C_history = np.empty((n_saved, ny, nx), dtype=np.float32)
        save_idx = 0

        for step in range(n_steps):
            t = step * dt

            # --- Strang step 1: reaction + source for dt/2 ---
            S_n = self.source_model.evaluate(t, source_params_list)
            C = self._reaction_step(C, S_n, k_uptake, dt / 2.0)

            # --- Strang step 2: pure diffusion for dt (ADI) ---
            # ADI half-step 1: implicit in y, explicit in x
            rhs = _apply_laplacian_x(C, rx)
            C_star = np.empty_like(C)
            for j in range(nx):
                C_star[:, j] = My_lu.solve(rhs[:, j])

            # ADI half-step 2: implicit in x, explicit in y
            rhs2 = _apply_laplacian_y(C_star, ry)
            C = np.empty_like(C_star)
            for i in range(ny):
                C[i, :] = Mx_lu.solve(rhs2[i, :])

            # --- Strang step 3: reaction + source for dt/2 ---
            S_next = self.source_model.evaluate(t + dt, source_params_list)
            C = self._reaction_step(C, S_next, k_uptake, dt / 2.0)

            # Enforce non-negativity and mask
            np.clip(C, 0, None, out=C)
            if self.mask is not None:
                C[~self.mask] = 0.0

            if step % save_every == 0 and save_idx < n_saved:
                C_history[save_idx] = C.astype(np.float32)
                save_idx += 1

        return C_history[:save_idx]


# ============================================================================
# PARAMETER PACKING / UNPACKING
# ============================================================================

def pack_params(D: float, k_uptake: float, source_params_list: list[dict]) -> np.ndarray:
    """Pack model parameters into a 1D array for optimization.

    Layout: [D, k_uptake, src1_xs, src1_ys, src1_q0, src1_sigma_s,
             src1_t_on, src1_tau_on, src1_tau_off, src2_..., ...]
    """
    vec = [D, k_uptake]
    for p in source_params_list:
        vec.extend([p['xs'], p['ys'], p['q0'], p['sigma_s'],
                    p['t_on'], p['tau_on'], p['tau_off']])
    return np.array(vec, dtype=np.float64)


def unpack_params(vec: np.ndarray, n_sources: int) -> tuple:
    """Unpack 1D parameter vector back to (D, k_uptake, source_params_list)."""
    D = float(vec[0])
    k_uptake = float(vec[1])
    source_params_list = []
    for i in range(n_sources):
        off = 2 + i * 7
        source_params_list.append({
            'xs': float(vec[off + 0]),
            'ys': float(vec[off + 1]),
            'q0': float(vec[off + 2]),
            'sigma_s': float(vec[off + 3]),
            't_on': float(vec[off + 4]),
            'tau_on': float(vec[off + 5]),
            'tau_off': float(vec[off + 6]),
        })
    return D, k_uptake, source_params_list


def default_bounds(n_sources: int, ny: int, nx: int, dy: float, dx: float,
                   t_max: float) -> list[tuple]:
    """Sensible default bounds for L-BFGS-B optimization.

    Returns list of (lower, upper) tuples, one per parameter.
    """
    bounds = [
        (10.0, 2000.0),    # D (μm²/s)
        (0.001, 20.0),     # k_uptake (1/s)
    ]
    for _ in range(n_sources):
        bounds.extend([
            (0.0, nx * dx),          # xs (μm)
            (0.0, ny * dy),          # ys (μm)
            (0.001, 200.0),          # q0 (a.u./s)
            (1.0, 80.0),            # sigma_s (μm)
            (0.0, t_max),           # t_on (s)
            (0.1, 100.0),           # tau_on (s)
            (0.5, 500.0),           # tau_off (s)
        ])
    return bounds


# ============================================================================
# FITTER
# ============================================================================

class DiffusionFitter:
    """Fit the 2D reaction-diffusion model to observed concentration data.

    Uses scipy L-BFGS-B with bounded optimization. The objective is
    mean squared error between simulated and observed fields, evaluated
    only within the provided mask.
    """

    def __init__(self, observed: np.ndarray, time_vec: np.ndarray,
                 dy: float, dx: float, mask: Optional[np.ndarray] = None,
                 n_sources: int = 1):
        """
        Parameters
        ----------
        observed : (T, ny, nx) float array
            Observed concentration fields (e.g. normalized GFP/RFP ratio).
        time_vec : (T,) float array
            Time in seconds for each frame.
        dy, dx : float
            Pixel spacing in μm.
        mask : (ny, nx) bool array or None
            Fit only within mask. If None, fit everywhere.
        n_sources : int
            Number of source locations to fit.
        """
        self.observed = observed.astype(np.float32)
        self.time_vec = time_vec.astype(np.float64)
        self.T, self.ny, self.nx = observed.shape
        self.dy, self.dx = dy, dx
        self.mask = mask if mask is not None else np.ones((self.ny, self.nx), dtype=bool)
        self.n_sources = n_sources
        self.n_mask = np.sum(self.mask)

        # Determine dt from time_vec — use median spacing for robustness
        dt_data = np.median(np.diff(self.time_vec))
        self.dt_data = dt_data

        # substeps and dt_sim are set in fit() once bounds are known
        self.substeps = None
        self.dt_sim = None

        self._n_eval = 0
        self._best_cost = np.inf

    def _objective(self, vec: np.ndarray) -> float:
        """Compute MSE between simulation and observed data."""
        D, k_uptake, src_list = unpack_params(vec, self.n_sources)

        solver = ReactionDiffusionSolver2D(
            self.ny, self.nx, self.dy, self.dx, self.dt_sim, mask=self.mask
        )

        n_total_steps = (self.T - 1) * self.substeps
        C_all = solver.simulate(
            D, k_uptake, src_list, n_total_steps,
            C0=None, save_every=self.substeps
        )

        # C_all may have slightly fewer frames due to rounding — pad/trim
        n_sim = min(len(C_all), self.T)

        # MSE within mask
        obs = self.observed[:n_sim]
        sim = C_all[:n_sim]
        diff = (obs - sim)
        diff[:, ~self.mask] = 0.0
        mse = np.sum(diff ** 2) / (n_sim * self.n_mask)

        self._n_eval += 1
        if mse < self._best_cost:
            self._best_cost = mse
        if self._n_eval % 10 == 0:
            print(f"  eval {self._n_eval}: MSE={mse:.6f} (best={self._best_cost:.6f})")

        return float(mse)

    def fit(self, p0: Optional[np.ndarray] = None,
            bounds: Optional[list[tuple]] = None,
            maxiter: int = 200) -> dict:
        """Run the optimization.

        Parameters
        ----------
        p0 : 1D array or None
            Initial parameter guess. If None, uses heuristic defaults.
        bounds : list of (lo, hi) or None
            Parameter bounds. If None, uses default_bounds().
        maxiter : int
            Maximum L-BFGS-B iterations.

        Returns
        -------
        result : dict with keys:
            params     — dict of named fitted parameters
            D, k_uptake, source_params_list — unpacked fitted parameters
            cost       — final MSE
            R2         — R² on the masked data
            predicted  — (T, ny, nx) predicted field
            residuals  — (T, ny, nx) observed - predicted
            opt_result — raw scipy OptimizeResult
        """
        t_max = self.time_vec[-1] - self.time_vec[0]

        if bounds is None:
            bounds = default_bounds(self.n_sources, self.ny, self.nx,
                                    self.dy, self.dx, t_max)

        # Compute substeps from the D upper bound for ADI accuracy.
        # ADI is unconditionally stable, but we want the Courant number
        # r = D*dt_sim/(2*dx²) ≤ R_target for accuracy.
        D_upper = bounds[0][1]
        R_target = 5.0
        dh_min = min(self.dx, self.dy)
        self.substeps = max(1, int(np.ceil(
            D_upper * self.dt_data / (2.0 * dh_min ** 2 * R_target)
        )))
        self.dt_sim = self.dt_data / self.substeps

        if p0 is None:
            p0 = self._heuristic_p0(bounds)

        print(f"Fitting {self.n_sources}-source model "
              f"({len(p0)} params, {self.T} frames, "
              f"grid {self.ny}×{self.nx}, substeps={self.substeps})")
        print(f"  dt_data={self.dt_data:.3f}s, dt_sim={self.dt_sim:.4f}s")

        self._n_eval = 0
        self._best_cost = np.inf

        opt = minimize(
            self._objective, p0, method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-10,
                     'eps': 1e-6},
        )

        D, k_uptake, src_list = unpack_params(opt.x, self.n_sources)

        # Final forward pass to get predicted field
        predicted = self._forward(opt.x)

        # Compute R²
        metrics = compute_fit_metrics(self.observed, predicted, self.mask)

        print(f"\nOptimization finished: {opt.message}")
        print(f"  Iterations: {opt.nit}, Function evals: {opt.nfev}")
        print(f"  Final MSE: {opt.fun:.6f}")
        print(f"  R² (overall): {metrics['R2']:.4f}")

        return {
            'D': D,
            'k_uptake': k_uptake,
            'source_params_list': src_list,
            'params_vec': opt.x,
            'cost': opt.fun,
            'predicted': predicted,
            'residuals': self.observed - predicted,
            'opt_result': opt,
            **metrics,
        }

    def _forward(self, vec: np.ndarray) -> np.ndarray:
        """Run forward simulation with given parameter vector, returning
        one frame per data time point."""
        D, k_uptake, src_list = unpack_params(vec, self.n_sources)
        solver = ReactionDiffusionSolver2D(
            self.ny, self.nx, self.dy, self.dx, self.dt_sim, mask=self.mask
        )
        n_total_steps = (self.T - 1) * self.substeps
        C_all = solver.simulate(
            D, k_uptake, src_list, n_total_steps,
            C0=None, save_every=self.substeps
        )
        n_sim = min(len(C_all), self.T)
        # Pad if needed
        if n_sim < self.T:
            pad = np.zeros((self.T - n_sim, self.ny, self.nx), dtype=np.float32)
            C_all = np.concatenate([C_all[:n_sim], pad], axis=0)
        return C_all[:self.T]

    def _heuristic_p0(self, bounds: list[tuple]) -> np.ndarray:
        """Generate a reasonable initial guess from the data."""
        # D: geometric midpoint of bounds (covers wide ranges better)
        D0 = np.sqrt(bounds[0][0] * bounds[0][1])
        k0 = np.sqrt(bounds[1][0] * bounds[1][1])

        # Find approximate source location from peak of observed signal
        # Use the frame with maximum total signal
        total_per_frame = np.array([
            np.nansum(self.observed[t][self.mask])
            for t in range(self.T)
        ])
        peak_frame = np.argmax(total_per_frame)
        peak_field = self.observed[peak_frame].copy()
        peak_field[~self.mask] = 0

        # Find peak location
        iy, ix = np.unravel_index(np.argmax(peak_field), peak_field.shape)

        # Estimate q0 from peak observed signal.
        # At steady state near a Gaussian source: peak_C ≈ q0/(2π σ² k)
        # Invert: q0 ≈ peak_C * 2π σ² k
        sigma_s0 = 10.0
        peak_obs = float(np.nanmax(peak_field[self.mask]))
        q0_est = max(0.01, peak_obs * 2.0 * np.pi * sigma_s0 ** 2 * k0)

        p0 = [D0, k0]
        for s in range(self.n_sources):
            # Spread multiple sources around the peak
            offset_x = (s - self.n_sources // 2) * 10.0 * self.dx
            offset_y = 0.0
            p0.extend([
                ix * self.dx + offset_x,   # xs
                iy * self.dy + offset_y,    # ys
                q0_est,                      # q0
                sigma_s0,                    # sigma_s
                self.time_vec[max(0, peak_frame - 5)] - self.time_vec[0],  # t_on
                2.0,                         # tau_on
                30.0,                        # tau_off
            ])

        p0 = np.array(p0, dtype=np.float64)

        # Clip to bounds
        for i, (lo, hi) in enumerate(bounds):
            p0[i] = np.clip(p0[i], lo, hi)

        return p0

    def fit_global(self, bounds: Optional[list[tuple]] = None,
                   maxiter: int = 100, seed: int = 42,
                   polish: bool = True, tol: float = 0.01,
                   popsize: int = 10) -> dict:
        """Fit using differential evolution for global optimization.

        Uses scipy differential_evolution to search the full parameter space,
        then optionally polishes with L-BFGS-B for fine convergence.

        Parameters
        ----------
        bounds : list of (lo, hi) or None
            Parameter bounds. If None, uses default_bounds().
        maxiter : int
            Maximum DE generations.
        seed : int
            Random seed for reproducibility.
        polish : bool
            If True, polish the DE result with L-BFGS-B.
        tol : float
            Relative tolerance for convergence.
        popsize : int
            Multiplier for population size (total pop = popsize * n_params).

        Returns
        -------
        dict : Same format as fit().
        """
        t_max = self.time_vec[-1] - self.time_vec[0]

        if bounds is None:
            bounds = default_bounds(self.n_sources, self.ny, self.nx,
                                    self.dy, self.dx, t_max)

        D_upper = bounds[0][1]
        R_target = 5.0
        dh_min = min(self.dx, self.dy)
        self.substeps = max(1, int(np.ceil(
            D_upper * self.dt_data / (2.0 * dh_min ** 2 * R_target)
        )))
        self.dt_sim = self.dt_data / self.substeps

        n_params = 2 + self.n_sources * 7
        print(f"Global fitting {self.n_sources}-source model "
              f"({n_params} params, {self.T} frames, "
              f"grid {self.ny}×{self.nx}, substeps={self.substeps})")
        print(f"  dt_data={self.dt_data:.3f}s, dt_sim={self.dt_sim:.4f}s")
        print(f"  DE: popsize={popsize}×{n_params}={popsize * n_params}, "
              f"maxiter={maxiter}, polish={polish}")

        self._n_eval = 0
        self._best_cost = np.inf

        opt = differential_evolution(
            self._objective,
            bounds=bounds,
            maxiter=maxiter,
            seed=seed,
            tol=tol,
            popsize=popsize,
            polish=polish,
            workers=1,
            updating='deferred',
        )

        D, k_uptake, src_list = unpack_params(opt.x, self.n_sources)
        predicted = self._forward(opt.x)
        metrics = compute_fit_metrics(self.observed, predicted, self.mask)

        print(f"\nGlobal optimization finished: {opt.message}")
        print(f"  DE generations: {opt.nit}, Function evals: {opt.nfev}")
        print(f"  Final MSE: {opt.fun:.6f}")
        print(f"  R² (overall): {metrics['R2']:.4f}")

        return {
            'D': D,
            'k_uptake': k_uptake,
            'source_params_list': src_list,
            'params_vec': opt.x,
            'cost': opt.fun,
            'predicted': predicted,
            'residuals': self.observed - predicted,
            'opt_result': opt,
            **metrics,
        }


# ============================================================================
# METRICS
# ============================================================================

def compute_fit_metrics(observed: np.ndarray, predicted: np.ndarray,
                        mask: Optional[np.ndarray] = None) -> dict:
    """Compute goodness-of-fit metrics between observed and predicted fields.

    Parameters
    ----------
    observed, predicted : (T, ny, nx) arrays
    mask : (ny, nx) bool or None

    Returns
    -------
    dict with R2, RMSE, MAE, R2_per_frame
    """
    if mask is None:
        mask = np.ones(observed.shape[1:], dtype=bool)

    T = min(len(observed), len(predicted))
    obs = observed[:T].copy()
    pred = predicted[:T].copy()
    obs[:, ~mask] = np.nan
    pred[:, ~mask] = np.nan

    # Overall R²
    obs_flat = obs[:, mask].ravel()
    pred_flat = pred[:, mask].ravel()
    valid = np.isfinite(obs_flat) & np.isfinite(pred_flat)
    obs_v = obs_flat[valid]
    pred_v = pred_flat[valid]

    ss_res = np.sum((obs_v - pred_v) ** 2)
    ss_tot = np.sum((obs_v - np.mean(obs_v)) ** 2)
    R2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    rmse = np.sqrt(np.mean((obs_v - pred_v) ** 2))
    mae = np.mean(np.abs(obs_v - pred_v))

    # Per-frame R²
    R2_per_frame = np.full(T, np.nan)
    for t in range(T):
        o = obs[t, mask]
        p = pred[t, mask]
        v = np.isfinite(o) & np.isfinite(p)
        if np.sum(v) < 2:
            continue
        ov, pv = o[v], p[v]
        ss_r = np.sum((ov - pv) ** 2)
        ss_t = np.sum((ov - np.mean(ov)) ** 2)
        R2_per_frame[t] = 1.0 - ss_r / ss_t if ss_t > 0 else 0.0

    return {
        'R2': R2,
        'RMSE': rmse,
        'MAE': mae,
        'R2_per_frame': R2_per_frame,
    }


# ============================================================================
# SYNTHETIC DATA GENERATION (for validation)
# ============================================================================

def generate_synthetic(
    ny: int = 60, nx: int = 80, dy: float = 1.0, dx: float = 1.0,
    dt: float = 0.5, n_frames: int = 100,
    D: float = 300.0, k_uptake: float = 1.0,
    source_params: Optional[list[dict]] = None,
    noise_std: float = 0.01,
    seed: int = 42,
) -> dict:
    """Generate synthetic reaction-diffusion data with known parameters.

    Useful for validating the fitter (round-trip test).

    Returns
    -------
    dict with keys: data, time_vec, true_params, D, k_uptake, source_params,
                    clean_data, dy, dx
    """
    rng = np.random.default_rng(seed)

    if source_params is None:
        source_params = [{
            'xs': nx * dx * 0.5,
            'ys': ny * dy * 0.5,
            'q0': 2.0,
            'sigma_s': 8.0,
            't_on': 5.0,
            'tau_on': 2.0,
            'tau_off': 40.0,
        }]

    # Compute substeps for numerical stability: keep r = D*dt_sim/(2*dx²) ≤ 0.4
    dt_max = 0.4 * min(dx, dy) ** 2 / max(D, 1e-6)
    substeps = max(1, int(np.ceil(dt / dt_max)))
    dt_sim = dt / substeps

    solver = ReactionDiffusionSolver2D(ny, nx, dy, dx, dt_sim)
    n_total_steps = n_frames * substeps
    clean = solver.simulate(D, k_uptake, source_params, n_total_steps,
                            save_every=substeps)
    # Trim to exactly n_frames
    clean = clean[:n_frames]

    noisy = clean.copy()
    if noise_std > 0:
        noisy = clean + rng.normal(0, noise_std, clean.shape).astype(np.float32)
        np.clip(noisy, 0, None, out=noisy)

    time_vec = np.arange(len(clean)) * dt

    return {
        'data': noisy,
        'clean_data': clean,
        'time_vec': time_vec,
        'D': D,
        'k_uptake': k_uptake,
        'source_params': source_params,
        'true_params_vec': pack_params(D, k_uptake, source_params),
        'ny': ny, 'nx': nx, 'dy': dy, 'dx': dx, 'dt': dt,
    }


# ============================================================================
# DATA PREPARATION HELPERS
# ============================================================================

def prepare_2d_ratio_from_h5(data: dict, frame_slice: Optional[slice] = None,
                              bin_factor: int = 1) -> dict:
    """Prepare 2D (T, H, W) ratio data from load_utils.load_from_h5() output.

    Z-projects by summing GFP and RFP channels across Z, then computing ratio.
    This is more accurate than averaging pre-computed ratios.

    Parameters
    ----------
    data : dict from load_utils.load_from_h5()
    frame_slice : slice or None
        Time frames to keep. If None, uses all frames.
    bin_factor : int
        Additional spatial binning factor (on top of h5 binning).

    Returns
    -------
    dict with:
        ratio_2d : (T, H, W) — Z-projected normalized ratio
        mask     : (H, W) bool
        time_vec : (T,) seconds
        dy, dx   : pixel size in μm
        fps      : frames per second
        encounter_frame : int or None (index into the sliced array)
    """
    ratio_4d = data['ratio']  # (T, Z, H, W)
    if frame_slice is not None:
        ratio_4d = ratio_4d[frame_slice]

    # Z-project by mean (since ratio is already GFP/RFP, mean over Z is fine)
    ratio_2d = np.nanmean(ratio_4d, axis=1)  # (T, H, W)

    mask = data['fixed_mask'].astype(bool)

    # Spatial binning
    if bin_factor > 1:
        T, H, W = ratio_2d.shape
        Hb = H // bin_factor
        Wb = W // bin_factor
        ratio_2d = ratio_2d[:, :Hb * bin_factor, :Wb * bin_factor]
        ratio_2d = ratio_2d.reshape(T, Hb, bin_factor, Wb, bin_factor)
        ratio_2d = np.nanmean(ratio_2d, axis=(2, 4))

        mask = mask[:Hb * bin_factor, :Wb * bin_factor]
        mask = mask.reshape(Hb, bin_factor, Wb, bin_factor)
        mask = mask.any(axis=(1, 3))

    # # Baseline normalization
    # baseline_window = data.get('baseline_window')
    # if baseline_window is not None:
    #     start, end = baseline_window
    #     if frame_slice is not None:
    #         # Adjust baseline window to sliced coordinates
    #         start = max(0, start - (frame_slice.start or 0))
    #         end = max(0, end - (frame_slice.start or 0))
    #     if end > start and start >= 0 and end <= len(ratio_2d):
    #         baseline = np.nanmean(ratio_2d[start:end], axis=0)
    #         baseline[baseline == 0] = np.nan
    #         ratio_2d = ratio_2d / baseline[np.newaxis, :, :]

    # Build time vector
    fps = data['fps']
    h5_binning = data.get('binning_factor', 1)
    pixel_size_um = pixel_size_um_x * h5_binning * bin_factor  # physical pixel size after all binning

    time_vec = np.arange(len(ratio_2d)) / fps

    # Adjust encounter frame index
    encounter = data.get('encounter_frame')
    if encounter is not None and frame_slice is not None:
        encounter = encounter - (frame_slice.start or 0)

    return {
        'ratio_2d': ratio_2d.astype(np.float32),
        'mask': mask,
        'time_vec': time_vec,
        'dy': pixel_size_um,
        'dx': pixel_size_um,
        'fps': fps,
        'encounter_frame': encounter,
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def print_parameter_table(result: dict, n_sources: int):
    """Print a formatted table of fitted parameters with literature comparison."""
    print("=" * 80)
    print("FITTED PARAMETERS")
    print("=" * 80)

    D = result['D']
    k = result['k_uptake']
    lit_D = LITERATURE['D']
    lit_k = LITERATURE['k_uptake']

    def _status(val, lo, hi):
        if lo <= val <= hi:
            return "✓ plausible"
        elif val < lo:
            return "⚠ below range"
        else:
            return "⚠ above range"

    print(f"\n{'Parameter':<20} {'Value':<15} {'Unit':<10} {'Lit. Range':<20} {'Status'}")
    print("-" * 80)
    print(f"{'D (diffusion)':<20} {D:<15.2f} {lit_D['unit']:<10} "
          f"{lit_D['min']:.0f}–{lit_D['max']:.0f}{'':<8} "
          f"{_status(D, lit_D['min'], lit_D['max'])}")
    print(f"{'k_uptake':<20} {k:<15.4f} {lit_k['unit']:<10} "
          f"{lit_k['min']:.2f}–{lit_k['max']:.1f}{'':<9} "
          f"{_status(k, lit_k['min'], lit_k['max'])}")

    for i, src in enumerate(result['source_params_list']):
        print(f"\n  Source {i + 1}:")
        print(f"    {'xs (position)':<18} {src['xs']:<15.2f} {'μm':<10}")
        print(f"    {'ys (position)':<18} {src['ys']:<15.2f} {'μm':<10}")
        print(f"    {'q0 (amplitude)':<18} {src['q0']:<15.4f} {'a.u./s':<10} "
              f"{LITERATURE['q0']['min']:.1f}–{LITERATURE['q0']['max']:.0f}")
        print(f"    {'σ_s (width)':<18} {src['sigma_s']:<15.2f} {'μm':<10} "
              f"{LITERATURE['sigma_s']['min']:.0f}–{LITERATURE['sigma_s']['max']:.0f}")
        print(f"    {'t_on (onset)':<18} {src['t_on']:<15.2f} {'s':<10}")
        print(f"    {'τ_on (rise)':<18} {src['tau_on']:<15.2f} {'s':<10}")
        print(f"    {'τ_off (decay)':<18} {src['tau_off']:<15.2f} {'s':<10}")

    print(f"\n{'R²':<20} {result['R2']:<15.4f}")
    print(f"{'RMSE':<20} {result['RMSE']:<15.6f}")
    print(f"{'MAE':<20} {result['MAE']:<15.6f}")
    print("=" * 80)


def plot_diffusion_snapshots(observed: np.ndarray, predicted: np.ndarray,
                              time_vec: np.ndarray, mask: Optional[np.ndarray] = None,
                              n_snapshots: int = 6, title_prefix: str = ''):
    """Side-by-side observed vs predicted snapshots at evenly spaced times."""
    T = min(len(observed), len(predicted))
    indices = np.linspace(0, T - 1, n_snapshots, dtype=int)

    vmin = min(np.nanmin(observed[observed > 0]) if np.any(observed > 0) else 0,
               np.nanmin(predicted[predicted > 0]) if np.any(predicted > 0) else 0)
    vmax = max(np.nanpercentile(observed[np.isfinite(observed)], 99),
               np.nanpercentile(predicted[np.isfinite(predicted)], 99))

    fig, axes = plt.subplots(3, n_snapshots, figsize=(3 * n_snapshots, 9))

    for col, idx in enumerate(indices):
        obs = observed[idx].copy()
        pred = predicted[idx].copy()
        if mask is not None:
            obs[~mask] = np.nan
            pred[~mask] = np.nan
        resid = obs - pred

        axes[0, col].imshow(obs, vmin=vmin, vmax=vmax, cmap='hot',
                            interpolation='nearest', aspect='auto')
        axes[0, col].set_title(f't={time_vec[idx]:.1f}s', fontsize=10)

        axes[1, col].imshow(pred, vmin=vmin, vmax=vmax, cmap='hot',
                            interpolation='nearest', aspect='auto')

        rlim = max(abs(np.nanmin(resid)), abs(np.nanmax(resid)), 1e-6)
        axes[2, col].imshow(resid, vmin=-rlim, vmax=rlim, cmap='RdBu_r',
                            interpolation='nearest', aspect='auto')

        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_ylabel('Observed', fontsize=12)
    axes[1, 0].set_ylabel('Predicted', fontsize=12)
    axes[2, 0].set_ylabel('Residual', fontsize=12)

    fig.suptitle(f'{title_prefix}Observed vs Predicted Snapshots', fontsize=14)
    plt.tight_layout()
    return fig


def plot_timeseries_at_points(observed: np.ndarray, predicted: np.ndarray,
                               time_vec: np.ndarray, points: list[tuple],
                               mask: Optional[np.ndarray] = None,
                               labels: Optional[list[str]] = None):
    """Plot observed vs predicted time traces at specific (row, col) locations."""
    n = len(points)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    axes = axes[0]

    for i, (iy, ix) in enumerate(points):
        obs_trace = observed[:, iy, ix]
        pred_trace = predicted[:min(len(predicted), len(observed)), iy, ix]
        T = len(pred_trace)

        ax = axes[i]
        ax.plot(time_vec[:T], obs_trace[:T], 'k-', lw=1.5, label='Observed')
        ax.plot(time_vec[:T], pred_trace, 'r--', lw=1.5, label='Predicted')
        lbl = labels[i] if labels else f'({iy},{ix})'
        ax.set_title(lbl, fontsize=10)
        ax.set_xlabel('Time (s)')
        if i == 0:
            ax.set_ylabel('Concentration')
            ax.legend(fontsize=8)

    plt.tight_layout()
    return fig


def plot_r2_per_frame(R2_per_frame: np.ndarray, time_vec: np.ndarray,
                       encounter_time: Optional[float] = None):
    """Plot per-frame R² over time."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(time_vec[:len(R2_per_frame)], R2_per_frame, 'k-', lw=1)
    ax.axhline(0, color='gray', ls='--', lw=0.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('R² (per frame)')
    ax.set_title('Per-Frame Goodness of Fit')
    if encounter_time is not None:
        ax.axvline(encounter_time, color='red', ls='--', lw=1, label='Encounter')
        ax.legend()
    ax.set_ylim(-0.5, 1.05)
    plt.tight_layout()
    return fig


def plot_residual_diagnostics(residuals: np.ndarray, mask: Optional[np.ndarray] = None):
    """Residual analysis: spatial mean, histogram, temporal mean map."""
    if mask is None:
        mask = np.ones(residuals.shape[1:], dtype=bool)

    fig = plt.figure(figsize=(14, 4))
    gs = gridspec.GridSpec(1, 3, figure=fig)

    # 1. Temporal residual (mean over space)
    ax1 = fig.add_subplot(gs[0, 0])
    resid_masked = residuals.copy()
    resid_masked[:, ~mask] = np.nan
    temporal_mean = np.nanmean(resid_masked, axis=(1, 2))
    ax1.plot(temporal_mean, 'k-', lw=1)
    ax1.axhline(0, color='gray', ls='--', lw=0.5)
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Mean residual')
    ax1.set_title('Temporal residual')

    # 2. Histogram of all residuals
    ax2 = fig.add_subplot(gs[0, 1])
    all_resid = resid_masked[:, mask].ravel()
    all_resid = all_resid[np.isfinite(all_resid)]
    ax2.hist(all_resid, bins=80, color='steelblue', edgecolor='none', alpha=0.8)
    ax2.axvline(0, color='red', ls='--', lw=1)
    ax2.set_xlabel('Residual')
    ax2.set_ylabel('Count')
    ax2.set_title(f'Residual distribution\n'
                  f'mean={np.mean(all_resid):.4f}, std={np.std(all_resid):.4f}')

    # 3. Spatial mean residual map
    ax3 = fig.add_subplot(gs[0, 2])
    spatial_mean = np.nanmean(resid_masked, axis=0)
    spatial_mean[~mask] = np.nan
    rlim = np.nanpercentile(np.abs(spatial_mean[mask]), 95)
    im = ax3.imshow(spatial_mean, cmap='RdBu_r', vmin=-rlim, vmax=rlim,
                    interpolation='nearest', aspect='auto')
    plt.colorbar(im, ax=ax3, shrink=0.8)
    ax3.set_title('Mean spatial residual')
    ax3.set_xticks([])
    ax3.set_yticks([])

    plt.tight_layout()
    return fig


def plot_parameter_sensitivity(fitter: DiffusionFitter, result: dict,
                                perturbation: float = 0.2):
    """Sensitivity analysis: perturb each parameter ±perturbation and measure R² change."""
    base_vec = result['params_vec'].copy()
    base_cost = result['cost']
    n_params = len(base_vec)

    param_names = ['D', 'k_uptake']
    for i in range(fitter.n_sources):
        param_names.extend([f'src{i+1}_xs', f'src{i+1}_ys', f'src{i+1}_q0',
                           f'src{i+1}_σs', f'src{i+1}_t_on', f'src{i+1}_τ_on',
                           f'src{i+1}_τ_off'])

    sensitivities = []
    for i in range(n_params):
        costs = []
        for sign in [-1, 1]:
            vec = base_vec.copy()
            vec[i] *= (1.0 + sign * perturbation)
            c = fitter._objective(vec)
            costs.append(c)
        # Normalized sensitivity: (cost_change / base_cost) / perturbation
        sensitivity = (max(costs) - base_cost) / (base_cost + 1e-12) / perturbation
        sensitivities.append(sensitivity)

    fig, ax = plt.subplots(figsize=(max(8, n_params * 0.8), 4))
    bars = ax.bar(range(n_params), sensitivities, color='steelblue')
    ax.set_xticks(range(n_params))
    ax.set_xticklabels(param_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Normalized sensitivity')
    ax.set_title(f'Parameter sensitivity (±{perturbation*100:.0f}% perturbation)')
    plt.tight_layout()
    return fig


def compare_models_aic(results: list[dict], n_data_points: int) -> None:
    """Compare 1-source vs 2-source (or more) models using AIC and BIC.

    Parameters
    ----------
    results : list of fit result dicts (each must have 'cost', 'params_vec')
    n_data_points : int
        Total number of observed data points used in fitting.
    """
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (AIC / BIC)")
    print("=" * 60)
    print(f"{'Model':<25} {'k':<6} {'MSE':<12} {'AIC':<12} {'BIC':<12} {'R²'}")
    print("-" * 60)

    for i, res in enumerate(results):
        k = len(res['params_vec'])
        n = n_data_points
        mse = res['cost']
        # AIC = n * ln(MSE) + 2k
        # BIC = n * ln(MSE) + k * ln(n)
        log_mse = np.log(mse + 1e-20)
        aic = n * log_mse + 2 * k
        bic = n * log_mse + k * np.log(n)
        label = f"{(k - 2) // 7}-source model"
        print(f"{label:<25} {k:<6} {mse:<12.6f} {aic:<12.1f} {bic:<12.1f} {res['R2']:.4f}")

    print("=" * 60)
    print("Lower AIC/BIC is better. Prefer simpler model unless ΔAIC > 10.\n")
