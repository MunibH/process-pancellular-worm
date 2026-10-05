"""Run WHOLISTIC fine-tuning (``wholistic_registration/wholistic_g5ht.py``) from the benchmark.

Uses wholistic_g5ht's own ``_build_reference`` and the same ``getMotion``/``correctMotion`` calls
as ``_register_volume``, but also returns the motion field so folding can be measured.

GPU: WHOLISTIC needs CuPy + CUDA, which only the ``wholistic_registration`` venv provides, so
``wh:`` benchmark methods must run in that venv on a GPU node (``launch_benchmark.py`` does this).
:func:`require_gpu` refuses to run on the CPU unless ``G5HT_WHOLISTIC_ALLOW_CPU=1``.

Option string (benchmark method ``wh:<source>:<opts>``), comma-separated; parsed by
``wholistic_g5ht.options_from_bench``. Unspecified options take the ``legacy`` preset values:
    sp<float>  smooth penalty (0.08)             zr<float>  z ratio dz/dx (3.0 = 1.08 / 0.36 um)
    L<int>     pyramid layers (2)                it<int>    iterations per layer (10)
    r<int>     patch radius (5)                  mr<float>  max motion update per iteration (5)
    mown|mfixed|mwarp  moving mask: the warped-frame ``masks/<i>.tif`` (legacy), the fixed mask, or
               the moving mask carried through the source's elastix transform (3D; falls back to
               the fixed mask if the source has none)
    fix<int>   fold repair: up to N rounds of local smoothing of the motion field where det J <= 0.05
               (0 = off, legacy)
The ``recommended`` preset of ``wholistic_g5ht.py`` is ``mfixed,fix40``.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

WHOLISTIC_DIR = Path(__file__).resolve().parents[2] / "wholistic_registration"


def _load():
    """Import wholistic_g5ht (stubbing ``toml`` if the running venv lacks it)."""
    if "wholistic_g5ht" in sys.modules:
        return sys.modules["wholistic_g5ht"]
    for p in (str(WHOLISTIC_DIR / "src"), str(WHOLISTIC_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if importlib.util.find_spec("toml") is None:
        sys.modules["toml"] = types.ModuleType("toml")
    if "wholistic_registration" not in sys.modules:
        # Register the package without running its __init__ (which imports dask/nd2/... for the
        # ND2 pipeline); wholistic_g5ht only needs wholistic_registration.utils.*.
        pkg = types.ModuleType("wholistic_registration")
        pkg.__path__ = [str(WHOLISTIC_DIR / "src" / "wholistic_registration")]
        sys.modules["wholistic_registration"] = pkg
    import wholistic_g5ht

    return wholistic_g5ht


def gpu_available():
    """True if WHOLISTIC will run on the GPU (CuPy + a CUDA device)."""
    _load()
    from wholistic_registration.utils import CUPY_AVAILABLE

    return bool(CUPY_AVAILABLE)


def require_gpu():
    """Raise unless a GPU is usable or ``G5HT_WHOLISTIC_ALLOW_CPU=1`` is set."""
    if gpu_available():
        print("[wholistic] backend: GPU (CuPy)", flush=True)
    elif os.environ.get("G5HT_WHOLISTIC_ALLOW_CPU") == "1":
        print("[wholistic] backend: CPU (NumPy) -- slow (G5HT_WHOLISTIC_ALLOW_CPU=1)", flush=True)
    else:
        raise RuntimeError(
            "WHOLISTIC needs a GPU: run wh: methods in the wholistic_registration venv on a GPU node "
            "(registration/launch_benchmark.py does this), or set G5HT_WHOLISTIC_ALLOW_CPU=1.")


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


class Wholistic:
    """WHOLISTIC refinement against a fixed (Z, 2, Y, X) volume with a benchmark option string."""

    def __init__(self, fixed, fixed_mask_yx, opts=""):
        self.wg = _load()
        self.o = self.wg.options_from_bench(opts)
        self.backend = "gpu" if gpu_available() else "cpu"
        self.fixed_mask = fixed_mask_yx
        o = self.o
        self.base_option = {"layer": o["layer"], "iter": o["iter"], "r": o["patch_radius"],
                            "zRatio": o["z_ratio"], "movRange": o["mov_range"], "tol": 1e-3,
                            "save_ite": max(o["iter"], 1), "smoothPenalty_raw": o["smooth_penalty"]}
        self.ref = self.wg._build_reference(
            fixed, fixed_mask_yx, ref_channel=1, sensor_channel=0, dual_channel=False, k=0.0, function="raw",
            target_zyx=(fixed.shape[0], fixed.shape[2], fixed.shape[3]), base_option=self.base_option,
            thres_factor=5.0, mask_size_range=[5, 4000], mask_outliers=False)

    def register(self, moving, own_mask_yx, warped_mask_zyx=None):
        """Refine ``moving`` (already elastix-registered).

        Args:
            moving: (Z, 2, Y, X) elastix-registered volume.
            own_mask_yx: the frame's ``masks/<i>.tif`` (pre-elastix frame; ``mown``).
            warped_mask_zyx: that mask carried through the source's elastix transform (``mwarp``),
                or None. When given it is also carried through the WHOLISTIC motion, for
                mask-obedience metrics.

        Returns:
            ``(volume, det_j, disp, runtime_s, mask_out)``; ``mask_out`` is (Z, Y, X) bool or None.
        """
        from wholistic_registration.utils import calFlow3d_Wei_v1 as cf

        t0 = time.time()
        mm = self.o["moving_mask"]
        if mm == "warped" and warped_mask_zyx is None:
            print("[wholistic] mwarp: source has no warped mask; using the fixed mask", flush=True)
        mask_yx = {"fixed": self.fixed_mask, "own": own_mask_yx,
                   "warped": warped_mask_zyx if warped_mask_zyx is not None else self.fixed_mask}[mm]
        mem = np.ascontiguousarray(moving[:, 1].astype(np.float32).transpose(2, 1, 0))
        ca = np.ascontiguousarray(moving[:, 0].astype(np.float32).transpose(2, 1, 0))
        nx, ny, nz = mem.shape
        option = dict(self.base_option)
        option.update(mask_ref=self.ref.mask_ref, smoothPenalty=self.ref.smooth_penalty,
                      mask_mov=self.wg._exclusion_mask_xyz(mask_yx, nz, dat_xyz=mem),
                      motion=np.zeros([nx, ny, nz, 3], dtype=np.float32))
        motion, *_ = cf.getMotion(mem, self.ref.dat_ref, option, verbose=False)  # on the GPU if available
        disp = motion.transpose(2, 1, 0, 3)  # (Z, Y, X, 3)
        if self.o["fold_repair"]:
            disp, _ = self.wg.repair_folds(disp, max_iter=self.o["fold_repair"])
            motion = self.wg._xp(disp).ascontiguousarray(disp.transpose(2, 1, 0, 3))
        out = np.zeros_like(moving, dtype=np.float32)
        for c, d in ((1, mem), (0, ca)):
            out[:, c] = np.clip(_host(cf.correctMotion(d, motion)).transpose(2, 1, 0), 0, 4095)
        mask_out = None
        if warped_mask_zyx is not None:
            wm = np.broadcast_to(warped_mask_zyx, (nz, ny, nx))
            mx = np.ascontiguousarray(np.asarray(wm, np.float32).transpose(2, 1, 0))
            mask_out = _host(cf.correctMotion(mx, motion)).transpose(2, 1, 0) > 0.5
        det = self.wg.jacobian_det(disp)
        return out, _host(det), _host(disp), time.time() - t0, mask_out


def jacobian_det(disp_zyx3):
    """det(I + grad u) of a (Z, Y, X, 3) displacement field (implemented in ``wholistic_g5ht``)."""
    return _load().jacobian_det(disp_zyx3)


def repair_folds(disp_zyx3, **kw):
    """Fold repair of a (Z, Y, X, 3) displacement field (implemented in ``wholistic_g5ht``)."""
    return _load().repair_folds(disp_zyx3, **kw)
