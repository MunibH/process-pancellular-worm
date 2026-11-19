"""Reading g5ht confocal volumes: raw (from the .nd2) and the pipeline's ``shear_corrected`` output.

Raw reading mirrors ``g5ht_processing.common.nd2.read_volume`` exactly (camera-noise subtraction,
clip to [0, 4095], z trimming by recording date), so ``Recording.raw(i)`` is what the pipeline's
shear-correction step sees as its input.

Acquisition geometry (``g5ht_processing.common.imaging``): 41 planes per volume in a sawtooth
(1.08 um steps, 13 ms per plane -> 533 ms per volume, ~1.88 vol/s), 0.36 um pixels. Two unstable
piezo planes are dropped: the last two before 2025-12-01, the first two after. Kept planes are
still uniformly spaced in time, so plane ``z`` of a kept stack was imaged at ``(z + z0) * 13 ms``.
"""
from __future__ import annotations

import glob
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

GFP, RFP = 0, 1
XY_PIXEL_UM = 0.36          # never the ND2 metadata pixel size (0.77, wrong for these recordings)
Z_STEP_UM = 1.08
Z_RATIO = Z_STEP_UM / XY_PIXEL_UM
PLANE_DT_S = 0.013          # nominal; Recording.plane_dt reads the real value from the nd2
STACK_LENGTH = 41

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent                 # .../g5ht-shear-validation
REPO_ROOT = PROJECT_DIR.parent                   # .../g5ht
PROCESSING_DIR = Path(os.environ.get("G5HT_PROCESSING_DIR", REPO_ROOT / "g5ht-processing"))
DATA_ROOT = Path(os.environ.get("G5HT_DATA_ROOT", "/orcd/data/flavell/001/g5ht/DATA"))
NOISE_TIF = PROCESSING_DIR / "resources" / "noise_111125.tif"
SHEAR_DIR = "shear_corrected"
SHEAR_LOG_DIR = "elx_log_shear_correct"


def resolve_nd2(path) -> str:
    """Accept an ``.nd2`` path, its output directory, or a bare ``date-YYYYMMDD_...`` name."""
    p = str(path).rstrip("/")
    if p.endswith(".nd2"):
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        return p
    if os.path.exists(p + ".nd2"):
        return p + ".nd2"
    m = re.match(r"date-(\d{8})_", os.path.basename(p))
    if m:
        cand = DATA_ROOT / m.group(1) / (os.path.basename(p) + ".nd2")
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(f"cannot resolve dataset {path!r}")


def recording_date(name: str) -> datetime:
    m = re.match(r"date-(\d{8})", name)
    if not m:
        raise ValueError(f"no date-YYYYMMDD in {name!r}")
    return datetime.strptime(m.group(1), "%Y%m%d")


def z_keep_for(name: str, stack_length: int = STACK_LENGTH) -> tuple[int, int]:
    """Same rule as ``PipelineConfig.z_keep_for``."""
    return (0, stack_length - 2) if recording_date(name) < datetime(2025, 12, 1) else (2, stack_length)


def _noise_chw(noise_tif) -> np.ndarray:
    n = np.asarray(tifffile.imread(str(noise_tif)), np.float32)
    if n.ndim == 4:          # (Z, C, H, W) reference -> z-average, as normalize_noise does on a mismatch
        n = n.mean(axis=0)
    if n.ndim == 2:
        n = np.stack([n, n])
    return n


class Recording:
    """One recording. Keeps the nd2 open between reads (open once, read many volumes).

    Args:
        path: ``.nd2`` path, output directory, or dataset name.
        z_keep: override the (start, stop) planes kept.
    """

    def __init__(self, path, z_keep=None, noise_tif=NOISE_TIF):
        self.nd2 = resolve_nd2(path)
        self.dir = os.path.splitext(self.nd2)[0]
        self.name = os.path.basename(self.dir)
        self.stack_length = 122 if "immo" in self.name.lower() else STACK_LENGTH
        self.z_keep = tuple(z_keep) if z_keep is not None else z_keep_for(self.name, self.stack_length)
        self.noise = _noise_chw(noise_tif)
        self._reader = None
        self._meta = None
        self._plane_dt = None

    # ---- nd2 ------------------------------------------------------------------------------
    @property
    def reader(self):
        if self._reader is None:
            import warnings

            warnings.filterwarnings("ignore", category=SyntaxWarning)
            from nd2reader import ND2Reader

            self._reader = ND2Reader(self.nd2)
        return self._reader

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def n_volumes(self) -> int:
        return self.reader.metadata["num_frames"] // self.stack_length

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """(Z_kept, C, H, W) of one volume."""
        m = self.reader.metadata
        z0, z1 = self.z_keep
        return (len(range(self.stack_length)[z0:z1]), len(m["channels"]), m["height"], m["width"])

    @property
    def plane_dt(self) -> float:
        """Seconds between consecutive planes (median of the nd2 timestamps)."""
        if self._plane_dt is None:
            try:
                ts = np.asarray(self.reader.timesteps[: 4 * self.stack_length], float)  # ms
                self._plane_dt = float(np.median(np.diff(ts))) / 1000.0
            except Exception:
                self._plane_dt = PLANE_DT_S
        return self._plane_dt

    def plane_times(self) -> np.ndarray:
        """Acquisition time (s) of each kept plane relative to the start of its volume."""
        z0 = self.z_keep[0]
        return (np.arange(self.shape[0]) + z0) * self.plane_dt

    def raw(self, index: int, channels=(GFP, RFP), denoise=True) -> np.ndarray:
        """Volume ``index`` as (Z, C, H, W) float32, noise-subtracted, clipped, z-trimmed.

        ``channels`` selects which channels are read (others are left as zeros) to halve I/O when
        only RFP is needed.
        """
        if not 0 <= index < self.n_volumes:
            raise IndexError(f"volume {index} outside [0, {self.n_volumes})")
        _, c, h, w = self.shape
        nz = self.stack_length
        z0, z1 = self.z_keep
        planes = list(range(nz))[z0:z1]
        out = np.zeros((len(planes), c, h, w), np.float32)
        for k, z in enumerate(planes):
            frame = nz * index + z
            for ch in channels:
                out[k, ch] = self.reader.get_frame_2D(ch, frame)
        if denoise:
            for ch in channels:
                out[:, ch] -= self.noise[ch]
        return np.clip(out, 0, 4095)

    # ---- pipeline outputs -----------------------------------------------------------------
    def path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def pipeline_indices(self) -> list[int]:
        """Volumes that have a ``shear_corrected/NNNN.tif``."""
        files = glob.glob(self.path(SHEAR_DIR, "[0-9][0-9][0-9][0-9].tif"))
        return sorted(int(os.path.basename(f)[:4]) for f in files)

    def pipeline(self, index: int, channels=None) -> np.ndarray | None:
        """The pipeline's shear-corrected volume (Z, C, H, W) float32, or None if absent.

        With ``channels`` only those channels are read (memory-mapped) and the rest are zeros.
        """
        f = self.path(SHEAR_DIR, f"{int(index):04d}.tif")
        if not os.path.exists(f):
            return None
        if channels is None:
            return np.asarray(tifffile.imread(f), np.float32)
        try:
            mm = tifffile.memmap(f)
        except Exception:
            mm = tifffile.imread(f)
        out = np.zeros(mm.shape, np.float32)
        for ch in channels:
            out[:, ch] = mm[:, ch]
        return out

    def shear_failures(self) -> dict[int, list[int]]:
        """``{volume: [slice, ...]}`` for slices whose elastix registration raised in the pipeline.

        Only *exceptions* are recorded there: a registration that converges to a bad optimum is
        silent, which is why this package measures residual shear on the output instead.
        """
        out = {}
        for d in sorted(glob.glob(self.path(SHEAR_LOG_DIR, "frame_*"))):
            errs = glob.glob(os.path.join(d, "slice_*_error.txt"))
            if errs:
                out[int(d.rsplit("_", 1)[1])] = sorted(int(os.path.basename(e)[6:8]) for e in errs)
        return out

    def __repr__(self):
        return f"Recording({self.name!r}, z_keep={self.z_keep})"
