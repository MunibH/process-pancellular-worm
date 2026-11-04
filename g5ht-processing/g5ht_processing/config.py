"""Pipeline parameters in one place (``PipelineConfig``) with per-dataset overrides.

The old drivers hard-coded these in ``batch_pipeline_stage1.py`` / ``stage2.py`` / ``mip.py``.
Defaults below reproduce that behaviour. A dataset can override any field through
``<dataset>/processing_params.json`` (flat ``{"field": value}``), and the CLI through
``--set field=value``.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from datetime import datetime

from .common.datasets import Dataset


@dataclass
class PipelineConfig:
    # ---- volume geometry ----------------------------------------------------------------
    stack_length: int = 41            # z planes acquired per volume (122 for 'immo' recordings)
    z_keep: tuple[int, int] | None = None   # (start, stop) planes kept; None = by recording date (see z_keep_for)
    # ---- stage 1 ------------------------------------------------------------------------
    cuda_device: int = 0
    bleach_method: str = "block"      # 'block' | 'exponential'
    bleach_fbc: float = 0.04
    bleach_intensity_mode: str = "total"
    bleach_channels: list[int] | None = None   # None = RFP only, or both for 'gfprfp' control strains
    mip_framerate: int = 8
    mip_mp4_quality: int = 10
    rmax: int | None = None           # display ranges for MIP movies; None = by strain (images.display_ranges)
    gmax: int | None = None
    drift_n_slices: int = 24
    spline_r_dilation: int = 8
    spline_r_erosion: int = 32
    done_fraction: float = 0.95       # fraction of volumes that must exist for a step to count as done
    # ---- stage 2 ------------------------------------------------------------------------
    warp_shape: tuple[int, int] = (200, 500)
    fixed_weights: dict = field(default_factory=lambda: {
        "straightness": 0.35, "sharpness": 0.2, "zncc": 0.35, "z_coverage": 0.0, "temporal": 0.1})
    reg_preset: str = "auto"          # elastix preset for step 11 ($G5HT_REG_PRESET overrides)
    reg_zoom: int = 1
    reg_threads: int | None = None    # per-volume elastix threads ($G5HT_REG_THREADS)
    # ---- NIR ----------------------------------------------------------------------------
    nir_orient_check: bool = True     # DLC-vs-spline head/tail check after orientation
    nir_half_window_s: float = 1.0    # central-difference half window for velocity
    nir_reversal_thresh: float = -0.01  # mm/s
    nir_reversal_min_s: float = 1.0
    # ---- export -------------------------------------------------------------------------
    reg_type: str = "registered_finetuned"   # which registered series feeds zarr / preprocessing

    # ---- derived ------------------------------------------------------------------------
    def z_keep_for(self, ds: Dataset) -> tuple[int, int]:
        """Planes kept: the 2 unstable piezo slices are the last two before 2025-12-01, the first two after."""
        if self.z_keep is not None:
            return tuple(self.z_keep)
        n = self.stack_length
        return (0, n - 2) if ds.date < datetime(2025, 12, 1) else (2, n)

    def stack_length_for(self, ds: Dataset) -> int:
        return 122 if "immo" in ds.name.lower() else self.stack_length

    def bleach_channels_for(self, ds: Dataset) -> list[int]:
        if self.bleach_channels is not None:
            return list(self.bleach_channels)
        return [0, 1] if "gfprfp" in ds.name.lower() else [1]

    def display_ranges_for(self, ds: Dataset) -> tuple[int, int]:
        from .common.images import display_ranges

        r, g = display_ranges(ds.name)
        return (self.rmax or r, self.gmax or g)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


PARAMS_FILE = "processing_params.json"


def _coerce(value, current):
    if isinstance(current, bool):
        return str(value).lower() in ("1", "true", "yes") if isinstance(value, str) else bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, (tuple, list)):
        if isinstance(value, str):
            value = json.loads(value)
        return type(current)(value) if isinstance(current, tuple) else list(value)
    if isinstance(current, dict) and isinstance(value, str):
        return json.loads(value)
    return value


def load_config(ds: Dataset | None = None, overrides: dict | None = None) -> PipelineConfig:
    """Defaults <- ``<dataset>/processing_params.json`` <- ``overrides`` (e.g. from ``--set``)."""
    cfg = PipelineConfig()
    layers = []
    if ds is not None and ds.exists(PARAMS_FILE):
        with open(ds.path(PARAMS_FILE)) as f:
            layers.append(json.load(f))
    if overrides:
        layers.append(overrides)
    names = {f.name for f in dataclasses.fields(cfg)}
    for layer in layers:
        for k, v in layer.items():
            if k not in names:
                raise KeyError(f"unknown config field {k!r}; known: {sorted(names)}")
            setattr(cfg, k, _coerce(v, getattr(cfg, k)))
    env = os.environ.get("G5HT_REG_PRESET")
    if env and not any("reg_preset" in l for l in layers):
        cfg.reg_preset = env
    return cfg


def parse_set(items) -> dict:
    """``['a=1', 'b=x']`` -> ``{'a': '1', 'b': 'x'}`` (values are coerced by :func:`load_config`)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out
