"""Small I/O helpers for the NIR pipeline (raw h5 reads, pumping rates, encounter files)."""
from __future__ import annotations

import json
import os

import h5py
import numpy as np
import pandas as pd

from .params import Params


def downsample_idx(m, maxp=3000):
    return np.arange(m) if m <= maxp else np.linspace(0, m - 4, maxp).astype(int)


def h5_shape(h5_path, key="img_nir"):
    with h5py.File(h5_path, "r") as f:
        return tuple(f[key].shape), f[key].dtype


def print_h5_structure(h5_path):
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"  {name:40s} shape={str(obj.shape):20s} dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"  {name}/")

    with h5py.File(h5_path, "r") as f:
        print(f"\nHDF5 file structure: {h5_path}\n")
        f.visititems(visitor)


def load_img_nir(h5_path, frames=None):
    """Frames of ``img_nir`` (any order; h5py needs increasing indices so we sort and unsort)."""
    with h5py.File(h5_path, "r") as f:
        if "img_nir" not in f:
            raise KeyError("img_nir dataset not found in HDF5 file.")
        d = f["img_nir"]
        if frames is None:
            return d[:]
        if isinstance(frames, (int, np.integer)):
            return d[int(frames)]
        idx = np.asarray(frames, dtype=int)
        order = np.argsort(idx)
        uniq, inv = np.unique(idx[order], return_inverse=True)
        block = d[uniq.tolist()]
        out = np.empty((idx.size,) + block.shape[1:], dtype=block.dtype)
        out[order] = block[inv]
        return out


def load_raw_tracking(h5_path, p: Params | None = None):
    """``(pos_stage_mm (N,2), pos_feature (N,[x,y,conf],[nose,metacorpus,grinder]))`` from the raw NIR h5."""
    p = p or Params()
    with h5py.File(h5_path, "r") as f:
        return f["pos_stage"][:] / p.stage_unit_per_mm, f["pos_feature"][:]


def load_nir_params(path) -> Params:
    return Params.from_json(path)


def save_encounter(path, payload: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_encounter(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def compute_pumping_rate(pumps_sec, method="instantaneous", window_size=1.0, bin_size=1.0, unit="bpm"):
    """Pump onset times (s) -> rate DataFrame ('instantaneous' IPI, 'rolling' window, or 'binned')."""
    pumps = np.sort(np.asarray(pumps_sec, float))
    scale = 60.0 if unit.lower() == "bpm" else 1.0
    key = f"rate_{unit}"
    if method == "instantaneous":
        ipis = np.diff(pumps)
        ipis = np.where(ipis == 0, np.nan, ipis)
        rates = (1.0 / ipis) * scale
        return pd.DataFrame({"time_sec": pumps, "ipi_sec": np.append(ipis, np.nan), key: np.append(rates, np.nan)})
    if method == "rolling":
        half = window_size / 2.0
        rates = [np.sum((pumps >= t - half) & (pumps <= t + half)) / window_size * scale for t in pumps]
        return pd.DataFrame({"time_sec": pumps, key: rates})
    if method == "binned":
        if len(pumps) == 0:
            return pd.DataFrame(columns=["time_sec", key])
        bins = np.arange(0, pumps[-1] + bin_size, bin_size)
        counts, edges = np.histogram(pumps, bins=bins)
        return pd.DataFrame({"time_sec": edges[:-1] + bin_size / 2.0, key: counts / bin_size * scale})
    raise ValueError("method must be 'instantaneous', 'rolling' or 'binned'")
