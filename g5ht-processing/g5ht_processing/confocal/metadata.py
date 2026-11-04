"""``<ds>/metadata.json``: the small per-recording summary older tools read.

Keys (frame indices are POSITIONAL, 0..nframes-1, into the registered series; ``volume_number``
maps them to acquisition volume numbers):
    fps, nframes, baseline_start_frame, baseline_end_frame, encounter_frame, bad_frames,
    frame_index, volume_number

Sources, in priority order: the canonical encounter ``<ds>/qc/encounter.json`` (``confocal_volume``),
bad frames from ``<ds>/preprocess/annotations.json``, then whatever an existing ``metadata.json``
already says (manual values are never overwritten with None). This replaces pipeline.ipynb §12.
"""
from __future__ import annotations

import json
import os

from ..common.datasets import Dataset
from ..common.imaging import FPS
from ..common.tifs import frame_index, list_tifs


def _load_json(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def encounter_from_qc(ds: Dataset):
    d = _load_json(ds.path("qc", "encounter.json"))
    if d and d.get("confocal_volume") is not None:
        return int(d["confocal_volume"])
    return None


def bad_frames_from_annotations(ds: Dataset):
    d = _load_json(ds.path("preprocess", "annotations.json"))
    if not d:
        return None
    bad = d.get("bad_frames")
    if isinstance(bad, dict):  # {"add": [...], "remove": [...]} style
        bad = bad.get("add", [])
    if bad is None:
        return None
    from ..preproc.frames import parse_frame_list  # annotations.json stores '10-20,300' range strings

    return parse_frame_list(bad)


def registered_volume_numbers(ds: Dataset, reg_type="registered_finetuned"):
    """Acquisition volume numbers of the registered series (zarr attrs first, else the tif names)."""
    zp = ds.zarr(reg_type)
    if os.path.isdir(zp):
        try:
            import zarr

            fi = zarr.open(zp, mode="r").attrs.get("frame_indices")
            if fi:
                return [int(i) for i in fi]
        except Exception:
            pass
    for rt in (reg_type, "registered_finetuned", "registered_elastix"):
        tifs = list_tifs(ds.path(rt))
        if tifs:
            return [frame_index(p) for p in tifs]
    return []


def build(ds: Dataset, reg_type="registered_finetuned") -> dict:
    """Assemble the metadata dict (see module docstring) without writing it."""
    old = _load_json(ds.path("metadata.json")) or {}
    vols = registered_volume_numbers(ds, reg_type)
    enc = encounter_from_qc(ds)
    if enc is None:
        enc = old.get("encounter_frame")
    bad = bad_frames_from_annotations(ds)
    if bad is None:
        bad = old.get("bad_frames", [])
    b0, b1 = old.get("baseline_start_frame"), old.get("baseline_end_frame")
    if b0 is None and b1 is None and enc is not None:
        b0, b1 = 0, max(int(enc) - 1, 0)
    meta = {"fps": old.get("fps", FPS),
            "nframes": len(vols) if vols else old.get("nframes"),
            "baseline_start_frame": b0, "baseline_end_frame": b1,
            "encounter_frame": enc,
            "bad_frames": [int(b) for b in bad],
            "frame_index": list(range(len(vols))) if vols else old.get("frame_index", []),
            "volume_number": vols if vols else old.get("volume_number", [])}
    for k, v in old.items():  # keep any extra manual keys
        meta.setdefault(k, v)
    return meta


def write(ds: Dataset, reg_type="registered_finetuned") -> dict:
    """Write ``<ds>/metadata.json`` and print the non-list fields."""
    meta = build(ds, reg_type)
    path = ds.path("metadata.json")
    with open(path, "w") as f:
        json.dump(meta, f, indent=4)
    summary = {k: v for k, v in meta.items() if k not in ("frame_index", "volume_number")}
    summary["bad_frames"] = f"{len(meta['bad_frames'])} frame(s)"
    print(f"metadata.json -> {path}\n  " + "\n  ".join(f"{k}: {v}" for k, v in summary.items()))
    return meta
