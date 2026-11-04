"""Save / load the NIR result bundle ``nir_rez.h5`` (format_version 2).

Layout
------
  /                       attrs: format_version (2), exp
  /valid_mask (N,) bool · /areas (N,) · /frame_indices (N,) int64 · /seg (N,H,W) uint8
  /per_frame/<field>      (N, ...) float, NaN where invalid: splines, angles, widths, normals,
                          perp_endpoints, intensity_profiles
  /skeletons/present, /skeletons/<i>
  /angle_matrix, /pca_scores, /eigenworms, /explained_var, /pca/{components_,mean_,...}
  /flipped, /orient_score, /intensity_template, /manual_flips       (orientation)
  /pos_stage_mm (N,2), /pos_feature (N,3,3)                          (raw stage / DLC)
  /locomotion/*  (see locomotion.compute_locomotion; attrs method, half_window_s, ...)
  /posture/*, /confocal/*, /sync/*, /orient_check/*
  /locomotion_v1_buggy/*  only in files repaired by ``locomotion.recompute`` (the old group)

Format 1 files (written by g5ht-pipeline) have ``locomotion/*`` computed with the wrong sign of
the image offset; ``aggregate.load_behavior`` recomputes locomotion for them on the fly.
"""
from __future__ import annotations

import h5py
import numpy as np

FORMAT_VERSION = 2
PER_FRAME_FIELDS = ("splines", "angles", "widths", "normals", "perp_endpoints", "intensity_profiles")
_FLAT_KEYS = ("angle_matrix", "pca_scores", "eigenworms", "explained_var", "flipped", "orient_score",
              "intensity_template", "manual_flips", "pos_stage_mm", "pos_feature")
_GROUP_KEYS = ("locomotion", "posture", "confocal", "sync", "orient_check", "locomotion_v1_buggy")


def format_version(path) -> int:
    with h5py.File(path, "r") as f:
        return int(f.attrs.get("format_version", 1))


def is_v2(path) -> bool:
    return format_version(path) >= 2


def stack_optional(items):
    """List of equal-shape arrays / None -> (N, ...) float array with NaN rows; None if all missing."""
    ref = next((np.asarray(x, dtype=float) for x in items if x is not None), None)
    if ref is None:
        return None
    out = np.full((len(items),) + ref.shape, np.nan, dtype=float)
    for i, x in enumerate(items):
        if x is not None:
            out[i] = np.asarray(x, dtype=float)
    return out


def unstack_optional(arr, valid):
    return [arr[i] if valid[i] else None for i in range(len(arr))]


def write_group(group, d, compression="gzip"):
    """Nested dict -> h5 group: arrays as datasets, scalars/strings as attrs, dicts as subgroups."""
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, dict):
            write_group(group.create_group(k), v, compression=compression)
        elif isinstance(v, (str, bytes)):
            group.attrs[k] = v
        elif isinstance(v, (np.ndarray, list, tuple)):
            try:
                arr = np.asarray(v)
            except ValueError:
                print(f"[save_rez_h5] skipping ragged field '{k}'")
                continue
            if arr.dtype == object:
                print(f"[save_rez_h5] skipping object-dtype field '{k}'")
                continue
            kw = dict(compression=compression) if arr.size > 64 else {}
            group.create_dataset(k, data=arr, **kw)
        elif np.isscalar(v) or isinstance(v, (bool, np.bool_)):
            group.attrs[k] = v
        else:
            print(f"[save_rez_h5] skipping unsupported field '{k}' ({type(v)})")


def read_group(group):
    d = {k: v for k, v in group.attrs.items()}
    for k in group:
        item = group[k]
        d[k] = read_group(item) if isinstance(item, h5py.Group) else item[:]
    return d


def _reconstruct_pca(group):
    from sklearn.decomposition import PCA

    n = int(group.attrs["n_components"])
    pca = PCA(n_components=n)
    pca.components_ = group["components_"][:]
    pca.mean_ = group["mean_"][:]
    pca.explained_variance_ = group["explained_variance_"][:]
    pca.explained_variance_ratio_ = group["explained_variance_ratio_"][:]
    pca.n_components_ = n
    return pca


def save_rez_h5(rez: dict, path: str, compression: str = "gzip") -> None:
    """Serialise the full result bundle (see module docstring)."""
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["exp"] = str(rez.get("exp", ""))
        f.create_dataset("exp", data=str(rez.get("exp", "")))
        valid = np.asarray(rez["valid_mask"], bool)
        f.create_dataset("valid_mask", data=valid)
        f.create_dataset("areas", data=np.asarray(rez["areas"], dtype=float))
        f.create_dataset("frame_indices", data=np.asarray(rez["frame_indices"], dtype=np.int64))
        if rez.get("seg") is not None:
            segm = np.asarray(rez["seg"], dtype=np.uint8)
            f.create_dataset("seg", data=segm, chunks=(1,) + segm.shape[1:], compression=compression)
        pf = f.create_group("per_frame")
        for key in PER_FRAME_FIELDS:
            arr = stack_optional(rez.get(key, [None] * len(valid)))
            if arr is not None:
                pf.create_dataset(key, data=arr, compression=compression)
        sk = f.create_group("skeletons")
        skeletons = rez.get("skeletons") or [None] * len(valid)
        present = np.array([s is not None for s in skeletons])
        sk.create_dataset("present", data=present)
        for i, s in enumerate(skeletons):
            if s is not None:
                sk.create_dataset(str(i), data=np.asarray(s), compression=compression)
        for key in _FLAT_KEYS:
            v = rez.get(key)
            if v is not None and np.asarray(v).size:
                kw = dict(compression=compression) if key in ("pos_stage_mm", "pos_feature") else {}
                f.create_dataset(key, data=np.asarray(v), **kw)
        pca = rez.get("pca")
        if pca is not None:
            g = f.create_group("pca")
            for a in ("components_", "mean_", "explained_variance_", "explained_variance_ratio_"):
                g.create_dataset(a, data=getattr(pca, a))
            g.attrs["n_components"] = int(pca.components_.shape[0])
        for key in _GROUP_KEYS:
            if isinstance(rez.get(key), dict):
                write_group(f.create_group(key), rez[key], compression=compression)


def load_rez_h5(path, load_seg=False, load_skeleton=False, load_per_frame=True):
    """Inverse of :func:`save_rez_h5`; the per-frame lists are rebuilt with None where invalid."""
    rez = {}
    with h5py.File(path, "r") as f:
        rez["format_version"] = int(f.attrs.get("format_version", 1))
        if "exp" in f:
            v = f["exp"][()]
            rez["exp"] = v.decode() if isinstance(v, bytes) else str(v)
        valid = f["valid_mask"][:].astype(bool)
        rez["valid_mask"] = valid
        rez["areas"] = f["areas"][:]
        rez["frame_indices"] = f["frame_indices"][:].tolist()
        if load_seg and "seg" in f:
            rez["seg"] = f["seg"][:]
        n = len(valid)
        pf = (f["per_frame"] if "per_frame" in f else {}) if load_per_frame else {}
        for key in PER_FRAME_FIELDS:
            rez[key] = unstack_optional(pf[key][:], valid) if key in pf else [None] * n
        if load_skeleton and "skeletons" in f:
            sk = f["skeletons"]
            present = sk["present"][:]
            rez["skeletons"] = [sk[str(i)][:] if present[i] else None for i in range(len(present))]
        for key in _FLAT_KEYS:
            if key in f:
                rez[key] = f[key][:]
        if "pca" in f:
            rez["pca"] = _reconstruct_pca(f["pca"])
        for key in _GROUP_KEYS:
            if key in f:
                rez[key] = read_group(f[key])
    return rez
