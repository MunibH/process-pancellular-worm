"""Hierarchical / multi-stage registration strategies.

1. **Posture-cluster warm start** (``ClusterWarmStart``): every volume is straightened by its own
   centerline, so its residual distortion relative to the fixed frame is largely set by posture.
   Frames are clustered by anterior posture (spline tangent angles, available for all frames at no
   cost); each cluster medoid ("anchor") is registered to the fixed frame with a full preset, and
   every member is then registered to the *fixed frame* starting from its medoid's transform, with a
   B-spline-only refinement. Members therefore start close to the solution, which avoids local
   minima, and the target stays the true fixed frame (no error accumulation through intermediate
   templates).

2. **Two-pass template** (``build_template``): register a subset of frames to the fixed frame, take the
   voxel-wise median of the registered RFP as a high-SNR template, and register to that template
   instead of a single noisy time point.
"""
from __future__ import annotations

import numpy as np

from . import data
from .elastix_register import register_volume


def cluster_postures(ds: data.Dataset, n_clusters: int = 12, seed: int = 0):
    """K-means clustering of all frames by anterior posture.

    Returns:
        tuple[dict[int, int], dict[int, int]]: (frame -> cluster label, cluster label -> medoid frame).
    """
    from sklearn.cluster import KMeans

    idx, feats = data.posture_features(ds)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(feats)
    labels = dict(zip(idx.tolist(), km.labels_.tolist()))
    medoids = {}
    for c in range(n_clusters):
        members = np.where(km.labels_ == c)[0]
        d = np.linalg.norm(feats[members] - km.cluster_centers_[c], axis=1)
        medoids[c] = int(idx[members[np.argmin(d)]])
    return labels, medoids


class ClusterWarmStart:
    """Register frames via posture-cluster anchors (see module docstring).

    Args:
        ds: dataset.
        anchor_preset: full preset used for medoid -> fixed (e.g. ``ncc_g16_be0.05``).
        member_preset: refinement preset for members; defaults to ``<anchor_preset>_nonlin``.
        n_clusters: number of posture clusters.
        cache_dir: where regenerated warped volumes are cached.
        threads, spacing_xyz: forwarded to :func:`register_volume`.
    """

    def __init__(self, ds, anchor_preset, member_preset=None, n_clusters=12, cache_dir=None,
                 threads=None, spacing_xyz=None):
        self.ds, self.anchor_preset = ds, anchor_preset
        self.member_preset = member_preset or f"{anchor_preset}_nonlin"
        self.cache_dir, self.threads = cache_dir, threads
        self.spacing = spacing_xyz or ds.spacing_xyz()
        self.labels, self.medoids = cluster_postures(ds, n_clusters)
        self.fixed, self.fmask = data.load_fixed(ds)
        self._anchor = {}

    def anchor(self, cluster):
        """Register (once) and return the medoid result of ``cluster``."""
        if cluster not in self._anchor:
            f = self.medoids[cluster]
            w, wm = data.regenerate_warped(self.ds, f, self.cache_dir)
            self._anchor[cluster] = register_volume(self.fixed, w, self.fmask, wm, self.anchor_preset,
                                                    spacing_xyz=self.spacing, threads=self.threads,
                                                    diagnostics=False)
        return self._anchor[cluster]

    def register(self, frame, moving=None, moving_mask=None):
        """Register one frame; returns ``(RegResult, info dict)``."""
        c = self.labels[frame]
        if moving is None:
            moving, moving_mask = data.regenerate_warped(self.ds, frame, self.cache_dir)
        anc = self.anchor(c)
        if frame == self.medoids[c]:
            res = register_volume(self.fixed, moving, self.fmask, moving_mask, self.anchor_preset,
                                  spacing_xyz=self.spacing, threads=self.threads)
        else:
            res = register_volume(self.fixed, moving, self.fmask, moving_mask, self.member_preset,
                                  spacing_xyz=self.spacing, threads=self.threads,
                                  initial_transform=anc.transform)
            res.runtime_s += anc.runtime_s / max(1, sum(v == c for v in self.labels.values()))
        return res, {"cluster": c, "medoid": self.medoids[c], "anchor_runtime_s": anc.runtime_s}


def build_template(registered_volumes, channel=data.RFP):
    """Voxel-wise median of registered volumes -> (Z, 2, Y, X) template (other channel = median too)."""
    V = np.stack(registered_volumes).astype(np.float32)
    return np.median(V, axis=0)
