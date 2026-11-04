"""Reading volumes from ``.nd2`` recordings (the one copy of the former ``get_stack`` helpers)."""
from __future__ import annotations

import numpy as np
import tifffile


def nd2_info(nd2_path, stack_length=41):
    """``(num_volumes, height, width, num_channels)`` of a recording."""
    from nd2reader import ND2Reader

    with ND2Reader(str(nd2_path)) as f:
        n = f.metadata["num_frames"] // stack_length
        return n, f.metadata["height"], f.metadata["width"], len(f.metadata["channels"])


def noise_stack(noise_path, stack_length=41):
    """Camera noise image (C=2, H, W) tiled into a (stack_length, 2, H, W) float32 stack."""
    noise = tifffile.imread(str(noise_path))
    return np.stack([noise] * stack_length, axis=0).astype(np.float32)


def normalize_noise(noise, stack_shape):
    """Broadcast a noise reference to ``stack_shape`` = (Z, C, H, W) for subtraction.

    Accepts (H, W), (C, H, W) or (Z', C, H, W). A z-stack whose depth differs from Z (e.g. the
    41-plane reference used with a 122-plane 'immo' recording) is averaged over z and broadcast,
    which is what the old ``get_channel_alignment.get_stack`` / ``shear_correct`` did.
    """
    z, c, h, w = stack_shape
    ns = np.asarray(noise, np.float32)
    if ns.ndim == 2:
        return np.broadcast_to(ns[None, None], (z, c, h, w)).astype(np.float32)
    if ns.ndim == 3:
        if ns.shape != (c, h, w):
            raise ValueError(f"noise {ns.shape} does not match channels/shape {(c, h, w)}")
        return np.broadcast_to(ns[None], (z, c, h, w)).astype(np.float32)
    if ns.ndim == 4:
        if ns.shape[1:] != (c, h, w):
            raise ValueError(f"noise {ns.shape} does not match {(c, h, w)}")
        if ns.shape[0] == z:
            return ns
        return np.broadcast_to(ns.mean(axis=0, keepdims=True), (z, c, h, w)).astype(np.float32)
    raise ValueError(f"unsupported noise shape {ns.shape}")


def read_volume(nd2_path, index, noise=None, stack_shape=(41, 2, 512, 512), z_keep=(2, None), denoise=True):
    """One volume (Z, C, H, W) float32 from an nd2, noise-subtracted, clipped to [0, 4095], z-trimmed.

    Args:
        index: volume number (frames ``index*Z .. (index+1)*Z - 1``).
        noise: noise reference (see :func:`normalize_noise`); required when ``denoise``.
        z_keep: ``(start, stop)`` planes kept (``stop`` exclusive, ``None``/-1 = to the end).
            Ignored when the stack has a single plane.
    """
    from nd2reader import ND2Reader

    stack = np.zeros(stack_shape, np.float32)
    nz = stack_shape[0]
    with ND2Reader(str(nd2_path)) as f:
        for i, frame in enumerate(range(nz * index, nz * (index + 1))):
            stack[i, 0] = f.get_frame_2D(0, frame)
            stack[i, 1] = f.get_frame_2D(1, frame)
    if denoise:
        stack = stack - normalize_noise(noise, stack_shape)
    stack = np.clip(stack, 0, 4095)
    if nz == 1 or z_keep is None:
        return stack
    start, stop = z_keep
    if stop is None or stop == -1:
        return stack[start:]
    return stack[start:stop]
