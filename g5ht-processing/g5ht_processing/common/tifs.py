"""Helpers for the per-volume ``NNNN.tif`` series every confocal stage reads and writes."""
from __future__ import annotations

import os
import re

_IDX = re.compile(r"^(\d{4,})")


def frame_index(path) -> int | None:
    """Volume number encoded at the start of a file name (``0123.tif`` / ``0123_x.tif``)."""
    m = _IDX.match(os.path.basename(str(path)))
    return int(m.group(1)) if m else None


def list_tifs(directory):
    """Sorted ``NNNN*.tif`` paths in ``directory`` (empty list if missing)."""
    if not os.path.isdir(directory):
        return []
    files = [os.path.join(directory, n) for n in os.listdir(directory)
             if n.endswith(".tif") and _IDX.match(n)]
    return sorted(files, key=frame_index)


def tif_indices(directory) -> set[int]:
    """Set of volume numbers present as tifs in ``directory``."""
    return {frame_index(p) for p in list_tifs(directory)}


def count_tifs(directory) -> int:
    return len(list_tifs(directory))


def tif_path(directory, index) -> str:
    return os.path.join(directory, f"{int(index):04d}.tif")


def fraction_done(directory, expected, threshold=0.95) -> bool:
    """True when at least ``threshold`` of ``expected`` volumes exist (some may legitimately fail)."""
    return expected > 0 and count_tifs(directory) >= int(threshold * expected)
