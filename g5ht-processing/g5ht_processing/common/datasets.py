"""The ``datasets.txt`` registry and the per-dataset directory layout.

``datasets.txt`` is a plain-text file of ``.nd2`` paths grouped under ``# SECTION`` headers::

    # STAGE1
    /orcd/data/.../20260714/date-20260714_strain-..._worm005.nd2  (optional note)

A section runs from its header to the next line starting with ``#``. A trailing parenthesised
note on a path line is ignored. Outputs of ``/.../name.nd2`` live next to it in ``/.../name/``.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def read_section(datasets_path, section):
    """Raw paths listed under ``# <section>`` (file order, notes stripped, no filtering)."""
    paths, in_section = [], False
    with open(datasets_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(f"# {section}"):
                in_section = True
                continue
            if line.startswith("#"):
                if in_section:
                    break
                continue
            if in_section and line:
                paths.append(re.sub(r"\s*\(.*\)\s*$", "", line))
    return paths


def parse_datasets(datasets_path, section="STAGE1"):
    """Existing ``.nd2`` paths listed under ``# <section>``."""
    return [p for p in read_section(datasets_path, section) if "nd2" in p and os.path.exists(p)]


def sections(datasets_path):
    """All section names in a datasets file, in order."""
    out = []
    with open(datasets_path) as f:
        for line in f:
            if line.startswith("# "):
                out.append(line[2:].strip().split()[0])
    return out


def dataset_dir(nd2_path):
    """Output directory of a recording: the nd2 path without its extension (not created)."""
    return os.path.splitext(str(nd2_path))[0]


def get_output_dir(nd2_path):
    """Create (if needed) and return the dataset output directory."""
    out = dataset_dir(nd2_path)
    os.makedirs(out, exist_ok=True)
    return out


@dataclass(frozen=True)
class Dataset:
    """One recording: the ``.nd2`` path, its output directory and the files every stage uses.

    Build with :meth:`from_path`, which accepts the ``.nd2`` path, the output directory, or the
    dataset name (looked up under ``DATA_ROOT/<date>/``).
    """

    nd2: str

    @classmethod
    def from_path(cls, path) -> "Dataset":
        from .paths import DATA_ROOT

        p = str(path).rstrip("/")
        if p.endswith(".nd2"):
            return cls(p)
        if os.path.isdir(p) or os.path.exists(p + ".nd2"):
            return cls(p + ".nd2")
        # bare dataset name: date-YYYYMMDD_...
        m = re.match(r"date-(\d{8})_", os.path.basename(p))
        if m:
            cand = DATA_ROOT / m.group(1) / (os.path.basename(p) + ".nd2")
            if cand.exists():
                return cls(str(cand))
        raise FileNotFoundError(f"cannot resolve dataset {path!r}")

    # ---- identity ---------------------------------------------------------------------
    @property
    def dir(self) -> str:
        return dataset_dir(self.nd2)

    @property
    def name(self) -> str:
        return os.path.basename(self.dir)

    @property
    def date(self) -> datetime:
        m = re.match(r"date-(\d{8})", self.name)
        if not m:
            raise ValueError(f"no date-YYYYMMDD in dataset name {self.name!r}")
        return datetime.strptime(m.group(1), "%Y%m%d")

    @property
    def strain(self) -> str:
        m = re.search(r"strain-([^_]+)", self.name)
        return m.group(1) if m else ""

    @property
    def nir_h5(self) -> str:
        """Raw NIR recording (``<date_dir>/<name>.h5``)."""
        return self.dir + ".h5"

    @property
    def beads_nd2(self) -> str | None:
        """Bead recording for channel alignment (``<name>_chan_alignment.nd2``), if present."""
        p = self.dir + "_chan_alignment.nd2"
        return p if os.path.exists(p) else None

    # ---- files -------------------------------------------------------------------------
    def path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def exists(self, *parts) -> bool:
        return os.path.exists(self.path(*parts))

    def mkdir(self, *parts) -> str:
        p = self.path(*parts)
        os.makedirs(p, exist_ok=True)
        return p

    @property
    def fixed_tif(self) -> str | None:
        hits = sorted(glob.glob(self.path("fixed_[0-9][0-9][0-9][0-9]*.tif")))
        hits = [h for h in hits if "mask" not in os.path.basename(h)]
        return hits[0] if hits else None

    @property
    def fixed_mask_tif(self) -> str | None:
        hits = sorted(glob.glob(self.path("fixed_mask_[0-9][0-9][0-9][0-9]*.tif")))
        return hits[0] if hits else None

    @property
    def fixed_index(self) -> int | None:
        f = self.fixed_tif
        return int(os.path.basename(f).split("_")[1][:4]) if f else None

    def zarr(self, reg_type="registered_finetuned") -> str:
        return self.path(f"{reg_type}.zarr")

    @property
    def nir_dir(self) -> str:
        return self.path("nir")

    @property
    def preprocess_dir(self) -> str:
        return self.path("preprocess")

    def __str__(self) -> str:
        return self.nd2
