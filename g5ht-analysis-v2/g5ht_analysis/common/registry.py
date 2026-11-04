"""The worm registry (``worms.csv``): short names, groups and dataset paths used by every study.

    ALL      {name: Worm}  sensor worms first, then GFP controls (= old norm_decode.ALL, whose values were (path, group))
    SENSOR / CONTROL   {name: nd2 path}  (= old norm_decode.SENSOR / CONTROL)
    EXCLUDE_FIT / EXCLUDE_POOL  names left out of per-worm fits / pooled results (ctrl001: 72 s recording)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

from .paths import WORMS_CSV


@dataclass(frozen=True)
class Worm:
    name: str
    group: str          # 'g5ht' (sensor) | 'gfp' (control)
    nd2: str
    in_fits: bool = True
    in_pool: bool = True
    flow: bool = False  # one of the default flow worms

    @property
    def dir(self) -> str:
        return self.nd2[:-4] if self.nd2.endswith(".nd2") else self.nd2

    @property
    def dataset(self):
        from g5ht_processing.common.datasets import Dataset

        return Dataset(self.nd2)

    @property
    def path(self) -> str:      # old code called the nd2 'path'
        return self.nd2


def _load(path=WORMS_CSV) -> dict:
    out = {}
    with open(path) as f:
        rows = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
    for r in rows:
        out[r["name"]] = Worm(r["name"], r["group"], r["nd2"], r.get("in_fits", "1") == "1",
                              r.get("in_pool", "1") == "1", r.get("flow", "0") == "1")
    return out


ALL: dict = _load()
SENSOR = {n: w.nd2 for n, w in ALL.items() if w.group == "g5ht"}
CONTROL = {n: w.nd2 for n, w in ALL.items() if w.group == "gfp"}
GROUPS = ("g5ht", "gfp")
EXCLUDE_FIT = tuple(n for n, w in ALL.items() if not w.in_fits)
EXCLUDE_POOL = tuple(n for n, w in ALL.items() if not w.in_pool)
FLOW_WORMS = tuple(n for n, w in ALL.items() if w.flow)


def worm(name: str) -> Worm:
    return ALL[name]


def by_name(*names: str) -> dict:
    return {n: ALL[n] for n in names}


def by_group(group: str, fits_only: bool = False) -> list:
    return [n for n, w in ALL.items() if w.group == group and (w.in_fits or not fits_only)]


def legacy_all() -> dict:
    """``{name: (nd2, group)}`` exactly as the old ``norm_decode.ALL``."""
    return {n: (w.nd2, w.group) for n, w in ALL.items()}
