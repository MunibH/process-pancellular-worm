"""npz save / load of nested dicts (= spatiotemporal.save_npz / load_npz, re-exported by flow and neural_pde)."""
from __future__ import annotations

import io as _io
import os

import numpy as np
import pandas as pd


def save_npz(obj: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat = {}

    def put(prefix, v):
        if isinstance(v, dict):
            for k, vv in v.items():
                put(f"{prefix}.{k}" if prefix else str(k), vv)
        elif isinstance(v, (pd.DataFrame, pd.Series)):
            flat[f"{prefix}#df"] = v.to_json(orient="split")
        elif v is None:
            flat[f"{prefix}#none"] = np.array(0)
        else:
            flat[prefix] = np.asarray(v)

    put("", obj)
    np.savez_compressed(path, **flat)


def load_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in z.files:
        v = z[k]
        key, tag = (k.split("#") + [""])[:2]
        if tag == "df":
            v = pd.read_json(_io.StringIO(str(v)), orient="split")
        elif tag == "none":
            v = None
        elif v.ndim == 0:
            v = v.item() if v.dtype.kind in "biuf" else str(v)
        d = out
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


def worm_cache_path(study: str, name: str, stage: str = None, ext: str = "npz") -> str:
    from .paths import cache_dir

    fn = f"{stage}_{name}.{ext}" if stage else f"{name}.{ext}"
    return os.path.join(cache_dir(study), fn)
