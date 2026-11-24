"""Low-level ITK/elastix helpers shared by channel alignment, registration and the benchmark."""
from __future__ import annotations

import os
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="itk")

GFP, RFP = 0, 1


def set_threads(n):
    """Limit ITK's global thread pool (elastix and transformix) to ``n`` threads."""
    import itk

    n = int(n)
    itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(n)
    itk.MultiThreaderBase.SetGlobalMaximumNumberOfThreads(n)


def default_threads():
    """``$SLURM_CPUS_PER_TASK`` if set, else 4 (a polite default for shared login nodes)."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK", 4))


def to_image(arr, spacing_xyz=None, pixel=np.float32, origin_xyz=None):
    """numpy (Z, Y, X) / (Y, X) -> itk image with optional physical spacing and origin."""
    import itk

    img = itk.image_from_array(np.ascontiguousarray(np.asarray(arr).astype(pixel)))
    if spacing_xyz is not None:
        img.SetSpacing([float(s) for s in spacing_xyz])
    if origin_xyz is not None:
        img.SetOrigin([float(o) for o in origin_xyz])
    return img


def to_parameter_object(maps, threads=None):
    """``itk.ParameterObject`` from a list of ``dict[str, list[str]]`` parameter maps."""
    import itk

    po = itk.ParameterObject.New()
    for m in maps:
        m = dict(m)
        if threads:
            m["MaximumNumberOfThreads"] = [str(threads)]
        po.AddParameterMap({k: tuple(v) for k, v in m.items()})
    return po


def read_parameter_file(path):
    """``itk.ParameterObject`` read from an elastix parameter text file."""
    import itk

    po = itk.ParameterObject.New()
    po.ReadParameterFile(str(path))
    return po


def write_parameter_file(po, path):
    """Write an ``itk.ParameterObject`` to an elastix parameter text file.

    Called through the class so the same line works across itk-elastix versions: older builds
    exposed ``WriteParameterFile(po, path)`` as a static method, newer ones (>= 0.25) as a bound
    ``po.WriteParameterFile(path)``, where the legacy ``po.WriteParameterFile(po, path)`` spelling
    raises ``TypeError`` (three arguments once ``self`` is bound).
    """
    import itk

    itk.ParameterObject.WriteParameterFile(po, str(path))


def with_params(transform, **params):
    """Copy of a transform chain with ``params`` (key -> list[str]) set in every map."""
    import itk

    out = itk.ParameterObject.New()
    for i in range(transform.GetNumberOfParameterMaps()):
        m = dict(transform.GetParameterMap(i))
        m.update({k: tuple(v) for k, v in params.items()})
        out.AddParameterMap(m)
    return out


def concat_transforms(*objs):
    """Concatenate ParameterObjects into one transform chain."""
    import itk

    out = itk.ParameterObject.New()
    for o in objs:
        for i in range(o.GetNumberOfParameterMaps()):
            out.AddParameterMap(o.GetParameterMap(i))
    return out


def apply_transform(volume, transform, spacing_xyz=None, channels=(GFP, RFP)):
    """Apply a transform chain to the given channels of a (Z, C, Y, X) volume with transformix."""
    import itk

    out = np.zeros(volume.shape, np.float32)
    for c in channels:
        res = itk.transformix_filter(to_image(volume[:, c], spacing_xyz), transform)
        out[:, c] = np.clip(itk.array_from_image(res), 0, 4095)
    return out
