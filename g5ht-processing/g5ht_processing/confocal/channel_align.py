"""Step 2: align the GFP channel to RFP with one 3-D rigid (Euler) transform per recording.

``estimate``  per-volume elastix 3-D rigid registration GFP->RFP (mutual information) on the
              shear-corrected volumes, or on the bead recording ``<name>_chan_alignment.nd2`` when
              present                                               -> <align_dir>/txt/NNNN.txt, elastix_logs/
``median``    median of all per-volume transforms into the template  -> chan_align.txt, chan_align_params.csv
``apply``     transformix of the GFP channel of every shear-corrected volume -> channel_aligned/NNNN.tif

``align_dir`` is the dataset directory, or the bead recording's directory when beads are used.
"""
from __future__ import annotations

import os
from functools import partial

import numpy as np
import pandas as pd
import tifffile

from ..common.datasets import Dataset, dataset_dir
from ..common.elastix import read_parameter_file, write_parameter_file
from ..common.nd2 import nd2_info, noise_stack, read_volume
from ..common.parallel import cpu_count, memory_limited_workers, run_parallel_frames
from ..common.paths import ELASTIX_TEMPLATE_3D, NOISE_TIF
from ..common.tifs import list_tifs, tif_indices, tif_path
from ..config import PipelineConfig

OUT_DIR = "channel_aligned"
BEADS_Z_KEEP = (2, None)   # bead recordings always drop the first two planes (legacy behaviour)


def _single_thread_env():
    """The old driver imported get_channel_alignment at start-up, which pinned ITK/OpenMP to 1 thread
    per worker process for the whole stage; keep that for the registration workers."""
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def align_dir_for(ds: Dataset) -> str:
    beads = ds.beads_nd2
    return dataset_dir(beads) if beads else ds.dir


def rigid_3d_parameter_object(num_resolutions=3):
    """3-D rigid EulerTransform (6 dof), Mattes MI, B-spline interpolation."""
    import itk

    po = itk.ParameterObject.New()
    pm = po.GetDefaultParameterMap("rigid", num_resolutions)
    pm["WriteResultImage"] = ["false"]
    pm["Transform"] = ["EulerTransform"]
    pm["AutomaticScalesEstimation"] = ["true"]
    pm["MaximumNumberOfIterations"] = ["1024"]
    pm["NumberOfSpatialSamples"] = ["4096"]
    pm["Metric"] = ["AdvancedMattesMutualInformation"]
    pm["Interpolator"] = ["BSplineInterpolator"]
    pm["ResampleInterpolator"] = ["FinalBSplineInterpolator"]
    pm["FinalBSplineInterpolationOrder"] = ["3"]
    po.AddParameterMap(pm)
    return po


def registration_worker_gb(stack_shape):
    """Peak resident memory of one ``_estimate_one`` worker, in GB.

    Measured 1.83 GB for a (39, 2, 512, 512) volume (82 MB as float32): elastix holds roughly 18
    float32 copies of the volume at its peak (pyramids, B-spline coefficients, sample containers)
    on top of ~0.4 GB of interpreter + ITK. 32 such workers do not fit the 32 GB a stage-1 job used
    to request, which is what got them OOM-killed.
    """
    return 0.4 + 18 * float(np.prod(stack_shape)) * 4 / 1e9


def _register(fixed, moving, parameter_object, threads=8, log_dir=None, index=None):
    import itk

    kw = dict(parameter_object=parameter_object, number_of_threads=threads, log_to_console=False)
    if log_dir is not None and index is not None:
        os.makedirs(log_dir, exist_ok=True)
        kw.update(log_to_file=True, log_file_name=os.path.join(log_dir, f"elastix_log_{index:04d}.txt"),
                  output_directory=log_dir)
    return itk.elastix_registration_method(fixed, moving, **kw)


def align_channels_3d(stack, parameter_object, log_dir=None, index=None):
    """Transform parameters registering GFP (channel 0) onto RFP (channel 1) of a (Z, 2, H, W) volume."""
    import itk

    gfp = stack[:, 0].astype(np.float32)
    rfp = stack[:, 1].astype(np.float32)
    if np.all(gfp == 0) or np.all(rfp == 0):
        raise ValueError(f"Frame {index}: one of the channels is all zeros!")
    _, params = _register(itk.image_view_from_array(rfp), itk.image_view_from_array(gfp), parameter_object,
                          log_dir=log_dir, index=index)
    return params


def _estimate_one(index, source_nd2, noise, align_dir, stack_shape, use_beads, force=False):
    txt_fn = os.path.join(align_dir, "txt", f"{index:04d}.txt")
    if os.path.exists(txt_fn) and not force:
        return
    try:
        po = rigid_3d_parameter_object(3)
        log_dir = os.path.join(align_dir, "elastix_logs")
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.join(align_dir, "txt"), exist_ok=True)
        if use_beads:
            stack = read_volume(source_nd2, index, noise, stack_shape, BEADS_Z_KEEP)
            stack = np.clip(stack, 0, 4095).astype(np.float32)
        else:
            stack = tifffile.imread(tif_path(os.path.join(align_dir, "shear_corrected"), index)).astype(np.float32)
        params = align_channels_3d(stack, po, log_dir=log_dir, index=index)
        tmp = txt_fn + ".tmp"
        write_parameter_file(params, tmp)
        os.replace(tmp, txt_fn)
    except Exception as e:  # a failed registration writes no .txt (reported after the pool)
        print(f"Frame {index}: {type(e).__name__}: {e}")


def estimate(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None, indices=None):
    """Per-volume GFP->RFP transforms -> ``<align_dir>/txt/NNNN.txt``."""
    _single_thread_env()
    stack_length = cfg.stack_length_for(ds)
    beads = ds.beads_nd2
    source = beads or ds.nd2
    num_frames, h, w, c = nd2_info(source, stack_length)
    if beads:
        _, h, w, c = nd2_info(ds.nd2, stack_length)
    stack_shape = (stack_length, c, h, w)
    align_dir = align_dir_for(ds)
    os.makedirs(align_dir, exist_ok=True)
    noise = noise_stack(NOISE_TIF, stack_length)
    idx = list(indices) if indices is not None else list(range(num_frames))
    n_jobs = memory_limited_workers(n_jobs or cpu_count(), registration_worker_gb(stack_shape),
                                    label="channel_align")
    print(f"channel alignment on {'beads ' + os.path.basename(beads) if beads else 'shear_corrected/'}: "
          f"{len(idx)} volumes, {n_jobs} workers", flush=True)
    run_parallel_frames(idx, partial(_estimate_one, source_nd2=source, noise=noise, align_dir=align_dir,
                                     stack_shape=stack_shape, use_beads=bool(beads), force=force),
                        n_workers=n_jobs, desc="channel_align")
    txt_dir = os.path.join(align_dir, "txt")
    produced = len([n for n in os.listdir(txt_dir) if n.endswith(".txt")]) if os.path.isdir(txt_dir) else 0
    if produced < len(idx):
        print(f"WARNING: channel alignment produced {produced}/{len(idx)} transforms ({len(idx) - produced} failed).", flush=True)
    else:
        print(f"channel alignment: {produced}/{len(idx)} transforms written.", flush=True)


def transform_params(path):
    """``CenterOfRotationPoint``, ``Size`` and ``TransformParameters`` of an elastix parameter file."""
    pm = read_parameter_file(path).GetParameterMap(0)
    return {"CenterOfRotationPoint": np.array(pm["CenterOfRotationPoint"], float),
            "Size": np.array(pm["Size"], int),
            "TransformParameters": np.array(pm["TransformParameters"], float)}


def write_median_alignment(align_dir):
    """Median of ``txt/*.txt`` into the 3-D template -> ``chan_align.txt`` (+ ``chan_align_params.csv``)."""
    txt_dir = os.path.join(align_dir, "txt")
    files = sorted(os.path.join(txt_dir, n) for n in os.listdir(txt_dir) if n.endswith(".txt"))
    if not files:
        raise FileNotFoundError(f"no per-volume transforms in {txt_dir}")
    all_params = []
    for f in files:
        try:
            all_params.append(transform_params(f))
        except Exception as e:
            print(f"WARNING: could not read {f}: {e}")
    cols = ([f"CenterOfRotationPoint_{i}" for i in range(len(all_params[0]["CenterOfRotationPoint"]))]
            + [f"Size_{i}" for i in range(len(all_params[0]["Size"]))]
            + [f"TransformParameter_{i}" for i in range(len(all_params[0]["TransformParameters"]))])
    data = np.array([np.concatenate([p["CenterOfRotationPoint"], p["Size"], p["TransformParameters"]]) for p in all_params])
    pd.DataFrame(data, columns=cols).to_csv(os.path.join(align_dir, "chan_align_params.csv"), index=False)

    med_center = np.median([p["CenterOfRotationPoint"] for p in all_params], axis=0)
    med_size = np.median([p["Size"] for p in all_params], axis=0).astype(int)
    med_tp = np.median([p["TransformParameters"] for p in all_params], axis=0)
    po = read_parameter_file(ELASTIX_TEMPLATE_3D)
    pm = po.GetParameterMap(0)
    pm["CenterOfRotationPoint"] = [f"{v:.15f}" for v in med_center]
    pm["Size"] = [str(v) for v in med_size]
    pm["TransformParameters"] = [f"{v:.15f}" for v in med_tp]
    po.SetParameterMap(0, pm)
    write_parameter_file(po, os.path.join(align_dir, "chan_align.txt"))


def median(ds: Dataset):
    write_median_alignment(align_dir_for(ds))


def apply_transform(stack, parameter_object):
    """Apply the alignment transform to the GFP channel of a (Z, 2, H, W) volume in place."""
    import itk

    gfp = itk.image_from_array(np.ascontiguousarray(stack[:, 0]).astype(np.float32))
    stack[:, 0] = np.asarray(itk.transformix_filter(gfp, parameter_object))
    return stack


def _apply_one(index, ds_dir, save_dir, align_file, force=False):
    out = tif_path(save_dir, index)
    if os.path.exists(out) and not force:
        return
    try:
        po = read_parameter_file(align_file)   # ITK objects cannot be pickled: load per worker
        stack = tifffile.imread(tif_path(os.path.join(ds_dir, "shear_corrected"), index)).astype(np.float32)
        aligned = np.clip(apply_transform(stack, po), 0, 4095).astype(np.uint16)
        tmp = out + ".tmp"
        tifffile.imwrite(tmp, aligned, imagej=True)
        os.replace(tmp, out)
    except Exception as e:
        print(f"Warning: Frame {index}: {type(e).__name__}: {e}")


def apply(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None, indices=None):
    """``chan_align.txt`` applied to every shear-corrected volume -> ``channel_aligned/``."""
    save_dir = ds.mkdir(OUT_DIR)
    align_file = os.path.join(align_dir_for(ds), "chan_align.txt")
    if not os.path.exists(align_file):
        raise FileNotFoundError(align_file)
    idx = list(indices) if indices is not None else sorted(tif_indices(ds.path("shear_corrected")))
    n_jobs = n_jobs or cpu_count()
    print(f"Applying channel alignment to {len(idx)} volumes using {n_jobs} workers...", flush=True)
    run_parallel_frames(idx, partial(_apply_one, ds_dir=ds.dir, save_dir=save_dir, align_file=align_file, force=force),
                        n_workers=n_jobs, desc="apply_channel_align")


def plot_params(ds: Dataset, show=False):
    """Histograms of the six rigid parameters -> ``chan_align_params_histograms.png`` (worm and beads)."""
    import matplotlib.pyplot as plt

    from ..common.plotting import default_plt_params

    default_plt_params()
    labels = ["Rx", "Ry", "Rz", "Tx", "Ty", "Tz"]
    dirs = [(ds.dir, "red")]
    if ds.beads_nd2:
        dirs.append((dataset_dir(ds.beads_nd2), "blue"))
    for d, color in dirs:
        csv = os.path.join(d, "chan_align_params.csv")
        if not os.path.exists(csv):
            print(f"No chan_align_params.csv in {d}")
            continue
        df = pd.read_csv(csv)
        plt.figure(figsize=(12, 8), tight_layout=True)
        for i, lab in enumerate(labels):
            col = f"TransformParameter_{i}"
            plt.subplot(2, 3, i + 1)
            plt.hist(df[col], bins=30, color=color, alpha=0.6)
            m = df[col].median()
            plt.axvline(m, color="black", linestyle="dashed", linewidth=2)
            plt.xlabel(lab); plt.ylabel("Frequency"); plt.title(f"Median: {np.round(m, 3)}", fontsize=14)
        plt.savefig(os.path.join(d, "chan_align_params_histograms.png"))
        if show:
            plt.show()
        plt.close()


def run(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None):
    """estimate -> median -> apply (+ parameter histograms)."""
    estimate(ds, cfg, force=force, n_jobs=n_jobs)
    median(ds)
    apply(ds, cfg, force=force, n_jobs=n_jobs)
    try:
        plot_params(ds)
    except Exception as e:  # plotting must never fail the stage
        print(f"Warning: could not plot channel-alignment parameters: {e}")
