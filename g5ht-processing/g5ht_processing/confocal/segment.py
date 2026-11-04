"""Step 6: worm segmentation of the RFP max projection with DeepLabV3+ (ResNet-50).

Reads ``<ds>/mip_bleach_corrected.tif``, writes ``<ds>/label.tif`` (T, 512, 512) bool and
``<ds>/frames.json`` (positional label frame -> source volume number). Weights:
``common.paths.DEEPLAB_WEIGHTS``. Falls back to CPU when CUDA is unavailable.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import tifffile
from scipy.stats import zscore

from ..common.datasets import Dataset
from ..common.paths import DEEPLAB_WEIGHTS
from ..config import PipelineConfig

BATCH_SIZE = 4
MIP_NAME = "mip_bleach_corrected"


def preprocess_slice(rfp_slice):
    """(H, W) or (C, H, W) float -> z-scored 3-channel torch tensor [1, 3, H, W]."""
    import torch

    if rfp_slice.ndim == 3:
        rfp_slice = rfp_slice.max(axis=0)
    z = zscore(rfp_slice.astype(np.float32), axis=None)
    if np.isnan(z).any():
        z = np.nan_to_num(z, nan=0.0)
    return torch.from_numpy(np.stack([z, z, z], axis=0)).unsqueeze(0).float()


def load_model(device, checkpoint=DEEPLAB_WEIGHTS):
    import segmentation_models_pytorch as smp
    import torch

    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=2).to(device)
    ckpt = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def predict_batch(model, imgs, device):
    """[B, 3, H, W] tensor -> [B, H, W] bool."""
    import torch

    imgs = imgs.to(device, non_blocking=True)
    with torch.no_grad():
        labels = torch.argmax(model(imgs), dim=1)
    return labels.cpu().numpy().astype(bool)


def resolve_volume_numbers(mip_path, n_frames):
    """Positional MIP/label frame -> source volume number (sidecar json, else source tif listing)."""
    out_dir = os.path.dirname(mip_path)
    sidecar = os.path.splitext(mip_path)[0] + "_frames.json"
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            vols = json.load(f)
        if len(vols) == n_frames:
            return [int(v) for v in vols]
        print(f"Warning: {os.path.basename(sidecar)} has {len(vols)} entries but label has {n_frames} frames; "
              "falling back to directory listing.")
    name = os.path.splitext(os.path.basename(mip_path))[0]
    if name.startswith("mip_"):
        tif_dir = os.path.join(out_dir, name[len("mip_"):])
        if os.path.isdir(tif_dir):
            try:
                files = sorted(glob.glob(os.path.join(tif_dir, "*.tif")),
                               key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
                vols = [int(os.path.splitext(os.path.basename(p))[0]) for p in files]
            except ValueError:
                vols = []
            if len(vols) == n_frames:
                return vols
            print(f"Warning: {tif_dir} has {len(vols)} tifs but label has {n_frames} frames; cannot map frames.")
    print("Warning: could not resolve volume numbers; assuming a contiguous 0..N-1 mapping.")
    return list(range(n_frames))


def segment_mip(mip_path, device="cpu", checkpoint=DEEPLAB_WEIGHTS):
    """Segment every frame of a MIP tif -> ``label.tif`` + ``frames.json`` next to it."""
    import torch

    mip = tifffile.imread(mip_path)   # (T, C, H, W) or (T, H, W)
    name = os.path.splitext(os.path.basename(mip_path))[0]
    if "cuda" in str(device) and not torch.cuda.is_available():
        print(f"CUDA device specified ({device}) but not available. Falling back to CPU.")
        device = "cpu"
    if "cuda" in str(device):
        free = torch.cuda.get_device_properties(device).total_memory - torch.cuda.memory_allocated(device)
        if free < 8 * 1024 ** 3:
            print(f"Warning: CUDA device {device} has less than 8 GB free memory.")
    model = load_model(device, checkpoint)
    T = len(mip)
    output = np.zeros((T, 512, 512), dtype=bool)
    out_dir = os.path.dirname(mip_path)
    for i in range(0, T, BATCH_SIZE):
        idx = range(i, min(i + BATCH_SIZE, T))
        batch = torch.cat([preprocess_slice(mip[j, 1] if mip.ndim == 4 else mip[j]) for j in idx], dim=0)
        output[list(idx)] = predict_batch(model, batch, device)
        print(f"{name}: {i}")
    tifffile.imwrite(os.path.join(out_dir, "label.tif"), output)
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump(resolve_volume_numbers(mip_path, T), f)
    return output


def run(ds: Dataset, cfg: PipelineConfig, *, force=False, n_jobs=None, mip_name=MIP_NAME):
    device = f"cuda:{cfg.cuda_device}" if cfg.cuda_device is not None else "cpu"
    segment_mip(ds.path(f"{mip_name}.tif"), device=device)
