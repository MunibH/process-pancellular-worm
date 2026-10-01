import os
import sys
import glob
import json
import torch
import numpy as np
import tifffile as tif
from scipy.stats import zscore
import segmentation_models_pytorch as smp

BATCH_SIZE = 4             
CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'segment', 'deeplab_v3p_resnet50_20251109.pth')   # from training step, train_torch.py

# ----------------------------------------
# Preprocessing
# ----------------------------------------
def preprocess_slice(rfp_slice):
    """Input: (H, W) float32 or (C,H,W) slice. Output: torch tensor [1,3,H,W]."""
    if rfp_slice.ndim == 3:
        rfp_slice = rfp_slice.max(axis=0)

    rfp_z = zscore(rfp_slice.astype(np.float32), axis=None)
    if np.isnan(rfp_z).any():
        rfp_z = np.nan_to_num(rfp_z, nan=0.0)

    img = np.stack([rfp_z, rfp_z, rfp_z], axis=0)  # CHW
    return torch.from_numpy(img).unsqueeze(0).float()  # [1,3,H,W]


# ----------------------------------------
# Model loading
# ----------------------------------------
def load_model(DEVICE):
    """Load the DeepLabV3+ (ResNet-50) worm segmentation model from ``CHECKPOINT``.

    Args:
        DEVICE (str): torch device string, e.g. ``'cuda:0'`` or ``'cpu'``.

    Returns:
        torch.nn.Module: model in eval mode.
    """
    model = smp.DeepLabV3Plus(
        encoder_name='resnet50',
        encoder_weights=None,
        in_channels=3,
        classes=2
    ).to(DEVICE)

    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model


# ----------------------------------------
# Batched inference
# ----------------------------------------
def predict_batch(model, imgs, DEVICE):
    """
    imgs: torch tensor [B,3,H,W]
    return: numpy array [B,H,W] bool
    """
    imgs = imgs.to(DEVICE, non_blocking=True)
    with torch.no_grad():
        logits = model(imgs)             # [B,2,H,W]
        labels = torch.argmax(logits, dim=1)  # [B,H,W]
    return labels.cpu().numpy().astype(bool)


# ----------------------------------------
# Frame -> volume-number mapping
# ----------------------------------------
def resolve_volume_numbers(mip_path, n_frames):
    """Return the list mapping positional label-frame index -> source volume number.

    When some volumes fail upstream they have no .tif, so the MIP/label frames are a
    gap-free positional stack whose index no longer equals the volume number. This
    recovers the true volume number for each frame so downstream steps stay aligned.
    """
    out_dir = os.path.dirname(mip_path)

    # 1) authoritative sidecar written by mip.py alongside the MIP
    sidecar = os.path.splitext(mip_path)[0] + '_frames.json'
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            vols = json.load(f)
        if len(vols) == n_frames:
            return [int(v) for v in vols]
        print(f"Warning: {os.path.basename(sidecar)} has {len(vols)} entries but label "
              f"has {n_frames} frames; falling back to directory listing.")

    # 2) derive from the source tif directory parsed from the MIP filename
    #    e.g. 'mip_bleach_corrected.tif' -> '<out_dir>/bleach_corrected'
    name = os.path.splitext(os.path.basename(mip_path))[0]
    if name.startswith('mip_'):
        tif_dir = os.path.join(out_dir, name[len('mip_'):])
        if os.path.isdir(tif_dir):
            try:
                files = sorted(
                    glob.glob(os.path.join(tif_dir, '*.tif')),
                    key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
                )
                vols = [int(os.path.splitext(os.path.basename(p))[0]) for p in files]
            except ValueError:
                vols = []
            if len(vols) == n_frames:
                return vols
            print(f"Warning: {tif_dir} has {len(vols)} tifs but label has "
                  f"{n_frames} frames; cannot map frames to volume numbers.")

    print("Warning: could not resolve volume numbers; assuming a contiguous 0..N-1 "
          "mapping. Downstream warp/registration may be misaligned if any volumes "
          "were skipped.")
    return list(range(n_frames))


# ----------------------------------------
# Main
# ----------------------------------------
def main():
    """CLI step 6 (segment): segment every frame of a MIP tif.

    Usage: ``python segment_torch.py <path/to/mip.tif> [cuda_device_index]``. Writes
    ``label.tif`` (Z, 512, 512 bool) and ``frames.json`` (positional index -> volume number)
    next to the MIP. Falls back to CPU if CUDA is unavailable.
    """
    mip_path = sys.argv[1]
    mip = tif.imread(mip_path)      # expected shape (Z, C, H, W) or (Z, H, W)
    name = os.path.splitext(os.path.basename(mip_path))[0]
    
    DEVICE = f"cuda:{sys.argv[2]}" if len(sys.argv) > 2 else "cpu"
    
    # make sure cuda device can be found
    if "cuda" in DEVICE and not torch.cuda.is_available():
        print(f"CUDA device specified ({DEVICE}) but not available. Falling back to CPU.")
        DEVICE = "cpu"
        
    # make sure there's at least 8 GB on DEVICE
    if "cuda" in DEVICE:
        free_mem = torch.cuda.get_device_properties(DEVICE).total_memory - torch.cuda.memory_allocated(DEVICE)
        if free_mem < 8 * 1024**3:
            print(f"Warning: CUDA device {DEVICE} has less than 8 GB free memory. Consider using CPU or a different GPU.")

    model = load_model(DEVICE)

    Z = len(mip)
    output = np.zeros((Z, 512, 512), dtype=bool)

    out_dir = os.path.dirname(mip_path)
    out_path = os.path.join(out_dir, "label.tif")

    # ----------------------------------------
    # Iterate over slices with batch_size=1
    # ----------------------------------------
    for i in range(0, Z, BATCH_SIZE):
        batch_indices = range(i, min(i + BATCH_SIZE, Z))

        batch_imgs = []
        for idx in batch_indices:
            slice_2d = mip[idx, 1] if mip.ndim == 4 else mip[idx]
            batch_imgs.append(preprocess_slice(slice_2d))

        batch_tensor = torch.cat(batch_imgs, dim=0)   # [B,3,H,W]
        batch_pred = predict_batch(model, batch_tensor, DEVICE)

        output[list(batch_indices)] = batch_pred
        print(f"{name}: {i}")

    tif.imwrite(out_path, output)

    # Persist the positional-frame -> source-volume-number mapping next to label.tif
    # so spline.py / warp.py / nose_annotator.py can map each label frame back to the
    # volume it came from (label frames are positional and skip failed volumes).
    volume_numbers = resolve_volume_numbers(mip_path, Z)
    with open(os.path.join(out_dir, 'frames.json'), 'w') as f:
        json.dump(volume_numbers, f)
