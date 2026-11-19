"""UNet2D used for NIR worm segmentation + weight I/O.

Architecture is the Flavell-lab private_unet2d model (adapted from milesial/Pytorch-UNet),
identical to g5ht-pipeline/segment/unet_model.py so state dicts are interchangeable.
The pipeline loads weights as a *plain state dict* with n_feature=16, bilinear=False
(nir_segment.load_model), so `save_weights` writes exactly that plus a .json sidecar.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(conv => BN => ReLU) * 2"""

    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch // 2, in_ch // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):
    def __init__(self, n_ch_in=1, n_class=1, n_feature=16, bilinear=False):
        super().__init__()
        self.n_ch_in, self.n_class, self.bilinear = n_ch_in, n_class, bilinear
        factor = 2 if bilinear else 1
        self.inc = DoubleConv(n_ch_in, n_feature)
        self.down1 = Down(n_feature, n_feature * 2)
        self.down2 = Down(n_feature * 2, n_feature * 4)
        self.down3 = Down(n_feature * 4, n_feature * 8)
        self.down4 = Down(n_feature * 8, n_feature * 16 // factor)
        self.up1 = Up(n_feature * 16, n_feature * 8, bilinear)
        self.up2 = Up(n_feature * 8, n_feature * 4, bilinear)
        self.up3 = Up(n_feature * 4, n_feature * 2, bilinear)
        self.up4 = Up(n_feature * 2, n_feature * factor, bilinear)
        self.outc = OutConv(n_feature, n_class)

    def encoder_modules(self):
        return [self.inc, self.down1, self.down2, self.down3, self.down4]

    def decoder_modules(self):
        return [self.up1, self.up2, self.up3, self.up4, self.outc]

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


# ----------------------------------------------------------------------------- I/O
def _clean_state(raw):
    state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
    return {k.removeprefix("module."): v for k, v in state.items()}


def infer_arch(state):
    """Architecture kwargs from a state dict (raises KeyError on unknown layouts)."""
    w = state["inc.double_conv.0.weight"]
    return dict(n_ch_in=int(w.shape[1]), n_class=int(state["outc.conv.weight"].shape[0]),
                n_feature=int(w.shape[0]), bilinear="up1.up.weight" not in state)


def load_unet(weights_path, device="cpu"):
    """Build a UNet2D with the architecture stored in `weights_path`, load it strictly, eval()."""
    raw = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = _clean_state(raw)
    model = UNet2D(**infer_arch(state))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def save_weights(state_dict, path, meta=None):
    """Plain state dict (pipeline-loadable) + <path>.json with provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(state, path)
    if meta is not None:
        meta = {"arch": infer_arch(state), **meta}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return path


def pick_device(device=None):
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_proba(model, frame_u8, device, preprocess="zscore"):
    """Probability map for one raw (H, W) frame, preprocessed exactly like the pipeline
    (per-frame normalization on the full frame, no padding)."""
    from .preprocess import preprocess_nir
    x = preprocess_nir(frame_u8, mode=preprocess)
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None, None].to(device)
    return torch.sigmoid(model(t))[0, 0].float().cpu().numpy()
