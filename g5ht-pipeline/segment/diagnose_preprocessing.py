"""
Runs the PRETRAINED weights on a few raw frames under several candidate
normalizations and reports which one gives a sane mask.
Whichever wins is the preprocessing you MUST use in the dataloader.
"""
import sys, torch, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

SEGMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SEGMENT_DIR.parent))  # g5ht-pipeline
from segment.unet_model import UNet2D
from nir.nir_preprocess import preprocess_nir, PREPROCESS_MODES, pad_to_multiple

WEIGHTS = str(SEGMENT_DIR / 'worm_segmentation_best_weights_0310.pt')
IMAGES  = "/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data/images"
OUT_PNG = str(SEGMENT_DIR / "preprocessing_diagnostic.png")
N_FRAMES = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sd = torch.load(WEIGHTS, map_location="cpu")
sd = sd.get("model_state_dict", sd)
n_feature = sd['inc.double_conv.0.weight'].shape[0]
bilinear  = 'up1.up.weight' not in sd
model = UNet2D(n_ch_in=1, n_class=1, n_feature=n_feature, bilinear=bilinear)
model.load_state_dict(sd)
model.to(device).eval()
print(f"pretrained arch: n_feature={n_feature}, bilinear={bilinear}")

paths = sorted(Path(IMAGES).glob("*.png"))[:N_FRAMES]
modes = list(PREPROCESS_MODES)

fig, axes = plt.subplots(len(paths), len(modes) + 1,
                         figsize=(3 * (len(modes) + 1), 3 * len(paths)))
axes = np.atleast_2d(axes)

for r, p in enumerate(paths):
    raw = np.array(Image.open(p).convert("L"), dtype=np.float32)  # 0..255
    axes[r, 0].imshow(raw, cmap="gray"); axes[r, 0].set_title("raw"); axes[r, 0].axis("off")
    for c, mode in enumerate(modes, start=1):
        x = preprocess_nir(raw, mode=mode)
        x, _ = pad_to_multiple(x, 16)
        t = torch.from_numpy(np.ascontiguousarray(x))[None, None].float().to(device)
        with torch.no_grad():
            prob = torch.sigmoid(model(t))[0, 0].cpu().numpy()
        m = prob > 0.5
        axes[r, c].imshow(m, cmap="viridis")
        axes[r, c].set_title(f"{mode}\nfg={100*m.mean():.1f}%", fontsize=9)
        axes[r, c].axis("off")

plt.tight_layout(); plt.savefig(OUT_PNG, dpi=120)
print(f"wrote {OUT_PNG}")
print("Pick the mode whose masks are clean worms (fg ~1-5%). Use it everywhere.")