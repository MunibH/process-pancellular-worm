"""Run weights on a few labelled frames under every normalization mode.

Ported from segment/diagnose_preprocessing.py. The pretrained Flavell weights only
work with 'zscore'; use this if a new init checkpoint ever scores badly at baseline.
"""
import numpy as np

from .data import read_gray
from .metrics import dice
from .model import load_unet, pick_device, predict_proba
from .preprocess import PREPROCESS_MODES


def diagnose(weights, rows, out_png, n_frames=3, device=None, threshold=0.5):
    import matplotlib.pyplot as plt
    device = pick_device(device)
    model = load_unet(weights, device)
    rows = rows.head(n_frames)
    modes = list(PREPROCESS_MODES)
    fig, ax = plt.subplots(len(rows), len(modes) + 1, figsize=(3 * (len(modes) + 1), 2.6 * len(rows)),
                           squeeze=False)
    scores = {m: [] for m in modes}
    for r, row in enumerate(rows.itertuples()):
        img = read_gray(row.image_path)
        gt = read_gray(row.mask_path) > 127
        ax[r, 0].imshow(img, cmap="gray"); ax[r, 0].set_title("raw", fontsize=9)
        for c, mode in enumerate(modes, 1):
            pred = predict_proba(model, img, device, mode) > threshold
            d = dice(pred, gt)
            scores[mode].append(d)
            ax[r, c].imshow(pred, cmap="gray")
            ax[r, c].set_title(f"{mode}\nDice {d:.2f}", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)
    for m in modes:
        print(f"  {m:10s} mean Dice {np.mean(scores[m]):.3f}")
    print(f"-> {out_png}")
    return {m: float(np.mean(v)) for m, v in scores.items()}
