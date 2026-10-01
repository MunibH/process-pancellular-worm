"""
Finetune the NIR worm-segmentation UNet2D on newly labelled frames.

    uv run --no-sync python segment/finetune_nir_segment.py



"""
import json
import sys
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

SEGMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SEGMENT_DIR.parent))  # g5ht-pipeline

from segment.unet_model import UNet2D
from segment.train_nir_segment import train_model
from segment.nir_segment_dataloader import get_data_loaders, estimate_pos_weight

# ============================================================================
# CONFIGURATION
# ============================================================================
WEIGHTS_PATH        = str(SEGMENT_DIR / 'worm_segmentation_best_weights_0310.pt')
OUTPUT_WEIGHTS_PATH = str(SEGMENT_DIR / 'worm_segmentation_best_weights_FINETUNED.pt')
IMAGES_DIR = "/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data/images"
MASKS_DIR  = "/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data/masks"

# --- preprocessing: MUST match nir_segment.py inference -------------------
PREPROCESS      = "zscore"     # 'minmax' | 'percentile' | 'zscore' | 'flatfield' | 'clahe' | 'unit'    , using zscore for finetuning the already flavell lab nir segmentatino pretrained model

# --- finetuning behaviour ------------------------------------------------
BATCH_SIZE      = 1            # full 732x968 frames; raise if VRAM allows
CROP_SIZE       = None         # e.g. (352, 352) for crop training (multiples of 16)
N_EPOCHS        = 30           # 50 @ 1e-4 is far too much for a few hundred frames
LR_DECODER      = 2e-5
LR_ENCODER      = 2e-6         # 10x smaller -> protects pretrained features
WEIGHT_DECAY    = 1e-5
FREEZE_BN       = True         # critical: keeps pretrained batch normalization
FREEZE_ENCODER  = False        # True = train decoder only (most conservative)
VALIDATION_SPLIT = 0.2
AUGMENT_DATA    = True
NUM_WORKERS     = 4
USE_DICE_LOSS   = True         # BCE + soft Dice (handles ~3% foreground)
AUTO_POS_WEIGHT = False        # set True if worm pixels are extremely rare
SEED            = 42

CHECKPOINT_PATH = str(SEGMENT_DIR / 'checkpoint_finetuned.pt')
LOG_TB_PATH     = str(SEGMENT_DIR / 'logs_tb_finetuned')
LOG_CSV_PATH    = str(SEGMENT_DIR / 'logs_finetuned.csv')
PREVIEW_DIR     = str(SEGMENT_DIR / 'finetune_previews')

torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 70)
print("NIR Segmentation Model Finetuning")
print("=" * 70)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")
if device.type == "cuda":
    print(f"  {torch.cuda.get_device_name(0)}")


# ============================================================================
# LOSSES / METRICS
# ============================================================================
class BCEDiceLoss(nn.Module):
    """BCEWithLogits + soft Dice. Robust to the strong class imbalance."""
    def __init__(self, w_bce=0.5, w_dice=0.5, pos_weight=None, smooth=1.0):
        super().__init__()
        self.w_bce, self.w_dice, self.smooth = w_bce, w_dice, smooth
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=None if pos_weight is None else torch.tensor([pos_weight]))

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        p = torch.sigmoid(logits)
        num = 2.0 * (p * target).sum(dim=(1, 2, 3)) + self.smooth
        den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + self.smooth
        dice = 1.0 - (num / den).mean()
        return self.w_bce * bce + self.w_dice * dice


class DiceMetric(nn.Module):
    """Hard Dice @0.5 -- what you should actually watch (1.0 = perfect)."""
    def __init__(self, thr=0.5, smooth=1e-6):
        super().__init__()
        self.thr, self.smooth = thr, smooth

    @torch.no_grad()
    def forward(self, logits, target):
        p = (torch.sigmoid(logits) > self.thr).float()
        t = (target > 0.5).float()
        num = 2.0 * (p * t).sum(dim=(1, 2, 3)) + self.smooth
        den = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + self.smooth
        return (num / den).mean()


@torch.no_grad()
def evaluate(model, device, loader, thr=0.5):
    """Dice / IoU / foreground fraction on a loader (model left in eval mode)."""
    model.eval()
    dice = DiceMetric(thr)
    ds, ious, fgs, n = 0.0, 0.0, 0.0, 0
    for s in loader:
        x, y = s["x"].to(device), s["y_true"].to(device)
        logits = model(x)
        p = (torch.sigmoid(logits) > thr).float()
        t = (y > 0.5).float()
        inter = (p * t).sum(dim=(1, 2, 3))
        union = ((p + t) > 0).float().sum(dim=(1, 2, 3))
        b = x.size(0)
        ds += float(dice(logits, y)) * b
        ious += float((inter / union.clamp(min=1)).mean()) * b
        fgs += float(p.mean()) * b
        n += b
    return {"dice": ds / n, "iou": ious / n, "pred_fg_frac": fgs / n}


# ============================================================================
# STEP 1: LOAD MODEL (architecture inferred from the checkpoint)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 1: Loading Model and Weights")
print("=" * 70)

raw = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
state = {k.replace("module.", "", 1): v for k, v in state.items()}

try:
    n_feature = state['inc.double_conv.0.weight'].shape[0]
    n_ch_in   = state['inc.double_conv.0.weight'].shape[1]
    n_class   = state['outc.conv.weight'].shape[0]
    bilinear  = 'up1.up.weight' not in state   # ConvTranspose2d has weights
except KeyError as e:
    print(f"Unrecognised checkpoint layout, missing {e}"); sys.exit(1)

print(f"Inferred architecture from checkpoint:")
print(f"  n_ch_in={n_ch_in}  n_class={n_class}  n_feature={n_feature}  bilinear={bilinear}")

model = UNet2D(n_ch_in=n_ch_in, n_class=n_class,
               n_feature=n_feature, bilinear=bilinear).to(device)
missing, unexpected = model.load_state_dict(state, strict=True), None
print("Pretrained weights loaded (strict=True)")
print(f"  {WEIGHTS_PATH}")
print(f"  trainable params: {sum(p.numel() for p in model.parameters()):,}")

pretrained_state = copy.deepcopy(model.state_dict())   # for the rollback check

# ============================================================================
# STEP 2: FREEZING (BN stats + optional encoder)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: Freezing Strategy")
print("=" * 70)

if FREEZE_BN:
    # train_model() calls model.train() every epoch, which would re-enable BN
    # stat updates -> patch train() so BN modules always stay in eval mode.
    def _train_keep_bn_eval(mode=True, _m=model):
        nn.Module.train(_m, mode)
        for mod in _m.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.eval()
        return _m
    model.train = _train_keep_bn_eval
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.weight.requires_grad_(False)
            mod.bias.requires_grad_(False)
    print("BatchNorm frozen: running stats + affine params locked to pretrained values")
else:
    print("BatchNorm NOT frozen (risk: running stats drift to this small dataset)")

encoder_mods = [model.inc, model.down1, model.down2, model.down3, model.down4]
decoder_mods = [model.up1, model.up2, model.up3, model.up4, model.outc]

if FREEZE_ENCODER:
    for m in encoder_mods:
        for p in m.parameters():
            p.requires_grad_(False)
    print("Encoder frozen (decoder-only finetuning)")

enc_params = [p for m in encoder_mods for p in m.parameters() if p.requires_grad]
dec_params = [p for m in decoder_mods for p in m.parameters() if p.requires_grad]
print(f"  encoder trainable: {sum(p.numel() for p in enc_params):,}")
print(f"  decoder trainable: {sum(p.numel() for p in dec_params):,}")

# ============================================================================
# STEP 3: OPTIMIZER / SCHEDULER
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: Optimizer and Scheduler")
print("=" * 70)

groups = []
if enc_params:
    groups.append({"params": enc_params, "lr": LR_ENCODER})
if dec_params:
    groups.append({"params": dec_params, "lr": LR_DECODER})
if not groups:
    print("Nothing to train!"); sys.exit(1)

optimizer = optim.Adam(groups, lr=LR_DECODER, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7)  # no `verbose` in torch>=2.2

print(f"Adam  encoder lr={LR_ENCODER:g}  decoder lr={LR_DECODER:g}  wd={WEIGHT_DECAY:g}")
print("ReduceLROnPlateau(factor=0.5, patience=3)")

# ============================================================================
# STEP 4: DATA
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: Loading Data")
print("=" * 70)

data_loader = get_data_loaders(
    images_dir=IMAGES_DIR, masks_dir=MASKS_DIR,
    batch_size=BATCH_SIZE, val_split=VALIDATION_SPLIT,
    augment_train=AUGMENT_DATA, num_workers=NUM_WORKERS, seed=SEED,
    preprocess=PREPROCESS, crop_size=CROP_SIZE,
)

sample = next(iter(data_loader["train"]))
x, y = sample["x"], sample["y_true"]
print("\nSanity check on one training batch:")
print(f"  x: {tuple(x.shape)} dtype={x.dtype} range=[{x.min():.3f},{x.max():.3f}] mean={x.mean():.3f}")
print(f"  y: {tuple(y.shape)} unique={torch.unique(y).tolist()[:4]} fg={100*y.mean():.2f}%")
assert x.shape[1] == n_ch_in, "channel mismatch vs model"
assert x.shape[-2] % 16 == 0 and x.shape[-1] % 16 == 0, "H,W must be multiples of 16"
assert set(torch.unique(y).tolist()) <= {0.0, 1.0}, "masks must be binary 0/1"

# ============================================================================
# STEP 5: LOSS / METRIC
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: Loss and Metric")
print("=" * 70)

pos_weight = None
if AUTO_POS_WEIGHT:
    pos_weight = estimate_pos_weight(data_loader["train"], max_batches=20)
    print(f"pos_weight estimated from data: {pos_weight:.1f}")

if USE_DICE_LOSS:
    f_loss = BCEDiceLoss(0.5, 0.5, pos_weight=pos_weight).to(device)
    print("Loss  : 0.5*BCEWithLogits + 0.5*softDice")
else:
    f_loss = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else torch.tensor([pos_weight], device=device))
    print("Loss  : BCEWithLogits")
f_metric = DiceMetric().to(device)
print("Metric: hard Dice @0.5  (higher is better; watch this, not the loss)")

# ============================================================================
# STEP 6: BASELINE -- how good is the PRETRAINED model on your labels?
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: Pretrained Baseline (preprocessing sanity check)")
print("=" * 70)

base = evaluate(model, device, data_loader["val"])
print(f"  val Dice = {base['dice']:.4f}   IoU = {base['iou']:.4f}   "
      f"predicted fg = {100*base['pred_fg_frac']:.2f}%")
if base["dice"] < 0.5:
    print("\n  !!! The PRETRAINED model already scores poorly with "
          f"preprocess='{PREPROCESS}'.")
    print("  !!! Your normalization does not match what these weights expect.")
    print("  !!! Run diagnose_preprocessing.py and change PREPROCESS before finetuning.")
    print("  !!! (Finetuning from a mismatched baseline is what broke the last run.)")
    if input("  Continue anyway? [y/N] ").strip().lower() != "y":
        sys.exit(0)

# ============================================================================
# STEP 7: TRAIN (uses train_nir_segment.train_model unchanged)
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: Finetuning")
print("=" * 70)

Path(LOG_TB_PATH).mkdir(parents=True, exist_ok=True)
Path(CHECKPOINT_PATH).parent.mkdir(parents=True, exist_ok=True)
Path(PREVIEW_DIR).mkdir(parents=True, exist_ok=True)

args = {
    "start_epoch": 0,
    "n_epochs": N_EPOCHS,
    "print_freq": 1,
    "path_checkpoint": CHECKPOINT_PATH,
    "checkpoint_freq": 5,
    "path_log_tb": LOG_TB_PATH,
    "path_log_csv": LOG_CSV_PATH,
}
for k, v in args.items():
    print(f"  {k}: {v}")
print()

best_weights = train_model(
    model, device, data_loader, f_loss, f_metric,
    optimizer, scheduler, args,
    loss_weighting=False, metric_weighting=False,
)

# ============================================================================
# STEP 8: VERIFY BEFORE SAVING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 8: Verification")
print("=" * 70)

model.load_state_dict(best_weights)
after = evaluate(model, device, data_loader["val"])
print(f"  pretrained : Dice {base['dice']:.4f}  IoU {base['iou']:.4f}")
print(f"  finetuned  : Dice {after['dice']:.4f}  IoU {after['iou']:.4f}")

if after["dice"] <= base["dice"]:
    print("\n  Finetuning did NOT improve val Dice -> NOT overwriting the good weights.")
    print("  Try: FREEZE_ENCODER=True, lower LR, more/more-diverse labels.")
    sys.exit(1)

torch.save(best_weights, OUTPUT_WEIGHTS_PATH)
meta = {
    "source_weights": WEIGHTS_PATH,
    "arch": {"n_ch_in": n_ch_in, "n_class": n_class,
             "n_feature": n_feature, "bilinear": bilinear},
    "preprocess": PREPROCESS,           # <-- inference MUST read this
    "crop_size": CROP_SIZE,
    "epochs": N_EPOCHS,
    "lr_encoder": LR_ENCODER, "lr_decoder": LR_DECODER,
    "freeze_bn": FREEZE_BN, "freeze_encoder": FREEZE_ENCODER,
    "val_dice_pretrained": base["dice"], "val_dice_finetuned": after["dice"],
}
meta_path = Path(OUTPUT_WEIGHTS_PATH).with_suffix(".json")
meta_path.write_text(json.dumps(meta, indent=2))

print(f"\nSaved weights : {OUTPUT_WEIGHTS_PATH}")
print(f"Saved config  : {meta_path}")

# ============================================================================
# STEP 9: QUALITATIVE PREVIEW
# ============================================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    s = next(iter(data_loader["val"]))
    xb, yb = s["x"].to(device), s["y_true"]
    with torch.no_grad():
        pb = (torch.sigmoid(model(xb)) > 0.5).float().cpu()
    k = min(3, xb.size(0))
    fig, ax = plt.subplots(k, 3, figsize=(12, 4 * k))
    ax = np.atleast_2d(ax)
    for i in range(k):
        ax[i, 0].imshow(xb[i, 0].cpu(), cmap="gray"); ax[i, 0].set_title(f"input ({PREPROCESS})")
        ax[i, 1].imshow(yb[i, 0], cmap="viridis");    ax[i, 1].set_title("ground truth")
        ax[i, 2].imshow(pb[i, 0], cmap="viridis");    ax[i, 2].set_title("prediction")
        for j in range(3):
            ax[i, j].axis("off")
    out = Path(PREVIEW_DIR) / "val_predictions_finetuned.png"
    plt.tight_layout(); plt.savefig(out, dpi=120)
    print(f"Preview       : {out}")
except Exception as e:
    print(f"(preview skipped: {e})")

print("\n" + "=" * 70)
print("Done.  IMPORTANT: nir_segment.py must call")
print(f"       preprocess_nir(frame, mode='{PREPROCESS}')")
print("       before model(x), or you will reproduce the same failure.")
print(f"TensorBoard: tensorboard --logdir={LOG_TB_PATH}")
print("=" * 70)