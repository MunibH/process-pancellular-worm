"""
Dataloaders for finetuning the NIR worm-segmentation UNet2D.

Contract with train_nir_segment.train_model():
    each sample is a dict {"x": (1,H,W) float32, "y_true": (1,H,W) float32 in {0,1}}

Key design points:
  * geometric augs applied jointly to image+mask, on RAW intensities
  * photometric augs (gamma / brightness / vignette / gradient / noise / blur)
    applied to the image only, BEFORE normalization  -> teaches lighting invariance
  * normalization done LAST via segment.nir_preprocess.preprocess_nir, i.e. the
    exact same call used at inference time
  * H,W padded/cropped to a multiple of 16 so skip connections line up exactly
"""
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import sys
from pathlib import Path

# Add the parent folder ('pipeline') to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Now can import from 'nir'
from nir.nir_preprocess import preprocess_nir, pad_to_multiple


# ---------------------------------------------------------------- geometric
class RandomFlip:
    """Random horizontal / vertical flip (applied to image and mask)."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, mask, rng):
        if rng.random() < self.p:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < self.p:
            img, mask = img[::-1, :], mask[::-1, :]
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class RandomRotate:
    """Real small-angle rotation (the old np.rot90 version was a no-op)."""
    def __init__(self, max_deg=20.0, p=0.7):
        self.max_deg, self.p = max_deg, p

    def __call__(self, img, mask, rng):
        if rng.random() > self.p:
            return img, mask
        import cv2
        h, w = img.shape
        ang = rng.uniform(-self.max_deg, self.max_deg)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT_101)
        return img, mask


# ------------------------------------------------------------- photometric
class RandomGamma:
    def __init__(self, gamma_range=(0.6, 1.6), p=0.7):
        self.g, self.p = gamma_range, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        g = rng.uniform(*self.g)
        return 255.0 * np.power(np.clip(img / 255.0, 0, 1), g)


class RandomBrightnessContrast:
    def __init__(self, brightness=0.25, contrast=0.35, p=0.8):
        self.b, self.c, self.p = brightness, contrast, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        m = img.mean()
        c = 1.0 + rng.uniform(-self.c, self.c)
        b = rng.uniform(-self.b, self.b) * 255.0
        return np.clip((img - m) * c + m + b, 0, 255)


class RandomVignette:
    """Multiplicative radial falloff with random centre/strength"""
    def __init__(self, strength=(0.1, 0.55), p=0.8):
        self.s, self.p = strength, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        h, w = img.shape
        cy = rng.uniform(0.25, 0.75) * h
        cx = rng.uniform(0.25, 0.75) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2)
        r /= max(r.max(), 1e-8)
        s = rng.uniform(*self.s)
        gain = 1.0 - s * (r ** 2)
        if rng.random() < 0.5:          # sometimes brighten the edges instead
            gain = 1.0 + s * (r ** 2)
        return np.clip(img * gain, 0, 255)


class RandomIlluminationGradient:
    def __init__(self, strength=(0.05, 0.35), p=0.6):
        self.s, self.p = strength, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        h, w = img.shape
        theta = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = (np.cos(theta) * xx / w + np.sin(theta) * yy / h)
        # ramp = (ramp - ramp.min()) / max(ramp.ptp(), 1e-8) # .ptp deprecated
        ramp = (ramp - ramp.min()) / max(np.ptp(ramp), 1e-8)
        s = rng.uniform(*self.s)
        return np.clip(img * (1.0 - s / 2 + s * ramp), 0, 255)


class RandomNoise:
    def __init__(self, sigma=(0.0, 6.0), p=0.5):
        self.s, self.p = sigma, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        return np.clip(img + rng.normal(0, rng.uniform(*self.s), img.shape), 0, 255)


class RandomBlur:
    def __init__(self, sigma=(0.4, 1.4), p=0.3):
        self.s, self.p = sigma, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        import cv2
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(*self.s))


def default_geometric():
    return [RandomFlip(), RandomRotate()]


def default_photometric():
    return [RandomGamma(), RandomBrightnessContrast(), RandomVignette(),
            RandomIlluminationGradient(), RandomNoise(), RandomBlur()]


# ------------------------------------------------------------------ dataset
class NIRSegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, preprocess="minmax",
                 augment=False, crop_size=None, pad_multiple=16,
                 mask_threshold=127, seed=0, geometric=None, photometric=None):
        assert len(image_paths) == len(mask_paths), "images/masks count mismatch"
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.preprocess = preprocess
        self.augment = augment
        self.crop_size = crop_size
        self.pad_multiple = pad_multiple
        self.mask_threshold = mask_threshold
        self.base_seed = seed
        self.geometric = default_geometric() if (augment and geometric is None) else (geometric or [])
        self.photometric = default_photometric() if (augment and photometric is None) else (photometric or [])

    def __len__(self):
        return len(self.image_paths)

    # ---- helpers ---------------------------------------------------------
    def _random_crop(self, img, mask, rng, fg_bias=0.7, tries=20):
        ch, cw = self.crop_size
        h, w = img.shape
        if h < ch or w < cw:                      # pad up first
            img, _ = pad_to_multiple(img, max(ch, cw))
            mask, _ = pad_to_multiple(mask, max(ch, cw))
            h, w = img.shape
        want_fg = rng.random() < fg_bias and mask.max() > 0
        for _ in range(tries if want_fg else 1):
            y = rng.integers(0, h - ch + 1)
            x = rng.integers(0, w - cw + 1)
            mc = mask[y:y + ch, x:x + cw]
            if not want_fg or mc.max() > 0:
                return img[y:y + ch, x:x + cw], mc
        return img[y:y + ch, x:x + cw], mc

    # ---- main ------------------------------------------------------------
    def __getitem__(self, idx):
        rng = np.random.default_rng(None if self.augment else self.base_seed + idx)

        img = np.array(Image.open(self.image_paths[idx]).convert("L"), dtype=np.float32)
        msk = np.array(Image.open(self.mask_paths[idx]).convert("L"), dtype=np.float32)
        if msk.shape != img.shape:
            raise ValueError(f"shape mismatch {self.image_paths[idx]}: "
                             f"img {img.shape} vs mask {msk.shape}")

        # hard-binarize the label (kills anti-aliasing / resave artifacts)
        msk = (msk > self.mask_threshold).astype(np.float32)

        # 1) geometric (image + mask, raw scale)
        for t in self.geometric:
            img, msk = t(img, msk, rng)

        # 2) photometric (image only, raw scale)
        for t in self.photometric:
            img = t(img, rng)

        # 3) crop or pad to a multiple of 16
        if self.crop_size is not None:
            img, msk = self._random_crop(img, msk, rng)
        elif self.pad_multiple:
            img, _ = pad_to_multiple(img, self.pad_multiple, mode="reflect")
            msk, _ = pad_to_multiple(msk, self.pad_multiple, mode="reflect")

        # 4) normalization -- IDENTICAL to inference
        img = preprocess_nir(img, mode=self.preprocess)

        img = np.ascontiguousarray(img, dtype=np.float32)
        msk = np.ascontiguousarray(msk, dtype=np.float32)

        return {"x": torch.from_numpy(img).unsqueeze(0),
                "y_true": torch.from_numpy(msk).unsqueeze(0)}


# --------------------------------------------------------------- factory
def _pair_files(images_dir, masks_dir, mask_suffix="_mask"):
    ip, mp = Path(images_dir), Path(masks_dir)
    imgs, msks, missing = [], [], []
    for f in sorted(ip.glob("*.png")):
        cand = [mp / f"{f.stem}{mask_suffix}.png", mp / f"{f.stem}.png"]
        hit = next((c for c in cand if c.exists()), None)
        if hit is None:
            missing.append(f.name)
            continue
        imgs.append(str(f)); msks.append(str(hit))
    if missing:
        print(f"  WARNING: {len(missing)} image(s) with no mask, e.g. {missing[:5]}")
    if not imgs:
        raise ValueError(f"no image/mask pairs found in {images_dir} / {masks_dir}")
    return imgs, msks


def get_data_loaders(images_dir, masks_dir, batch_size=4, val_batch_size=None,
                     val_split=0.2, augment_train=True, num_workers=4, seed=42,
                     preprocess="minmax", crop_size=None, mask_suffix="_mask",
                     group_by_prefix=None):
    """Build {'train': DataLoader, 'val': DataLoader}.

    preprocess   : must match nir_segment.py inference (see diagnose_preprocessing.py)
    crop_size    : (h, w) multiple of 16 for random crops, or None for full frames
    group_by_prefix : callable(path)->group key. If given, the split is done by
                      group (e.g. per recording) so val frames are NOT near-
                      duplicates of train frames. Strongly recommended.
    """
    imgs, msks = _pair_files(images_dir, masks_dir, mask_suffix)
    n = len(imgs)
    print(f"\nFound {n} paired image/mask files")
    print(f"  preprocess : {preprocess}")
    print(f"  crop_size  : {crop_size}")

    rng = np.random.default_rng(seed)

    if group_by_prefix is None:
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_split)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
    else:
        keys = np.array([group_by_prefix(p) for p in imgs])
        uniq = np.unique(keys)
        rng.shuffle(uniq)
        n_val_g = max(1, int(round(len(uniq) * val_split)))
        val_groups = set(uniq[:n_val_g].tolist())
        val_idx = np.array([i for i, k in enumerate(keys) if k in val_groups])
        train_idx = np.array([i for i, k in enumerate(keys) if k not in val_groups])
        print(f"  grouped split -> val groups: {sorted(val_groups)}")

    sel = lambda lst, ix: [lst[i] for i in ix]
    print(f"  train: {len(train_idx)}   val: {len(val_idx)}")
    if augment_train:
        print("  augmentation: flips, rotation, gamma, brightness/contrast, "
              "vignette, illumination gradient, noise, blur")

    train_ds = NIRSegmentationDataset(
        sel(imgs, train_idx), sel(msks, train_idx), preprocess=preprocess,
        augment=augment_train, crop_size=crop_size, seed=seed)
    val_ds = NIRSegmentationDataset(
        sel(imgs, val_idx), sel(msks, val_idx), preprocess=preprocess,
        augment=False, crop_size=None, seed=seed)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=num_workers > 0)
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            drop_last=len(train_ds) > batch_size, **common),
        "val":   DataLoader(val_ds, batch_size=val_batch_size or max(1, batch_size // 2),
                            shuffle=False, **common),
    }


def estimate_pos_weight(loader, max_batches=20):
    """pos_weight for BCEWithLogitsLoss = (#neg / #pos) over the training set."""
    pos = neg = 0.0
    for i, s in enumerate(loader):
        y = s["y_true"]
        pos += float(y.sum()); neg += float(y.numel() - y.sum())
        if i + 1 >= max_batches:
            break
    return neg / max(pos, 1.0)


if __name__ == "__main__":
    dl = get_data_loaders(
        "/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data/images",
        "/orcd/data/flavell/001/munib/nir_seg_training_data/nir_seg_training_data/masks",
        batch_size=2, preprocess="minmax", crop_size=None, num_workers=0)
    for b in dl["train"]:
        x, y = b["x"], b["y_true"]
        print("x", tuple(x.shape), f"[{x.min():.3f}, {x.max():.3f}] mean {x.mean():.3f}")
        print("y", tuple(y.shape), "unique", torch.unique(y).tolist(),
              f"fg {100*y.mean():.2f}%")
        break
    print("pos_weight ~", round(estimate_pos_weight(dl['train'], 5), 1))