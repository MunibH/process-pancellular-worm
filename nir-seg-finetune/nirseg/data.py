"""Augmentation, torch Dataset, and recording-level splits for finetuning.

Per sample (training):
  1. geometric augs on image + mask, raw 0..255 scale (flip, small rotation)
  2. photometric augs on the image only, raw scale (gamma, brightness/contrast,
     vignette, illumination gradient, noise, blur) -> lighting invariance
  3. normalization on the full frame, as at inference (pipeline z-scores full frames)
  4. random crop, or reflect-pad H, W to a multiple of 16
Validation samples skip 1-2. Validation *metrics* are computed separately in
validate.py on unpadded full frames through the exact inference path.
"""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .preprocess import pad_to_multiple, preprocess_nir


# ------------------------------------------------------------------ geometric
class RandomFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, mask, rng):
        if rng.random() < self.p:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < self.p:
            img, mask = img[::-1, :], mask[::-1, :]
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class RandomRotate:
    def __init__(self, max_deg=20.0, p=0.7):
        self.max_deg, self.p = max_deg, p

    def __call__(self, img, mask, rng):
        if rng.random() > self.p:
            return img, mask
        import cv2
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-self.max_deg, self.max_deg), 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        return img, mask


# ---------------------------------------------------------------- photometric
class RandomGamma:
    def __init__(self, gamma_range=(0.6, 1.6), p=0.7):
        self.g, self.p = gamma_range, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        return 255.0 * np.power(np.clip(img / 255.0, 0, 1), rng.uniform(*self.g))


class RandomBrightnessContrast:
    def __init__(self, brightness=0.25, contrast=0.35, p=0.8):
        self.b, self.c, self.p = brightness, contrast, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        m = img.mean()
        c = 1.0 + rng.uniform(-self.c, self.c)
        return np.clip((img - m) * c + m + rng.uniform(-self.b, self.b) * 255.0, 0, 255)


class RandomVignette:
    """Multiplicative radial falloff (or edge brightening) with random centre/strength."""

    def __init__(self, strength=(0.1, 0.55), p=0.8):
        self.s, self.p = strength, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        h, w = img.shape
        cy, cx = rng.uniform(0.25, 0.75) * h, rng.uniform(0.25, 0.75) * w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2)
        r /= max(r.max(), 1e-8)
        s = rng.uniform(*self.s)
        gain = 1.0 + s * r ** 2 if rng.random() < 0.5 else 1.0 - s * r ** 2
        return np.clip(img * gain, 0, 255)


class RandomIlluminationGradient:
    def __init__(self, strength=(0.05, 0.35), p=0.6):
        self.s, self.p = strength, p

    def __call__(self, img, rng):
        if rng.random() > self.p:
            return img
        h, w = img.shape
        th = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = np.cos(th) * xx / w + np.sin(th) * yy / h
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


# -------------------------------------------------------------------- dataset
def read_gray(path):
    return np.array(Image.open(path).convert("L"), dtype=np.float32)


class NIRSegDataset(Dataset):
    """Samples are dicts {'x': (1,H,W) float32, 'y_true': (1,H,W) float32 in {0,1}}."""

    def __init__(self, image_paths, mask_paths, preprocess="zscore", augment=False,
                 crop_size=None, pad_multiple=16, seed=0, fg_crop_bias=0.7):
        assert len(image_paths) == len(mask_paths)
        self.image_paths, self.mask_paths = list(image_paths), list(mask_paths)
        self.preprocess, self.augment, self.crop_size = preprocess, augment, crop_size
        self.pad_multiple, self.seed, self.fg_crop_bias = pad_multiple, seed, fg_crop_bias
        self.geometric = default_geometric() if augment else []
        self.photometric = default_photometric() if augment else []

    def __len__(self):
        return len(self.image_paths)

    def _crop(self, img, msk, rng, tries=20):
        ch, cw = self.crop_size
        if img.shape[0] < ch or img.shape[1] < cw:
            img, _ = pad_to_multiple(img, max(ch, cw))
            msk, _ = pad_to_multiple(msk, max(ch, cw))
        h, w = img.shape
        want_fg = rng.random() < self.fg_crop_bias and msk.max() > 0
        for _ in range(tries if want_fg else 1):
            y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
            mc = msk[y:y + ch, x:x + cw]
            if not want_fg or mc.max() > 0:
                break
        return img[y:y + ch, x:x + cw], mc

    def __getitem__(self, idx):
        rng = np.random.default_rng(None if self.augment else self.seed + idx)
        img = read_gray(self.image_paths[idx])
        msk = (read_gray(self.mask_paths[idx]) > 127).astype(np.float32)
        if msk.shape != img.shape:
            raise ValueError(f"shape mismatch: {self.image_paths[idx]}")
        for t in self.geometric:
            img, msk = t(img, msk, rng)
        for t in self.photometric:
            img = t(img, rng)
        img = preprocess_nir(img, mode=self.preprocess)
        if self.crop_size is not None:
            img, msk = self._crop(img, msk, rng)
        elif self.pad_multiple:
            img, _ = pad_to_multiple(img, self.pad_multiple, mode="reflect")
            msk, _ = pad_to_multiple(msk, self.pad_multiple, mode="reflect")
        return {"x": torch.from_numpy(np.ascontiguousarray(img, np.float32))[None],
                "y_true": torch.from_numpy(np.ascontiguousarray(msk, np.float32))[None]}


# --------------------------------------------------------------------- splits
def split_by_recording(manifest, val_datasets=None, test_datasets=None, val_frac=0.2,
                       seed=42, mode="recording"):
    """Return {'train','val','test'} -> manifest row indices.

    mode='recording' (default): whole recordings go to val/test, so validation measures
        generalization to an unseen recording. If val_datasets is None, recordings are
        drawn at random until they hold >= val_frac of the non-test frames.
    mode='random': legacy frame-level split (frames of the same recording on both
        sides; optimistic, kept only to compare with the old FINETUNED run).
    """
    test_datasets = set(test_datasets or [])
    ds = manifest["dataset"].to_numpy()
    idx_test = np.flatnonzero(np.isin(ds, list(test_datasets)))
    pool = np.flatnonzero(~np.isin(ds, list(test_datasets)))
    rng = np.random.default_rng(seed)

    if mode == "random":
        perm = rng.permutation(pool)
        n_val = max(1, int(round(len(pool) * val_frac)))
        return {"train": np.sort(perm[n_val:]), "val": np.sort(perm[:n_val]), "test": idx_test}
    if mode != "recording":
        raise ValueError(mode)

    if val_datasets is None:
        recs = np.unique(ds[pool])
        rng.shuffle(recs)
        target, chosen, n = val_frac * len(pool), [], 0
        for r in recs:
            if n >= target or len(chosen) >= len(recs) - 1:
                break
            chosen.append(r); n += int((ds[pool] == r).sum())
        val_datasets = chosen
    val_mask = np.isin(ds[pool], list(val_datasets))
    return {"train": pool[~val_mask], "val": pool[val_mask], "test": idx_test}


def make_loaders(manifest, splits, preprocess="zscore", batch_size=1, crop_size=None,
                 augment=True, num_workers=4, seed=42):
    def ds(ix, aug):
        sub = manifest.iloc[ix]
        return NIRSegDataset(sub["image_path"], sub["mask_path"], preprocess=preprocess,
                             augment=aug, crop_size=crop_size if aug else None, seed=seed)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=num_workers > 0)
    train = ds(splits["train"], augment)
    out = {"train": DataLoader(train, batch_size=batch_size, shuffle=True,
                               drop_last=len(train) > batch_size, **common)}
    if len(splits["val"]):
        out["val"] = DataLoader(ds(splits["val"], False), batch_size=1, shuffle=False, **common)
    return out


def estimate_pos_weight(loader, max_batches=20):
    pos = neg = 0.0
    for i, s in enumerate(loader):
        y = s["y_true"]
        pos += float(y.sum()); neg += float(y.numel() - y.sum())
        if i + 1 >= max_batches:
            break
    return neg / max(pos, 1.0)
