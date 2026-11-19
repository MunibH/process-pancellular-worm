"""Step 4 - finetune the pretrained NIR UNet on the curated dataset.

Replaces segment/finetune_nir_segment.py + segment/train_nir_segment.py. Same recipe
(BN frozen, encoder LR 10x below decoder, BCE+Dice, ReduceLROnPlateau) with these changes:
  * train/val split is by recording (see data.split_by_recording); optional held-out
    test recordings that are never used for model selection
  * best epoch chosen on val hard-Dice (configurable), not val loss
  * BN freezing is explicit (re-applied after every model.train()), no monkeypatching
  * normalization happens on the full frame before padding/cropping, as at inference
  * output goes to a fresh run directory; never overwrites the pipeline's weights
  * after training, `validate.run_validation` compares init vs finetuned weights on the
    val (and test) recordings through the pipeline's inference path

Run directory:
  config.json  split.json  history.csv  curves.png  weights.pt (+ weights.json)
  checkpoint.pt  tb/  validation/{val,test}/...
"""
import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import paths
from .build import load_manifest
from .data import estimate_pos_weight, make_loaders, split_by_recording
from .losses import BCEDiceLoss, hard_dice
from .model import load_unet, pick_device, save_weights


@dataclass
class FinetuneConfig:
    curated_dir: str = str(paths.CURATED_DIR)
    init_weights: str = str(paths.PRETRAINED_WEIGHTS)
    out_dir: str = ""                       # default: runs/<timestamp>
    datasets: list | None = None            # restrict to these recordings (None = all)
    val_datasets: list | None = None        # explicit validation recordings
    test_datasets: list | None = None       # held out entirely (reported, never selected on)
    val_frac: float = 0.2                   # if val_datasets is None
    split_mode: str = "recording"           # 'recording' | 'random' (legacy, leaky)
    preprocess: str = "zscore"              # must match the pipeline (z-score per frame)
    epochs: int = 30
    batch_size: int = 1                     # full 732x968 frames
    crop_size: tuple | None = None          # e.g. (352, 352), multiples of 16
    lr_encoder: float = 2e-6
    lr_decoder: float = 2e-5
    weight_decay: float = 1e-5
    freeze_bn: bool = True
    freeze_encoder: bool = False
    augment: bool = True
    dice_loss: bool = True
    auto_pos_weight: bool = False
    select_on: str = "dice"                 # 'dice' | 'loss'
    checkpoint_freq: int = 5
    num_workers: int = 4
    seed: int = 42
    device: str | None = None
    max_frames_per_dataset: int | None = None   # subsample (smoke tests)
    validate_after: bool = True
    threshold: float = 0.5
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def _param_groups(model, cfg):
    if cfg.freeze_bn:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                for p in m.parameters():
                    p.requires_grad_(False)
    if cfg.freeze_encoder:
        for m in model.encoder_modules():
            for p in m.parameters():
                p.requires_grad_(False)
    enc = [p for m in model.encoder_modules() for p in m.parameters() if p.requires_grad]
    dec = [p for m in model.decoder_modules() for p in m.parameters() if p.requires_grad]
    groups = []
    if enc:
        groups.append({"params": enc, "lr": cfg.lr_encoder, "name": "encoder"})
    if dec:
        groups.append({"params": dec, "lr": cfg.lr_decoder, "name": "decoder"})
    if not groups:
        raise ValueError("nothing to train (everything frozen)")
    return groups, sum(p.numel() for p in enc), sum(p.numel() for p in dec)


def _run_epoch(model, loader, f_loss, device, optimizer=None, freeze_bn=True):
    train = optimizer is not None
    model.train(train)
    if train and freeze_bn:
        _set_bn_eval(model)
    tot_loss = tot_dice = n = 0
    with torch.set_grad_enabled(train):
        for s in loader:
            x = s["x"].to(device, non_blocking=True)
            y = s["y_true"].to(device, non_blocking=True)
            logits = model(x)
            loss = f_loss(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            b = x.size(0)
            tot_loss += loss.item() * b
            tot_dice += float(hard_dice(logits, y)) * b
            n += b
    return tot_loss / max(n, 1), tot_dice / max(n, 1)


def _subsample(man, k, seed):
    if not k:
        return man
    rng = np.random.default_rng(seed)
    keep = [i for _, ix in man.groupby("dataset").indices.items()
            for i in rng.choice(ix, size=min(k, len(ix)), replace=False)]
    return man.loc[sorted(keep)].reset_index(drop=True)


def finetune(cfg: FinetuneConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out = Path(cfg.out_dir or paths.RUNS_DIR / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    cfg.out_dir = str(out)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    device = pick_device(cfg.device)
    print(f"run dir: {out}\ndevice : {device}")

    # ---------------------------------------------------------------- data
    man = load_manifest(cfg.curated_dir)
    if cfg.datasets:
        man = man[man["dataset"].isin(cfg.datasets)].reset_index(drop=True)
    man = _subsample(man, cfg.max_frames_per_dataset, cfg.seed)
    splits = split_by_recording(man, cfg.val_datasets, cfg.test_datasets, cfg.val_frac,
                                cfg.seed, cfg.split_mode)
    split_info = {k: {"datasets": sorted(man.iloc[v]["dataset"].unique().tolist()),
                      "n_frames": int(len(v)),
                      "sample_ids": man.iloc[v]["sample_id"].tolist()} for k, v in splits.items()}
    (out / "split.json").write_text(json.dumps(split_info, indent=2))
    for k in ("train", "val", "test"):
        print(f"  {k:5s}: {split_info[k]['n_frames']:4d} frames  {split_info[k]['datasets']}")
    loaders = make_loaders(man, splits, cfg.preprocess, cfg.batch_size, cfg.crop_size,
                           cfg.augment, cfg.num_workers, cfg.seed)

    # --------------------------------------------------------------- model
    model = load_unet(cfg.init_weights, device)
    groups, n_enc, n_dec = _param_groups(model, cfg)
    print(f"init   : {cfg.init_weights}\ntrainable: encoder {n_enc:,}  decoder {n_dec:,}"
          f"  (BN frozen={cfg.freeze_bn}, encoder frozen={cfg.freeze_encoder})")
    optimizer = torch.optim.Adam(groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7)

    pos_weight = estimate_pos_weight(loaders["train"]) if cfg.auto_pos_weight else None
    f_loss = (BCEDiceLoss(pos_weight=pos_weight) if cfg.dice_loss else
              nn.BCEWithLogitsLoss(pos_weight=None if pos_weight is None else torch.tensor([pos_weight])))
    f_loss = f_loss.to(device)

    has_val = "val" in loaders
    if has_val:
        l0, d0 = _run_epoch(model, loaders["val"], f_loss, device)
        print(f"init weights on val: loss {l0:.4f}  dice {d0:.4f}")
        if d0 < 0.5:
            print("  WARNING: pretrained weights score < 0.5 Dice -> preprocessing mismatch? "
                  "(`nirseg diagnose`)")

    # --------------------------------------------------------------- train
    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))
    except Exception:
        pass
    history, best_score, best_state, best_epoch = [], -np.inf, copy.deepcopy(model.state_dict()), -1
    t0 = time.time()
    for ep in range(cfg.epochs):
        tl, td = _run_epoch(model, loaders["train"], f_loss, device, optimizer, cfg.freeze_bn)
        vl, vd = _run_epoch(model, loaders["val"], f_loss, device) if has_val else (np.nan, np.nan)
        scheduler.step(vl if has_val else tl)
        lrs = {g.get("name", i): g["lr"] for i, g in enumerate(optimizer.param_groups)}
        history.append({"epoch": ep, "train_loss": tl, "val_loss": vl, "train_dice": td,
                        "val_dice": vd, **{f"lr_{k}": v for k, v in lrs.items()}})
        score = (vd if cfg.select_on == "dice" else -vl) if has_val else ep
        if score > best_score:
            best_score, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), ep
        if tb:
            for k, v in history[-1].items():
                if k != "epoch":
                    tb.add_scalar(k, v, ep)
        print(f"epoch {ep:3d}  train loss {tl:.4f} dice {td:.4f} | val loss {vl:.4f} dice {vd:.4f}"
              f"{'  *' if best_epoch == ep else ''}  ({time.time() - t0:.0f}s)", flush=True)
        if cfg.checkpoint_freq and (ep + 1) % cfg.checkpoint_freq == 0:
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict()}, out / "checkpoint.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    if tb:
        tb.close()

    # ---------------------------------------------------------------- save
    weights = save_weights(best_state, out / "weights.pt", meta={
        "init_weights": cfg.init_weights, "preprocess": cfg.preprocess,
        "best_epoch": best_epoch, "select_on": cfg.select_on,
        "train_datasets": split_info["train"]["datasets"],
        "val_datasets": split_info["val"]["datasets"],
        "test_datasets": split_info["test"]["datasets"],
        "n_train_frames": split_info["train"]["n_frames"],
        "config": asdict(cfg)})
    print(f"best epoch {best_epoch} -> {weights}")

    from .figures import plot_history
    plot_history(pd.DataFrame(history), out / "curves.png", best_epoch=best_epoch)

    summary = {"run_dir": str(out), "weights": str(weights), "best_epoch": best_epoch}
    if cfg.validate_after:
        from .validate import run_validation
        model_set = {"init": cfg.init_weights, "finetuned": str(weights)}
        for part in ("val", "test"):
            if len(splits[part]):
                res = run_validation(model_set, man.iloc[splits[part]], out / "validation" / part,
                                     device=device, preprocess=cfg.preprocess,
                                     threshold=cfg.threshold, reference="init")
                summary[part] = res["overall"].to_dict(orient="index")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
