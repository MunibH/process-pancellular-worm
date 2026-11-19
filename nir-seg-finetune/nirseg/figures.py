"""Diagnostic figures (matplotlib; saved to PNG and closed). Model identity uses a fixed categorical order."""

import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "font.size": 10, "legend.frameon": False})


def _colors(names):
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(dict.fromkeys(names))}


def plot_history(hist, path, best_epoch=None):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    c = _colors(["train", "val"])
    for k in ("train", "val"):
        ax[0].plot(hist["epoch"], hist[f"{k}_loss"], color=c[k], lw=2, label=k)
        ax[1].plot(hist["epoch"], hist[f"{k}_dice"], color=c[k], lw=2, label=k)
    lr_cols = [col for col in hist if col.startswith("lr_")]
    lc = _colors(lr_cols)
    for col in lr_cols:
        ax[2].plot(hist["epoch"], hist[col], color=lc[col], lw=2, label=col[3:])
    ax[2].set_yscale("log")
    for a, t in zip(ax, ("loss (BCE + Dice)", "hard Dice @0.5 (padded frames)", "learning rate")):
        a.set_title(t, fontsize=10); a.set_xlabel("epoch"); a.legend()
        if best_epoch is not None and best_epoch >= 0:
            a.axvline(best_epoch, color=MUTED, ls="--", lw=1)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_by_recording(by_rec, path, metric="dice_clean", title=None):
    """One row per recording, one dot per model (recording is the unit of replication)."""
    recs = sorted(by_rec["dataset"].unique())
    models = list(dict.fromkeys(by_rec["model"]))
    c = _colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(recs) + 1.6), sharey=True)
    for ax, (m, lab) in zip(axes, ((metric, f"{metric} (higher = better)"),
                                   ("failure", "failure rate (lower = better)"))):
        for k, model in enumerate(models):
            sub = by_rec[by_rec["model"] == model].set_index("dataset").reindex(recs)
            y = np.arange(len(recs)) + (k - (len(models) - 1) / 2) * 0.18
            ax.scatter(sub[m], y, s=40, color=c[model], edgecolor="white", lw=1.5,
                       label=model, zorder=3)
        ax.set_xlabel(lab)
    axes[0].set_yticks(np.arange(len(recs)))
    axes[0].set_yticklabels([r.replace("_condition-", "\n").replace("date-", "") for r in recs],
                            fontsize=7)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models))
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_thresholds(th, chosen, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    c = _colors(th.columns)
    for m in th.columns:
        ax.plot(th.index, th[m], color=c[m], lw=2, label=m)
        i = th[m].idxmax()
        ax.plot([i], [th[m].max()], "o", color=c[m], ms=8, mec="white", mew=2)
    ax.axvline(chosen, color=MUTED, ls="--", lw=1)
    ax.set_xlabel("probability threshold"); ax.set_ylabel("mean Dice")
    ax.set_title("Dice vs threshold (dot = best; dashed = used)", fontsize=10)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_paired(pf, reference, path, metric="dice_clean"):
    others = [m for m in dict.fromkeys(pf["model"]) if m != reference]
    c = _colors(dict.fromkeys(pf["model"]))
    fig, axes = plt.subplots(1, len(others), figsize=(4.4 * len(others), 4.2), squeeze=False)
    ref = pf[pf["model"] == reference].set_index("sample_id")[metric]
    for ax, m in zip(axes[0], others):
        oth = pf[pf["model"] == m].set_index("sample_id")[metric].reindex(ref.index)
        ax.scatter(ref, oth, s=12, color=c[m], alpha=0.6, edgecolor="none")
        lo = float(np.nanmin([ref.min(), oth.min(), 0.5]))
        ax.plot([lo, 1], [lo, 1], color=MUTED, lw=1)
        ax.set_xlabel(f"{reference} {metric}"); ax.set_ylabel(f"{m} {metric}")
        n_up, n_dn = int((oth > ref).sum()), int((oth < ref).sum())
        ax.set_title(f"per frame: {n_up} better, {n_dn} worse", fontsize=10)
        ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def prediction_gallery(sel, rows, weights_path, device, preprocess, threshold, path, title=""):
    """Image with GT (orange) and prediction (blue) outlines for the selected frames."""
    from .data import read_gray
    from .model import load_unet, predict_proba
    if not len(sel):
        return
    model = load_unet(weights_path, device)
    lookup = rows.set_index("sample_id")
    ncol = 4
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.6, nrow * 2.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, sel.itertuples()):
        row = lookup.loc[r.sample_id]
        img = read_gray(row["image_path"])
        gt = read_gray(row["mask_path"]) > 127
        pred = predict_proba(model, img, device, preprocess) > threshold
        ax.imshow(img, cmap="gray")
        if gt.any():
            ax.contour(gt, levels=[0.5], colors=[SERIES[1]], linewidths=1.2)
        if pred.any():
            ax.contour(pred, levels=[0.5], colors=[SERIES[0]], linewidths=1.2)
        ax.set_title(f"{r.dataset[5:13]}..{r.dataset[-7:]} f{r.frame}\n"
                     f"dice_clean {r.dice_clean:.2f}  ncomp {r.n_components}", fontsize=8)
    fig.suptitle(f"{title}   (orange = label, blue = prediction)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def plot_video_qc(df, path, title=""):
    models = list(dict.fromkeys(df["model"]))
    c = _colors(models)
    panels = [("area_clean", "worm area (px)"), ("skel_px", "skeleton length (px)"),
              ("largest_frac", "largest comp. / fg"), ("iou_prev", "IoU with prev. frame")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.0 * len(panels)), sharex=True)
    for ax, (col, lab) in zip(axes, panels):
        for m in models:
            g = df[df["model"] == m]
            ax.plot(g["frame"], g[col], color=c[m], lw=1, label=m)
            bad = g[g["any_flag"]]
            ax.plot(bad["frame"], bad[col], "o", ms=3, color=c[m], alpha=0.8)
        ax.set_ylabel(lab, fontsize=9)
    axes[0].legend(ncol=len(models), loc="lower left", bbox_to_anchor=(0, 1.0))
    axes[-1].set_xlabel("frame (dots = flagged)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
