"""Leave-one-recording-out (LORO) cross-validation of the finetuning recipe.

For each recording R: finetune on the others (inner val = recordings drawn from the
rest, used only for epoch selection), then score init vs finetuned weights on R.
This estimates how the recipe does on a *new* recording, the case that matters when
the pipeline runs on fresh data. One fold per Slurm array task:

    sbatch --array=0-9 slurm/cv.sh <cv_dir>        # then: nirseg cv-summary <cv_dir>
"""
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .build import load_manifest
from .train import FinetuneConfig, finetune


def fold_recordings(cfg: FinetuneConfig):
    man = load_manifest(cfg.curated_dir)
    if cfg.datasets:
        man = man[man["dataset"].isin(cfg.datasets)]
    return sorted(man["dataset"].unique())


def run_fold(cfg: FinetuneConfig, cv_dir, fold):
    recs = fold_recordings(cfg)
    held = recs[fold] if isinstance(fold, int) else fold
    fcfg = replace(cfg, test_datasets=[held], val_datasets=None,
                   out_dir=str(Path(cv_dir) / f"fold_{held}"))
    print(f"=== LORO fold {recs.index(held)}/{len(recs)}: held out {held}")
    return finetune(fcfg)


def summarize(cv_dir):
    cv_dir = Path(cv_dir)
    rows = []
    for f in sorted(cv_dir.glob("fold_*/validation/test/by_recording.csv")):
        rows.append(pd.read_csv(f))
    if not rows:
        raise FileNotFoundError(f"no finished folds under {cv_dir}")
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(cv_dir / "cv_by_recording.csv", index=False)
    piv = df.pivot(index="dataset", columns="model", values=["dice_clean", "centerline_dist_px", "failure"])
    piv.columns = [f"{m}:{k}" for k, m in piv.columns]
    if {"init:dice_clean", "finetuned:dice_clean"} <= set(piv.columns):
        piv["delta_dice_clean"] = piv["finetuned:dice_clean"] - piv["init:dice_clean"]
    piv.to_csv(cv_dir / "cv_summary.csv")
    overall = df.groupby("model")[["dice", "dice_clean", "boundary_f1", "centerline_dist_px",
                                   "failure"]].mean()
    overall.to_csv(cv_dir / "cv_overall.csv")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.precision", 4):
        print(piv.to_string())
        print("\nrecording-averaged:\n" + overall.to_string())
    from .figures import plot_by_recording
    plot_by_recording(df, cv_dir / "cv_by_recording.png",
                      title="LORO CV: each recording scored by a model that never saw it")
    (cv_dir / "cv_folds.json").write_text(json.dumps(sorted(df["dataset"].unique().tolist())))
    return piv, overall
