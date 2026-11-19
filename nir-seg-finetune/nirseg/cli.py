"""`python -m nirseg <command>` - see README.md for the full workflow."""
import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

from . import paths


def _add_train_args(p):
    """Expose every FinetuneConfig field as --kebab-case flag."""
    from .train import FinetuneConfig
    p.add_argument("--config", help="JSON file of FinetuneConfig fields (flags override it)")
    for f in fields(FinetuneConfig):
        if f.name == "extra":
            continue
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif f.name.endswith("datasets"):
            p.add_argument(flag, nargs="+", default=None)
        elif f.name == "crop_size":
            p.add_argument(flag, nargs=2, type=int, default=None, metavar=("H", "W"))
        else:
            typ = {"int": int, "float": float}.get(str(f.type), None)
            typ = typ or (type(f.default) if f.default not in (None, "") else str)
            if "int | None" in str(f.type):
                typ = int
            p.add_argument(flag, type=typ, default=None)


def _train_cfg(a):
    from .train import FinetuneConfig
    kw = json.loads(Path(a.config).read_text()) if a.config else {}
    for f in fields(FinetuneConfig):
        v = getattr(a, f.name, None)
        if v is not None:
            kw[f.name] = tuple(v) if f.name == "crop_size" else v
    return FinetuneConfig(**kw)


def _weights(specs):
    if not specs:
        return {"pretrained": str(paths.PRETRAINED_WEIGHTS), "finetuned": str(paths.FINETUNED_WEIGHTS)}
    out = {}
    for s in specs:
        name, _, path = s.partition("=")
        if not path:
            name, path = Path(s).stem, s
        out[name] = path
    return out


def pd_ctx():
    import pandas as pd
    return pd.option_context("display.width", 200, "display.max_columns", None)


def main(argv=None):
    os.environ.setdefault("MPLBACKEND", "Agg")
    ap = argparse.ArgumentParser(prog="nirseg", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="1. frames from .h5 -> PNGs for SAM")
    p.add_argument("--dataset", required=True)
    p.add_argument("--h5", help="default: <DATA_DIR>/<date>/<dataset>.h5")
    p.add_argument("--n", type=int, default=100, help="number of frames (uniform / random)")
    p.add_argument("--mode", choices=["uniform", "random"], default="uniform")
    p.add_argument("--frames", type=int, nargs="+", help="explicit frame indices")
    p.add_argument("--frames-csv", help="CSV with a 'frame' column (e.g. video-qc hard_frames.csv)")
    p.add_argument("--max-frames", type=int, help="random subset of --frames-csv")
    p.add_argument("--out", default=str(paths.RAW_FRAMES_DIR))
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("sam", help="2. SAM + worm filter -> labelme JSON (needs segment_anything)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--raw-root", default=str(paths.RAW_FRAMES_DIR))
    p.add_argument("--label-root", default=str(paths.LABEL_ROOT))
    p.add_argument("--checkpoint", default=str(paths.SAM_CHECKPOINT))
    p.add_argument("--overwrite", action="store_true", help="replace existing JSONs (hand edits!)")
    p.add_argument("--no-previews", action="store_true")

    p = sub.add_parser("status", help="per-recording progress: extracted / SAM / reviewed / curated")
    p.add_argument("--label-root", default=str(paths.LABEL_ROOT))
    p.add_argument("--raw-root", default=str(paths.RAW_FRAMES_DIR))
    p.add_argument("--curated-dir", default=str(paths.CURATED_DIR))

    p = sub.add_parser("export-labels", help="zip SAM labels for labelme on a local machine")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--label-root", default=str(paths.LABEL_ROOT))
    p.add_argument("--all", action="store_true", help="every frame, not only unreviewed ones")
    p.add_argument("--user", default=os.environ.get("USER", "user"))
    p.add_argument("--host", default="orcd-login.mit.edu")

    p = sub.add_parser("import-labels", help="copy cleaned labelme JSONs (zip or dir) back")
    p.add_argument("src")
    p.add_argument("--label-root", default=str(paths.LABEL_ROOT))
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("build", help="3. labelme dirs -> curated images/masks/manifest + QC")
    p.add_argument("--label-root", default=str(paths.LABEL_ROOT))
    p.add_argument("--out", default=str(paths.CURATED_DIR))
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--keep-flagged", action="store_true", help="keep empty/mismatched samples")
    p.add_argument("--no-sheets", action="store_true", help="skip QC contact sheets")

    p = sub.add_parser("train", help="4. finetune (writes a new run dir)")
    _add_train_args(p)

    p = sub.add_parser("validate", help="5. score weight files on labelled frames")
    p.add_argument("--weights", nargs="+", metavar="NAME=PATH",
                   help="default: pretrained=..0310.pt finetuned=.._FINETUNED.pt")
    p.add_argument("--curated-dir", default=str(paths.CURATED_DIR))
    p.add_argument("--run", help="run dir: use its split.json (and its weights as 'run')")
    p.add_argument("--part", default="val", choices=["train", "val", "test"])
    p.add_argument("--datasets", nargs="+", help="restrict to these recordings")
    p.add_argument("--max-frames-per-dataset", type=int)
    p.add_argument("--out", help="default: <run>/validation/<part> or runs/validate_<ts>")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--reference", help="model name deltas are computed against (default: first)")
    p.add_argument("--device")

    p = sub.add_parser("cv", help="6. leave-one-recording-out CV (one fold per call)")
    _add_train_args(p)
    p.add_argument("--cv-dir", required=False)
    p.add_argument("--fold", type=int, help="default: $SLURM_ARRAY_TASK_ID")
    p.add_argument("--list", action="store_true", help="print fold -> recording and exit")

    p = sub.add_parser("cv-summary", help="collect finished LORO folds")
    p.add_argument("cv_dir")

    p = sub.add_parser("video-qc", help="7. label-free QC on a recording; finds hard frames")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset")
    g.add_argument("--h5")
    p.add_argument("--weights", nargs="+", metavar="NAME=PATH")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--n", type=int, help="n uniformly spaced frames instead of start:stop:step")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-gap", type=int, default=50, help="min frames between hard frames")
    p.add_argument("--out")
    p.add_argument("--device")

    p = sub.add_parser("diagnose", help="weights x normalization modes on a few frames")
    p.add_argument("--weights", default=str(paths.PRETRAINED_WEIGHTS))
    p.add_argument("--curated-dir", default=str(paths.CURATED_DIR))
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--out", default="diagnose_preprocessing.png")

    a = ap.parse_args(argv)
    import time
    ts = time.strftime("%Y%m%d-%H%M%S")

    if a.cmd == "extract":
        from .extract import existing_frames, extract_frames, frames_from_csv, select_frames
        if a.frames_csv:
            frames, src = frames_from_csv(a.frames_csv, max_frames=a.max_frames), "csv"
        elif a.frames:
            frames, src = sorted(set(a.frames)), "manual"
        else:
            skip = existing_frames(a.dataset, a.out, paths.LABEL_ROOT)
            frames, src = select_frames(a.dataset, a.mode, a.n, skip=skip, h5_path=a.h5), a.mode
        extract_frames(a.dataset, a.out, frames=frames, h5_path=a.h5, overwrite=a.overwrite,
                       source=src)

    elif a.cmd == "status":
        from .handoff import label_status
        from .splits import load_splits
        with pd_ctx():
            print(label_status(a.label_root, a.raw_root, a.curated_dir,
                               splits=load_splits(Path(a.label_root) / "_splits.json")).to_string())

    elif a.cmd == "export-labels":
        from .handoff import export_for_labelme, transfer_commands
        z = export_for_labelme(a.datasets, a.label_root, only_pending=not a.all)
        print(transfer_commands(z, a.user, a.host))

    elif a.cmd == "import-labels":
        from .handoff import import_from_labelme
        import_from_labelme(a.src, a.label_root, dry_run=a.dry_run)

    elif a.cmd == "sam":
        from .sam_label import label_dataset
        label_dataset(a.dataset, a.raw_root, a.label_root, a.checkpoint,
                      overwrite=a.overwrite, previews=not a.no_previews)

    elif a.cmd == "build":
        from .build import build_dataset
        build_dataset(a.label_root, a.out, a.datasets, a.keep_flagged, sheets=not a.no_sheets)

    elif a.cmd == "train":
        from .train import finetune
        finetune(_train_cfg(a))

    elif a.cmd == "validate":
        from .build import load_manifest
        from .validate import run_validation
        weights = _weights(a.weights)
        man = load_manifest(a.curated_dir)
        if a.run:
            run = Path(a.run)
            split = json.loads((run / "split.json").read_text())
            man = man[man["sample_id"].isin(split[a.part]["sample_ids"])]
            if not a.weights:
                cfg = json.loads((run / "config.json").read_text())
                weights = {"init": cfg["init_weights"], "run": str(run / "weights.pt")}
        if a.datasets:
            man = man[man["dataset"].isin(a.datasets)]
        if a.max_frames_per_dataset:
            man = man.groupby("dataset", group_keys=False).head(a.max_frames_per_dataset)
        if not len(man):
            sys.exit("no frames selected")
        if not a.run:
            print("NOTE: no --run given -> scoring every selected frame, including any that a "
                  "model was trained on; per-recording numbers for training recordings are optimistic.")
        out = a.out or (Path(a.run) / "validation" / a.part if a.run else paths.RUNS_DIR / f"validate_{ts}")
        run_validation(weights, man, out, device=a.device, threshold=a.threshold, reference=a.reference)

    elif a.cmd == "cv":
        from .cv import fold_recordings, run_fold
        cfg = _train_cfg(a)
        recs = fold_recordings(cfg)
        if a.list:
            for i, r in enumerate(recs):
                print(i, r)
            return
        fold = a.fold if a.fold is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
        if fold is None or not a.cv_dir:
            sys.exit("need --cv-dir and --fold (or SLURM_ARRAY_TASK_ID); --list shows folds")
        run_fold(cfg, a.cv_dir, int(fold))

    elif a.cmd == "cv-summary":
        from .cv import summarize
        summarize(a.cv_dir)

    elif a.cmd == "video-qc":
        from .video_qc import video_qc
        h5 = a.h5 or paths.h5_for_dataset(a.dataset)
        out = a.out or paths.RUNS_DIR / f"video_qc_{Path(h5).stem}_{ts}"
        video_qc(h5, _weights(a.weights), out, a.start, a.stop, a.step, a.n,
                 device=a.device, threshold=a.threshold, min_gap=a.min_gap)

    elif a.cmd == "diagnose":
        from .build import load_manifest
        from .diagnose import diagnose
        diagnose(a.weights, load_manifest(a.curated_dir), a.out, n_frames=a.n)


if __name__ == "__main__":
    main()
