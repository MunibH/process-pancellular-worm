"""``g5ht``: one command line for every processing step.

    g5ht stage1   [--nd2 X | --section STAGE1] [--steps 1 2 ..] [--force] [--set k=v]
    g5ht stage2   [...] [--steps 8 9 10 11] [--reg-preset auto]
    g5ht register --nd2 X [--start A --end B] [--preset P] [--force]      (step 11 only, chunkable)
    g5ht presets  [--section STAGE2]                                      (elastix presets + benchmark selections)
    g5ht wholistic [--nd2 X | --section WHOLISTIC] [--preset auto] [-- extra wholistic_g5ht args]
    g5ht zarr     [...] [--reg-type registered_finetuned] [--force]
    g5ht metadata [...]                                                   (write <ds>/metadata.json)
    g5ht nir run|orient-check|flip|pumps|recompute-locomotion [...]
    g5ht roi export|build|quantify|check [...]
    g5ht encounter show|suggest|set|accept [...]
    g5ht preprocess [...] [--stages extract,signal] [--set k=v] [--reg-type ..] [--tag ..] [--force]
    g5ht studio   --nd2 X                                                 (Preprocess Studio, Dash)
    g5ht validate [...] [--movies-only]
    g5ht status   [--out status.csv]
    g5ht benchmark ...                                                    (registration benchmark chain)
    g5ht slurm <step> [...]                                               (submit any step as an array)

Dataset selection (``--nd2`` may repeat; ``--section`` reads datasets.txt) is shared by every
per-dataset command. Implementations are imported lazily so ``g5ht --help`` stays fast.
"""
from __future__ import annotations

import argparse
import sys
import traceback

from .common.datasets import Dataset, parse_datasets
from .common.paths import DATASETS_TXT


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _dataset_args(p, default_section=None):
    g = p.add_argument_group("datasets")
    g.add_argument("--nd2", action="append", help="dataset .nd2 path / dir / name (repeatable)")
    g.add_argument("--section", default=default_section, help=f"datasets.txt section (default {default_section})")
    g.add_argument("--datasets", default=str(DATASETS_TXT), help="registry file")
    return p


def _datasets(args) -> list[Dataset]:
    if getattr(args, "nd2", None):
        return [Dataset.from_path(p) for p in args.nd2]
    section = getattr(args, "section", None)
    if not section:
        raise SystemExit("give --nd2 PATH or --section NAME")
    paths = parse_datasets(args.datasets, section)
    if not paths:
        raise SystemExit(f"no existing datasets under '# {section}' in {args.datasets}")
    return [Dataset(p) for p in paths]


def _for_each(args, fn) -> int:
    """Run ``fn(ds)`` for every selected dataset; keep going on errors; non-zero exit if any failed."""
    failed = []
    dss = _datasets(args)
    for i, ds in enumerate(dss):
        print(f"\n{'=' * 80}\n[{i + 1}/{len(dss)}] {ds.name}\n{'=' * 80}", flush=True)
        try:
            rc = fn(ds)
            if rc not in (None, 0, True):
                failed.append(ds.name)
        except Exception:
            traceback.print_exc()
            failed.append(ds.name)
    if failed:
        print(f"\nFAILED ({len(failed)}): " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def _cfg(args, ds):
    from .config import load_config, parse_set

    return load_config(ds, parse_set(getattr(args, "set", None)))


def _set_arg(p):
    p.add_argument("--set", action="append", metavar="FIELD=VALUE", help="override a PipelineConfig field")
    return p


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def cmd_stage1(args):
    from .confocal import stage1

    return _for_each(args, lambda ds: stage1.run(ds, steps=args.steps, force=args.force, cfg=_cfg(args, ds)))


def cmd_stage2(args):
    from .confocal import stage2

    def go(ds):
        cfg = _cfg(args, ds)
        if args.reg_preset:
            cfg.reg_preset = args.reg_preset
        return stage2.run(ds, steps=args.steps, force=args.force, cfg=cfg)

    return _for_each(args, go)


def cmd_register(args):
    from .confocal import register

    def go(ds):
        cfg = _cfg(args, ds)
        if args.preset:
            cfg.reg_preset = args.preset
        return register.run(ds, cfg, start=args.start, end=args.end, force=args.force)

    return _for_each(args, go)


def cmd_presets(args):
    from .registration import presets_report

    print(presets_report([ds.nd2 for ds in _datasets(args)] if (args.nd2 or args.section) else []))
    return 0


def cmd_wholistic(args):
    from . import wholistic

    extra = list(args.extra)
    return _for_each(args, lambda ds: wholistic.run(ds, preset=args.preset, gpu=args.gpu, extra=extra, dry_run=args.dry_run))


def cmd_zarr(args):
    from .export import tiff_to_zarr

    return _for_each(args, lambda ds: tiff_to_zarr.run(ds, reg_type=args.reg_type, force=args.force))


def cmd_metadata(args):
    from .confocal import metadata

    return _for_each(args, lambda ds: metadata.write(ds))


def cmd_nir(args):
    from .nir import pipeline as nirp

    if args.nir_cmd == "run":
        return _for_each(args, lambda ds: nirp.run(ds, cfg=_cfg(args, ds), force=args.force, max_frames=args.max_frames))
    if args.nir_cmd == "orient-check":
        from .nir import orient_check

        return _for_each(args, lambda ds: orient_check.run(ds, cfg=_cfg(args, ds), apply=not args.no_apply))
    if args.nir_cmd == "flip":
        from .nir import orient_check

        return _for_each(args, lambda ds: orient_check.apply_manual(ds, csv_path=args.from_csv, frames=args.frames))
    if args.nir_cmd == "pumps":
        from .nir import pumping

        return _for_each(args, lambda ds: pumping.run(ds, force=args.force))
    if args.nir_cmd == "recompute-locomotion":
        from .nir import locomotion

        return _for_each(args, lambda ds: locomotion.recompute(ds, cfg=_cfg(args, ds), dry_run=args.dry_run, force=args.force))
    raise SystemExit(f"unknown nir command {args.nir_cmd}")


def cmd_roi(args):
    from .export import roi

    fn = {"export": lambda ds: roi.export_fixed_png(ds, force=args.force),
          "build": lambda ds: roi.build_roi_tif(ds, force=args.force),
          "quantify": lambda ds: roi.quantify(ds, reg_type=args.reg_type, tag=args.tag),
          "check": lambda ds: roi.check(ds)}[args.roi_cmd]
    return _for_each(args, fn)


def cmd_encounter(args):
    from .preproc import annotate

    if args.enc_cmd == "show":
        return _for_each(args, lambda ds: annotate.show(ds))
    if args.enc_cmd == "suggest":
        return _for_each(args, lambda ds: annotate.suggest(ds))
    if args.enc_cmd == "set":
        return _for_each(args, lambda ds: annotate.set_encounter(ds, args.frame, note=args.note))
    if args.enc_cmd == "accept":
        return _for_each(args, lambda ds: annotate.accept_suggestion(ds))
    raise SystemExit(args.enc_cmd)


def cmd_preprocess(args):
    from .preproc import pipeline as pp

    stages = [s.strip() for s in args.stages.split(",")] if args.stages else None
    return _for_each(args, lambda ds: pp.run(ds, stages=stages, overrides=args.set, reg_type=args.reg_type, tag=args.tag,
                                             force=args.force, n_jobs=args.n_jobs, figures=not args.no_figures,
                                             save_params=args.save_params))


def cmd_studio(args):
    from .preproc.app import launch

    (ds,) = _datasets(args)
    return launch(ds, port=args.port, tag=args.tag)


def cmd_validate(args):
    from .qc import validate

    return _for_each(args, lambda ds: validate.run(ds, cfg=_cfg(args, ds), movies_only=args.movies_only, steps=args.steps))


def cmd_status(args):
    from .qc import status

    return status.main(out=args.out, root=args.root, sections=args.section, disk_usage=args.disk_usage)


def cmd_benchmark(args):
    from .registration import benchmark

    return benchmark.main(list(args.extra))


def cmd_slurm(args):
    from .slurm import launch

    if args.step == "list":
        launch.list_steps()
        return 0
    return launch.main(args)


# ---------------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(prog="g5ht", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = _set_arg(_dataset_args(sub.add_parser("stage1", help="confocal steps 1-7"), "STAGE1"))
    s.add_argument("--steps", nargs="+", type=int, help="subset of 1..7")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_stage1)

    s = _set_arg(_dataset_args(sub.add_parser("stage2", help="confocal steps 8-11"), "STAGE2"))
    s.add_argument("--steps", nargs="+", type=int, help="subset of 8..11")
    s.add_argument("--force", action="store_true")
    s.add_argument("--reg-preset", help="elastix preset for step 11 (default: config / $G5HT_REG_PRESET / auto)")
    s.set_defaults(fn=cmd_stage2)

    s = _set_arg(_dataset_args(sub.add_parser("register", help="step 11 (elastix) for a volume range"), "STAGE2"))
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int, help="exclusive; default all volumes")
    s.add_argument("--preset")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_register)

    s = _dataset_args(sub.add_parser("presets", help="elastix preset grammar + per-dataset benchmark selections"), None)
    s.set_defaults(fn=cmd_presets)

    s = _dataset_args(sub.add_parser("wholistic", help="WHOLISTIC fine-tuning (external env, GPU)"), "WHOLISTIC")
    s.add_argument("--preset", default="auto", choices=["auto", "recommended", "warped-mask", "legacy"])
    s.add_argument("--gpu", type=int, default=0)
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_wholistic)

    s = _dataset_args(sub.add_parser("zarr", help="registered TIFFs -> zarr"), "MAKE_ZARR")
    s.add_argument("--reg-type", default="registered_finetuned")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_zarr)

    s = _dataset_args(sub.add_parser("metadata", help="write <ds>/metadata.json"), "PREPROCESS")
    s.set_defaults(fn=cmd_metadata)

    s = sub.add_parser("nir", help="NIR behaviour pipeline")
    ns = s.add_subparsers(dest="nir_cmd", required=True)
    t = _set_arg(_dataset_args(ns.add_parser("run", help="sync, segment, spline, orient, check, locomotion, posture"), "NIR"))
    t.add_argument("--force", action="store_true")
    t.add_argument("--max-frames", type=int)
    t = _set_arg(_dataset_args(ns.add_parser("orient-check", help="DLC-vs-spline head/tail check (+ apply flips)"), "NIR"))
    t.add_argument("--no-apply", action="store_true", help="only write orient_check.csv/png")
    t = _dataset_args(ns.add_parser("flip", help="apply manual flips to nir_rez.h5"), None)
    t.add_argument("--from-csv", help="default <ds>/nir/orient_manual.csv")
    t.add_argument("--frames", nargs="+", type=int, help="explicit frames to flip")
    t = _dataset_args(ns.add_parser("pumps", help="automatic pumping detection -> nir/pumps_detected.csv"), "NIR")
    t.add_argument("--force", action="store_true")
    t = _set_arg(_dataset_args(ns.add_parser("recompute-locomotion", help="backfill locomotion/* (velocity fix)"), "PREPROCESS"))
    t.add_argument("--dry-run", action="store_true")
    t.add_argument("--force", action="store_true", help="recompute even if format_version is already 2")
    s.set_defaults(fn=cmd_nir)

    s = sub.add_parser("roi", help="labelme ROI tools")
    rs = s.add_subparsers(dest="roi_cmd", required=True)
    t = _dataset_args(rs.add_parser("export", help="fixed-frame RFP slices -> fixed_png/ for labelme"), "PREPROCESS")
    t.add_argument("--force", action="store_true")
    t = _dataset_args(rs.add_parser("build", help="labelme json -> roi.tif"), "PREPROCESS")
    t.add_argument("--force", action="store_true")
    t = _dataset_args(rs.add_parser("quantify", help="ROI traces from preprocessed.zarr"), "PREPROCESS")
    t.add_argument("--reg-type", default="registered_finetuned")
    t.add_argument("--tag", default="")
    t = _dataset_args(rs.add_parser("check", help="overlay ROIs on the fixed frame"), "PREPROCESS")
    s.set_defaults(fn=cmd_roi)

    s = sub.add_parser("encounter", help="food-encounter label (qc/encounter.json)")
    es = s.add_subparsers(dest="enc_cmd", required=True)
    _dataset_args(es.add_parser("show", help="all encounter labels and their sources"), "PREPROCESS")
    _dataset_args(es.add_parser("suggest", help="automatic changepoint suggestion"), "PREPROCESS")
    t = _dataset_args(es.add_parser("set", help="set the encounter volume"), None)
    t.add_argument("frame", type=int)
    t.add_argument("--note", default="")
    _dataset_args(es.add_parser("accept", help="accept the automatic suggestion"), "PREPROCESS")
    s.set_defaults(fn=cmd_encounter)

    s = _dataset_args(sub.add_parser("preprocess", help="extract + signal -> preprocess/"), "PREPROCESS")
    s.add_argument("--stages", help="comma list of extract,signal (default both)")
    s.add_argument("--set", action="append", metavar="K=V", help="PreprocParams override")
    s.add_argument("--reg-type", default=None)
    s.add_argument("--tag", default=None)
    s.add_argument("--force", action="store_true")
    s.add_argument("--n-jobs", type=int, default=None)
    s.add_argument("--no-figures", action="store_true")
    s.add_argument("--save-params", action="store_true")
    s.set_defaults(fn=cmd_preprocess)

    s = _dataset_args(sub.add_parser("studio", help="Preprocess Studio (Dash) for one dataset"), None)
    s.add_argument("--port", type=int, default=8050)
    s.add_argument("--tag", default="")
    s.set_defaults(fn=cmd_studio)

    s = _set_arg(_dataset_args(sub.add_parser("validate", help="QC figures/metrics/movies -> validation/"), "VALIDATE_REGISTRATION"))
    s.add_argument("--movies-only", action="store_true")
    s.add_argument("--steps", nargs="+", type=int, help="subset of validation steps 0..12")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("status", help="CSV of processing status for every recording")
    s.add_argument("--out", default="status.csv")
    s.add_argument("--root", default=None, help="data root (default $G5HT_DATA_ROOT)")
    s.add_argument("--section", action="append", help="limit to datasets.txt section(s)")
    s.add_argument("--disk-usage", action="store_true", help="also sum each dataset directory's size (slow)")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("benchmark", help="registration benchmark: `g5ht benchmark -- <subcommand> ...` (see registration/README)")
    s.set_defaults(fn=cmd_benchmark)

    from .slurm.launch import build_parser as slurm_parser

    s = slurm_parser(sub)
    s.set_defaults(fn=cmd_slurm)
    return p


def split_extra(argv):
    """Everything after the first standalone ``--`` is forwarded verbatim (``args.extra``)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv, extra = split_extra(argv)
    args = build_parser().parse_args(argv)
    args.extra = extra
    rc = args.fn(args)
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
