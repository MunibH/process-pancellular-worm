#!/usr/bin/env python
"""Preprocess registered g5ht recordings into clean per-voxel dR/R0 (g5ht_preproc).

Two stages:
    extract  heavy (~20 GB RAM, 10-20 min): registered zarr -> preprocess/extract.zarr
    signal   light (minutes): extract cache -> preprocess/preprocessed.zarr + preprocess/qc/

Run on a compute node (sbatch via batch/launch_preprocess_slurm.py, or srun), never on a login node.

Examples:
    # full run for one dataset
    uv run --no-sync python run_preprocess.py /orcd/data/.../worm001.nd2

    # after labelling the encounter / bad frames, re-run only stage B (minutes)
    uv run --no-sync python run_preprocess.py /orcd/data/.../worm001.nd2 --stages signal

    # try different parameters (also saved per dataset via --save-params)
    uv run --no-sync python run_preprocess.py worm001.nd2 --stages signal --set correction=regress lowpass_hz=0.5

    # every dataset in a datasets.txt section
    uv run --no-sync python run_preprocess.py --datasets-file ../g5ht-pipeline/datasets.txt --section PREPROCESS
"""
import argparse
import os
import sys
import traceback

import g5ht_preproc  # noqa: F401  (sets sys.path for g5ht_common / nir)
from g5ht_preproc import io
from g5ht_preproc.params import parse_overrides, resolve_params, save_dataset_params
from g5ht_preproc.pipeline import default_jobs, run

import utils


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('nd2_path', nargs='?', help='.nd2 path (or dataset OUT_DIR) to process')
    p.add_argument('--datasets-file', help='datasets.txt with "# SECTION" headers (batch mode)')
    p.add_argument('--section', default='PREPROCESS', help='section of --datasets-file')
    p.add_argument('--stages', default='extract,signal', help="comma list of 'extract','signal'")
    p.add_argument('--reg-type', default=None, help="registered zarr basename (default registered_finetuned)")
    p.add_argument('--tag', default=None, help="output folder suffix: preprocess_<tag>/ (env G5HT_TAG); use with --reg-type")
    p.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='parameter overrides')
    p.add_argument('--save-params', action='store_true',
                   help='persist the overrides into <OUT_DIR>/preprocess/params.json')
    p.add_argument('--force', action='store_true', help='rebuild the extract cache even if current')
    p.add_argument('--no-figures', action='store_true', help='skip QC figures/report')
    p.add_argument('--n-jobs', type=int, default=None, help='threads (default $SLURM_CPUS_PER_TASK or 8)')
    return p.parse_args()


def _run_one(target, args, overrides):
    print(f'=== {target} ===', flush=True)
    try:
        out_dir = io.out_dir_from(target)
        if args.save_params and overrides:
            path = save_dataset_params(out_dir, resolve_params(out_dir, overrides))
            print(f'saved parameters -> {path}')
        res = run(target, stages=[s.strip() for s in args.stages.split(',') if s.strip()],
                  overrides=overrides, n_jobs=args.n_jobs or default_jobs(), force=args.force,
                  figures=False if args.no_figures else None)
        print(f'PASS -> {io.preprocess_dir(out_dir)}')
        if res is not None:
            from g5ht_preproc.qc import qc_checks
            for s, m in qc_checks(res):
                print(f'  [{s}] {m}')
        return True
    except Exception:  # noqa: BLE001
        print('FAIL')
        traceback.print_exc()
        return False


def main():
    args = _parse_args()
    if getattr(args, 'tag', None):
        os.environ['G5HT_TAG'] = args.tag
    overrides = parse_overrides(args.set)
    if args.reg_type:
        overrides['reg_type'] = args.reg_type
    if args.datasets_file:
        targets = utils.parse_datasets(args.datasets_file, section=args.section)
    elif args.nd2_path:
        targets = [args.nd2_path]
    else:
        print('Provide an nd2_path or --datasets-file', file=sys.stderr)
        sys.exit(1)
    n_ok = sum(_run_one(t, args, overrides) for t in targets)
    print(f'{n_ok}/{len(targets)} datasets processed successfully')
    sys.exit(0 if n_ok == len(targets) else 1)


if __name__ == '__main__':
    main()
