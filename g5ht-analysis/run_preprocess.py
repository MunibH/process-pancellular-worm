#!/usr/bin/env python
"""CLI entry point for the voluseg-style ratiometric preprocessing pipeline (preprocess_steps/).

Usage:
    uv run --no-sync python run_preprocess.py <nd2_path> [--reg-type registered_finetuned] [--no-figures]
    uv run --no-sync python run_preprocess.py --datasets-file datasets.txt --section UNPROCESSED
    uv run --no-sync python run_preprocess.py --datasets-file ../g5ht-pipeline/datasets.txt --section PREPROCESS

    uv run --no-sync python run_preprocess.py /orcd/data/flavell/001/g5ht/DATA/20250220/date-20250220_strain-EXg5HT_41z_starved_worm007.nd2

Requirements:

    - Memory: 64G
    
"""
import argparse
import sys
import traceback

import preprocess_steps as ps
import utils


def _parse_args():
    """Parse the command line.

    Returns:
        argparse.Namespace
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('nd2_path', nargs='?', help='Path to a single .nd2 dataset to process')
    p.add_argument('--datasets-file', help='Text file with "# SECTION" headers listing nd2 paths (batch mode)')
    p.add_argument('--section', default='UNPROCESSED', help='Section header to read from --datasets-file')
    p.add_argument('--reg-type', default='registered_finetuned', help="Registered zarr basename (without '.zarr')")
    p.add_argument('--no-figures', action='store_true', help='Skip saving diagnostic figures')
    return p.parse_args()


def _run_one(nd2_path, reg_type, save_figures):
    """Preprocess one dataset, printing PASS/FAIL instead of raising.

    Args:
        nd2_path (str): path to the ``.nd2`` recording.
        reg_type (str): registered zarr basename, e.g. ``'registered_finetuned'``.
        save_figures (bool): whether to write diagnostic figures.

    Returns:
        bool: True on success.
    """
    print(f'=== {nd2_path} ===')
    try:
        _proc, dirs, summary = ps.run_all(nd2_path, reg_type=reg_type, save_figures=save_figures)
        print(f"PASS -> {dirs['root']}")
        print(summary)
        return True
    except Exception:
        print('FAIL')
        traceback.print_exc()
        return False


def main():
    """CLI entry point; exits non-zero if any dataset fails."""
    args = _parse_args()
    if args.datasets_file:
        paths = utils.parse_datasets(args.datasets_file, section=args.section)
    elif args.nd2_path:
        paths = [args.nd2_path]
    else:
        print('Provide either an nd2_path or --datasets-file', file=sys.stderr)
        sys.exit(1)

    n_ok = sum(_run_one(p, args.reg_type, not args.no_figures) for p in paths)
    print(f'{n_ok}/{len(paths)} datasets processed successfully')
    sys.exit(0 if n_ok == len(paths) else 1)


if __name__ == '__main__':
    main()
