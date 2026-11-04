"""Copy the caches, figures and movies of the old ``g5ht-analysis`` checkout into this project (one-time import).

    g5ht-analysis import-caches [--src DIR] [--dry-run] [--only STUDY ...]

Mapping (old -> new):
    notebooks/norm_decode_cache/<worm>.npz   -> cache/worms/              (per-worm tables, registry names)
    notebooks/norm_decode_cache/<other>      -> cache/normalization/      (fit / coupling results)
    notebooks/spatiotemporal_cache           -> cache/spatiotemporal/
    notebooks/kernel_cache                   -> cache/kernel/
    notebooks/space_info_cache               -> cache/space_info/         (orphaned worm_states_*.npz skipped)
    notebooks/state_glm_cache                -> cache/state_glm/
    notebooks/rev_glm_cache                  -> cache/rev_glm/
    notebooks/flow_cache                     -> cache/flow/               (~6.8 GB)
    notebooks/neural_pde_cache               -> cache/neural_pde/
    notebooks/story_cache                    -> cache/story/
    benchmarks/                              -> cache/artifacts/benchmarks/
    movies/flow                              -> movies/flow/
    figures/presentation, figures/story      -> figures/presentation, figures/story
Files already present with the same size and mtime are skipped; counts are verified afterwards.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

from .common.paths import CACHE_ROOT, FIG_ROOT, MOVIE_ROOT, REPO_ROOT
from .common.registry import ALL

NORM = "notebooks/norm_decode_cache"


def _worm_npz(f):
    return f.endswith(".npz") and f[:-4] in ALL


def mappings(src: str) -> dict:
    """study -> list of (src_dir, dst_dir, filter(fname) -> bool)."""
    nb = os.path.join(src, "notebooks")
    return {
        "worms": [(os.path.join(src, NORM), CACHE_ROOT / "worms", _worm_npz)],
        "normalization": [(os.path.join(src, NORM), CACHE_ROOT / "normalization", lambda f: not _worm_npz(f))],
        "spatiotemporal": [(os.path.join(nb, "spatiotemporal_cache"), CACHE_ROOT / "spatiotemporal", None)],
        "kernel": [(os.path.join(nb, "kernel_cache"), CACHE_ROOT / "kernel", None)],
        "space_info": [(os.path.join(nb, "space_info_cache"), CACHE_ROOT / "space_info",
                        lambda f: not f.startswith("worm_states_"))],
        "state_glm": [(os.path.join(nb, "state_glm_cache"), CACHE_ROOT / "state_glm", None)],
        "rev_glm": [(os.path.join(nb, "rev_glm_cache"), CACHE_ROOT / "rev_glm", None)],
        "flow": [(os.path.join(nb, "flow_cache"), CACHE_ROOT / "flow", None)],
        "neural_pde": [(os.path.join(nb, "neural_pde_cache"), CACHE_ROOT / "neural_pde", None)],
        "story": [(os.path.join(nb, "story_cache"), CACHE_ROOT / "story", None)],
        "artifacts": [(os.path.join(src, "benchmarks"), CACHE_ROOT / "artifacts" / "benchmarks", None)],
        "movies": [(os.path.join(src, "movies", "flow"), MOVIE_ROOT / "flow", None)],
        "figures": [(os.path.join(src, "figures", "presentation"), FIG_ROOT / "presentation", None),
                    (os.path.join(src, "figures", "story"), FIG_ROOT / "story", None)],
    }


def _walk(src_dir, keep):
    for root, _, files in os.walk(src_dir):
        for f in sorted(files):
            if keep is None or keep(f):
                p = os.path.join(root, f)
                yield os.path.relpath(p, src_dir), p


def _same(a, b):
    try:
        sa, sb = os.stat(a), os.stat(b)
    except FileNotFoundError:
        return False
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def import_study(study, items, dry_run) -> tuple:
    n_files = n_bytes = n_copied = 0
    for src_dir, dst_dir, keep in items:
        if not os.path.isdir(src_dir):
            print(f"  [{study}] missing source {src_dir}")
            continue
        for rel, p in _walk(src_dir, keep):
            n_files += 1
            n_bytes += os.path.getsize(p)
            d = os.path.join(dst_dir, rel)
            if _same(p, d):
                continue
            n_copied += 1
            if not dry_run:
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(p, d)
    return n_files, n_bytes, n_copied


def verify(study, items) -> bool:
    ok = True
    for src_dir, dst_dir, keep in items:
        if not os.path.isdir(src_dir):
            continue
        for rel, p in _walk(src_dir, keep):
            d = os.path.join(dst_dir, rel)
            if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(p):
                print(f"  [{study}] MISMATCH {d}")
                ok = False
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(REPO_ROOT / "g5ht-analysis"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", nargs="+", help="studies to import (default all)")
    a = p.parse_args(argv)
    maps = mappings(a.src)
    studies = a.only or list(maps)
    bad = [s for s in studies if s not in maps]
    if bad:
        raise SystemExit(f"unknown study {bad}; known: {list(maps)}")
    tot_f = tot_b = tot_c = 0
    for s in studies:
        nf, nb, nc = import_study(s, maps[s], a.dry_run)
        tot_f, tot_b, tot_c = tot_f + nf, tot_b + nb, tot_c + nc
        print(f"[{s:14s}] {nf:5d} files {nb / 1e6:9.1f} MB  {'to copy' if a.dry_run else 'copied'}: {nc}")
    print(f"[total        ] {tot_f:5d} files {tot_b / 1e9:6.2f} GB  {'to copy' if a.dry_run else 'copied'}: {tot_c}")
    if a.dry_run:
        return 0
    ok = all(verify(s, maps[s]) for s in studies)
    print("verified OK" if ok else "VERIFICATION FAILED", file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
