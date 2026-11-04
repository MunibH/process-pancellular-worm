#!/usr/bin/env python
"""Checks for the study notebooks and the figure inventory.

    python scripts/check_notebooks.py --execute [NAME ...]      run notebooks headlessly (nbconvert) -> cache/notebook_runs/
    python scripts/check_notebooks.py --figures                 every fig_* / *_figure function must be used somewhere
    python scripts/check_notebooks.py --compare-figures DIR     figure file names here vs the old figures dir
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time

from g5ht_analysis.common.paths import CACHE_ROOT, FIG_ROOT, PACKAGE_DIR, PROJECT_DIR

NB_DIR = PROJECT_DIR / "notebooks"
RUN_DIR = CACHE_ROOT / "notebook_runs"


def notebooks(names=None):
    if not NB_DIR.is_dir():
        return []
    nbs = sorted(p for p in NB_DIR.glob("*.ipynb"))
    if names:
        nbs = [p for p in nbs if p.stem in names or p.name in names]
    return nbs


def execute(names, timeout=1800):
    nbs = notebooks(names)
    if not nbs:
        print("no notebooks found in", NB_DIR)
        return 1
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    failed = []
    for nb in nbs:
        out = RUN_DIR / nb.name
        t0 = time.time()
        cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
               f"--ExecutePreprocessor.timeout={timeout}", "--ExecutePreprocessor.kernel_name=python3",
               "--ExecutePreprocessor.allow_errors=True",   # keep the executed copy so the failing cell can be read
               "--output", str(out), str(nb)]
        r = subprocess.run(cmd, cwd=PROJECT_DIR, env=env, capture_output=True, text=True)
        dt = time.time() - t0
        cell, err = _first_error(out) if out.exists() else (None, None)
        if r.returncode == 0 and err is None:
            print(f"OK    {nb.name}  ({dt / 60:.1f} min)")
            continue
        failed.append(nb.name)
        tail = (r.stderr or "").strip().splitlines()[-3:]
        print(f"FAIL  {nb.name}  ({dt / 60:.1f} min)  cell {cell}: {err or ' | '.join(tail)}")
    print(f"\n{len(nbs) - len(failed)}/{len(nbs)} notebooks ran clean")
    return 1 if failed else 0


def _first_error(path):
    try:
        nb = json.load(open(path))
    except Exception:  # noqa: BLE001
        return None, None
    for i, c in enumerate(nb.get("cells", [])):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                return i, f"{o.get('ename')}: {o.get('evalue', '')[:200]}"
    return None, None


def figure_functions():
    """{name: [module paths]} of every def fig_* / *_figure in the package (legacy excluded)."""
    out = {}
    for root, dirs, files in os.walk(PACKAGE_DIR):
        dirs[:] = [d for d in dirs if d not in ("legacy", "__pycache__")]
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            try:
                tree = ast.parse(open(p).read())
            except SyntaxError as e:
                print(f"SYNTAX {p}: {e}")
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.FunctionDef) and (n.name.startswith("fig_") or n.name.endswith("_figure")):
                    out.setdefault(n.name, []).append(os.path.relpath(p, PROJECT_DIR))
    return out


def referenced_text():
    """Source of every notebook + the figure drivers / report modules, as one string."""
    chunks = []
    for nb in notebooks():
        try:
            d = json.load(open(nb))
            chunks += ["".join(c.get("source", [])) for c in d.get("cells", [])]
        except Exception as e:  # noqa: BLE001
            print(f"unreadable notebook {nb.name}: {e}")
    for rel in ("g5ht_analysis/make_figures.py", "scripts/make_figures.py"):
        p = PROJECT_DIR / rel
        if p.exists():
            chunks.append(p.read_text())
    for root, dirs, files in os.walk(PACKAGE_DIR):
        dirs[:] = [d for d in dirs if d not in ("legacy", "__pycache__")]
        for f in files:
            if f in ("report.py", "plots.py", "make_figures.py") or f.endswith("_figures.py") or f == "figures.py":
                chunks.append(open(os.path.join(root, f)).read())
    return "\n".join(chunks)


def check_figures():
    funcs = figure_functions()
    text = referenced_text()
    orphans = {}
    for name, where in sorted(funcs.items()):
        # referenced = called/attributed anywhere outside its own definition line(s)
        n_def = len(re.findall(rf"def {re.escape(name)}\(", text))
        n_ref = len(re.findall(rf"\b{re.escape(name)}\b", text))
        if n_ref - n_def <= 0:
            orphans[name] = where
    print(f"{len(funcs)} figure functions in the package; {len(orphans)} not referenced by any notebook / figure driver:")
    for name, where in orphans.items():
        print(f"  {name:40s} {', '.join(where)}")
    return 1 if orphans else 0


def compare_figures(old_dir):
    rc = 0
    for sub in ("presentation", "story"):
        new = set(os.listdir(FIG_ROOT / sub)) if (FIG_ROOT / sub).is_dir() else set()
        oldp = os.path.join(old_dir, sub)
        old = set(os.listdir(oldp)) if os.path.isdir(oldp) else set()
        missing, extra = sorted(old - new), sorted(new - old)
        print(f"figures/{sub}: {len(new)} here, {len(old)} in {oldp}; missing {len(missing)}, extra {len(extra)}")
        for m in missing:
            print(f"  missing {m}")
        for e in extra:
            print(f"  extra   {e}")
        rc |= bool(missing)
    return rc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--execute", nargs="*", metavar="NAME")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--figures", action="store_true")
    p.add_argument("--compare-figures", metavar="DIR")
    a = p.parse_args(argv)
    rc = 0
    if a.execute is not None:
        rc |= execute(a.execute, a.timeout)
    if a.figures:
        rc |= check_figures()
    if a.compare_figures:
        rc |= compare_figures(a.compare_figures)
    if a.execute is None and not a.figures and not a.compare_figures:
        p.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main())
