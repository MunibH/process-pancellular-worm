#!/usr/bin/env python
"""Registration benchmark: run elastix presets / strategies on sampled frames, score, select, plot.

Run from ``g5ht-pipeline/`` (``python -m registration.benchmark <cmd> ...``):

    frames     sample benchmark frames (even spread + hardest postures) -> <out>/frames.json
    run        register every benchmark frame with one METHOD -> <out>/rows/<METHOD>.csv
    existing   score on-disk outputs (warped, registered_elastix, registered_finetuned, ...)
    select     choose the production elastix method (presets + simulated fallback chains)
               -> <out>/selected_preset.json; WHOLISTIC is then benchmarked on exactly that output
    aggregate  merge rows, temporal metrics, automatic preset selection, figures, report.md

METHOD is an elastix preset (see ``registration.elastix_presets``), ``hier:<preset>`` (posture-cluster
warm start) or ``tmpl:<preset>`` (two-pass: register to the leave-one-out median template of the
``<preset>`` results; requires ``run <preset>`` first) or ``wh:<source>:<opts>`` (WHOLISTIC applied to
``<source>``'s registered volumes, see ``registration.wholistic_bridge``; run these in the
``wholistic_registration`` venv on a GPU node) or ``blur:<source>:<sigma>`` (``<source>``'s volumes
Gaussian-smoothed by ``sigma`` px: the blur-only control for WHOLISTIC). ``@best`` in a method name
is replaced by the best single elastix preset found so far (``@best_iso`` / ``@best_mask`` = its
flavors; used by the ``hier:``/``tmpl:``/flavor strategies). ``@selected`` is replaced by the
production elastix selection written by ``select`` (a preset or a fallback chain ``fb:p1>p2>...``).

WHOLISTIC is only ever run on an elastix result and is scored as a refinement of it: ``aggregate``
reports every ``wh:`` variant's change vs its source and vs a blurred copy of the source at the same
sharpness, and selects ``"none"`` when no variant beats that blur control. Only variants run on the
selected elastix method (``wh:@selected:...``) can be selected, so ``reg.py`` (``auto``) followed by
``wholistic_g5ht.py --preset auto`` reproduces exactly what was benchmarked.

Voxel size: (0.36, 0.36, 1.08) um (``g5ht_common.imaging``); never the ND2 metadata pixel size.

Registered volumes / deformation fields go to ``--cache`` (scratch); CSVs, figures and the report go
to ``--out`` (default ``<repo>/registration_evaluation_outputs/<dataset>``). Slurm: see
``registration/launch_benchmark.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PIPELINE_DIR.parent
for p in (str(PIPELINE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

from registration import adaptive, data, diagnostics as D, metrics as M  # noqa: E402
from registration.adaptive import split_method  # noqa: E402
from registration.elastix_presets import FALLBACK_CHAINS  # noqa: E402

DEFAULT_CACHE = Path.home() / "orcd" / "scratch" / "g5ht_regcache"
ON_DISK = ("warped", "registered_elastix", "registered_finetuned")


def _safe(method):
    return method.replace(":", "__").replace(",", "_")


def _out(args):
    ds = data.Dataset.from_path(args.dataset)
    out = Path(args.out) if args.out else REPO_ROOT / "registration_evaluation_outputs" / ds.name
    out.mkdir(parents=True, exist_ok=True)
    return ds, out, Path(args.cache) / ds.name


def _frames(out):
    return json.loads((out / "frames.json").read_text())


def _vol_path(cache, method, frame):
    return cache / "vols" / _safe(method) / f"{frame:04d}.tif"


FALLBACK_CHOICE = {}  # "fb:..." method -> {frame: preset actually used}
# Strategies reg.py cannot run on whole recordings: benchmarked for the report, never selected.
NOT_PRODUCTION = ("wh:", "blur:", "hier:", "tmpl:")


def elastix_candidates(methods):
    """Methods ``reg.py`` can run (presets and ``fb:`` chains): the production selection pool."""
    return [m for m in methods if m not in ON_DISK and not m.startswith(NOT_PRODUCTION)
            and m not in adaptive.NOT_SELECTABLE]


def _load_rows(out):
    """All successful benchmark rows (``<out>/rows/*.csv``)."""
    df = pd.concat([pd.read_csv(p) for p in sorted((out / "rows").glob("*.csv"))], ignore_index=True)
    return df[df.get("failed", 0).fillna(0) == 0]


def _add_chains(df, chains):
    """Append the simulated rows of each fallback chain whose presets all have rows (fills FALLBACK_CHOICE)."""
    for chain in chains:
        presets = chain.split(">")
        if set(presets) <= set(df.method):
            fb, choice = adaptive.simulate_fallback(df, presets)
            FALLBACK_CHOICE[fb.method.iloc[0]] = choice
            df = pd.concat([df, fb], ignore_index=True)
    return df


def _select_elastix(df, runtime_budget=None):
    """The production elastix selection: ``(best, ranking)`` over :func:`elastix_candidates`."""
    cands = elastix_candidates(list(dict.fromkeys(df.method)))
    return adaptive.select_preset(df, candidates=cands, runtime_budget_s=runtime_budget)


def _mask_path(cache, method, frame):
    return cache / "masks" / _safe(method) / f"{frame:04d}.tif"


def load_result_mask(ds, cache, method, frame):
    """The moving worm mask in ``method``'s output frame, (Z, Y, X) bool, or None if unknown.

    ``warped``: ``masks/<i>.tif`` as (Y, X). On-disk ``registered_*``: the
    ``<method>_masks/`` directory ``reg.py`` writes. Benchmarked methods: the cached mask.
    """
    if method.startswith("fb:"):
        method = FALLBACK_CHOICE.get(method, {}).get(frame)  # None: the chain lacks rows for this frame
        if method is None:
            return None
    if method == "warped":  # (Y, X); metrics broadcast it through z
        try:
            return data.load_moving_mask(ds, frame)
        except FileNotFoundError:
            return None
    p = (ds.root / f"{method}_masks" / f"{frame:04d}.tif") if (method in ON_DISK or (ds.root / method).is_dir()) \
        else _mask_path(cache, method, frame)
    return tifffile.imread(p).astype(bool) if p.exists() else None


def load_result_volume(ds, cache, method, frame):
    """Registered (Z,2,Y,X) volume of ``method`` for ``frame`` (on-disk method or cached result)."""
    if method.startswith("fb:"):
        method = FALLBACK_CHOICE.get(method, {}).get(frame)  # None: the chain lacks rows for this frame
        if method is None:
            return None
    if method == "warped":
        return data.regenerate_warped(ds, frame, cache.parent)[0]
    if method in ON_DISK or (ds.root / method).is_dir():
        return data.load_method_volume(ds, method, frame)
    p = _vol_path(cache, method, frame)
    return tifffile.imread(p).astype(np.float32) if p.exists() else None


# ----------------------------------------------------------------------------- commands
def cmd_frames(args):
    ds, out, _ = _out(args)
    frames = [int(f) for f in (args.frames or data.sample_frames(ds, args.n_even, args.n_hard))]
    diff = data.posture_difficulty(ds)
    showcase = [max(frames, key=lambda f: diff[f]), sorted(frames, key=lambda f: diff[f])[len(frames) // 2]]
    (out / "frames.json").write_text(json.dumps(frames))
    (out / "showcase_frames.json").write_text(json.dumps(showcase))
    print(f"{len(frames)} frames: {frames}\nshowcase (hardest, median): {showcase}")


def _register(method, ds, frame, w, wm, fixed, fmask, spacing, threads, cache, strategy_state):
    from registration.elastix_register import RegResult, register_volume

    if method.startswith(("wh:", "blur:")):
        kind, source, opts = split_method(method)
        src = load_result_volume(ds, cache, source, frame)
        if src is None:
            raise RuntimeError(f"no {source} volume for frame {frame} (run it first)")
        src_mask = load_result_mask(ds, cache, source, frame)
        if kind == "blur":
            t0 = time.time()
            vol = np.clip(M.blur_volume(src, float(opts), spacing), 0, 4095)
            return RegResult(vol, None, time.time() - t0, moving_mask_reg=src_mask), {"source": source}
        from registration import wholistic_bridge as WB
        if method not in strategy_state:
            strategy_state[method] = WB.Wholistic(fixed, fmask, opts)
        vol, det, disp, rt, mask_out = strategy_state[method].register(src, data.load_moving_mask(ds, frame), src_mask)
        return RegResult(vol, None, rt, det, disp, moving_mask_reg=mask_out), \
            {"source": source, "backend": strategy_state[method].backend}
    if method.startswith("hier:"):
        if "hier" not in strategy_state:
            from registration.hierarchical import ClusterWarmStart
            strategy_state["hier"] = ClusterWarmStart(ds, method.split(":", 1)[1], cache_dir=cache.parent,
                                                      threads=threads, spacing_xyz=spacing)
        return strategy_state["hier"].register(frame, w, wm)
    if method.startswith("tmpl:"):
        base = method.split(":", 1)[1]
        frames = _frames(Path(strategy_state["out"]))
        others = [load_result_volume(ds, cache, base, f) for f in frames if f != frame]
        others = [v for v in others if v is not None]
        if len(others) < 5:
            raise RuntimeError(f"tmpl:{base} needs `run {base}` results first")
        from registration.hierarchical import build_template
        template = build_template(others)
        res = register_volume(template, w, fmask, wm, base, spacing_xyz=spacing, threads=threads)
        return res, {"template_n": len(others)}
    return register_volume(fixed, w, fmask, wm, method, spacing_xyz=spacing, threads=threads), {}


def resolve_best(method, out):
    """Replace ``@best`` in a method name with the best folding-free single elastix preset.

    The first resolution is frozen in ``<out>/resolved_best.json`` so that every strategy task
    (``hier:``, ``@best_iso``, ``wh:@best:...``, ``blur:@best:...``) refines the **same** preset,
    even while other tasks keep adding rows. Only methods with rows for every benchmark frame
    count. Delete the file (``launch_benchmark.py`` does on a full run) to re-resolve.
    """
    if "@best" not in method:
        return method
    frozen = out / "resolved_best.json"
    if frozen.exists():
        best = json.loads(frozen.read_text())["best"]
    else:
        df = pd.concat([pd.read_csv(p) for p in sorted((out / "rows").glob("*.csv"))], ignore_index=True)
        df = df[df.get("failed", 0).fillna(0) == 0]
        n = len(_frames(out))
        complete = {m for m, g in df.groupby("method") if g["frame"].nunique() >= n}
        cands = [m for m in df.method.unique() if m in complete and m not in ON_DISK and ":" not in m
                 and m not in adaptive.NOT_SELECTABLE]
        best, _ = adaptive.select_preset(df, candidates=cands)
        frozen.write_text(json.dumps({"best": best, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"[resolve] @best -> {best}", flush=True)
    return method.replace("@best", best)


def resolve_selected(method, out):
    """Replace ``@selected`` with the production elastix selection (``<out>/selected_preset.json``)."""
    if "@selected" not in method:
        return method
    sel = out / "selected_preset.json"
    if not sel.exists():
        raise SystemExit(f"{method}: no {sel}; run `benchmark select` first")
    best = json.loads(sel.read_text())["best_preset"]
    print(f"[resolve] @selected -> {best}", flush=True)
    return method.replace("@selected", best)


def cmd_select(args):
    """Choose the production elastix method from the sweep rows and write ``selected_preset.json``.

    Runs before the WHOLISTIC sweep, which then refines exactly this method's output
    (``wh:@selected:...``). ``aggregate`` re-checks the choice.
    """
    ds, out, _ = _out(args)
    df = _add_chains(_load_rows(out), args.fallback_chains)
    best, ranking = _select_elastix(df, args.runtime_budget)
    ranking.round(4).to_csv(out / "preset_ranking.csv")
    adaptive.write_selection(out / "selected_preset.json", best, ranking,
                             {"dataset": str(ds.root), "frames": _frames(out)})
    print(f"selected elastix method: {best} (reg.py preset {adaptive.production_preset(best)!r})\n"
          + ranking.head(10).round(4).to_string(), flush=True)


def cmd_run(args):
    ds, out, cache = _out(args)
    via_best = "@best" in args.method or "@selected" in args.method
    args.method = resolve_best(resolve_selected(args.method, out), out)
    if args.method.startswith(("wh:", "blur:")):
        source = split_method(args.method)[1]
        if source.startswith("fb:"):  # a chain's volumes are its per-frame chosen presets' volumes
            _add_chains(_load_rows(out), [source[3:]])
            if source not in FALLBACK_CHOICE:
                raise SystemExit(f"{args.method}: missing sweep rows for the presets of {source}")
    frames = _frames(out)[: args.limit] if args.limit else _frames(out)
    done = out / "rows" / f"{_safe(args.method)}.csv"
    if via_best and done.exists() and not args.force and not args.limit:
        prev = pd.read_csv(done)
        if set(frames) <= set(prev.loc[prev.get("failed", 0).fillna(0) == 0, "frame"]):
            # e.g. @best_iso resolving to an _iso preset the sweep already ran
            print(f"[{args.method}] rows already complete ({done}); skipping (--force to redo)", flush=True)
            return
    showcase = set(json.loads((out / "showcase_frames.json").read_text()))
    fixed, fmask = data.load_fixed(ds)
    mask = M.eval_mask(fmask, fixed.shape[0])
    spacing = ds.spacing_xyz()
    threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    rows_dir = out / "rows"
    rows_dir.mkdir(exist_ok=True)
    rows, state = [], {"out": str(out)}
    print(f"[{args.method}] {len(frames)} frames, voxel size (x, y, z) = {spacing} um", flush=True)
    if args.method.startswith("wh:"):
        from registration import wholistic_bridge
        wholistic_bridge.require_gpu()
    refine = args.method.startswith(("wh:", "blur:"))
    for f in frames:
        t0 = time.time()
        # WHOLISTIC (and its blur control) refines an existing registration result; it never reads
        # the warped input.
        w, wm = (None, None) if refine else data.regenerate_warped(ds, f, cache.parent, n_jobs=threads)
        try:
            res, info = _register(args.method, ds, f, w, wm, fixed, fmask, spacing, threads, cache, state)
        except Exception as e:  # keep going; a failed frame is a result too
            print(f"[{args.method}] frame {f}: FAILED {type(e).__name__}: {e}", flush=True)
            rows.append({"method": args.method, "frame": f, "failed": 1})
            continue
        row = {"method": args.method, "frame": f, "failed": 0, "runtime_s": res.runtime_s,
               **M.image_metrics(res.registered[:, 1], fixed[:, 1], mask),
               **M.mask_metrics(res.registered[:, 1], fmask, res.moving_mask_reg), **info}
        if res.det_jacobian is not None:
            row.update(M.jacobian_stats(res.det_jacobian, mask))
            row.update(M.displacement_stats(res.displacement, mask))
        rows.append(row)
        vp = _vol_path(cache, args.method, f)
        vp.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(vp, res.registered.astype(np.uint16), imagej=True)
        if res.moving_mask_reg is not None:
            mp = _mask_path(cache, args.method, f)
            mp.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(mp, res.moving_mask_reg.astype(np.uint8), compression="zlib")
        if f in showcase and res.det_jacobian is not None:
            dp = cache / "deform" / _safe(args.method) / f"{f:04d}.npz"
            dp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dp, det=res.det_jacobian.astype(np.float16), disp=res.displacement.astype(np.float16))
        print(f"[{args.method}] frame {f}: lncc {row['lncc_mean']:.3f} p10 {row['lncc_p10']:.3f} "
              f"lncc_s {row['lncc_s']:.3f} ncc {row['ncc']:.3f} dice {row.get('mask_dice', float('nan')):.3f} "
              f"fold {row.get('fold_frac', float('nan')):.2e} "
              f"reg {res.runtime_s:.0f}s total {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(rows_dir / f"{_safe(args.method)}.csv", index=False)


def cmd_existing(args):
    ds, out, cache = _out(args)
    fixed, fmask = data.load_fixed(ds)
    mask = M.eval_mask(fmask, fixed.shape[0])
    (out / "rows").mkdir(exist_ok=True)
    for method in args.methods:
        rows = []
        for f in _frames(out):
            v = load_result_volume(ds, cache, method, f)
            if v is None:
                continue
            rows.append({"method": method, "frame": f, "failed": 0, **M.image_metrics(v[:, 1], fixed[:, 1], mask),
                         **M.mask_metrics(v[:, 1], fmask, load_result_mask(ds, cache, method, f))})
        pd.DataFrame(rows).to_csv(out / "rows" / f"{_safe(method)}.csv", index=False)
        print(f"{method}: {len(rows)} frames, lncc_mean {np.mean([r['lncc_mean'] for r in rows]):.3f}")


def cmd_aggregate(args):
    ds, out, cache = _out(args)
    frames, showcase = _frames(out), json.loads((out / "showcase_frames.json").read_text())
    # per-frame fallback chains, evaluated from existing rows exactly as reg.py would run them
    df = _add_chains(_load_rows(out), args.fallback_chains)
    fixed, fmask = data.load_fixed(ds)
    mask = M.eval_mask(fmask, fixed.shape[0])
    methods = list(dict.fromkeys([m for m in ON_DISK if m in set(df.method)] +
                                 sorted(set(df.method) - set(ON_DISK), key=lambda m: (m != "baseline", m))))

    # population (target-independent) metrics per method
    temporal = []
    for m in methods:
        vols = [load_result_volume(ds, cache, m, f) for f in frames]
        vols = [v[:, 1] for v in vols if v is not None]
        if len(vols) >= 3:
            temporal.append({"method": m, "n_vols": len(vols), **M.temporal_metrics(vols, fixed[:, 1], mask)})
    tdf = pd.DataFrame(temporal, columns=["method", "n_vols", "template_sharpness", "temporal_cv",
                                          "template_ncc"]).set_index("method")

    agg_cols = [c for c in ["ncc", "nmi", "ssim", "edge_ncc", "fg_dice", "lncc_mean", "lncc_p10", "lncc_frac_lt05",
                            "lncc_s", "sharpness", "rfp_outside", "mask_dice", "fold_frac", "jac_min", "logjac_std", "extreme_frac", "disp_p99", "runtime_s"] if c in df]
    summary = df.groupby("method")[agg_cols].mean().reindex(methods).join(tdf)
    summary["n_frames"] = df.groupby("method")["frame"].nunique()
    ref = "registered_elastix" if "registered_elastix" in methods else methods[0]
    piv = df.pivot_table(index="frame", columns="method", values="lncc_mean")
    summary["lncc_win_rate_vs_" + ref] = [(piv[m] > piv[ref]).mean() if m in piv else np.nan for m in summary.index]
    summary.round(4).to_csv(out / "summary.csv")

    sel_path = out / "selected_preset.json"
    swept_on = json.loads(sel_path.read_text())["best_preset"] if sel_path.exists() else None  # from `select`
    best, ranking = None, None
    if elastix_candidates(methods):
        best, ranking = _select_elastix(df, args.runtime_budget)
        ranking.round(4).to_csv(out / "preset_ranking.csv")
        adaptive.write_selection(sel_path, best, ranking, {"dataset": str(ds.root), "frames": frames})
        if swept_on is not None and swept_on != best:
            print(f"[aggregate] WARNING: the elastix selection changed from {swept_on!r} (the one `select` chose "
                  f"and WHOLISTIC was swept on) to {best!r}: new elastix rows since `select`? WHOLISTIC can "
                  "only be selected if it was run on the new selection.", flush=True)
    # WHOLISTIC as a refinement of its elastix source, with the blur control
    paired = adaptive.paired_table(df, tdf)
    if len(paired):
        paired.round(4).to_csv(out / "refinement_vs_source.csv")
    wh_best, wh_ranking, wh_reason = None, None, None
    if len(paired) and (paired["kind"] == "wh").any():
        # production WHOLISTIC refines the output of the selected elastix method, and nothing else
        src = best
        wh_best, wh_ranking, wh_reason = adaptive.select_wholistic(paired, source=src)
        wh_ranking.round(4).to_csv(out / "wholistic_ranking.csv")
        adaptive.write_selection(out / "selected_wholistic.json", wh_best, wh_ranking,
                                 {"dataset": str(ds.root), "reason": wh_reason, "refines": src})

    # how tightly the worm masks fit the worm signal (fixed frame + each benchmark frame, pre-registration)
    loose = [{"frame": ds.fixed_index, "which": "fixed", **M.mask_looseness(fixed[:, 1], fmask)}]
    for f in frames:
        w = load_result_volume(ds, cache, "warped", f)
        if w is not None:
            loose.append({"frame": f, "which": "moving", **M.mask_looseness(w[:, 1], data.load_moving_mask(ds, f))})
    loose = pd.DataFrame(loose)
    loose.round(4).to_csv(out / "mask_looseness.csv", index=False)

    # figures
    fig_dir = out / "figures"
    D.summary_boxplots(df, ["lncc_mean", "lncc_p10", "edge_ncc", "nmi", "ssim", "fg_dice"],
                       fig_dir / "metrics_boxplots.png", order=methods, title=f"{ds.name}: per-frame metrics")
    D.paired_improvement(df, "lncc_mean", ref, fig_dir / f"paired_lncc_vs_{ref}.png")
    D.mask_looseness_plot(loose, fig_dir / "mask_looseness.png", title=f"{ds.name}: worm mask vs worm signal")
    show = [m for m in [ref, "baseline", best, "registered_finetuned", wh_best, *args.also_show] if m in methods]
    show = list(dict.fromkeys(show))
    for f in showcase:
        w = load_result_volume(ds, cache, "warped", f)[:, 1]
        reg = {m: load_result_volume(ds, cache, m, f)[:, 1] for m in show if load_result_volume(ds, cache, m, f) is not None}
        za = ds.spacing_xyz()[2] / ds.spacing_xyz()[0]
        D.multiplanar(fixed[:, 1], w, reg, fig_dir / f"frame{f:04d}_multiplanar.png", z_aspect=za, title=f"frame {f}")
        D.overlays(fixed[:, 1], w, reg, fig_dir / f"frame{f:04d}_overlay.png", z_aspect=za, title=f"frame {f}",
                   mask_yx=fmask)
        D.residuals(fixed[:, 1], w, reg, mask, fig_dir / f"frame{f:04d}_residuals.png", title=f"frame {f}")
        dets, disps = {}, {}
        for m in show:
            src = FALLBACK_CHOICE[m].get(f, m) if m in FALLBACK_CHOICE else m  # fallback chain -> preset used
            p = cache / "deform" / _safe(src) / f"{f:04d}.npz"
            if p.exists():
                z = np.load(p)
                dets[m], disps[m] = z["det"].astype(np.float32), z["disp"].astype(np.float32)
        if dets:
            D.deformation(dets, disps, mask, fig_dir / f"frame{f:04d}_deformation.png", title=f"frame {f}")

    _write_report(out, ds, summary, ranking, best, ref, frames, showcase, wh_ranking, wh_best, wh_reason, paired, loose)
    print((out / "report.md").read_text())


def _verdict(kind, best, ranking):
    """One-line selection verdict; says so explicitly when no candidate is eligible (all fold)."""
    if bool(ranking.loc[best, "eligible"]):
        return f"**Automatically selected {kind}: `{best}`**"
    return f"**No eligible {kind}: every candidate folds (or exceeds the runtime budget).**"


def _md(df, digits=3):
    """Render a DataFrame as a GitHub Markdown table (no tabulate dependency)."""
    fmt = lambda v: f"{v:.{digits}g}" if isinstance(v, (float, np.floating)) else str(v)
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    rows = [[str(i)] + [fmt(v) for v in r] for i, r in zip(df.index, df.itertuples(index=False))]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def _write_report(out, ds, summary, ranking, best, ref, frames, showcase, wh_ranking=None, wh_best=None,
                  wh_reason=None, paired=None, loose=None):
    cols = [c for c in ["lncc_mean", "lncc_p10", "lncc_frac_lt05", "lncc_s", "edge_ncc", "ncc", "nmi", "ssim", "fg_dice",
                        "sharpness", "template_sharpness", "temporal_cv", "rfp_outside", "mask_dice",
                        "fold_frac", "logjac_std", "runtime_s", f"lncc_win_rate_vs_{ref}"] if c in summary]
    lines = [f"# Registration benchmark: `{ds.name}`", "",
             f"{len(frames)} benchmark frames (default sampling: 12 spread over the recording + 6 hardest postures); "
             f"fixed frame {ds.fixed_index}; metrics on RFP inside the eroded fixed worm mask; "
             f"voxel size (x, y, z) = {tuple(ds.spacing_xyz())} um.", "",
             "Per-frame means (higher is better except `lncc_frac_lt05`, `temporal_cv`, `rfp_outside`, `fold_frac`, "
             "`logjac_std`, `runtime_s`):", "", _md(summary[cols]), "",
             "* `lncc_s`: local NCC after smoothing both images by ~0.36 um, which removes most of the advantage "
             "that resampling blur gives (blur-fair).",
             "* `rfp_outside`: fraction of bright RFP lying outside the (dilated) fixed worm mask; `mask_dice`: the "
             "moving mask carried through the registration vs the fixed mask (mask obedience).",
             "* `baseline_unit` (unit spacing, legacy reference) and `affine_only` are never selected.", "",
             "## elastix", "",
             *([_verdict("elastix preset", best, ranking), "", _md(ranking), ""] if ranking is not None else []),
             "Selection score = lncc_mean + 0.5*lncc_p10 + 0.5*edge_ncc; any method whose deformation folds "
             "(det J <= 0 on > 0.01% of worm voxels in any frame) is ineligible.", ""]
    if paired is not None and len(paired):
        pc = [c for c in ["kind", "source", "d_lncc_mean", "d_lncc_s", "d_lncc_p10", "d_edge_ncc", "sharp_ratio",
                          "blur_gain", "lncc_gain_vs_blur", "d_template_sharpness", "template_vs_blur", "d_rfp_outside",
                          "d_mask_dice",
                          "fold_frac_max", "runtime_s"] if c in paired]
        lines += ["## WHOLISTIC: refinement of the elastix output", "",
                  "WHOLISTIC is only ever run **on top of** an elastix result (`wh:<source>:<opts>`), so it is "
                  "scored by its change vs that source (`d_*`). It resamples linearly, and blur alone raises "
                  "lncc: `blur:<source>:<sigma>` rows are the source Gaussian-smoothed with no motion. "
                  "`blur_gain` is the lncc gain that blur alone gives at the variant's own sharpness "
                  "(`sharp_ratio` = output / source sharpness), and `lncc_gain_vs_blur` = `d_lncc_mean - blur_gain`.", "",
                  _md(paired[pc]), ""]
        if wh_ranking is not None:
            verdict = (f"**Automatically selected WHOLISTIC variant: `{wh_best}`** ({wh_reason})" if wh_best != "none"
                       else f"**WHOLISTIC verdict: do not use WHOLISTIC.** {wh_reason}.")
            lines += [verdict, "",
                      "A variant is eligible only if it does not fold, `d_lncc_s` > 0.01, `lncc_gain_vs_blur` > 0, "
                      "`template_vs_blur` > 0 (temporal template sharper than with the same blur alone) and "
                      "`d_rfp_outside` <= 0.005, and only variants run on the selected elastix method "
                      f"(`{best}`, whose output production WHOLISTIC refines) can be selected.", "",
                      _md(wh_ranking[[c for c in ["source", "d_lncc_s", "lncc_gain_vs_blur", "template_vs_blur", "eligible", "why_not",
                                                  "selected"] if c in wh_ranking]]), ""]
    if loose is not None and len(loose):
        mv = loose[loose["which"] == "moving"]
        lines += ["## Worm masks", "",
                  f"Mask vs Otsu worm signal (z-max RFP), before registration: signal outside the mask "
                  f"{mv['signal_outside'].mean():.3f} (moving frames, mean) / "
                  f"{loose.loc[loose['which'] == 'fixed', 'signal_outside'].iloc[0]:.3f} (fixed); mask area "
                  f"without signal {mv['mask_empty'].mean():.3f} / "
                  f"{loose.loc[loose['which'] == 'fixed', 'mask_empty'].iloc[0]:.3f}. See `mask_looseness.csv` "
                  "and `figures/mask_looseness.png`. The masks are 2D (Y, X) and broadcast through z; elastix "
                  "uses them only to choose metric samples, so they do not force signal to stay inside the "
                  "worm. The `_mask` presets add a mask-alignment stage for that.", ""]
    lines += [f"Figures (`figures/`): metrics_boxplots.png, paired_lncc_vs_{ref}.png, mask_looseness.png, and for "
              f"showcase frames {showcase}: *_multiplanar, *_overlay (cyan = fixed mask), *_residuals, *_deformation."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    """CLI entry point (see module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["frames", "run", "existing", "select", "aggregate"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--method", help="run: preset / hier:<preset> / tmpl:<preset> / wh:<source>:<opts> / "
                                     "blur:<source>:<sigma px>")
    ap.add_argument("--methods", nargs="+", default=list(ON_DISK), help="existing: on-disk method dirs")
    ap.add_argument("--frames", nargs="+", type=int, help="frames: explicit frame list")
    ap.add_argument("--n-even", type=int, default=12)
    ap.add_argument("--n-hard", type=int, default=6)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="run: only the first N frames (testing)")
    ap.add_argument("--force", action="store_true", help="run: redo a method whose rows are already complete")
    ap.add_argument("--runtime-budget", type=float, default=None, help="select/aggregate: max mean s/volume")
    ap.add_argument("--also-show", nargs="*", default=[], help="aggregate: extra methods in figures")
    ap.add_argument("--fallback-chains", nargs="*", default=FALLBACK_CHAINS,
                    help="select/aggregate: per-frame fallback chains 'p1>p2>...' simulated from existing rows")
    args = ap.parse_args(argv)
    {"frames": cmd_frames, "run": cmd_run, "existing": cmd_existing, "select": cmd_select,
     "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    main()
