"""Data-adaptive parameter selection.

* :func:`select_preset` ranks presets from benchmark rows (one row per frame x method) by the
  mean :func:`metrics.composite_score`, disqualifying any preset that folds on any frame or exceeds a
  runtime budget, and returns the winner plus the ranking table.
* :func:`paired_table` / :func:`select_wholistic` evaluate WHOLISTIC **as a refinement of its
  source** (the elastix result it was run on): per-frame deltas vs that source, plus a blur
  control (``blur:<source>:<sigma>`` rows) so that a gain that blur alone would give is not
  credited to WHOLISTIC. If no variant beats its source beyond blur, the selection is ``"none"``
  (= use elastix alone).
* :func:`register_with_fallback` is a per-frame QC guard: it accepts a result only if it is
  folding-free and locally better aligned than the input; otherwise it tries the next preset and
  finally falls back to rigid+affine (``affine_only``), returning the best acceptable result.
"""
from __future__ import annotations

import functools
import json

import numpy as np

from ..common import metrics as M
from .data import DEFAULT_SPACING_XYZ
from .elastix_register import register_volume

DEFAULT_FALLBACKS = ("ncc_g16_be0", "affine_only")



def select_preset(df, candidates=None, runtime_budget_s=None, fold_tol=1e-4, tie_tol=0.01):
    """Pick the best preset from a benchmark DataFrame.

    Args:
        df: rows with columns ``method, frame, lncc_mean, lncc_p10, edge_ncc, fold_frac, runtime_s``.
        candidates: restrict to these methods (default: all elastix presets in ``df``).
        runtime_budget_s: max mean runtime per volume (None = no limit).
        fold_tol: max allowed folding fraction on every frame.
        tie_tol: eligible presets within ``tie_tol`` of the top score are treated as tied and the
            fastest one is chosen (a 4x slower preset should not win on noise-level gains).

    Returns:
        tuple[str, pandas.DataFrame]: (best method, ranking table sorted best-first).
    """
    d = df if candidates is None else df[df["method"].isin(candidates)]
    d = d.copy()
    d["score"] = [M.composite_score(r, fold_tol=fold_tol) for r in d.to_dict("records")]
    g = d.groupby("method")
    tab = g.agg(score=("score", "mean"), lncc_mean=("lncc_mean", "mean"), lncc_p10=("lncc_p10", "mean"),
                edge_ncc=("edge_ncc", "mean"), fold_frac_max=("fold_frac", "max"),
                runtime_s=("runtime_s", "mean"), n=("frame", "nunique"))
    ok = np.isfinite(tab["score"])
    if runtime_budget_s is not None:
        ok &= tab["runtime_s"].fillna(0) <= runtime_budget_s
    tab["eligible"] = ok
    tab = tab.sort_values(["eligible", "score"], ascending=[False, False])
    best = tab.index[0]
    if ok.any():
        top = tab.loc[tab["eligible"], "score"].max()
        tied = tab[tab["eligible"] & (tab["score"] >= top - tie_tol)]
        best = tied["runtime_s"].fillna(np.inf).idxmin() if tied["runtime_s"].notna().any() else tied.index[0]
    tab["selected"] = tab.index == best
    return best, tab


def split_method(method):
    """Split a refinement method ``<kind>:<source>[:<opts>]`` into ``(kind, source, opts)``.

    ``source`` may itself be a fallback chain ``fb:p1>p2>...`` (the elastix selection production
    uses), e.g. ``wh:fb:ncc_g4_be0>ncc_g6_be0:mfixed,fix40`` -> ``("wh", "fb:ncc_g4_be0>ncc_g6_be0",
    "mfixed,fix40")``.
    """
    kind, rest = method.split(":", 1)
    prefix = ""
    if rest.startswith("fb:"):
        prefix, rest = "fb:", rest[3:]
    source, _, opts = rest.partition(":")
    return kind, prefix + source, opts


def production_preset(method):
    """The ``g5ht register`` preset string for a benchmark elastix method (``fb:p1>p2`` -> ``p1>p2``)."""
    return method[3:] if method.startswith("fb:") else method


# Per-frame metrics compared between a refinement (wh:/blur:) and its source.
PAIRED_COLS = ["lncc_mean", "lncc_p10", "edge_ncc", "lncc_s", "ncc", "rfp_outside", "mask_dice"]
# Legacy unit-spacing reference; never selected for production (and has no _iso/_mask flavor).
NOT_SELECTABLE = ("baseline_unit", "affine_only")


def _extrapolate(x, xs, ys):
    """Piecewise-linear interpolation of (xs, ys) at x, extended linearly beyond the end points."""
    o = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[o], np.asarray(ys, float)[o]
    if xs[0] <= x <= xs[-1]:
        return float(np.interp(x, xs, ys))
    i = (0, 1) if x < xs[0] else (-2, -1)
    dx = xs[i[1]] - xs[i[0]]
    slope = (ys[i[1]] - ys[i[0]]) / dx if dx else 0.0
    return float(ys[i[0]] + slope * (x - xs[i[0]]))


def paired_table(df, temporal=None):
    """Compare every refinement method (``wh:<src>:<opts>``, ``blur:<src>:<sigma>``) with its source.

    Args:
        df: benchmark rows (one per frame x method), incl. the source methods' rows.
        temporal: optional per-method table (index = method) with ``template_sharpness``.

    Returns:
        pandas.DataFrame indexed by method: ``kind`` (wh|blur), ``source``, ``n`` frames,
        ``d_<metric>`` mean per-frame change vs the source, ``sharp_ratio`` (output / source
        sharpness; < 1 = blurrier), ``fold_frac_max``, ``runtime_s``, ``d_template_sharpness``,
        and for ``wh`` rows ``blur_gain`` (lncc gain a pure blur of the source gives at the same
        ``sharp_ratio``, interpolated from that source's ``blur:`` rows),
        ``lncc_gain_vs_blur`` = ``d_lncc_mean - blur_gain`` (NaN without blur controls), and the
        same for the temporal template: ``blur_template`` and ``template_vs_blur``.
    """
    import pandas as pd

    rows = []
    for m in df["method"].unique():
        if not str(m).startswith(("wh:", "blur:")):
            continue
        kind, src, _ = split_method(m)
        a, b = df[df.method == m].set_index("frame"), df[df.method == src].set_index("frame")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        r = {"method": m, "kind": kind, "source": src, "n": len(common)}
        for c in PAIRED_COLS:
            if c in a and c in b:
                r[f"d_{c}"] = float((a[c] - b[c]).mean())
        if "sharpness" in a and "sharpness" in b:
            r["sharp_ratio"] = float((a["sharpness"] / b["sharpness"]).mean())
        r["fold_frac_max"] = float(a["fold_frac"].max()) if "fold_frac" in a and a["fold_frac"].notna().any() else 0.0
        r["runtime_s"] = float(a["runtime_s"].mean()) if "runtime_s" in a else np.nan
        if temporal is not None and m in temporal.index and src in temporal.index:
            r["d_template_sharpness"] = float(temporal.loc[m, "template_sharpness"] - temporal.loc[src, "template_sharpness"])
        rows.append(r)
    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab
    tab = tab.set_index("method")
    tab["blur_gain"] = np.nan
    tab["blur_template"] = np.nan
    for m in tab.index[tab["kind"] == "wh"]:
        ctl = tab[(tab["kind"] == "blur") & (tab["source"] == tab.loc[m, "source"])]
        if len(ctl) and "sharp_ratio" in tab and np.isfinite(tab.loc[m, "sharp_ratio"]):
            xs = [1.0] + ctl["sharp_ratio"].tolist()   # no blur = no change
            r = tab.loc[m, "sharp_ratio"]
            tab.loc[m, "blur_gain"] = _extrapolate(r, xs, [0.0] + ctl["d_lncc_mean"].tolist())
            if "d_template_sharpness" in ctl and ctl["d_template_sharpness"].notna().all():
                tab.loc[m, "blur_template"] = _extrapolate(r, xs, [0.0] + ctl["d_template_sharpness"].tolist())
    tab["lncc_gain_vs_blur"] = tab["d_lncc_mean"] - tab["blur_gain"]
    if "d_template_sharpness" in tab:
        # blur alone makes the temporal template blurrier too; compare at matched sharpness
        tab["template_vs_blur"] = tab["d_template_sharpness"] - tab["blur_template"]
    return tab


def select_wholistic(paired, source=None, fold_tol=1e-4, tie_tol=0.01, outside_tol=0.005):
    """Pick the WHOLISTIC variant that genuinely improves on its elastix source, or ``"none"``.

    A variant is eligible only if **all** hold: it never folds (``fold_frac_max <= fold_tol``);
    blur-equalized local NCC beats the source (``d_lncc_s > tie_tol``); its lncc gain beats a pure
    blur of the source at the same sharpness (``lncc_gain_vs_blur > 0``, which needs ``blur:``
    controls); the temporal template is sharper than with that same blur alone
    (``template_vs_blur > 0``: blur by itself blurs the template, so the raw change would
    penalize the resampling blur twice); and it
    does not push more worm signal outside the fixed mask (``d_rfp_outside <= outside_tol``).
    Among eligible variants the highest ``d_lncc_s`` wins (within ``tie_tol``: the fastest).

    Args:
        paired: :func:`paired_table` output.
        source: the selected elastix method (``selected_preset.json``), whose output production
            WHOLISTIC refines. Only variants run on exactly this source can be selected; variants on
            other sources are ranked for the report only (``why_not`` "other source"). If none was
            run on it, the verdict is ``"none"``. None = any source (no production guarantee).

    Returns:
        tuple[str, pandas.DataFrame, str]: (method or ``"none"``, ranking with ``eligible`` and
        ``why_not`` columns, one-line reason / verdict).
    """
    tab = paired[paired["kind"] == "wh"].copy() if len(paired) else paired.copy()
    if tab.empty:
        return "none", tab, "no WHOLISTIC rows"
    get = lambda c: tab[c] if c in tab else _nan_series(tab)
    checks = {
        "folds": get("fold_frac_max").fillna(0) > fold_tol,
        "no lncc_s gain": ~(get("d_lncc_s") > tie_tol),
        "no blur control": get("lncc_gain_vs_blur").isna(),
        "gain is only blur": get("lncc_gain_vs_blur") <= 0,
        "template not sharper than blur": ~(get("template_vs_blur") > 0) & get("blur_template").notna(),
        "more signal outside mask": get("d_rfp_outside") > outside_tol,
    }
    if source is not None:
        checks["other source"] = tab["source"] != source
    tab["why_not"] = [", ".join(k for k, v in checks.items() if bool(v.loc[m])) for m in tab.index]
    tab["eligible"] = tab["why_not"] == ""
    pool = tab if source is None else tab[tab["source"] == source]
    tab = tab.sort_values(["eligible", "d_lncc_s"], ascending=[False, False])
    ok = pool[pool["eligible"]]
    if pool.empty:
        tab["selected"] = False
        return "none", tab, (f"no WHOLISTIC variant was benchmarked on the selected elastix preset {source!r}; "
                             "re-run `g5ht benchmark launch` (until then use elastix alone)")
    if ok.empty:
        fails = [f for why in pool["why_not"] for f in why.split(", ")]
        if all("gain is only blur" in w or "no lncc_s gain" in w for w in pool["why_not"]):
            reason = ("WHOLISTIC raises lncc only through blur (no variant beats a blurred copy of its "
                      "elastix source); use elastix alone (--reg-type registered_elastix)")
        else:
            common = max(set(fails), key=fails.count) if fails else "?"
            reason = (f"no WHOLISTIC variant improves on its elastix source (most common failure: "
                      f"{common}); use elastix alone (--reg-type registered_elastix)")
        tab["selected"] = False
        return "none", tab, reason
    top = ok["d_lncc_s"].max()
    tied = ok[ok["d_lncc_s"] >= top - tie_tol]
    best = tied["runtime_s"].fillna(np.inf).idxmin()
    tab["selected"] = tab.index == best
    r = tab.loc[best]
    return best, tab, (f"{best} improves on {r['source']}: d_lncc_s {r['d_lncc_s']:+.3f}, "
                       f"lncc gain beyond blur {r['lncc_gain_vs_blur']:+.3f}, no folds")


def _nan_series(tab):
    import pandas as pd

    return pd.Series(np.nan, index=tab.index)


def _accept(res, fixed_rfp, moving_rfp, mask, min_gain, fold_tol):
    after = M.local_ncc(res.registered[:, 1], fixed_rfp, mask)["lncc_mean"]
    before = M.local_ncc(moving_rfp, fixed_rfp, mask)["lncc_mean"]
    folds = M.jacobian_stats(res.det_jacobian, mask)["fold_frac"] if res.det_jacobian is not None else 0.0
    return (after - before >= min_gain and folds <= fold_tol), {"lncc_before": before, "lncc_after": after,
                                                                 "fold_frac": folds}


def register_with_fallback(fixed, moving, fixed_mask_yx, moving_mask_yx, presets, *, min_gain=0.0,
                           fold_tol=1e-4, **kw):
    """Try ``presets`` in order (then :data:`DEFAULT_FALLBACKS`) until a result passes QC.

    Returns:
        tuple[RegResult, list[dict]]: the accepted (or best-scoring) result and the attempt log.
    """
    mask = M.eval_mask(fixed_mask_yx, fixed.shape[0])
    tried, best = [], None
    for p in list(dict.fromkeys(list(presets) + list(DEFAULT_FALLBACKS))):
        res = register_volume(fixed, moving, fixed_mask_yx, moving_mask_yx, p, **kw)
        ok, info = _accept(res, fixed[:, 1], moving[:, 1], mask, min_gain, fold_tol)
        tried.append({"preset": p, "accepted": ok, **info, "runtime_s": res.runtime_s})
        if best is None or (info["fold_frac"] <= fold_tol and info["lncc_after"] > best[1]):
            best = (res, info["lncc_after"])
        if ok:
            return res, tried
    return best[0], tried


def write_selection(path, best, table, extra=None):
    """Save the selection (best preset + ranking) as JSON for downstream pipeline use.

    The voxel size the benchmark ran with is stored as ``voxel_size_xyz_um`` so that
    :func:`load_selected_preset` (and ``wholistic_g5ht.py --preset auto``) can reject selections
    made with a different voxel size.
    """
    out = {"best_preset": best,
           "ranking": json.loads(table.reset_index().to_json(orient="records")) if table is not None else [],
           "voxel_size_xyz_um": list(DEFAULT_SPACING_XYZ), **(extra or {})}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


def simulate_fallback(df, chain, fold_tol=1e-4, min_gain=0.0):
    """Evaluate a per-frame fallback chain exactly as production would run it, from benchmark rows.

    Mirrors :func:`register_with_fallback` (what ``g5ht register`` runs for a ``p1>p2>...`` preset): the
    presets are tried in order, followed by :data:`DEFAULT_FALLBACKS` (those with rows), and the
    first result that does not fold (``fold_frac <= fold_tol``) **and** raises local NCC over the
    straightened input (``lncc_mean - warped lncc_mean >= min_gain``; the ``warped`` rows from
    ``benchmark existing``) is used. If none passes, the result production keeps is used: the
    first one tried, replaced by any later folding-free one with a higher ``lncc_mean``. Runtime
    is the sum of the presets tried. Without ``warped`` rows only the fold test is applied.

    Returns:
        tuple[pandas.DataFrame, dict[int, str]]: (rows named ``fb:<p1>><p2>...``, frame -> chosen preset).
    """
    import pandas as pd

    name = "fb:" + ">".join(chain)
    tries = list(dict.fromkeys(list(chain) + [p for p in DEFAULT_FALLBACKS if p in set(df["method"])]))
    by = {m: d.set_index("frame") for m, d in df[df["method"].isin(tries)].groupby("method")}
    if set(chain) - set(by):
        raise KeyError(f"missing benchmark rows for {set(chain) - set(by)}")
    inp = df[df["method"] == "warped"].set_index("frame")["lncc_mean"] if "warped" in set(df["method"]) else None
    rows, choice = [], {}
    for f in sorted(set.intersection(*(set(by[m].index) for m in chain))):
        spent, best = 0.0, None
        for m in tries:
            if f not in by[m].index:
                continue
            r = by[m].loc[f]
            spent += float(r.get("runtime_s", 0) or 0)
            folds_ok = (r.get("fold_frac", 0) or 0) <= fold_tol
            gain_ok = inp is None or f not in inp.index or r["lncc_mean"] - inp.loc[f] >= min_gain
            if best is None or (folds_ok and r["lncc_mean"] > best[1]["lncc_mean"]):
                best = (m, r)
            if folds_ok and gain_ok:
                best = (m, r)
                break
        m, r = best
        choice[f] = m
        rows.append({**r.to_dict(), "method": name, "frame": f, "runtime_s": spent, "chosen": m})
    return pd.DataFrame(rows), choice


def selection_path(dataset_dir, kind="preset"):
    """``REG_EVAL_DIR/<dataset>/selected_<kind>.json`` (kind: preset|wholistic).

    ``REG_EVAL_DIR`` is ``$G5HT_REG_EVAL_DIR`` or ``<repo>/registration_evaluation_outputs`` (the
    location the old g5ht-pipeline benchmark wrote to, so existing selections are found).
    """
    from pathlib import Path

    from ..common.paths import REG_EVAL_DIR

    name = Path(dataset_dir).with_suffix("").name if str(dataset_dir).endswith(".nd2") else Path(dataset_dir).name
    return REG_EVAL_DIR / name / f"selected_{kind}.json"


@functools.lru_cache(maxsize=None)  # reg.main runs once per volume; read/print once per dataset
def load_selected_preset(dataset_dir, default="baseline"):
    """Return the benchmark-selected elastix preset for a dataset, or ``default``.

    Reads ``selected_preset.json`` (see :func:`selection_path`) written by
    ``python -m registration.benchmark aggregate``. Fallback chains are returned as ``p1>p2``.
    A selection is ignored (with a warning) if it was benchmarked with a different voxel size
    than :data:`registration.data.DEFAULT_SPACING_XYZ`, or if no candidate was eligible.
    """
    sel = selection_path(dataset_dir, "preset")
    if not sel.exists():
        print(f"[auto] no {sel}; using {default!r}", flush=True)
        return default
    d = json.loads(sel.read_text())
    vox = d.get("voxel_size_xyz_um")
    if vox is None or not np.allclose(vox, DEFAULT_SPACING_XYZ, rtol=1e-3):
        print(f"[auto] WARNING: {sel} was benchmarked with voxel size {vox or d.get('spacing_xyz')} um, "
              f"not {tuple(DEFAULT_SPACING_XYZ)}; ignoring it and using {default!r}. "
              "Re-run the benchmark (`g5ht benchmark launch`).", flush=True)
        return default
    ranking = {r["method"]: r for r in d.get("ranking", [])}
    best = d["best_preset"]
    if best in ranking and not ranking[best].get("eligible", True):
        print(f"[auto] WARNING: no eligible preset in {sel} (all fold); using {default!r}", flush=True)
        return default
    best = best[3:] if best.startswith("fb:") else best
    print(f"[auto] using benchmark-selected preset {best!r}", flush=True)
    return best
