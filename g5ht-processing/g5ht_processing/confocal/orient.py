"""Step 8 (orient): make every spline start at the nose, using the manual nose annotation.

Inputs (``<ds>/``): ``spline.json`` (volume number -> (N, 2) (y, x) centerline points, unoriented),
``dilated.tif`` (positional worm-mask stack), ``orient_nose.csv`` from the nose annotator
(``frame,nose_y,nose_x``; frame 0 = the primary nose, other rows = constraint frames; frames are
POSITIONAL indices into ``label.tif``/``dilated.tif``).

Outputs: ``oriented.json`` (volume number -> oriented points, truncated to 350), ``oriented_flips.csv``
(frames whose orientation looks inconsistent with their neighbours), and with ``checks=True``
``spline_quality*.{csv,png,txt}``, ``spline_centerline_*.png``, ``oriented.png``, ``oriented_stack.tif``.

The flip state of all frames is solved globally by :func:`resolve_orientations` (Viterbi), so a
single mis-flipped frame cannot propagate to every later frame. The same solver is reused by the
NIR head/tail check.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import tifffile
import tqdm
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
from skimage import measure

from ..common.datasets import Dataset

INF = np.inf


# ---------------------------------------------------------------------------
# Generic Viterbi flip solver
# ---------------------------------------------------------------------------
def resolve_orientations(unary, d_same, d_flip):
    """Globally resolve a per-frame binary flip state by dynamic programming (Viterbi).

    Each frame ``k`` has two states: 0 = keep as-is, 1 = flipped. The total cost of a state
    sequence is the sum of per-frame unary costs plus, between consecutive frames, ``d_same[k]``
    when frames ``k-1`` and ``k`` are in the same state and ``d_flip[k]`` when they differ. The
    minimum-cost sequence is returned.

    Args:
        unary: (K, 2) array of per-frame costs for [keep, flip]. Use ``np.inf`` for a state that
            is forbidden (a hard anchor, e.g. an annotated nose); 0 for "no evidence"; or soft
            evidence such as a distance-to-nose margin.
        d_same: (K,) transition cost between frame k-1 and k if both keep the same relative
            orientation (``d_same[0]`` is ignored).
        d_flip: (K,) transition cost if the relative orientation changes (``d_flip[0]`` ignored).

    Returns:
        np.ndarray: (K,) bool, True where the frame must be flipped. Empty input -> empty array.

    Transition costs are "same vs different relative orientation", so flipping both frames costs
    ``d_same`` (relative orientation unchanged). To penalize *any* flip with a constant, pass
    ``d_same = 0`` and ``d_flip = penalty``.
    """
    unary = np.asarray(unary, float)
    K = len(unary)
    if K == 0:
        return np.zeros(0, bool)
    d_same = np.asarray(d_same, float)
    d_flip = np.asarray(d_flip, float)
    prev = unary[0].copy()
    back = np.zeros((K, 2), int)
    for k in range(1, K):
        cur = np.full(2, INF)
        for b in range(2):
            if not np.isfinite(unary[k, b]):
                continue
            best, best_a = INF, -1
            for a in range(2):
                if not np.isfinite(prev[a]):
                    continue
                c = prev[a] + (d_same[k] if a == b else d_flip[k])
                if c < best:
                    best, best_a = c, a
            if best_a >= 0:
                cur[b] = best + unary[k, b]
                back[k, b] = best_a
        prev = cur
    if not np.isfinite(prev).any():
        raise ValueError("resolve_orientations: no feasible state sequence (contradictory anchors)")
    s = int(np.argmin(prev))
    states = np.zeros(K, int)
    states[-1] = s
    for k in range(K - 1, 0, -1):
        s = back[k, s]
        states[k - 1] = s
    return states.astype(bool)


def _resample_spline(arr, n=64):
    """Arc-length resample an (M, 2) polyline to ``n`` (y, x) points.

    Resampling by arc length makes the frame-to-frame comparison invariant to how many raw
    points each spline has and to worm stretch/contraction, so the flip cost compares body
    *shape*, not point counts.
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) < 2:
        return np.repeat(arr[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(arr[:1], n, axis=0)
    t = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(t, cum, arr[:, 0]), np.interp(t, cum, arr[:, 1])], axis=1)


def _resolve_spline_orientations(sorted_vols, spline_dict, pos_constraints, n_resample=64):
    """Flip states of the confocal splines (dict positional index -> 0/1) via :func:`resolve_orientations`.

    Transition cost between consecutive non-empty frames = mean point-to-point distance of the
    arc-length-resampled splines with matching (``d_same``) vs reversed (``d_flip``) indexing.
    Using the *whole* body makes this robust: whole-worm translation adds equally to both terms,
    and when head and tail sit close together (coiling) the rest of the body disambiguates.
    Annotated noses (``pos_constraints`` = {positional_frame: (y, x)}) are hard anchors: only
    the state whose head is nearest the nose is allowed.
    """
    order, heads, resamp = [], {}, {}
    for pos, vol in enumerate(sorted_vols):
        arr = np.asarray(spline_dict[vol])
        if arr.ndim != 2 or len(arr) == 0:
            continue
        heads[pos] = (arr[0].astype(float), arr[-1].astype(float))
        resamp[pos] = _resample_spline(arr, n_resample)
        order.append(pos)
    if not order:
        return {}
    K = len(order)
    unary = np.zeros((K, 2))
    d_same = np.zeros(K)
    d_flip = np.zeros(K)
    for k, pos in enumerate(order):
        if pos in pos_constraints:
            nose = np.asarray(pos_constraints[pos], float)
            d0, d1 = np.linalg.norm(heads[pos][0] - nose), np.linalg.norm(heads[pos][1] - nose)
            unary[k, 1 if d0 <= d1 else 0] = INF
        if k:
            P, Q = resamp[order[k - 1]], resamp[pos]
            d_same[k] = float(np.mean(np.linalg.norm(P - Q, axis=1)))
            d_flip[k] = float(np.mean(np.linalg.norm(P - Q[::-1], axis=1)))
    flips = resolve_orientations(unary, d_same, d_flip)
    return {pos: int(f) for pos, f in zip(order, flips)}


def orient_all(last_pt, spline_dict, constrain_frames=None, constrain_noses=None):
    """Orient every frame's spline so that it starts at the nose.

    Args:
        last_pt: (y, x) nose position on positional frame 0 (or None).
        spline_dict: volume number -> (N, 2) unoriented spline points.
        constrain_frames / constrain_noses: extra positional frames with known (y, x) noses.

    Returns:
        dict: volume number -> spline points, flipped where needed and truncated to 350 points.
        Empty/invalid splines are passed through unchanged.
    """
    # spline_dict is keyed by volume number (failed volumes are absent); nose constraints index
    # label.tif by POSITIONAL frame, so constraints are positional and the output is keyed by volume.
    pos_constraints = {}
    if last_pt is not None:
        pos_constraints[0] = np.asarray(last_pt, float)
    if constrain_frames is not None and constrain_noses is not None:
        for frame, nose in zip(constrain_frames, constrain_noses):
            pos_constraints[int(frame)] = np.asarray(nose, float)
    sorted_vols = sorted(spline_dict.keys())
    states = _resolve_spline_orientations(sorted_vols, spline_dict, pos_constraints)
    out = {}
    for pos, vol in enumerate(sorted_vols):
        data = spline_dict[vol]
        arr = np.asarray(data)
        if arr.ndim != 2 or len(arr) == 0:
            out[vol] = data
            continue
        if states.get(pos, 0) == 1:
            data = data[::-1]
        out[vol] = data[:350]
    return out


def read_nose_csv(path, clip=512):
    """``orient_nose.csv`` -> ``(last_pt, constrain_frames, constrain_noses)`` as :func:`orient_all` wants."""
    df = pd.read_csv(path)
    nose_row = df[df["frame"] == 0].iloc[0]
    c = lambda v: int(np.clip(int(v), 0, clip))
    last_pt = [c(nose_row["nose_y"]), c(nose_row["nose_x"])]
    rows = df[df["frame"] != 0].sort_values("frame")
    if len(rows) == 0:
        return last_pt, None, None
    return (last_pt, [int(r["frame"]) for _, r in rows.iterrows()],
            [[c(r["nose_y"]), c(r["nose_x"])] for _, r in rows.iterrows()])


# ---------------------------------------------------------------------------
# Flip review log
# ---------------------------------------------------------------------------
def log_orientation_jumps(out_dict, out_dir, margin_frac=0.15, min_abs=3.0):
    """Write ``oriented_flips.csv`` flagging frames that look mis-oriented.

    For each non-empty frame the endpoints are compared with the nearest non-empty neighbours on
    both sides: ``cost_keep`` = head-to-head + tail-to-tail distance, ``cost_flip`` = the same if
    this single frame were flipped. A frame is flagged when flipping would markedly reduce the
    local endpoint discontinuity (relative gain > ``margin_frac`` and absolute gain > ``min_abs``
    px): a likely residual flip the global solve could not fix without an anchor. Because both
    endpoints are used, whole-body translation cancels, so fast real motion does not produce
    false flags. ``head_jump`` is kept for plotting.
    """
    sorted_vols = sorted(out_dict.keys())

    def endpoints(vol):
        pts = np.asarray(out_dict[vol], float)
        return None if pts.ndim != 2 or len(pts) == 0 else (pts[0], pts[-1])

    nonempty = [v for v in sorted_vols if endpoints(v) is not None]
    rows, prev_head = [], None
    for vol in sorted_vols:
        ep = endpoints(vol)
        head_jump = np.nan
        if ep is not None:
            head_jump = 0.0 if prev_head is None else float(np.linalg.norm(ep[0] - prev_head))
            prev_head = ep[0]
        rows.append({"volume": vol, "head_jump": head_jump, "flip_gain": np.nan, "flagged": False})
    by_vol = {r["volume"]: r for r in rows}
    for idx, vol in enumerate(nonempty):
        head, tail = endpoints(vol)
        nbs = ([nonempty[idx - 1]] if idx > 0 else []) + ([nonempty[idx + 1]] if idx < len(nonempty) - 1 else [])
        if not nbs:
            continue
        keep = flip = 0.0
        for nb in nbs:
            nh, nt = endpoints(nb)
            keep += float(np.linalg.norm(head - nh) + np.linalg.norm(tail - nt))
            flip += float(np.linalg.norm(tail - nh) + np.linalg.norm(head - nt))
        gain = (keep - flip) / (keep + flip + 1e-9)
        by_vol[vol]["flip_gain"] = float(gain)
        by_vol[vol]["flagged"] = bool(gain > margin_frac and (keep - flip) > min_abs)
    if not nonempty:
        return None
    df = pd.DataFrame(rows, columns=["volume", "head_jump", "flip_gain", "flagged"])
    out_csv = os.path.join(out_dir, "oriented_flips.csv")
    df.to_csv(out_csv, index=False)
    print(f"Orientation: wrote {out_csv} ({int(df['flagged'].sum())} frame(s) flagged for review).")
    return df


# ---------------------------------------------------------------------------
# Spline quality checks (spline points are (y, x); dilated.tif is positional)
# ---------------------------------------------------------------------------
def _worm_boundary_points(mask):
    contours = measure.find_contours(mask.astype(float), 0.5)
    return np.concatenate(contours, axis=0) if contours else None


def spline_quality_metrics(spline_points, worm_boundary):
    """Residual of each spline point to the nearest boundary point: summary dict + per-point array."""
    d = np.min(cdist(spline_points, worm_boundary), axis=1)
    return {"mean_residual": float(d.mean()), "median_residual": float(np.median(d)),
            "max_residual": float(d.max()), "std_residual": float(d.std())}, d


def check_spline_symmetry(spline_points, mask):
    """Distance-to-edge statistics sampled along the spline (low std = centred)."""
    dt = distance_transform_edt(mask)
    vals = [dt[int(round(y)), int(round(x))] for y, x in spline_points
            if 0 <= int(round(y)) < dt.shape[0] and 0 <= int(round(x)) < dt.shape[1]]
    if not vals:
        return {"mean_distance_to_edge": np.nan, "std_distance_to_edge": np.nan}
    return {"mean_distance_to_edge": float(np.mean(vals)), "std_distance_to_edge": float(np.std(vals))}


def visualize_spline_quality(image, pts, residuals, save_path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(image, cmap="gray")
    sc = axes[0].scatter(pts[:, 1], pts[:, 0], c=residuals, cmap="RdYlGn_r", s=30, edgecolors="black")
    plt.colorbar(sc, ax=axes[0], label="Residual Distance (px)")
    axes[0].set_title("Spline Residuals")
    axes[1].plot(residuals, linewidth=2)
    axes[1].axhline(np.mean(residuals), color="r", linestyle="--", label="Mean")
    axes[1].set(xlabel="Position along spline", ylabel="Residual Distance (px)", title="Residual Profile")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def visualize_centerline_alignment(image, pts, save_path):
    import matplotlib.pyplot as plt

    dt = distance_transform_edt(image > 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    im = axes[0].imshow(dt, cmap="viridis")
    for ax in axes:
        ax.plot(pts[:, 1], pts[:, 0], "r-" if ax is axes[0] else "cyan", linewidth=2, label="Spline")
        ax.plot(pts[0, 1], pts[0, 0], "go", markersize=10, label="Head")
        ax.plot(pts[-1, 1], pts[-1, 0], "r^", markersize=10, label="Tail")
        ax.legend()
    plt.colorbar(im, ax=axes[0], label="Distance to Edge (px)")
    axes[0].set_title("Distance Transform + Spline")
    axes[1].imshow(image, cmap="gray")
    axes[1].set_title("Spline Overlay")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def format_orientation_report(pts, residuals, header="SPLINE ORIENTATION QUALITY REPORT"):
    arc = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    return "\n".join(["=" * 50, header, "=" * 50, f"Spline length: {len(pts)} points", f"Arc length: {arc:.1f} px", "",
                      "Residual Statistics:", f"  Mean:   {np.mean(residuals):.2f} px (goal: <2px)",
                      f"  Median: {np.median(residuals):.2f} px",
                      f"  Std:    {np.std(residuals):.2f} px (goal: <1px for good symmetry)",
                      f"  Max:    {np.max(residuals):.2f} px", "=" * 50])


def run_quality_checks(out_dict, dilated, out_dir):
    """Per-frame spline residual/symmetry metrics vs the worm mask.

    Writes ``spline_quality.csv``, ``spline_quality_summary.png``, ``spline_quality_report.txt`` and
    residual / centerline figures for the median and worst frames.
    """
    import matplotlib.pyplot as plt

    sorted_vols = sorted(out_dict.keys())
    metric_cols = ["mean_residual", "median_residual", "max_residual", "std_residual"]
    rows, cache = [], {}
    for pos, vol in enumerate(tqdm.tqdm(sorted_vols, desc="Quality checks")):
        pts = np.asarray(out_dict[vol], float)
        base = {"volume": vol, "n_points": 0, "arc_length": np.nan, **{c: np.nan for c in metric_cols},
                "mean_distance_to_edge": np.nan, "std_distance_to_edge": np.nan}
        if pts.ndim != 2 or len(pts) < 2 or pos >= len(dilated):
            rows.append(base)
            continue
        mask = np.asarray(dilated[pos]) > 0
        boundary = _worm_boundary_points(mask)
        residuals, metrics = None, {c: np.nan for c in metric_cols}
        if boundary is not None:
            metrics, residuals = spline_quality_metrics(pts, boundary)
        base.update({"n_points": len(pts), "arc_length": float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))),
                     **metrics, **check_spline_symmetry(pts, mask)})
        rows.append(base)
        if residuals is not None:
            cache[vol] = (pts, residuals, mask)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "spline_quality.csv")
    df.to_csv(csv_path, index=False)
    print(f"Quality: wrote {csv_path}")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(df["volume"], df["mean_residual"], "-", label="mean residual")
    axes[0].fill_between(df["volume"], df["mean_residual"] - df["std_residual"], df["mean_residual"] + df["std_residual"], alpha=0.2)
    axes[0].set(ylabel="Residual to boundary (px)", title="Spline centerline residual per volume")
    axes[1].plot(df["volume"], df["std_distance_to_edge"], "-", color="C1")
    axes[1].set(ylabel="Std distance-to-edge (px)\n(low = symmetric)", xlabel="Volume")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "spline_quality_summary.png"), dpi=120)
    plt.close(fig)

    valid = df.dropna(subset=["mean_residual"])
    report = ["=" * 50, "SPLINE QUALITY REPORT (dataset aggregate)", "=" * 50, f"Frames analyzed: {len(valid)} / {len(df)}"]
    if len(valid):
        report += [f"Mean arc length: {valid['arc_length'].mean():.1f} px", "",
                   "Residual (spline -> boundary) across frames [px]:",
                   f"  mean of per-frame mean:   {valid['mean_residual'].mean():.2f}",
                   f"  mean of per-frame median: {valid['median_residual'].mean():.2f}",
                   f"  mean of per-frame std:    {valid['std_residual'].mean():.2f}",
                   f"  worst per-frame max:      {valid['max_residual'].max():.2f}", "",
                   "Distance-to-edge symmetry across frames [px]:",
                   f"  mean distance:            {valid['mean_distance_to_edge'].mean():.2f}",
                   f"  mean std (low=symmetric): {valid['std_distance_to_edge'].mean():.2f}", "=" * 50]
        worst_vol = int(valid.loc[valid["mean_residual"].idxmax(), "volume"])
        med_vol = int(valid.iloc[(valid["mean_residual"] - valid["mean_residual"].median()).abs().argmin()]["volume"])
        for tag, vol in [("median", med_vol), ("worst", worst_vol)]:
            if vol not in cache:
                continue
            pts, residuals, mask = cache[vol]
            visualize_spline_quality(mask, pts, residuals, os.path.join(out_dir, f"spline_quality_{tag}_vol{vol:04d}.png"))
            visualize_centerline_alignment(mask, pts, os.path.join(out_dir, f"spline_centerline_{tag}_vol{vol:04d}.png"))
            report += ["", format_orientation_report(pts, residuals, header=f"{tag.upper()} FRAME (volume {vol})")]
    txt = "\n".join(report)
    print(txt)
    with open(os.path.join(out_dir, "spline_quality_report.txt"), "w") as f:
        f.write(txt + "\n")
    return df


def write_overview_figures(out_dict, dilated, out_dir):
    """``oriented.png`` (all splines, nose dots, time-coloured) and ``oriented_stack.tif`` (RGB per frame)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    sorted_vols = sorted(out_dict.keys())
    n = len(sorted_vols)
    cmap = plt.get_cmap("viridis")
    fig = plt.figure()
    plt.imshow(np.ones((512, 512)), cmap="gray", vmin=0, vmax=1)
    for pos, vol in enumerate(sorted_vols):
        if len(out_dict[vol]) == 0:
            continue
        y, x = np.array(out_dict[vol]).T
        color = cmap(pos / (n - 1)) if n > 1 else cmap(0.0)
        plt.scatter(x[0], y[0], color=color)
        plt.plot(x, y, color=color)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "oriented.png"))
    plt.close(fig)

    frames = []
    fig = plt.figure(figsize=(dilated.shape[2] / 100, dilated.shape[1] / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    for pos, vol in enumerate(tqdm.tqdm(sorted_vols, desc="oriented_stack")):
        fig.clf()
        ax = fig.add_subplot(111)
        ax.imshow(dilated[pos], cmap="gray", vmin=0, vmax=1)
        if len(out_dict[vol]):
            y, x = np.array(out_dict[vol]).T
            color = cmap(pos / (n - 1)) if n > 1 else cmap(0.0)
            ax.scatter(x[0], y[0], color=color, s=50)
            ax.plot(x, y, color=color, linewidth=2)
        ax.set_axis_off()
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        canvas.draw()
        s, (w, h) = canvas.print_to_buffer()
        frames.append(np.frombuffer(s, np.uint8).reshape((h, w, 4))[:, :, :3])
    plt.close(fig)
    if frames:
        tifffile.imwrite(os.path.join(out_dir, "oriented_stack.tif"), np.stack(frames), photometric="rgb",
                         compression="deflate", compressionargs={"level": 9})


# ---------------------------------------------------------------------------
def run(ds: Dataset, cfg=None, *, force=False, checks=True) -> dict:
    """Step 8 for one dataset: ``spline.json`` + ``orient_nose.csv`` -> ``oriented.json`` (+ checks).

    Always re-runs (it is cheap and the nose annotation may have changed); ``force`` is accepted
    for interface symmetry.
    """
    out_dir = ds.dir
    csv_path = ds.path("orient_nose.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found: annotate the nose first (notebooks/annotate_nose.ipynb)")
    last_pt, c_frames, c_noses = read_nose_csv(csv_path)
    with open(ds.path("spline.json")) as f:
        spline_dict = {int(k): v for k, v in json.load(f).items()}
    out_dict = orient_all(last_pt, spline_dict, c_frames, c_noses)
    with open(ds.path("oriented.json"), "w") as f:
        json.dump(out_dict, f, indent=4)
    log_orientation_jumps(out_dict, out_dir)
    if checks:
        dilated = tifffile.imread(ds.path("dilated.tif"))
        run_quality_checks(out_dict, dilated, out_dir)
        write_overview_figures(out_dict, dilated, out_dir)
    return out_dict
