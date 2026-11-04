"""Head/tail check of the NIR spline against the DeepLabCut nose and grinder points.

``orient.orient_splines`` decides head vs tail from intensity profiles and frame-to-frame
continuity only; one wrong greedy decision can propagate. The DLC points are independent
evidence: per frame the spline end nearest the DLC **nose** should be index 0, and the grinder
should be nearer the head end than the tail end. Votes are smoothed with a Viterbi path (a flip
between consecutive frames costs ``switch_penalty``) so single-frame DLC glitches do not flip.

Conventions: splines are (row, col); ``pos_feature`` is (x, y, conf) = (col, row, conf).

Outputs in ``<ds>/nir/``: ``orient_check.csv`` (frame, d_head, d_tail, grinder_vote, vote, conf,
applied_flip), ``orient_check.png``. Manual corrections live in ``orient_manual.csv``
(frame, flip) and are applied by :func:`apply_manual` / re-applied by the pipeline.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .params import Params

CHECK_CSV = "orient_check.csv"
CHECK_PNG = "orient_check.png"
MANUAL_CSV = "orient_manual.csv"


# ---------------------------------------------------------------------------------------------
# evidence
# ---------------------------------------------------------------------------------------------
def dlc_points_rowcol(pos_feature, min_conf=0.5):
    """``(nose_rc (N,2), grinder_rc (N,2))`` in (row, col); NaN where confidence < min_conf."""
    pf = np.asarray(pos_feature, float)
    out = []
    for j in (0, 2):  # nose, grinder
        xy = pf[:, 0:2, j]
        rc = xy[:, ::-1].copy()          # (x, y) -> (row, col)
        rc[pf[:, 2, j] < min_conf] = np.nan
        out.append(rc)
    return out[0], out[1]


def end_distances(splines, points_rc):
    """``(d_head, d_tail)`` (N,) px from a per-frame point to spline[0] and spline[-1]; NaN if missing."""
    n = len(splines)
    d_head = np.full(n, np.nan)
    d_tail = np.full(n, np.nan)
    for k, spl in enumerate(splines):
        p = points_rc[k]
        if spl is None or not np.all(np.isfinite(p)):
            continue
        d_head[k] = np.hypot(*(np.asarray(spl[0], float) - p))
        d_tail[k] = np.hypot(*(np.asarray(spl[-1], float) - p))
    return d_head, d_tail


def frame_votes(splines, pos_feature, margin_px=15.0, min_conf=0.5):
    """Per-frame evidence that the spline is flipped (head at index -1).

    Returns a DataFrame with ``d_head``, ``d_tail`` (nose), ``g_head``, ``g_tail`` (grinder),
    ``nose_vote`` / ``grinder_vote`` in {-1 keep, 0 abstain, +1 flip}, and ``vote`` (combined,
    nose weighted 1, grinder 0.5) and ``conf`` (|vote| in [0, 1.5]).
    """
    nose, grinder = dlc_points_rowcol(pos_feature, min_conf)
    d_head, d_tail = end_distances(splines, nose)
    g_head, g_tail = end_distances(splines, grinder)

    def vote(dh, dt):
        v = np.zeros(len(dh))
        ok = np.isfinite(dh) & np.isfinite(dt) & (np.abs(dh - dt) > margin_px)
        v[ok] = np.where(dt[ok] < dh[ok], 1.0, -1.0)
        return v

    nv, gv = vote(d_head, d_tail), vote(g_head, g_tail)
    combined = nv + 0.5 * gv
    return pd.DataFrame({"frame": np.arange(len(splines)), "d_head": d_head, "d_tail": d_tail,
                         "g_head": g_head, "g_tail": g_tail, "nose_vote": nv, "grinder_vote": gv,
                         "vote": combined, "conf": np.abs(combined)})


# ---------------------------------------------------------------------------------------------
# Viterbi smoothing
# ---------------------------------------------------------------------------------------------
def viterbi_flips(evidence_keep, evidence_flip, switch_penalty=4.0):
    """Two-state Viterbi path (0 keep, 1 flip) over frames.

    Args:
        evidence_keep, evidence_flip: (N,) non-negative support for each state per frame
            (0 = no information). Costs are ``-evidence``.
        switch_penalty: cost of changing state between consecutive frames.
    Returns:
        (N,) bool, True where the frame should be flipped.
    """
    ek = np.nan_to_num(np.asarray(evidence_keep, float))
    ef = np.nan_to_num(np.asarray(evidence_flip, float))
    n = len(ek)
    if n == 0:
        return np.zeros(0, bool)
    cost = np.stack([-ek, -ef], axis=1)                 # (N, 2)
    acc = np.zeros((n, 2))
    back = np.zeros((n, 2), dtype=np.int8)
    acc[0] = cost[0]
    for t in range(1, n):
        for s in (0, 1):
            stay = acc[t - 1, s]
            switch = acc[t - 1, 1 - s] + switch_penalty
            if switch < stay:
                acc[t, s] = switch + cost[t, s]
                back[t, s] = 1 - s
            else:
                acc[t, s] = stay + cost[t, s]
                back[t, s] = s
    path = np.zeros(n, dtype=np.int8)
    path[-1] = int(np.argmin(acc[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path.astype(bool)


def decide_flips(votes: pd.DataFrame, switch_penalty=4.0):
    """Frames to flip from the vote table (Viterbi over keep/flip evidence)."""
    v = votes["vote"].to_numpy()
    return viterbi_flips(np.clip(-v, 0, None), np.clip(v, 0, None), switch_penalty)


# ---------------------------------------------------------------------------------------------
# applying flips
# ---------------------------------------------------------------------------------------------
def flip_frames(rez: dict, frames, record_key=None):
    """Flip the listed frames in place (all per-point arrays + ``flipped``); then refit PCA + posture
    should be rerun by the caller."""
    from .orient import _flip_single_frame

    frames = [int(k) for k in frames if rez["splines"][int(k)] is not None]
    for k in frames:
        _flip_single_frame(rez, k)
    if record_key is not None and frames:
        prev = np.asarray(rez.get(record_key, np.zeros(0, int)), int)
        rez[record_key] = np.unique(np.concatenate([prev, np.asarray(frames, int)]))
    return frames


def refresh_derived(rez: dict, p: Params, n_pcs=4, verbose=False):
    """Recompute everything downstream of the spline orientation (PCA, posture)."""
    from . import posture
    from .orient import refit_pca

    out = refit_pca(rez, n_pcs=n_pcs)
    rez.update(out)
    rez["posture"] = posture.compute_posture_metrics(rez, p, verbose=verbose)
    return rez


def check_in_memory(rez: dict, p: Params, apply=True, verbose=True):
    """Vote + Viterbi on an in-memory ``rez``; optionally apply the flips. Returns the vote table."""
    pf = np.asarray(rez["pos_feature"])
    if len(pf) != len(rez["splines"]) and rez.get("frame_indices") is not None:
        pf = pf[np.asarray(rez["frame_indices"], int)]      # p.frames was a subset of the recording
    votes = frame_votes(rez["splines"], pf, p.orient_margin_px, p.min_feat_conf)
    flip = decide_flips(votes, p.orient_switch_penalty)
    votes["suggested_flip"] = flip
    votes["applied_flip"] = False
    if apply and flip.any():
        done = flip_frames(rez, np.flatnonzero(flip), record_key="auto_flips")
        votes.loc[done, "applied_flip"] = True
        refresh_derived(rez, p)
    n_inf = int((votes["conf"] > 0).sum())
    if verbose:
        print(f"[orient_check] {n_inf}/{len(votes)} frames with DLC evidence; "
              f"{int(flip.sum())} frame(s) flagged as flipped"
              + (f", {int(votes['applied_flip'].sum())} flipped" if apply else " (not applied)"))
    rez["orient_check"] = {"n_flagged": int(flip.sum()), "n_applied": int(votes["applied_flip"].sum()),
                           "margin_px": float(p.orient_margin_px), "switch_penalty": float(p.orient_switch_penalty),
                           "vote": votes["vote"].to_numpy(), "suggested_flip": flip}
    return votes


def plot_check(votes: pd.DataFrame, rez: dict, h5_path=None, out_png=None, n_worst=8):
    """Timeline of votes / flips + montage of the frames with the strongest flip evidence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fr = votes["frame"].to_numpy()
    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    gs = fig.add_gridspec(3, n_worst, height_ratios=[1.2, 1, 1.4])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(fr, votes["d_head"], lw=0.5, label="nose to spline[0] (head end)")
    ax.plot(fr, votes["d_tail"], lw=0.5, label="nose to spline[-1] (tail end)")
    ax.set_ylabel("distance (px)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("DLC nose vs spline ends — a correctly oriented frame has the nose near spline[0]")
    ax2 = fig.add_subplot(gs[1, :], sharex=ax)
    ax2.plot(fr, votes["vote"], ".", ms=2, label="vote (+1 flip / −1 keep; grinder ±0.5)")
    sug = votes["suggested_flip"].to_numpy(bool) if "suggested_flip" in votes else np.zeros(len(fr), bool)
    app = votes["applied_flip"].to_numpy(bool) if "applied_flip" in votes else np.zeros(len(fr), bool)
    if sug.any():
        ax2.fill_between(fr, -1.6, 1.6, where=sug, color="orange", alpha=0.3, label="Viterbi: flipped")
    if app.any():
        ax2.plot(fr[app], np.full(app.sum(), 1.4), "r|", ms=8, label="applied")
    ax2.set_ylim(-1.7, 1.7)
    ax2.set_xlabel("NIR frame")
    ax2.legend(loc="upper right", fontsize=8)
    # montage of strongest flip evidence (after application these should look correct)
    order = np.argsort(-votes["vote"].to_numpy())[:n_worst]
    imgs = None
    if h5_path is not None and len(order):
        try:
            from .utils import load_img_nir

            imgs = load_img_nir(h5_path, [int(fr[i]) for i in order])
        except Exception as e:  # noqa: BLE001
            print(f"[orient_check] montage skipped: {e}")
    for j, i in enumerate(order):
        a = fig.add_subplot(gs[2, j])
        k = int(fr[i])
        if imgs is not None:
            a.imshow(imgs[j], cmap="gray")
        spl = rez["splines"][k]
        if spl is not None:
            a.plot(spl[:, 1], spl[:, 0], "-", color="lime", lw=1)
            a.plot(spl[0, 1], spl[0, 0], "o", color="dodgerblue", ms=5)
        pf = np.asarray(rez["pos_feature"][k])
        a.plot(pf[0, 0], pf[1, 0], "y*", ms=9, label="DLC nose")
        a.plot(pf[0, 2], pf[1, 2], "m^", ms=6, label="DLC grinder")
        a.set_title(f"frame {k}  vote {votes['vote'].iloc[i]:+.1f}", fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
    if len(order):
        fig.axes[-1].legend(fontsize=7, loc="lower right")
    if out_png:
        fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------------------------
# dataset-level entry points
# ---------------------------------------------------------------------------------------------
def _paths(ds):
    nir = ds.nir_dir
    return (os.path.join(nir, "nir_rez.h5"), os.path.join(nir, "nir_params.json"),
            os.path.join(nir, CHECK_CSV), os.path.join(nir, CHECK_PNG), os.path.join(nir, MANUAL_CSV))


def _load(ds, cfg=None):
    from .pipeline import params_for
    from .rez import load_rez_h5

    rez_path, params_path, *_ = _paths(ds)
    p = params_for(ds, cfg)
    rez = load_rez_h5(rez_path, load_seg=True, load_skeleton=True, load_per_frame=True)
    return rez, p, rez_path


def run(ds, cfg=None, apply=True) -> bool:
    """Check (and by default fix) the head/tail orientation of ``<ds>/nir/nir_rez.h5``."""
    from .rez import save_rez_h5

    rez_path, _, csv_path, png_path, manual_csv = _paths(ds)
    if not os.path.exists(rez_path):
        print(f"[orient_check] {ds.name}: no nir_rez.h5")
        return False
    rez, p, _ = _load(ds, cfg)
    votes = check_in_memory(rez, p, apply=apply)
    votes.to_csv(csv_path, index=False)
    plot_check(votes, rez, ds.nir_h5 if os.path.exists(ds.nir_h5) else None, png_path)
    print(f"[orient_check] wrote {csv_path} and {png_path}")
    if apply and votes["applied_flip"].any():
        if os.path.exists(manual_csv):
            apply_manual_to_rez(rez, manual_csv, p)
        save_rez_h5(rez, rez_path)
        print(f"[orient_check] re-saved {rez_path}")
    return True


def read_manual_csv(path):
    """``orient_manual.csv`` -> sorted frames marked flip=1 (a bare 'frame' column means flip)."""
    df = pd.read_csv(path)
    if "flip" in df.columns:
        df = df[df["flip"].astype(int) == 1]
    return np.unique(df["frame"].astype(int).to_numpy())


def apply_manual_to_rez(rez: dict, csv_path, p: Params, frames=None):
    """Apply manual flips (CSV or explicit frames) in memory; records them in ``rez['manual_flips']``."""
    frames = read_manual_csv(csv_path) if frames is None else np.asarray(frames, int)
    done = flip_frames(rez, frames, record_key="manual_flips")
    if done:
        refresh_derived(rez, p)
    print(f"[orient_check] manual flips applied to {len(done)} frame(s)")
    return done


def apply_manual(ds, csv_path=None, frames=None) -> bool:
    """CLI ``g5ht nir flip``: apply ``nir/orient_manual.csv`` (or ``--frames``) to nir_rez.h5 on disk."""
    from .rez import save_rez_h5

    rez_path, _, _, _, manual_csv = _paths(ds)
    csv_path = csv_path or manual_csv
    if frames is None and not os.path.exists(csv_path):
        print(f"[orient_check] {ds.name}: no {csv_path} and no --frames")
        return False
    rez, p, _ = _load(ds)
    done = apply_manual_to_rez(rez, csv_path, p, frames=frames)
    if done:
        save_rez_h5(rez, rez_path)
        print(f"[orient_check] re-saved {rez_path}")
    return True
