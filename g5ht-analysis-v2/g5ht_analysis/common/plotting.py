"""Small drawing helpers shared by the figure modules (kymograph imshow, state shading, run shading)."""
from __future__ import annotations

import numpy as np

from .signals import runs
from .style import STATE_COLORS


def kymo(ax, K, t, x, cmap, vmin, vmax, origin="upper"):
    """imshow of a (T, X) kymograph with time on x and the A-P axis on y, anterior at the top
    (= the ``_kymo`` of spatiotemporal_figures / flow_figures / pres_figures / space_info_figures / story_utils)."""
    dt = (t[1] - t[0]) if len(t) > 1 else 1.0
    dx = (x[1] - x[0]) if len(x) > 1 else 1.0
    return ax.imshow(np.asarray(K).T, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, origin=origin,
                     extent=(t[0] - dt / 2, t[-1] + dt / 2, x[-1] + dx / 2, x[0] - dx / 2), interpolation="nearest")


def shade_states(ax, t, state, dt, colors=STATE_COLORS, alpha=0.25, skip=(0,)):
    """Forward / reverse raster behind a trace (= spatiotemporal_figures._shade)."""
    s = np.asarray(state, float)
    for k, c in colors.items():
        if k in skip:
            continue
        for a, b in runs(s == k):
            ax.axvspan(t[a] - dt / 2, t[b - 1] + dt / 2, color=c, alpha=alpha, lw=0)


def shade_runs(ax, t, mask, color, alpha=0.22, y0=None, y1=None):
    """Shade every run of ``mask`` (= pres_figures._rev_shade / the notebooks' ``shade``)."""
    for a, b in runs(np.asarray(mask, bool)):
        if y0 is None:
            ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha, lw=0)
        else:
            ax.fill_between([t[a], t[min(b, len(t) - 1)]], y0, y1, color=color, lw=0)


def lines_by_group(ax, x, Y: dict, groups: dict, colors, mean_lw=2.2, lw=0.7, alpha=0.4, label=True):
    """Thin per-worm lines coloured by group plus thick group means. ``Y`` {worm: (n,)}, ``groups`` {worm: group}."""
    for g in sorted(set(groups.values())):
        ys = [Y[w] for w in Y if groups[w] == g]
        for y in ys:
            ax.plot(x, y, c=colors[g], lw=lw, alpha=alpha)
        if ys:
            ax.plot(x, np.nanmean(ys, 0), c=colors[g], lw=mean_lw, label=g if label else None)


def tight_x(ax, t):
    ax.set_xlim(t[0], t[-1])
