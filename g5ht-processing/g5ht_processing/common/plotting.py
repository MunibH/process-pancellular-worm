"""Matplotlib defaults (call explicitly; nothing happens at import time)."""
from __future__ import annotations


def font_family():
    import matplotlib.font_manager as fm

    return "Arial" if any("Arial" in f for f in fm.findSystemFonts(fontext="ttf")) else "sans-serif"


def default_plt_params(size=15):
    import matplotlib

    matplotlib.rc("font", family=font_family(), weight="normal", size=size)


def pretty_plot(figsize=(6, 4), fontsize=20, tick_dir="out", tick_length=5, tick_width=1, spine_width=0.75,
                top_border=False, right_border=False):
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = font_family()
    plt.rcParams.update({"font.size": fontsize, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.tick_params(direction=tick_dir, length=tick_length, width=tick_width)
    for sp in ax.spines.values():
        sp.set_linewidth(spine_width)
    if not top_border:
        ax.spines["top"].set_visible(False)
    if not right_border:
        ax.spines["right"].set_visible(False)
    return fig, ax
