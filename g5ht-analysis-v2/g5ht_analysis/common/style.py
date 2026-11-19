"""One place for figure style, colours and colour maps (merges spatiotemporal_figures / pres_figures /
story_utils ``set_style`` and the colour tables spread over norm_decode, states, signal_behavior, flow_figures)."""
from __future__ import annotations

import os

import matplotlib.colors as mcolors
import numpy as np

GROUPS = ("g5ht", "gfp")
GROUP_COLORS = {"g5ht": "#1b7837", "gfp": "#762a83"}           # sensor green, GFP control purple (everywhere)
GLAB = {"g5ht": "g5HT sensor", "gfp": "GFP control"}            # spatiotemporal / presentation label
GLAB_FLOW = {"g5ht": "GRAB-5HT", "gfp": "GFP control"}          # flow figures used this wording
C_SENSOR, C_GFP = GROUP_COLORS["g5ht"], GROUP_COLORS["gfp"]

STATE_NAMES = {1: "forward", 0: "pause", -1: "reverse"}
# three historical pause greys: norm_decode '#dddddd' (kymograph/decoding figures), states '#bdbdbd' (state QC
# figures), signal_behavior '#999999' (phase figures, name-keyed). Keep them distinguishable by name.
STATE_COLORS = {1: "#2c7bb6", 0: "#dddddd", -1: "#d7191c"}           # norm_decode / spatiotemporal / flow
STATE_COLORS_QC = {1: "#2c7bb6", 0: "#bdbdbd", -1: "#d7191c"}        # states.py figures
STATE_COLORS_BY_NAME = {"forward": "#2c7bb6", "pause": "#999999", "reverse": "#d7191c"}   # signal_behavior
SPEED_COLOR = "#1b9e77"
C_REV, C_LEVEL, C_KYMO, C_MODES = "#d7191c", "#404040", "#1b9e77", "#7570b3"   # presentation (reversal story)
MODE_COLORS = {"ratio": "#d62728", "ratio_static": "#ff9896", "regress_rfp_modes": "#1f77b4", "gfp_nuisance": "#17becf"}
REC_COLORS = {"sensor": "#1f77b4", "control": "#7f7f7f"}
CONTROL_COLORS = ["#7f7f7f", "#bcbd22", "#8c564b"]
SCHEME_COLORS = {"g5ht>g5ht": "#1b7837", "g5ht>gfp": "#a6dba0", "gfp>gfp": "#762a83", "gfp>g5ht": "#c2a5cf",
                 "all>g5ht": "#e08214", "all>gfp": "#fdb863"}
CM_ABS, CM_FLUC, CM_ANG, CM_MAP = "magma", "RdBu_r", "PuOr", "RdBu_r"
NULL_C = "0.6"

_PRESETS = {
    # spatiotemporal_figures.set_style(font): notebooks / cached-data figures
    "default": lambda font: {"figure.dpi": 110, "savefig.dpi": 200, "font.size": font, "axes.titlesize": font + 1,
                             "axes.labelsize": font, "legend.fontsize": font - 1, "xtick.labelsize": font - 1,
                             "ytick.labelsize": font - 1, "axes.spines.top": False, "axes.spines.right": False,
                             "legend.frameon": False, "image.interpolation": "nearest", "figure.facecolor": "white",
                             "axes.linewidth": 0.8, "lines.linewidth": 1.2},
    # pres_figures.set_style(): presentation figures
    "presentation": lambda font: {"figure.dpi": 110, "savefig.dpi": 200, "font.size": 13, "axes.titlesize": 15,
                                  "axes.labelsize": 13, "legend.fontsize": 11, "xtick.labelsize": 11,
                                  "ytick.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
                                  "legend.frameon": False, "image.interpolation": "nearest",
                                  "figure.facecolor": "white", "axes.linewidth": 1.0, "lines.linewidth": 1.8,
                                  "axes.titleweight": "medium"},
    # story_utils.set_style(): artifact story figures
    "story": lambda font: {"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
                           "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                           "legend.frameon": False, "legend.fontsize": 9, "axes.titleweight": "medium",
                           "figure.facecolor": "white", "savefig.facecolor": "white", "image.interpolation": "nearest"},
}


def set_style(preset: str | int = "default", font: int = 12):
    """Apply one of the rcParams presets ('default' = notebook figures, 'presentation', 'story').
    A number as the first argument is the font size of the default preset (the old ``set_style(font)`` of the
    flow / spatiotemporal figure modules)."""
    import matplotlib as mpl

    if not isinstance(preset, str):
        preset, font = "default", int(preset)
    mpl.rcParams.update(_PRESETS[preset](font))


def cmaps() -> dict:
    """Named colour maps; cmcrameri / cmocean when installed (flow_figures.CM), matplotlib fallbacks otherwise.
    ``speed`` = matplotlib 'cool' (cyan -> magenta): set by the user for the flow arrows, keep."""
    import matplotlib.pyplot as plt

    cm = {"signal": "magma", "speed": plt.colormaps["cool"], "div": "RdBu_r", "curl": "PRGn", "phase": "twilight",
          "fluc": "RdBu_r", "rel": "cividis", "time": "viridis", "abs": CM_ABS, "map": CM_MAP, "ang": CM_ANG}
    try:
        import cmcrameri.cm as cc

        cm.update(signal=cc.lipari, fluc=cc.vik, rel=cc.davos, time=cc.batlow)
    except Exception:  # noqa: BLE001
        pass
    try:
        import cmocean.cm as co

        cm.update(div=co.balance, curl=co.curl, phase=co.phase)
    except Exception:  # noqa: BLE001
        pass
    return cm


def savefig(fig, name: str, study: str, formats=("png", "svg"), **kw):
    """Save ``fig`` as ``figures/<study>/<name>.<fmt>`` for each format (bbox tight). Returns the fig."""
    from .paths import fig_dir

    d = fig_dir(study)
    kw.setdefault("bbox_inches", "tight")
    for f in formats:
        fig.savefig(os.path.join(d, f"{name}.{f}"), **kw)
    return fig


# ----------------------------------------------------------------------------- the blue-grey-red signal colour map
# (plot_utils.CUSTOM_CMAP of the old g5ht-analysis: used by the side-view signal movies and the old QC dashboards)
def _custom_cmap():
    import numpy as np
    from matplotlib.colors import ListedColormap

    colormap_data = np.array([
        [0,0,157],[0,3,158],[0,6,160],[0,9,162],[0,12,163],[0,14,165],
        [0,17,166],[0,20,168],[0,23,169],[0,26,171],[0,29,172],[0,32,174],
        [0,35,175],[0,38,177],[0,40,179],[0,43,180],[0,46,182],[0,49,183],
        [0,52,185],[0,55,186],[0,58,188],[0,61,189],[0,63,191],[0,66,193],
        [0,69,194],[0,72,196],[0,75,197],[0,78,199],[0,81,200],[0,84,202],
        [0,87,203],[0,89,205],[0,92,207],[0,95,208],[0,98,210],[0,101,211],
        [0,104,213],[0,107,214],[0,110,216],[0,113,217],[0,115,219],[0,118,220],
        [0,121,222],[0,124,224],[0,127,225],[0,130,227],[0,133,228],[0,136,230],
        [0,138,231],[0,141,233],[0,144,234],[0,147,236],[0,150,238],[0,153,239],
        [0,156,241],[0,159,242],[0,162,244],[0,164,245],[0,167,247],[0,170,248],
        [0,173,250],[0,176,252],[0,179,253],[0,182,255],[1,184,255],[3,184,254],
        [6,183,253],[9,183,251],[11,183,250],[14,183,249],[17,183,247],[19,182,246],
        [22,182,244],[25,182,243],[27,182,242],[30,181,240],[33,181,239],[35,181,237],
        [38,181,236],[40,181,235],[43,180,233],[46,180,232],[48,180,231],[51,180,229],
        [54,179,228],[56,179,226],[59,179,225],[62,179,224],[64,179,222],[67,178,221],
        [70,178,219],[72,178,218],[75,178,217],[78,178,215],[80,177,214],[83,177,213],
        [86,177,211],[88,177,210],[91,176,208],[94,176,207],[96,176,206],[99,176,204],
        [102,176,203],[104,175,202],[107,175,200],[109,175,199],[112,175,197],[115,174,196],
        [117,174,195],[120,174,193],[123,174,192],[125,174,190],[128,173,189],[131,173,188],
        [133,173,186],[136,173,185],[139,173,184],[141,172,182],[144,172,181],[147,172,179],
        [149,172,178],[152,171,177],[155,171,175],[157,171,174],[160,171,173],[163,171,171],
        [165,170,170],[168,170,168],[170,169,167],[171,167,167],[173,165,166],[174,163,165],
        [175,161,165],[177,159,164],[178,158,163],[179,156,163],[181,154,162],[182,152,161],
        [183,150,160],[185,148,160],[186,146,159],[188,144,158],[189,142,158],[190,140,157],
        [192,138,156],[193,136,156],[194,135,155],[196,133,154],[197,131,154],[198,129,153],
        [200,127,152],[201,125,151],[202,123,151],[204,121,150],[205,119,149],[207,117,149],
        [208,115,148],[209,114,147],[211,112,147],[212,110,146],[213,108,145],[215,106,145],
        [216,104,144],[217,102,143],[219,100,142],[220,98,142],[221,96,141],[223,94,140],
        [224,92,140],[226,91,139],[227,89,138],[228,87,138],[230,85,137],[231,83,136],
        [232,81,136],[234,79,135],[235,77,134],[236,75,133],[238,73,133],[239,71,132],
        [241,69,131],[242,68,131],[243,66,130],[245,64,129],[246,62,129],[247,60,128],
        [249,58,127],[250,56,127],[251,54,126],[253,52,125],[254,50,124],[255,48,124],
        [254,48,123],[252,47,121],[250,47,120],[248,47,118],[246,46,117],[244,46,116],
        [241,46,114],[239,45,113],[237,45,112],[235,45,110],[233,44,109],[231,44,107],
        [229,44,106],[226,43,105],[224,43,103],[222,43,102],[220,42,100],[218,42,99],
        [216,42,98],[214,41,96],[212,41,95],[209,41,94],[207,40,92],[205,40,91],
        [203,40,89],[201,39,88],[199,39,87],[197,38,85],[194,38,84],[192,38,83],
        [190,37,81],[188,37,80],[186,37,78],[184,36,77],[182,36,76],[180,36,74],
        [177,35,73],[175,35,71],[173,35,70],[171,34,69],[169,34,67],[167,34,66],
        [165,33,65],[162,33,63],[160,33,62],[158,32,60],[156,32,59],[154,32,58],
        [152,31,56],[150,31,55],[148,31,54],[145,30,52],[143,30,51],[141,30,49],
        [139,29,48],[137,29,47],[135,29,45],[133,28,44],[130,28,42],[128,28,41],
        [126,27,40],[124,27,38],[122,27,37],[120,26,36]
    ])
    return ListedColormap(colormap_data / 255.0, name="custom_cmap")


CUSTOM_CMAP = None


def custom_cmap():
    """The blue-grey-red signal colour map (built on first use)."""
    global CUSTOM_CMAP
    if CUSTOM_CMAP is None:
        CUSTOM_CMAP = _custom_cmap()
    return CUSTOM_CMAP


class CenteredPowerNorm(mcolors.Normalize):
    """Normalize that centres *vcenter* at 0.5 in the colour-map and applies
    a power-law (gamma) stretch independently on each side.

    Useful for diverging colour-maps (e.g. RdBu) where the neutral colour
    should sit at a specific data value (e.g. encounter time) and the data
    distribution is skewed.

    Parameters
    ----------
    gamma : float
        Exponent for the power-law.  ``gamma < 1`` expands small
        deviations from *vcenter*; ``gamma > 1`` compresses them.
    vcenter : float
        Data value mapped to the middle of the colour-map (0.5).
    vmin, vmax : float
        Data limits.
    """

    def __init__(self, gamma: float = 1.0, vcenter: float = 0.0,
                 vmin: float = None, vmax: float = None, clip: bool = False):
        self.gamma = gamma
        self._vcenter = vcenter
        super().__init__(vmin, vmax, clip)

    @property
    def vcenter(self):
        return self._vcenter

    @vcenter.setter
    def vcenter(self, value):
        self._vcenter = value

    def __call__(self, value, clip=None):
        result = np.ma.asarray(value, dtype=float)
        self.autoscale_None(result)
        vmin, vcenter, vmax = self.vmin, self._vcenter, self.vmax

        # Clamp vcenter inside [vmin, vmax]
        vcenter = np.clip(vcenter, vmin, vmax)

        out = np.ma.empty_like(result)

        # --- below vcenter: map [vmin, vcenter] → [0, 0.5] ---
        below = result <= vcenter
        if vcenter != vmin:
            x = np.clip((vcenter - result[below]) / (vcenter - vmin), 0, 1)
            out[below] = 0.5 - 0.5 * np.power(x, self.gamma)
        else:
            out[below] = 0.5

        # --- above vcenter: map [vcenter, vmax] → [0.5, 1.0] ---
        above = ~below
        if vmax != vcenter:
            x = np.clip((result[above] - vcenter) / (vmax - vcenter), 0, 1)
            out[above] = 0.5 + 0.5 * np.power(x, self.gamma)
        else:
            out[above] = 0.5

        return np.ma.clip(out, 0, 1)

    def inverse(self, value):
        value = np.ma.asarray(value, dtype=float)
        vmin, vcenter, vmax = self.vmin, self._vcenter, self.vmax
        vcenter = np.clip(vcenter, vmin, vmax)

        out = np.ma.empty_like(value)
        below = value <= 0.5
        above = ~below

        if vcenter != vmin:
            x = np.clip((0.5 - value[below]) / 0.5, 0, 1)
            out[below] = vcenter - np.power(x, 1.0 / self.gamma) * (vcenter - vmin)
        else:
            out[below] = vcenter

        if vmax != vcenter:
            x = np.clip((value[above] - 0.5) / 0.5, 0, 1)
            out[above] = vcenter + np.power(x, 1.0 / self.gamma) * (vmax - vcenter)
        else:
            out[above] = vcenter

        return out
