# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/plot_utils.py
# Verbatim legacy code; reads n/a (plot helpers, CUSTOM_CMAP, scrub GUIs). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
import matplotlib.pyplot as plt
import numpy as np
from itertools import count
from matplotlib.gridspec import GridSpec
import matplotlib
import matplotlib.colors as mcolors
from matplotlib.widgets import Slider, Button, RadioButtons


# first check if arial font is available
if 'Arial' not in matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf'):
    # set a known default font
    font_family = 'DejaVu Sans'
else:
    font_family = 'Arial'


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Your colormap data (256x3, RGB values in 0-255 range)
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

# Normalize to [0, 1] range for matplotlib
colormap_normalized = colormap_data / 255.0

# Create a matplotlib colormap object
CUSTOM_CMAP = ListedColormap(colormap_normalized, name="custom_cmap")

# # --- Test it out ---
# if __name__ == "__main__":
#     # Generate sample data
#     data = np.random.rand(50, 50)

#     fig, ax = plt.subplots(figsize=(6, 5))
#     im = ax.imshow(data, cmap=custom_cmap)
#     fig.colorbar(im, ax=ax)
#     ax.set_title("Custom Colormap")
#     plt.show()


def default_plt_params():
    
        
    font = {'family' : font_family,
            'weight' : 'normal',
            'size'   : 15}
    matplotlib.rc('font', **font)
    # by default, matplotlib will convert text to paths in SVG output, which prevents editing the text in vector graphics software. This line prevents that conversion.
    matplotlib.rcParams['svg.fonttype'] = 'none'
    # set the default figure size to be 6x4 inches, which is a good aspect ratio for most plots
    matplotlib.rcParams['figure.figsize'] = (6, 4)
    # default line width
    matplotlib.rcParams['lines.linewidth'] = 1.5
    # tickss=
    matplotlib.rcParams['xtick.direction'] = 'out'
    matplotlib.rcParams['ytick.direction'] = 'out'
    matplotlib.rcParams['xtick.major.size'] = 5
    matplotlib.rcParams['ytick.major.size'] = 5
    matplotlib.rcParams['xtick.major.width'] = 1
    matplotlib.rcParams['ytick.major.width'] = 1
    # axis line width
    matplotlib.rcParams['axes.linewidth'] = 0.75
    # edge color
    matplotlib.rcParams['axes.edgecolor'] = 'black'
    # label
    matplotlib.rcParams['axes.labelsize'] = 15
    # title
    matplotlib.rcParams['axes.titlesize'] = 15
    # legend
    matplotlib.rcParams['legend.fontsize'] = 15
    matplotlib.rcParams['legend.edgecolor'] = 'black'
    matplotlib.rcParams['legend.facecolor'] = 'white'
    matplotlib.rcParams['legend.frameon'] = False
    # turn top and right border off by default
    matplotlib.rcParams['axes.spines.top'] = False
    matplotlib.rcParams['axes.spines.right'] = False

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from itertools import count
import numpy as np

def pretty_plot(figsize=(6,4), tick_dir='out', tick_length=5, tick_width=1, 
                spine_width=0.75, fontsize=16, top_border=False, right_border=False):
    
    # 1. Store global font settings
    plt.rcParams['font.family'] = font_family  # Make sure font_family is defined elsewhere
    plt.rcParams.update({'font.size': fontsize})
    plt.rcParams['svg.fonttype'] = 'none'
    
    # 2. Store tick defaults globally so new subplots automatically inherit them
    plt.rcParams['xtick.direction'] = tick_dir
    plt.rcParams['ytick.direction'] = tick_dir
    plt.rcParams['xtick.major.size'] = tick_length
    plt.rcParams['ytick.major.size'] = tick_length
    plt.rcParams['xtick.major.width'] = tick_width
    plt.rcParams['ytick.major.width'] = tick_width
    
    # 3. Cache custom properties directly on the figure object for reflow_gen to read
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig._custom_style = {
        'spine_width': spine_width,
        'top_border': top_border,
        'right_border': right_border
    }
    
    # Apply styling to the initial placeholder axis
    _apply_axis_style(ax, fig._custom_style)

    plt.tight_layout()
    return fig, ax


def _apply_axis_style(ax, style_dict):
    """Helper function to apply custom spine stylings to an axis."""
    if style_dict is None:
        return
    
    for spine in ax.spines.values():
        spine.set_linewidth(style_dict['spine_width'])
        
    if not style_dict['top_border']:
        ax.spines['top'].set_visible(False)
    if not style_dict['right_border']:
        ax.spines['right'].set_visible(False)


def reflow_gen(fig, layout='square'):
    '''Generator that yields new Axes objects on a Figure, respecting custom pretty_plot styles.'''
    base_w, base_h = fig.get_size_inches()
    
    # Safely extract style properties from the figure before clearing it
    style_dict = getattr(fig, '_custom_style', None)
    
    fig.clf()
    axcount = count(1)

    row_guess = col_guess = 0
    gs = None

    while True:
        j = next(axcount)
        
        # Determine grid shape based on chosen layout strategy
        if layout == 'row':
            row_guess = 1
            col_guess = j
        elif layout == 'col':
            row_guess = j
            col_guess = 1
        else: # Default 'square' behavior
            if j > row_guess * col_guess:
                col_guess = row_guess = int(np.ceil(np.sqrt(j)))
                for k in range(1, row_guess):
                    if (row_guess - 1) * col_guess < j:
                        break
                    else:
                        row_guess -= 1

        # Re-initialize the layout grid whenever a new axis is added
        gs = GridSpec(row_guess, col_guess, figure=fig)

        # Update existing axes to fit the new grid dimensions
        for n, ax in enumerate(fig.axes):
            ax.set_subplotspec(gs[*np.unravel_index(n, (row_guess, col_guess))])
        
        # Scale the total figure size based on the final grid dimensions
        fig.set_size_inches(col_guess * base_w, row_guess * base_h)

        # Append the new axes 
        new_ax = fig.add_subplot(gs[*np.unravel_index(j - 1, (row_guess, col_guess))])
        
        # FIX: Explicitly style the newly created axis before handing it back
        _apply_axis_style(new_ax, style_dict)
        
        yield new_ax


# ============================================================================
# CUSTOM NORMS
# ============================================================================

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


def _resample_diverging_cmap(
    cmap_name: str,
    vcenter_frac: float,
    N: int = 256,
) -> mcolors.ListedColormap:
    """Resample a diverging colourmap so its centre colour sits at *vcenter_frac*.

    The lower half of the source colourmap (0 → 0.5, e.g. blue→white in
    ``RdBu_r``) is compressed / stretched into ``[0, vcenter_frac]``, and the
    upper half (0.5 → 1.0, e.g. white→red) into ``[vcenter_frac, 1.0]``.

    This lets us pair the resampled colourmap with a **linear** (or power-law)
    ``Normalize`` and still have the neutral colour appear at the correct data
    value, while the colourbar width on each side is proportional to the data
    range.

    Parameters
    ----------
    cmap_name : str
        Name of a matplotlib diverging colourmap (e.g. ``'RdBu_r'``).
    vcenter_frac : float
        Fractional position (0–1) in the *output* colourmap where the centre
        colour of the *input* colourmap should appear.
    N : int
        Number of discrete colour samples.
    """
    vcenter_frac = float(np.clip(vcenter_frac, 0.005, 0.995))
    base_cmap = plt.get_cmap(cmap_name)
    n_lower = max(int(round(N * vcenter_frac)), 1)
    n_upper = N - n_lower
    lower = base_cmap(np.linspace(0, 0.5, n_lower))
    upper = base_cmap(np.linspace(0.5, 1.0, n_upper))
    newcmap = mcolors.ListedColormap(np.vstack([lower, upper]))
    newcmap.set_bad(alpha=0)
    return newcmap



def scrub_2D_frames_gui(data, fps=1/0.533, cmap='plasma'):
    """
    Interactive GUI to scrub through and inspect 3D time series data (T, H, W).
    Compatible with Jupyter notebooks using %matplotlib widget or %matplotlib notebook.
    
    Parameters:
    -----------
    data : np.ndarray
        Array of shape (T, H, W)
    fps : float
        Frames per second for playback (default: 1/0.533)
    cmap : str
        Initial colormap name (default: 'plasma')
    
    Usage in Jupyter:
    -----------------
    %matplotlib widget  # or %matplotlib notebook
    scrub_2D_frames_gui(data_array)
    """
    if data.ndim != 3:
        raise ValueError(f"Expected 3D array of shape (T, H, W), got shape {data.shape}")
        
    T, H, W = data.shape
    
    # Calculate global default limits
    vmin_global, vmax_global = float(np.nanmin(data)), float(np.nanmax(data))
    current_vmin, current_vmax = vmin_global, vmax_global
    
    # --- UI Layout Setup (Jupyter-compatible) ---
    fig = plt.figure(figsize=(12, 9))
    
    # Main plot axes (dominant area)
    ax_img = fig.add_axes([0.08, 0.35, 0.85, 0.60])
    
    # Initial image rendering
    current_frame = 0
    img = ax_img.imshow(data[current_frame], cmap=cmap, vmin=vmin_global, vmax=vmax_global, origin='upper')
    cbar = fig.colorbar(img, ax=ax_img, fraction=0.046, pad=0.04)
    ax_img.set_title(f"Frame {current_frame}/{T-1}", fontsize=12, fontweight='bold')
    
    # --- Control Axes Definitions (Bottom Section) ---
    # Row 1: Play button + Frame slider
    ax_play    = fig.add_axes([0.08, 0.265, 0.06, 0.04])
    ax_slider  = fig.add_axes([0.15, 0.265, 0.78, 0.04])
    
    # Row 2: vmin slider
    ax_vmin_slider = fig.add_axes([0.08, 0.18, 0.78, 0.04])
    
    # Row 3: vmax slider
    ax_vmax_slider = fig.add_axes([0.08, 0.10, 0.78, 0.04])
    
    # Row 4: Reset button (centered below sliders)
    ax_reset_v = fig.add_axes([0.36, 0.02, 0.10, 0.04])
    
    # --- Widget Initialization ---
    slider_frame = Slider(
        ax_slider, 'Frame', 0, T - 1, valinit=0, valfmt='%d',
        color='steelblue', alpha=0.7
    )
    
    slider_vmin = Slider(
        ax_vmin_slider, 'Min', vmin_global, vmax_global, valinit=vmin_global,
        color='coral', alpha=0.7, valfmt='%.2f'
    )
    
    slider_vmax = Slider(
        ax_vmax_slider, 'Max', vmin_global, vmax_global, valinit=vmax_global,
        color='mediumseagreen', alpha=0.7, valfmt='%.2f'
    )
    
    btn_play    = Button(ax_play, 'Play', hovercolor='lightblue', color='lightgray')
    btn_reset_v = Button(ax_reset_v, 'Reset Limits', hovercolor='lightyellow', color='lightgray')
    
    # Animation State Variables
    is_playing = False
    timer = fig.canvas.new_timer(interval=int(1000 / fps))
    
    # --- Callback Functions ---
    def update_frame(val):
        nonlocal current_frame
        current_frame = int(slider_frame.val)
        img.set_data(data[current_frame])
        ax_img.set_title(f"Frame {current_frame}/{T-1}", fontsize=12, fontweight='bold')
        fig.canvas.draw_idle()

    def advance_frame():
        nonlocal current_frame
        current_frame = (current_frame + 1) % T
        slider_frame.set_val(current_frame)

    def toggle_play(event=None):
        nonlocal is_playing
        if is_playing:
            timer.stop()
            btn_play.label.set_text('Play')
            btn_play.color = 'lightgray'
            is_playing = False
        else:
            timer.start()
            btn_play.label.set_text('Pause')
            btn_play.color = 'lightblue'
            is_playing = True
        fig.canvas.draw_idle()

    def update_vmin(val):
        nonlocal current_vmin
        current_vmin = float(slider_vmin.val)
        # Ensure vmin doesn't exceed vmax
        if current_vmin > current_vmax:
            slider_vmin.set_val(current_vmax)
            current_vmin = current_vmax
        img.set_clim(vmin=current_vmin, vmax=current_vmax)
        fig.canvas.draw_idle()

    def update_vmax(val):
        nonlocal current_vmax
        current_vmax = float(slider_vmax.val)
        # Ensure vmax doesn't go below vmin
        if current_vmax < current_vmin:
            slider_vmax.set_val(current_vmin)
            current_vmax = current_vmin
        img.set_clim(vmin=current_vmin, vmax=current_vmax)
        fig.canvas.draw_idle()

    def reset_climits(event):
        nonlocal current_vmin, current_vmax
        current_vmin, current_vmax = vmin_global, vmax_global
        slider_vmin.set_val(vmin_global)
        slider_vmax.set_val(vmax_global)
        img.set_clim(vmin_global, vmax_global)
        fig.canvas.draw_idle()

    def on_key_press(event):
        """Keyboard Shortcuts for snappy navigation"""
        nonlocal current_frame
        if event.key == ' ':
            toggle_play()
        elif event.key == 'right':
            slider_frame.set_val((current_frame + 1) % T)
        elif event.key == 'left':
            slider_frame.set_val((current_frame - 1) % T)
        elif event.key == 'home':
            slider_frame.set_val(0)
        elif event.key == 'end':
            slider_frame.set_val(T - 1)

    # --- Wire Events ---
    slider_frame.on_changed(update_frame)
    slider_vmin.on_changed(update_vmin)
    slider_vmax.on_changed(update_vmax)
    btn_play.on_clicked(toggle_play)
    btn_reset_v.on_clicked(reset_climits)
    
    timer.add_callback(advance_frame)
    fig.canvas.mpl_connect('key_press_event', on_key_press)
    
    plt.tight_layout(rect=[0, 0.22, 1, 1])  # Prevent overlap between controls and figure
    
    return fig, slider_frame, slider_vmin, slider_vmax, btn_play  # Return references for Jupyter stability

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons

def scrub_preprocessing_gui(gfp_data, rfp_data, mask2d=None, fps=1/0.533, eps=1e-6, min_rfp_percentile=10.0):
    """
    Interactive GUI for Jupyter Notebooks to explore frame-by-frame Z-MAX projected GFP, RFP,
    and Ratio data with dynamic ratio mode switching and color limit controls.

    Parameters
    ----------
    gfp_data : np.ndarray
        Array of shape (T, Z, H, W) or (T, H, W) for GFP.
    rfp_data : np.ndarray
        Array of shape (T, Z, H, W) or (T, H, W) for RFP.
    mask2d : np.ndarray, optional
        Boolean anatomical mask of shape (H, W).
    fps : float
        Frames per second for playback timer.
    eps : float
        Epsilon constant for division stability.
    min_rfp_percentile : float
        Percentile cutoff used for the 'expressed' ratio mode.
    """
    if gfp_data.shape != rfp_data.shape:
        raise ValueError(f"GFP shape {gfp_data.shape} does not match RFP shape {rfp_data.shape}")

    # Reduce Z dimension via MAX projection if 4D
    if gfp_data.ndim == 4:
        gfp_proj = np.nanmax(gfp_data, axis=1)
        rfp_proj = np.nanmax(rfp_data, axis=1)
    elif gfp_data.ndim == 3:
        gfp_proj = gfp_data
        rfp_proj = rfp_data
    else:
        raise ValueError("Expected data to be 3D (T, H, W) or 4D (T, Z, H, W)")

    T, H, W = gfp_proj.shape

    # Apply 2D anatomical mask if provided
    if mask2d is not None:
        gfp_proj = np.where(mask2d[None, :, :], gfp_proj, np.nan)
        rfp_proj = np.where(mask2d[None, :, :], rfp_proj, np.nan)

    # Precompute expression mask for the third ratio option
    rfp_mean = np.nanmean(rfp_proj, axis=0, keepdims=True)
    floor = np.nanpercentile(rfp_mean, min_rfp_percentile)
    expressed = rfp_mean > floor

    # Define ratio mode computations
    def compute_ratio_frame(mode, frame_idx):
        g = gfp_proj[frame_idx]
        r = rfp_proj[frame_idx]
        if mode == 'raw gfp/rfp':
            with np.errstate(divide='ignore', invalid='ignore'):
                return g / r
        elif mode == 'gfp/(rfp+eps)':
            return g / (r + eps)
        elif mode == 'np.where(expressed, ...)':
            return np.where(expressed[0], g / (r + eps), np.nan)
        raise ValueError(f"Unknown mode {mode}")

    current_mode = 'gfp/(rfp+eps)'
    current_frame = 0

    # Compute Initial Ratio Frame
    ratio_init = compute_ratio_frame(current_mode, current_frame)

    # Global min/max defaults for color limit sliders
    gfp_vmin_g, gfp_vmax_g = float(np.nanmin(gfp_proj)), float(np.nanmax(gfp_proj))
    rfp_vmin_g, rfp_vmax_g = float(np.nanmin(rfp_proj)), float(np.nanmax(rfp_proj))
    rat_vmin_g, rat_vmax_g = float(np.nanmin(ratio_init)), float(np.nanmax(ratio_init))

    # --- Figure and Subplot Layout ---
    fig = plt.figure(figsize=(14, 9))
    
    # Image Axes
    ax_gfp = fig.add_axes([0.05, 0.45, 0.28, 0.48])
    ax_rfp = fig.add_axes([0.36, 0.45, 0.28, 0.48])
    ax_rat = fig.add_axes([0.67, 0.45, 0.28, 0.48])

    img_gfp = ax_gfp.imshow(gfp_proj[current_frame], cmap='viridis', vmin=gfp_vmin_g, vmax=gfp_vmax_g)
    img_rfp = ax_rfp.imshow(rfp_proj[current_frame], cmap='Greys', vmin=rfp_vmin_g, vmax=rfp_vmax_g)
    img_rat = ax_rat.imshow(ratio_init, cmap='magma', vmin=rat_vmin_g, vmax=rat_vmax_g)

    fig.colorbar(img_gfp, ax=ax_gfp, fraction=0.046, pad=0.04)
    fig.colorbar(img_rfp, ax=ax_rfp, fraction=0.046, pad=0.04)
    cbar_rat = fig.colorbar(img_rat, ax=ax_rat, fraction=0.046, pad=0.04)

    ax_gfp.set_title(f"GFP (Z-Max) | t={current_frame}", fontsize=11, fontweight='bold')
    ax_rfp.set_title(f"RFP (Z-Max) | t={current_frame}", fontsize=11, fontweight='bold')
    ax_rat.set_title(f"Ratio [{current_mode}]", fontsize=11, fontweight='bold')

    # Controls Setup
    ax_play        = fig.add_axes([0.05, 0.35, 0.06, 0.04])
    ax_slider_t    = fig.add_axes([0.13, 0.35, 0.82, 0.04])

    # Sliders for Color Limits
    ax_gfp_vmin = fig.add_axes([0.05, 0.25, 0.25, 0.03])
    ax_gfp_vmax = fig.add_axes([0.05, 0.20, 0.25, 0.03])

    ax_rfp_vmin = fig.add_axes([0.36, 0.25, 0.25, 0.03])
    ax_rfp_vmax = fig.add_axes([0.36, 0.20, 0.25, 0.03])

    ax_rat_vmin = fig.add_axes([0.67, 0.25, 0.25, 0.03])
    ax_rat_vmax = fig.add_axes([0.67, 0.20, 0.25, 0.03])

    # Radio Buttons and Resets
    ax_radio  = fig.add_axes([0.05, 0.03, 0.25, 0.12])
    ax_reset  = fig.add_axes([0.36, 0.05, 0.12, 0.04])

    # Initialize Widgets
    slider_frame = Slider(ax_slider_t, 'Frame', 0, T - 1, valinit=0, valfmt='%d', color='steelblue')

    s_gfp_min = Slider(ax_gfp_vmin, 'GFP Min', gfp_vmin_g, gfp_vmax_g, valinit=gfp_vmin_g, color='seagreen', valfmt='%.1f')
    s_gfp_max = Slider(ax_gfp_vmax, 'GFP Max', gfp_vmin_g, gfp_vmax_g, valinit=gfp_vmax_g, color='seagreen', valfmt='%.1f')

    s_rfp_min = Slider(ax_rfp_vmin, 'RFP Min', rfp_vmin_g, rfp_vmax_g, valinit=rfp_vmin_g, color='crimson', valfmt='%.1f')
    s_rfp_max = Slider(ax_rfp_vmax, 'RFP Max', rfp_vmin_g, rfp_vmax_g, valinit=rfp_vmax_g, color='crimson', valfmt='%.1f')

    s_rat_min = Slider(ax_rat_vmin, 'Ratio Min', rat_vmin_g, rat_vmax_g, valinit=rat_vmin_g, color='purple', valfmt='%.2f')
    s_rat_max = Slider(ax_rat_vmax, 'Ratio Max', rat_vmin_g, rat_vmax_g, valinit=rat_vmax_g, color='purple', valfmt='%.2f')

    btn_play  = Button(ax_play, 'Play', color='lightgray', hovercolor='lightblue')
    btn_reset = Button(ax_reset, 'Reset Limits', color='lightgray', hovercolor='lightyellow')

    radio_mode = RadioButtons(
        ax_radio, ('raw gfp/rfp', 'gfp/(rfp+eps)', 'np.where(expressed, ...)'),
        active=1, activecolor='darkblue'
    )

    # --- Callbacks ---
    is_playing = False
    timer = fig.canvas.new_timer(interval=int(1000 / fps))

    def update_views():
        rat_data = compute_ratio_frame(current_mode, current_frame)
        
        img_gfp.set_data(gfp_proj[current_frame])
        img_rfp.set_data(rfp_proj[current_frame])
        img_rat.set_data(rat_data)

        ax_gfp.set_title(f"GFP (Z-Max) | t={current_frame}", fontsize=11, fontweight='bold')
        ax_rfp.set_title(f"RFP (Z-Max) | t={current_frame}", fontsize=11, fontweight='bold')
        ax_rat.set_title(f"Ratio [{current_mode}]", fontsize=11, fontweight='bold')
        
        fig.canvas.draw_idle()

    def on_frame_change(val):
        nonlocal current_frame
        current_frame = int(slider_frame.val)
        update_views()

    def advance_frame():
        nonlocal current_frame
        current_frame = (current_frame + 1) % T
        slider_frame.set_val(current_frame)

    def toggle_play(event=None):
        nonlocal is_playing
        if is_playing:
            timer.stop()
            btn_play.label.set_text('Play')
            btn_play.color = 'lightgray'
            is_playing = False
        else:
            timer.start()
            btn_play.label.set_text('Pause')
            btn_play.color = 'lightblue'
            is_playing = True
        fig.canvas.draw_idle()

    def on_mode_change(label):
        nonlocal current_mode
        current_mode = label
        update_views()

    def update_climits(val=None):
        img_gfp.set_clim(s_gfp_min.val, s_gfp_max.val)
        img_rfp.set_clim(s_rfp_min.val, s_rfp_max.val)
        img_rat.set_clim(s_rat_min.val, s_rat_max.val)
        fig.canvas.draw_idle()

    def reset_climits(event):
        s_gfp_min.set_val(gfp_vmin_g)
        s_gfp_max.set_val(gfp_vmax_g)
        s_rfp_min.set_val(rfp_vmin_g)
        s_rfp_max.set_val(rfp_vmax_g)
        s_rat_min.set_val(rat_vmin_g)
        s_rat_max.set_val(rat_vmax_g)
        update_climits()

    def on_key_press(event):
        nonlocal current_frame
        if event.key == ' ':
            toggle_play()
        elif event.key == 'right':
            slider_frame.set_val((current_frame + 1) % T)
        elif event.key == 'left':
            slider_frame.set_val((current_frame - 1) % T)

    # Connect Events
    slider_frame.on_changed(on_frame_change)
    btn_play.on_clicked(toggle_play)
    radio_mode.on_clicked(on_mode_change)
    btn_reset.on_clicked(reset_climits)
    timer.add_callback(advance_frame)

    for s in (s_gfp_min, s_gfp_max, s_rfp_min, s_rfp_max, s_rat_min, s_rat_max):
        s.on_changed(update_climits)

    fig.canvas.mpl_connect('key_press_event', on_key_press)

    # References maintained to prevent garbage collection in Jupyter
    widgets = {
        'slider_frame': slider_frame,
        's_gfp_min': s_gfp_min, 's_gfp_max': s_gfp_max,
        's_rfp_min': s_rfp_min, 's_rfp_max': s_rfp_max,
        's_rat_min': s_rat_min, 's_rat_max': s_rat_max,
        'btn_play': btn_play, 'btn_reset': btn_reset,
        'radio_mode': radio_mode, 'timer': timer
    }
    

    return fig, widgets