import os
import json
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display

# class NoseAnnotatorWithScroll:
#     def __init__(self, nd2_paths):
#         self.nd2_paths = nd2_paths
#         self.dataset_idx = 0
#         self.annotations = {}  
#         self.label = None
#         self.spline_dict = None
#         self.out_pth = None
#         self.num_frames = 0

#         self._build_ui()
#         self._load_dataset()

#     def _build_ui(self):
#         self.fig, self.ax = plt.subplots(figsize=(7, 7))
#         self.fig.canvas.header_visible = False
#         self.fig.canvas.toolbar_position = 'left'

#         self.slider = widgets.IntSlider(
#             value=0, min=0, max=0, step=1,
#             description='Frame:', layout=widgets.Layout(width='500px'),
#             continuous_update=False,
#         )
#         self.slider.observe(self._on_slider_change, names='value')

#         self.info_label = widgets.HTML(value='')
#         self.annot_label = widgets.HTML(value='')

#         btn_save = widgets.Button(description='Save CSV', button_style='success',
#                                   icon='save', layout=widgets.Layout(width='120px'))
#         btn_prev = widgets.Button(description='Prev Dataset', icon='arrow-left',
#                                   layout=widgets.Layout(width='130px'))
#         btn_next = widgets.Button(description='Next Dataset', icon='arrow-right',
#                                   layout=widgets.Layout(width='130px'))
#         btn_del = widgets.Button(description='Delete Annot.', button_style='danger',
#                                  icon='trash', layout=widgets.Layout(width='130px'))

#         btn_save.on_click(lambda _: self.save_csv())
#         btn_prev.on_click(lambda _: self._change_dataset(-1))
#         btn_next.on_click(lambda _: self._change_dataset(1))
#         btn_del.on_click(lambda _: self._delete_annotation())

#         nav_row = widgets.HBox([btn_prev, btn_next, btn_save, btn_del])
#         self.ui = widgets.VBox([self.info_label, self.slider, nav_row, self.annot_label])
#         display(self.ui)

#         # Connect the click event
#         self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        
#         ### NEW ###: Connect the scroll event to the canvas
#         self.fig.canvas.mpl_connect('scroll_event', self._on_scroll)

#     # ... (skipping _load_dataset, save_csv, and _draw_frame to keep it concise)
#     # ... (they remain exactly as you had them)

#     def _load_dataset(self):
#         nd2 = self.nd2_paths[self.dataset_idx]
#         self.out_pth = os.path.splitext(nd2)[0]
#         label_path = os.path.join(self.out_pth, 'label.tif')
#         spline_path = os.path.join(self.out_pth, 'spline.json')

#         if not os.path.exists(label_path) or not os.path.exists(spline_path):
#             self._set_info(f'<b style="color:orange">Skipped</b> — missing files.')
#             self.label = None
#             self.spline_dict = None
#             self.annotations = {}
#             self.num_frames = 0
#             self.slider.max = 0
#             self.slider.value = 0
#             self.ax.clear()
#             self.fig.canvas.draw_idle()
#             return

#         self.label = tifffile.imread(label_path)
#         with open(spline_path, 'r') as f:
#             self.spline_dict = {int(k): v for k, v in json.load(f).items()}

#         self.num_frames = self.label.shape[0]
#         self.slider.max = self.num_frames - 1
#         self.slider.value = 0

#         csv_path = os.path.join(self.out_pth, 'orient_nose.csv')
#         self.annotations = {}
#         if os.path.exists(csv_path):
#             df = pd.read_csv(csv_path)
#             for _, row in df.iterrows():
#                 self.annotations[int(row['frame'])] = (int(row['nose_y']), int(row['nose_x']))

#         self._set_info(f'<b>Dataset {self.dataset_idx + 1}/{len(self.nd2_paths)}</b>')
#         self._draw_frame(0)

#     def save_csv(self):
#         if self.out_pth is None or not self.annotations:
#             return
#         rows = sorted(self.annotations.items())
#         df = pd.DataFrame(rows, columns=['frame', 'nose_yx'])
#         df['nose_y'] = df['nose_yx'].apply(lambda t: t[0])
#         df['nose_x'] = df['nose_yx'].apply(lambda t: t[1])
#         csv_path = os.path.join(self.out_pth, 'orient_nose.csv')
#         df[['frame', 'nose_y', 'nose_x']].to_csv(csv_path, index=False)

#     def _draw_frame(self, frame_idx):
#         ax = self.ax
#         ax.clear()
#         if self.label is None: return
#         ax.imshow(self.label[frame_idx], cmap='gray')
#         spline = self.spline_dict.get(frame_idx, [])
#         if len(spline) > 0:
#             pts = np.array(spline)
#             ax.plot(pts[:, 1], pts[:, 0], 'c-', linewidth=2)
#         if frame_idx in self.annotations:
#             ny, nx = self.annotations[frame_idx]
#             ax.plot(nx, ny, marker='*', color='yellow', markersize=18)
#         ax.set_title(f'Frame {frame_idx}')
#         self.fig.canvas.draw_idle()
#         self._update_annot_label()

#     # -------------------------------------------------------- callbacks
#     def _on_slider_change(self, change):
#         self._draw_frame(change['new'])

#     ### NEW ###: The actual scroll handling logic
#     def _on_scroll(self, event):
#         """Scroll through frames with the mouse wheel."""
#         if event.inaxes is not self.ax:
#             return
        
#         # event.step is +1 for scrolling up, -1 for scrolling down
#         increment = int(event.step)
#         new_frame = self.slider.value + increment
        
#         # Clamp value within the valid range
#         if 0 <= new_frame <= self.slider.max:
#             self.slider.value = new_frame

#     def _on_click(self, event):
#         if event.inaxes is not self.ax or self.label is None:
#             return
#         if self.fig.canvas.toolbar.mode != '':
#             return
#         ny, nx = int(round(event.ydata)), int(round(event.xdata))
#         self.annotations[self.slider.value] = (ny, nx)
#         self._draw_frame(self.slider.value)

#     def _delete_annotation(self):
#         frame = self.slider.value
#         if frame in self.annotations:
#             del self.annotations[frame]
#             self._draw_frame(frame)

#     def _change_dataset(self, direction):
#         if self.annotations: self.save_csv()
#         new_idx = self.dataset_idx + direction
#         if 0 <= new_idx < len(self.nd2_paths):
#             self.dataset_idx = new_idx
#             self._load_dataset()

#     def _set_info(self, html):
#         self.info_label.value = html

#     def _update_annot_label(self, msg=None):
#         self.annot_label.value = msg if msg else f"Frames: {list(self.annotations.keys())}"


# # Before adding in scroll wheel functionality, see code below


class NoseAnnotator:
    """Interactive widget for annotating nose positions on spline overlays.
    
    Usage (in a notebook cell with %matplotlib widget):
        annotator = NoseAnnotator(nd2_paths)
    """

    def __init__(self, nd2_paths):
        self.nd2_paths = nd2_paths
        self.dataset_idx = 0
        self.annotations = {}  # {frame: (nose_y, nose_x)}
        self.label = None
        self.spline_dict = None
        # oriented.json (head/tail resolved by orient.py); None if not yet generated.
        self.oriented_dict = None
        # Which spline to overlay: True = oriented.json, False = raw spline.json.
        self.show_oriented = False
        # Guard so programmatic toggle changes during load don't trigger redraws.
        self._suspend_toggle = False
        self.out_pth = None
        self.num_frames = 0
        # Positional frame indices that are flagged as suspected flips.
        # Populated by _load_flips() whenever oriented_flips.csv exists.
        self.flagged_frames: list = []

        self._build_ui()
        self._load_dataset()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.fig.canvas.header_visible = False
        self.fig.canvas.toolbar_position = 'left'

        self.slider = widgets.IntSlider(
            value=0, min=0, max=0, step=1,
            description='Frame:', layout=widgets.Layout(width='500px'),
            continuous_update=False,
        )
        self.slider.observe(self._on_slider_change, names='value')

        self.info_label = widgets.HTML(value='')
        self.annot_label = widgets.HTML(value='')

        btn_save = widgets.Button(description='Save CSV', button_style='success',
                                  icon='save', layout=widgets.Layout(width='120px'))
        btn_prev = widgets.Button(description='Prev Dataset', icon='arrow-left',
                                  layout=widgets.Layout(width='130px'))
        btn_next = widgets.Button(description='Next Dataset', icon='arrow-right',
                                  layout=widgets.Layout(width='130px'))
        btn_del = widgets.Button(description='Delete Annot.', button_style='danger',
                                 icon='trash', layout=widgets.Layout(width='130px'))

        btn_save.on_click(lambda _: self.save_csv())
        btn_prev.on_click(lambda _: self._change_dataset(-1))
        btn_next.on_click(lambda _: self._change_dataset(1))
        btn_del.on_click(lambda _: self._delete_annotation())

        self.btn_prev_flip = widgets.Button(
            description='◀ Prev Flip', button_style='warning',
            icon='exclamation-triangle', layout=widgets.Layout(width='130px'),
            tooltip='Jump to previous flagged flip frame (from oriented_flips.csv)',
        )
        self.btn_next_flip = widgets.Button(
            description='Next Flip ▶', button_style='warning',
            icon='exclamation-triangle', layout=widgets.Layout(width='130px'),
            tooltip='Jump to next flagged flip frame (from oriented_flips.csv)',
        )
        self.btn_prev_flip.on_click(lambda _: self._jump_flip(-1))
        self.btn_next_flip.on_click(lambda _: self._jump_flip(+1))
        self.flip_label = widgets.HTML(value='')

        # Toggle between the raw (spline.json) and oriented (oriented.json) centerline.
        # The head (green) / tail (red) endpoints swap depending on orientation, so this
        # is what lets you verify whether a flagged frame is actually mis-flipped.
        self.tgl_oriented = widgets.ToggleButton(
            value=False, description='Spline: unoriented',
            icon='exchange', layout=widgets.Layout(width='180px'),
            tooltip='Toggle between the raw spline (spline.json) and the oriented '
                    'spline (oriented.json). Green = head (first point), red = tail.',
        )
        self.tgl_oriented.observe(self._on_toggle_oriented, names='value')

        nav_row = widgets.HBox([btn_prev, btn_next, btn_save, btn_del])
        flip_row = widgets.HBox([self.btn_prev_flip, self.btn_next_flip,
                                 self.tgl_oriented, self.flip_label])
        self.ui = widgets.VBox([self.info_label, self.slider, nav_row, flip_row, self.annot_label])
        display(self.ui)

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('scroll_event', self._on_scroll)

    # --------------------------------------------------------- dataset I/O
    def _load_dataset(self):
        """Load label.tif, spline.json, and any existing orient_nose.csv."""
        nd2 = self.nd2_paths[self.dataset_idx]
        self.out_pth = os.path.splitext(nd2)[0]

        label_path = os.path.join(self.out_pth, 'label.tif')
        spline_path = os.path.join(self.out_pth, 'spline.json')


        if not os.path.exists(label_path) or not os.path.exists(spline_path):
            self._set_info(f'<b style="color:orange">Skipped</b> — '
                           f'missing label.tif or spline.json for {os.path.basename(nd2)}')
            self.label = None
            self.spline_dict = None
            self.oriented_dict = None
            self.volumes = []
            self.annotations = {}
            self.num_frames = 0
            self.flagged_frames = []
            self.slider.max = 0
            self.slider.value = 0
            self.ax.clear()
            self.ax.set_title('No data')
            self.fig.canvas.draw_idle()
            self._update_annot_label()
            self.flip_label.value = ''
            self._update_flip_buttons()
            self._update_toggle()
            return

        self.label = tifffile.imread(label_path)            # (T, H, W)
        with open(spline_path, 'r') as f:
            self.spline_dict = {int(k): v for k, v in json.load(f).items()}
        # spline.json is keyed by volume number; label.tif frames are positional.
        # sorted volume keys give the volume number for each positional frame.
        self.volumes = sorted(self.spline_dict.keys())

        # oriented.json (if present) is keyed by the same volume numbers, but with the
        # head/tail resolved (and truncated). Load it so we can toggle the overlay.
        oriented_path = os.path.join(self.out_pth, 'oriented.json')
        self.oriented_dict = None
        if os.path.exists(oriented_path):
            try:
                with open(oriented_path, 'r') as f:
                    self.oriented_dict = {int(k): v for k, v in json.load(f).items()}
            except Exception:
                self.oriented_dict = None
        # Default to the oriented view when available (that's what flip flags describe).
        self.show_oriented = self.oriented_dict is not None
        self._update_toggle()

        self.num_frames = self.label.shape[0]
        self.slider.max = self.num_frames - 1
        self.slider.value = 0

        # load existing annotations if present
        csv_path = os.path.join(self.out_pth, 'orient_nose.csv')
        self.annotations = {}
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                self.annotations[int(row['frame'])] = (int(row['nose_y']), int(row['nose_x']))

        self._load_flips()
        self._set_info(f'<b>Dataset {self.dataset_idx + 1}/{len(self.nd2_paths)}</b> — '
                       f'{os.path.basename(self.nd2_paths[self.dataset_idx])}')
        self._draw_frame(0)

    # --------------------------------------------------------- flip helpers
    def _load_flips(self):
        """Load oriented_flips.csv and populate self.flagged_frames (positional indices).

        oriented_flips.csv uses *volume numbers* in its 'volume' column (same key space
        as spline.json / oriented.json). We convert them to positional frame indices so
        they can be used to index into label.tif and the slider.
        """
        self.flagged_frames = []
        if self.out_pth is None:
            return
        flips_path = os.path.join(self.out_pth, 'oriented_flips.csv')
        if not os.path.exists(flips_path):
            self.flip_label.value = ''
            self._update_flip_buttons()
            return
        try:
            df = pd.read_csv(flips_path)
            # Build volume → positional-frame mapping from self.volumes
            vol_to_pos = {vol: pos for pos, vol in enumerate(self.volumes)}
            flagged_vols = df[df['flagged'] == True]['volume'].tolist()  # noqa: E712
            self.flagged_frames = sorted(
                vol_to_pos[int(v)] for v in flagged_vols if int(v) in vol_to_pos
            )
        except Exception as e:
            self.flagged_frames = []
            self.flip_label.value = (
                f'<span style="color:orange">(could not load oriented_flips.csv: {e})</span>'
            )
            self._update_flip_buttons()
            return
        n = len(self.flagged_frames)
        if n:
            self.flip_label.value = (
                f'<b style="color:darkorange">⚑ {n} flagged flip(s)</b> '
                f'at positional frames: {self.flagged_frames}'
            )
        else:
            self.flip_label.value = '<span style="color:green">✓ No flagged flips</span>'
        self._update_flip_buttons()

    def _update_flip_buttons(self):
        """Enable/disable Prev Flip / Next Flip buttons based on available data."""
        has_flips = bool(self.flagged_frames)
        self.btn_prev_flip.disabled = not has_flips
        self.btn_next_flip.disabled = not has_flips

    def _jump_flip(self, direction):
        """Jump to the prev (direction=-1) or next (direction=+1) flagged flip frame."""
        if not self.flagged_frames:
            return
        cur = self.slider.value
        if direction > 0:
            candidates = [f for f in self.flagged_frames if f > cur]
            target = candidates[0] if candidates else self.flagged_frames[0]
        else:
            candidates = [f for f in self.flagged_frames if f < cur]
            target = candidates[-1] if candidates else self.flagged_frames[-1]
        self.slider.value = target

    # --------------------------------------------------------- oriented toggle
    def _update_toggle(self):
        """Sync the oriented/unoriented toggle button with data availability."""
        has_oriented = self.oriented_dict is not None
        self._suspend_toggle = True
        self.tgl_oriented.disabled = not has_oriented
        self.tgl_oriented.value = bool(self.show_oriented and has_oriented)
        self.tgl_oriented.description = (
            'Spline: oriented' if self.tgl_oriented.value else 'Spline: unoriented'
        )
        if not has_oriented:
            self.tgl_oriented.tooltip = 'oriented.json not found — run step 8 (orient) first.'
        else:
            self.tgl_oriented.tooltip = (
                'Toggle between the raw spline (spline.json) and the oriented spline '
                '(oriented.json). Green = head (first point), red = tail.'
            )
        self._suspend_toggle = False

    def _on_toggle_oriented(self, change):
        """Redraw with the chosen spline when the toggle is clicked."""
        if self._suspend_toggle:
            return
        self.show_oriented = bool(change['new'])
        self.tgl_oriented.description = (
            'Spline: oriented' if self.show_oriented else 'Spline: unoriented'
        )
        self._draw_frame(self.slider.value)

    def save_csv(self):
        """Write annotations to orient_nose.csv in the dataset directory."""
        if self.out_pth is None or not self.annotations:
            self._update_annot_label('Nothing to save.')
            return
        rows = sorted(self.annotations.items())
        df = pd.DataFrame(rows, columns=['frame', 'nose_yx'])
        df['nose_y'] = df['nose_yx'].apply(lambda t: t[0])
        df['nose_x'] = df['nose_yx'].apply(lambda t: t[1])
        df = df[['frame', 'nose_y', 'nose_x']]
        csv_path = os.path.join(self.out_pth, 'orient_nose.csv')
        df.to_csv(csv_path, index=False)
        self._update_annot_label(f'Saved {len(df)} annotation(s) to orient_nose.csv')

    # -------------------------------------------------------- drawing
    def _draw_frame(self, frame_idx):
        ax = self.ax
        ax.clear()

        if self.label is None:
            ax.set_title('No data')
            self.fig.canvas.draw_idle()
            return

        is_flagged = frame_idx in self.flagged_frames

        # Red border for flagged flip frames; default axes background otherwise.
        spine_color = '#e03030' if is_flagged else '#cccccc'
        spine_width = 4 if is_flagged else 1
        for spine in ax.spines.values():
            spine.set_edgecolor(spine_color)
            spine.set_linewidth(spine_width)

        ax.imshow(self.label[frame_idx], cmap='gray')

        # spline overlay. spline_dict / oriented_dict are keyed by volume number, while
        # frame_idx is a positional index into label.tif, so map it through self.volumes.
        # The oriented view (oriented.json) has the head/tail resolved and truncated;
        # the raw view (spline.json) shows the segmentation's native point ordering.
        use_oriented = self.show_oriented and self.oriented_dict is not None
        src = self.oriented_dict if use_oriented else self.spline_dict
        vol = self.volumes[frame_idx] if frame_idx < len(self.volumes) else None
        spline = src.get(vol, []) if (vol is not None and src is not None) else []
        if len(spline) > 0:
            pts = np.array(spline)
            ax.plot(pts[:, 1], pts[:, 0], 'c-', linewidth=2)
            ax.plot(pts[0, 1], pts[0, 0], 'go', markersize=8)   # first point (head)
            ax.plot(pts[-1, 1], pts[-1, 0], 'ro', markersize=8)  # last point (tail)

        # nose annotation
        if frame_idx in self.annotations:
            ny, nx = self.annotations[frame_idx]
            ax.plot(nx, ny, marker='*', color='yellow', markersize=18,
                    markeredgecolor='k', markeredgewidth=0.5)

        mode_tag = '  [oriented]' if use_oriented else '  [unoriented]'
        flip_tag = '  ⚑ FLAGGED FLIP' if is_flagged else ''
        flip_pos = f'  [{self.flagged_frames.index(frame_idx) + 1}/{len(self.flagged_frames)}]' \
            if is_flagged else ''
        title = f'Frame {frame_idx}/{self.num_frames - 1}{mode_tag}{flip_tag}{flip_pos}'
        if frame_idx in self.annotations:
            ny, nx = self.annotations[frame_idx]
            title += f'  |  nose=({ny}, {nx})'
        ax.set_title(title, color='#c00000' if is_flagged else 'black')
        ax.axis('equal')
        self.fig.canvas.draw_idle()
        self._update_annot_label()

    # -------------------------------------------------------- callbacks
    def _on_slider_change(self, change):
        self._draw_frame(change['new'])

    # def _on_click(self, event):
    #     if event.inaxes is not self.ax or self.label is None:
    #         return
    #     # ignore toolbar interactions (zoom/pan)
    #     if self.fig.canvas.toolbar.mode != '':
    #         return
    #     ny, nx = int(round(event.ydata)), int(round(event.xdata))
    #     frame = self.slider.value
    #     self.annotations[frame] = (ny, nx)
    #     self._draw_frame(frame)

    def _on_click(self, event):
        if event.inaxes is not self.ax or self.label is None:
            return
        # ignore toolbar interactions (zoom/pan)
        if self.fig.canvas.toolbar.mode != '':
            return
        ny, nx = int(round(event.ydata)), int(round(event.xdata))
        frame = self.slider.value
        self.annotations[frame] = (ny, nx)
        self._draw_frame(frame)
    
        # If this is a flagged frame, jump to the next one
        if frame in self.flagged_frames:
            self._jump_flip(+1)

    def _on_scroll(self, event):
        if event.inaxes is not self.ax:
            return
        new_frame = self.slider.value - int(event.step)
        new_frame = max(0, min(new_frame, self.slider.max))
        if new_frame != self.slider.value:
            self.slider.value = new_frame

    def _delete_annotation(self):
        frame = self.slider.value
        if frame in self.annotations:
            del self.annotations[frame]
            self._draw_frame(frame)
            self._update_annot_label(f'Deleted annotation for frame {frame}')

    def _change_dataset(self, direction):
        # auto-save current annotations
        if self.annotations:
            self.save_csv()
        new_idx = self.dataset_idx + direction
        if new_idx < 0 or new_idx >= len(self.nd2_paths):
            self._update_annot_label('No more datasets in that direction.')
            return
        self.dataset_idx = new_idx
        self._load_dataset()

    # -------------------------------------------------------- labels
    def _set_info(self, html):
        self.info_label.value = html

    def _update_annot_label(self, msg=None):
        parts = []
        if self.annotations:
            frames = sorted(self.annotations.keys())
            parts.append(f'Annotated frames: {frames}')
        else:
            parts.append('No annotations yet.')
        if msg:
            parts.append(msg)
        self.annot_label.value = '<br>'.join(parts)
