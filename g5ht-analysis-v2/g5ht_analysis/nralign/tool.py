"""The interactive nerve-ring tool of notebook 23. Needs ``%matplotlib widget`` (ipympl).

    %matplotlib widget
    from g5ht_analysis.nralign import tool as T
    tool = T.nr_align_tool(cfg)

Top row - WHERE the nerve ring is along the body (z-max projection, A-P horizontal, µm, anterior left):
    1  the reference worm with its band (two lines)          2  the worm being labelled with its band
Bottom row - the CROSS-SECTION through that band (max over the band; M-L horizontal = imaging depth, D-V vertical,
µm, every worm shown with its saved D-V flip applied):
    3  the reference worm with its ring                      4  the worm being labelled with its ring
    5  check: reference (magenta) + this worm mapped onto it (green); aligned structures look white

Band. Set the two lines on the reference worm first (tick "edit reference"). Every other worm starts with the band
its A-P map (notebook 22) predicts, drawn dashed, and follows the reference band until you drag one of its lines
(then it is "manual"; "band: follow A-P map" goes back). The sections are recomputed when you release a line.

Ring. A centre (+) and 8 handles: right / bottom / left / top of the inner edge and of the outer edge. A side
handle moves only along its own axis and stops at the other edge; the centre moves the whole ring. The two curves
drawn through the handles are what gets matched across worms, so judge the curves against the image, not the dots.
Outer handles may sit outside the image (a ring cut by the image edge). "centre on inner edge" puts the centre in
the middle of the inner edge without moving any handle. The ring buttons (centre, accept, reset, reload) act on the
shown worm, or on the reference worm while one of its handles is selected and "edit reference" is ticked. A new worm starts with the reference worm's ring shape,
centred on its own tissue: a starting guess, flagged until you move a handle or press "accept ring".

Mouse: drag a band line or a ring handle. Clicks are ignored while the zoom / pan tool of the toolbar is active.
Keys (click the figure first): arrows nudge the selected handle or band line (shift: 5 steps), ctrl+z / ctrl+y.
The D-V flip comes from notebook 22 and is changed there.

Everything can be undone, nothing is written until "save", and saving is refused while a ring is unusable. Every
action exists as a method (how the tool is tested without a display):
    tool.select('worm004'); tool.set_band(288, 331); tool.follow_map(); tool.move('in_top', dv=30.5)
    tool.move('centre', ml=20, dv=36); tool.recentre(); tool.accept(); tool.undo(); tool.reset(); tool.save()
    tool.set_band(290, 330, worm='worm001'); tool.move('out_left', ml=4, worm='worm001'); tool.save_reference()
Ring positions are in the displayed (D-V-flipped) frame, µm; band positions in native px.
"""
from __future__ import annotations

import copy

import numpy as np

from ..apalign.mapping import N_NATIVE, PX_UM
from ..apalign.tool import _safe, _stretch, _toolbar_busy
from . import data as ND
from . import ring as R
from .config import Config
from .ring import HANDLES, SIDES, Ring, RingMap

GRAB_PX = 11         # a press within this many screen pixels of a handle / band line grabs it
UNDO_DEPTH = 200
STEP_UM = R.DV_UM    # arrow-key step of a ring handle
BANDS = ('band0', 'band1')


class NrAlignTool:
    """See the module docstring.

    State (rings in the ALIGNED = displayed frame):
        band[w] (ap0, ap1) native px, used when mode[w] == 'manual'      mode[w] 'manual' | 'predicted'
        ring[w] Ring      ring_band[w] the band the ring was fitted on   guessed  worms whose ring is an untouched guess
        dirty   worms with unsaved edits      rec[w] what is on disk     sel (who, handle), who = 'ref' | 'tgt'
    """

    def __init__(self, cfg: Config | None = None, worm: str | None = None):
        import ipywidgets as W
        import matplotlib.pyplot as plt
        self.cfg = cfg = cfg or Config()
        self.ref = cfg.load.reference
        self.targets = [w for w in ND.worms(cfg) if w != self.ref]
        if not self.targets:
            raise ValueError('no worm to label besides the reference')
        self.vol, self.rec, self.flip, self.apm = {}, {}, {}, {}
        self.band, self.mode, self.ring, self.ring_band = {}, {}, {}, {}
        self.dirty, self.guessed = set(), set()
        self.sel, self.worm, self.last_error = ('tgt', 'centre'), None, ''
        self._undo, self._redo = [], []
        self._drag = None
        self._quiet, self._artists, self._problems, self._sec = False, [], {}, {}
        for w in [self.ref] + self.targets:
            try:
                self.rec[w] = ND.load_record(w, cfg)
            except ValueError as e:
                self._problems[w] = str(e)
                self.rec[w] = ND.empty_record(w, cfg)
            self.flip[w] = ND.dv_flip(w, cfg)
            self.apm[w] = ND.ap_map(w, cfg)

        first = worm or next((w for w in self.targets if not self.rec[w]['saved']), self.targets[0])
        lay = W.Layout
        self.worm_dd = W.Dropdown(options=[(w, w) for w in self.targets], value=first, description='worm',
                                  layout=lay(width='300px'))
        self.prev_b = W.Button(description='◀', layout=lay(width='40px'), tooltip='previous worm')
        self.next_b = W.Button(description='▶', layout=lay(width='40px'), tooltip='next worm')
        self.todo_b = W.Button(description='next to do', layout=lay(width='100px'),
                               tooltip='next worm that is not saved or needs a look')
        self.chan_tb = W.ToggleButtons(options=[('RFP', 'rfp'), ('GFP', 'gfp')], value='rfp', description='image',
                                       style={'button_width': '55px'})
        self.gamma = W.FloatSlider(0.6, min=0.2, max=1.5, step=0.05, description='gamma', continuous_update=False,
                                   layout=lay(width='250px'))
        self.edit_ref = W.Checkbox(not ND.usable(self.rec[self.ref]), description=f'edit reference ({self.ref})',
                                   indent=False, layout=lay(width='210px'))
        self.follow_b = W.Button(description='band: follow A-P map', layout=lay(width='160px'),
                                 tooltip='this worm\'s band = the reference band through its notebook-22 A-P map')
        self.centre_b = W.Button(description='centre on inner edge', layout=lay(width='155px'),
                                 tooltip='move the centre to the middle of the inner edge; no handle moves')
        self.accept_b = W.Button(description='accept ring', layout=lay(width='100px'),
                                 tooltip='the ring as shown is right (clears "starting guess" / "band moved")')
        self.undo_b = W.Button(description='undo', icon='undo', layout=lay(width='80px'))
        self.redo_b = W.Button(description='redo', icon='repeat', layout=lay(width='80px'))
        self.reset_b = W.Button(description='reset ring', layout=lay(width='95px'),
                                tooltip='back to the starting guess: the reference ring shape on this worm\'s tissue')
        self.reload_b = W.Button(description='reload saved', layout=lay(width='105px'),
                                 tooltip='discard this worm\'s unsaved edits')
        self.save_b = W.Button(description='save', button_style='primary', layout=lay(width='70px'),
                               tooltip='this worm (and the reference, if it changed)')
        self.save_next_b = W.Button(description='save + next to do', button_style='primary', layout=lay(width='150px'))
        self.save_ref_b = W.Button(description='save reference', layout=lay(width='120px'))
        self.note = W.Text('', description='note', placeholder='optional, saved with this worm',
                           layout=lay(width='380px'))
        self.info, self.msg = W.HTML(), W.HTML()

        with plt.ioff():
            self.fig = plt.figure(figsize=(11.5, 9.6))
        gs = self.fig.add_gridspec(2, 6, height_ratios=[1, 2.7], hspace=0.2, wspace=0.55, top=0.965, bottom=0.055,
                                   left=0.06, right=0.985)
        self.ax_br, self.ax_bt = self.fig.add_subplot(gs[0, 0:3]), self.fig.add_subplot(gs[0, 3:6])
        self.ax_sr, self.ax_st, self.ax_ck = (self.fig.add_subplot(gs[1, k:k + 2]) for k in (0, 2, 4))
        try:
            self.fig.canvas.header_visible = False
            self.fig.canvas.toolbar_position = 'bottom'
        except Exception:  # noqa: BLE001  (non-widget backend)
            pass
        ext = (0, N_NATIVE * PX_UM, R.DV_MAX, 0)
        kw = dict(cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        self.im_br = self.ax_br.imshow(np.zeros((2, 2)), extent=ext, aspect='auto', **kw)
        self.im_bt = self.ax_bt.imshow(np.zeros((2, 2)), extent=ext, aspect='auto', **kw)
        sx = (0, R.ML_MAX, R.DV_MAX, 0)
        self.im_sr = self.ax_sr.imshow(np.zeros((2, 2)), extent=sx, aspect='equal', **kw)
        self.im_st = self.ax_st.imshow(np.zeros((2, 2)), extent=sx, aspect='equal', **kw)
        self.im_ck = self.ax_ck.imshow(np.zeros((2, 2, 3)), extent=sx, aspect='equal', interpolation='nearest')
        for a in (self.ax_br, self.ax_bt):
            a.set_xlim(0, N_NATIVE * PX_UM)
            a.set_ylim(R.DV_MAX, 0)
            a.set_xlabel('A-P (µm, anterior left)', labelpad=1)
            a.set_ylabel('D-V (µm)')
        for a in (self.ax_sr, self.ax_st, self.ax_ck):
            a.set_xlim(-R.MARGIN, R.ML_MAX + R.MARGIN)
            a.set_ylim(R.DV_MAX + R.MARGIN, -R.MARGIN)
            a.set_facecolor('0.15')
            a.set_xlabel('M-L = imaging depth (µm)')
        self.ax_sr.set_ylabel('D-V (µm)')
        c = self.fig.canvas
        c.mpl_connect('button_press_event', self.on_press)
        c.mpl_connect('motion_notify_event', self.on_motion)
        c.mpl_connect('button_release_event', self.on_release)
        c.mpl_connect('key_press_event', self.on_key)

        self.worm_dd.observe(lambda ch: self._show(ch['new']), 'value')
        self.gamma.observe(lambda _: self._images(), 'value')
        self.chan_tb.observe(lambda _: self._images(), 'value')
        self.edit_ref.observe(lambda _: self.update(light=True), 'value')
        for b, fn in ((self.prev_b, lambda: self.step(-1)), (self.next_b, lambda: self.step(+1)),
                      (self.todo_b, self.next_todo), (self.follow_b, self.follow_map),
                      (self.centre_b, lambda: self.recentre(self._active())),
                      (self.accept_b, lambda: self.accept(self._active())), (self.undo_b, self.undo),
                      (self.redo_b, self.redo), (self.reset_b, lambda: self.reset(self._active())),
                      (self.reload_b, lambda: self.reload(self._active())), (self.save_b, self.save),
                      (self.save_next_b, self.save_and_next), (self.save_ref_b, self.save_reference)):
            b.on_click(lambda _, fn=fn: fn())
        self._load(self.ref)
        self._show(first)
        if self._problems:
            self._say('<br>'.join(self._problems.values()), bad=True)
        elif not ND.usable(self.rec[self.ref]):
            self._say(f'start with the reference worm {self.ref} (panels 1 and 3, "edit reference" is ticked): set its '
                      f'band, fit its ring, then "save reference".')

    # ================================================================== views of the state
    def band_of(self, w=None) -> tuple:
        """The band of ``w`` as it is now: its own when manual, else the reference band through its A-P map (the
        reference band itself when the worm has no A-P map)."""
        w = w or self.worm
        if w == self.ref or self.mode.get(w) == 'manual':
            return self.band[w]
        return ND.predicted_band(w, self.cfg, self.band[self.ref], m=self.apm[w]) or self.band[self.ref]

    def _who(self, w):
        return 'ref' if w == self.ref else 'tgt'

    def _worm_of(self, who):
        return self.ref if who == 'ref' else self.worm

    def _active(self):
        """The worm the ring buttons act on: the reference while one of its handles is selected and "edit
        reference" is ticked, else the shown worm."""
        return self.ref if (self.sel[0] == 'ref' and self.edit_ref.value) else self.worm

    def current_map(self, w=None):
        """The map of worm ``w`` (default: the shown one) from the rings as they are now: (RingMap | None, why)."""
        w = w or self.worm
        try:
            return RingMap(self.ring[w], self.ring[self.ref], w, self.ref, dv_flip=self.flip[w]), ''
        except (ValueError, KeyError) as e:
            return None, str(e)

    def reasons(self, w) -> list:
        """Why worm ``w`` needs a look, judged against the state of the tool (for a worm not opened in this session:
        against its file)."""
        r = self.rec[w]
        if not r['saved']:
            return []
        if w in self.ring:
            r = {**r, 'band': self.band_of(w), 'band_mode': self.mode[w], 'ring_guess': w in self.guessed,
                 'ring_band': self.ring_band.get(w), 'ring': self.ring[w]}
            out = ND.review_reasons(r, None)
            if w != self.ref and self.mode[w] == 'predicted' and not ND.same_band(self.rec[w]['band'], self.band_of(w)):
                out.append('its band follows the reference band / A-P map, which changed since this worm was saved')
            return out
        pred = ND.predicted_band(w, self.cfg, self.band.get(self.ref), m=self.apm[w]) if w != self.ref else None
        return ND.review_reasons(r, pred)

    def todo(self) -> list:
        """Worms still to do: not saved, needing a look, or with unsaved edits."""
        return [w for w in self.targets if not self.rec[w]['saved'] or self.reasons(w) or w in self.dirty]

    # ================================================================== undo
    def _snap(self):
        return copy.deepcopy((self.band, self.mode, self.ring, self.ring_band, set(self.dirty), set(self.guessed),
                              self.sel))

    def _push(self):
        self._undo.append(self._snap())
        del self._undo[:-UNDO_DEPTH]
        self._redo.clear()

    def _restore(self, snap):
        self.band, self.mode, self.ring, self.ring_band, self.dirty, self.guessed, self.sel = copy.deepcopy(snap)
        self._load(self.ref)
        self._load(self.worm)
        self._images()

    @_safe
    def undo(self):
        if not self._undo:
            return self._say('nothing to undo')
        self._redo.append(self._snap())
        self._restore(self._undo.pop())
        self._say('undone (files on disk are not changed by undo)')

    @_safe
    def redo(self):
        if not self._redo:
            return self._say('nothing to redo')
        self._undo.append(self._snap())
        self._restore(self._redo.pop())
        self._say('redone')

    # ================================================================== actions
    def select(self, w):
        self.worm_dd.value = w

    def step(self, d):
        self.select(self.targets[(self.targets.index(self.worm) + d) % len(self.targets)])

    @_safe
    def next_todo(self):
        rest = [w for w in self.todo() if w != self.worm]
        after = [w for w in rest if self.targets.index(w) > self.targets.index(self.worm)]
        if not rest:
            return self._say('nothing left to do: every worm is saved and up to date')
        self.select((after or rest)[0])

    def _touch_ring(self, w):
        """The ring of ``w`` was adjusted or accepted: it now belongs to the band shown."""
        self.dirty.add(w)
        self.guessed.discard(w)
        self.ring_band[w] = self.band_of(w)

    def _set_band(self, w, band):
        self.band[w] = ND.clean_band(band, self.cfg.band.min_width_px)
        if w != self.ref:
            self.mode[w] = 'manual'
        self.dirty.add(w)

    @_safe
    def set_band(self, ap0, ap1, worm=None):
        """Set the band of ``worm`` (default: the shown worm) to the native px (ap0, ap1); it becomes 'manual'."""
        w = worm or self.worm
        self._load(w)
        self._push()
        self._set_band(w, (ap0, ap1))
        self._images()
        self._band_note(w)

    @_safe
    def follow_map(self, worm=None):
        """Band of ``worm`` (default: the shown worm) = the reference band through its notebook-22 A-P map."""
        w = worm or self.worm
        if w == self.ref:
            return self._say(f'{self.ref} is the reference: its band is set by hand')
        self._load(w)
        if self.mode[w] == 'predicted':
            return self._say(f'{w} already follows its A-P map')
        self._push()
        self.mode[w] = 'predicted'
        self.dirty.add(w)
        self._images()
        self._band_note(w)

    @_safe
    def move(self, handle, ml=None, dv=None, worm=None):
        """Move ring handle ``handle`` ('centre', 'in_top', 'out_left', ...) of ``worm`` (default: the shown worm)
        to (ml, dv) µm in the displayed frame; a coordinate left out keeps its value. Side handles only use the
        coordinate along their own axis and stop at their limits."""
        w = worm or self.worm
        if handle not in HANDLES:
            raise KeyError(f'no handle {handle!r}; one of {HANDLES}')
        self._load(w)
        x, y = self.ring[w].handle_xy(handle)
        self._push()
        self.ring[w] = self.ring[w].moved(handle, x if ml is None else float(ml), y if dv is None else float(dv))
        self._touch_ring(w)
        self.sel = (self._who(w), handle)
        self.update()

    @_safe
    def set_ring(self, ring: Ring, worm=None):
        """Replace the ring of ``worm`` (displayed frame)."""
        w = worm or self.worm
        if ring.problems():
            return self._say('not set: ' + '; '.join(ring.problems()), bad=True)
        self._load(w)
        self._push()
        self.ring[w] = ring
        self._touch_ring(w)
        self.update()

    @_safe
    def recentre(self, worm=None):
        w = worm or self.worm
        self._load(w)
        self._push()
        self.ring[w] = self.ring[w].recentred()
        self._touch_ring(w)
        self.update()

    @_safe
    def accept(self, worm=None):
        """The ring of ``worm`` is right as shown (for the band shown)."""
        w = worm or self.worm
        self._load(w)
        self._push()
        self._touch_ring(w)
        self.update()
        self._say(f'{w}: ring accepted as shown (not saved yet)')

    def guess(self, w) -> Ring:
        """Starting ring of ``w``: centred on the tissue of its section; the reference worm's shape (for the
        reference itself: a circle of the config's radii)."""
        img, d = self._section(w, 'rfp')
        c_ml, c_dv = R.centroid(img, *d)
        if self.flip[w]:
            c_dv = R.DV_MAX - c_dv
        if w == self.ref or self.ref not in self.ring:
            return Ring(c_ml, c_dv, [self.cfg.ring.guess_r_in_um] * 4, [self.cfg.ring.guess_r_out_um] * 4).at(c_ml, c_dv)
        return self.ring[self.ref].at(c_ml, c_dv)

    @_safe
    def reset(self, worm=None):
        w = worm or self.worm
        self._load(w)
        self._push()
        self.ring[w] = self.guess(w)
        self.ring_band[w] = self.band_of(w)
        self.dirty.add(w)
        self.guessed.add(w)
        self.update()

    @_safe
    def reload(self, worm=None):
        """Discard unsaved edits of ``worm`` (back to its file; an unsaved worm goes back to the guess)."""
        w = worm or self.worm
        self._push()
        self.rec[w] = ND.load_record(w, self.cfg)
        self._problems.pop(w, None)
        for d in (self.band, self.mode, self.ring, self.ring_band):
            d.pop(w, None)
        self.dirty.discard(w)
        self.guessed.discard(w)
        self._load(w)
        self._images()

    # ================================================================== saving
    def _write(self, w, note=None):
        ref = w == self.ref
        p = ND.save_record(w, self.cfg, self.band_of(w), 'manual' if ref else self.mode[w],
                           ring=self.ring[w].aligned(self.flip[w]), ring_guess=w in self.guessed,
                           ring_band=self.ring_band.get(w) or self.band_of(w),
                           note='reference' if ref else (self.rec[w]['note'] if note is None else note))
        self.rec[w] = ND.load_record(w, self.cfg)
        self.dirty.discard(w)
        self._problems.pop(w, None)
        return p

    def _ref_problem(self):
        if self.ring[self.ref].problems():
            return '; '.join(self.ring[self.ref].problems())
        if self.ref in self.guessed:
            return (f'the ring of the reference worm {self.ref} is still the starting guess: fit it in panel 3 (tick "edit '
                    f'reference"), or click one of its handles and press "accept ring"')
        return None

    @_safe
    def save(self):
        """Save the shown worm (and the reference when it has unsaved changes). Returns the worm's file path, None
        when nothing was written."""
        err = self._ref_problem()
        m, why = self.current_map()
        if err or m is None:
            return self._say(f'not saved: {err or why}', bad=True)
        out = [self._write(self.ref)] if self.ref in self.dirty or not self.rec[self.ref]['saved'] else []
        out.append(self._write(self.worm, note=self.note.value))
        self.update()
        left = self.reasons(self.worm)
        self._say('saved ' + ' and '.join(out) + (f"<br>still flagged: {'; '.join(left)}" if left else ''))
        return out[-1]

    @_safe
    def save_and_next(self):
        if self.save() is not None:
            msg = self.msg.value
            self.next_todo()
            if not self.msg.value:
                self.msg.value = msg

    @_safe
    def save_reference(self):
        """Save only the reference worm's band and ring."""
        err = self._ref_problem()
        if err:
            return self._say(f'not saved: {err}', bad=True)
        p = self._write(self.ref)
        self.update()
        stale = [w for w in self.targets if self.reasons(w)]
        self._say(f'saved {p}' + (f'<br>{len(stale)} saved worm(s) now need a look: {", ".join(stale)}'
                                  if stale else ''))
        return p

    # ================================================================== loading / images
    def _vol(self, w):
        if w not in self.vol:
            self.vol[w] = ND.load_volume(w, self.cfg)
        return self.vol[w]

    def _section(self, w, channel=None):
        """(img [M-L, D-V] RAW frame, (d_ml, d_dv)) of ``w`` over its current band (cached per band and channel)."""
        channel = channel or self.chan_tb.value
        key = (w, channel, tuple(np.round(self.band_of(w), 2)))
        if key not in self._sec:
            if len(self._sec) > 60:
                self._sec.clear()
            self._sec[key] = ND.section(self._vol(w), self.band_of(w), channel)
        return self._sec[key]

    def _load(self, w):
        """Bring worm ``w`` into memory: its file, or band from the A-P map and the starting-guess ring."""
        if w is None or w in self.ring:
            return
        if w != self.ref:
            self._load(self.ref)
        r = self.rec[w]
        if r['band'] is not None:
            self.band[w], self.mode[w] = r['band'], ('manual' if w == self.ref else r['band_mode'])
        elif w == self.ref:
            self.band[w], self.mode[w] = ND.clean_band(self.cfg.band.guess_px, self.cfg.band.min_width_px), 'manual'
        else:
            self.band[w], self.mode[w] = self.band[self.ref], 'predicted'
        if r['ring'] is not None:
            self.ring[w] = r['ring'].aligned(self.flip[w])
            self.ring_band[w] = r['ring_band'] or r['band']
            if r['ring_guess']:
                self.guessed.add(w)
        else:
            self.ring[w] = self.guess(w)
            self.ring_band[w] = self.band_of(w)
            self.guessed.add(w)

    def _show(self, w):
        if w is None or self._quiet:
            return
        self.worm = w
        self._load(w)
        self._quiet = True
        self.note.value = self.rec[w]['note']
        self._quiet = False
        self._say(self._problems.get(w, ''), bad=True)
        self._images()

    def _show_img(self, im, img_ml_dv, d, flip):
        """Put a RAW-frame section [M-L, D-V] into an image artist, in the displayed frame."""
        a = _stretch(img_ml_dv, self.gamma.value).T                       # rows = D-V
        n = a.shape[0] * d[1]
        im.set_data(a[::-1] if flip else a)
        lo = R.DV_MAX - n if flip else 0.0
        im.set_extent((0, R.ML_MAX, lo + n, lo))

    def _images(self):
        ch = self.chan_tb.value
        for im, w in ((self.im_br, self.ref), (self.im_bt, self.worm)):
            a = _stretch(ND.mip(self._vol(w), ch), self.gamma.value)
            im.set_data(a[::-1] if self.flip[w] else a)
        for im, w in ((self.im_sr, self.ref), (self.im_st, self.worm)):
            img, d = self._section(w)
            self._show_img(im, img, d, self.flip[w])
        self.update()

    # ================================================================== drawing
    def _draw_ring(self, ax, ring, sel=None, handles=True, lw=1.6, alpha=1.0):
        add, st = self._artists.append, self.cfg.style
        for e, c in (('in', st.c_inner), ('out', st.c_outer)):
            add(ax.plot(*ring.curve(e), color=c, lw=lw, alpha=alpha)[0])
            if handles:
                for s in SIDES:
                    h = f'{e}_{s}'
                    add(ax.plot(*ring.handle_xy(h), 'o', color=c, ms=11 if h == sel else 7, mec='w',
                                mew=2.0 if h == sel else 0.8, clip_on=False)[0])
        if handles:
            add(ax.plot(ring.c_ml, ring.c_dv, '+', color='w', ms=16 if sel == 'centre' else 11,
                        mew=3.0 if sel == 'centre' else 1.5)[0])

    def _draw_band(self, ax, w, sel=None):
        add = self._artists.append
        a, b = self.band_of(w)
        dashed = w != self.ref and self.mode[w] == 'predicted'
        add(ax.axvspan(a * PX_UM, b * PX_UM, color='#ffe14d', alpha=0.13, lw=0))
        for k, x in zip(BANDS, (a, b)):
            add(ax.axvline(x * PX_UM, color='#ffe14d', lw=3.0 if k == sel else 1.8, ls=(0, (5, 3)) if dashed else '-'))
        tr = ax.get_xaxis_transform()
        for n, x in self._ap_points(w).items():                            # notebook-22 points, for orientation
            add(ax.plot([x * PX_UM] * 2, [1.0, 0.94], color='0.75', lw=0.8, transform=tr)[0])
            add(ax.text(x * PX_UM, 1.01, n, color='0.4', fontsize=7, ha='center', va='bottom', transform=tr))

    def _ap_points(self, w):
        if not hasattr(self, '_ap'):
            self._ap = {}
        if w not in self._ap:
            self._ap[w] = ND.ap_points(w, self.cfg)
        return self._ap[w]

    def update(self, light: bool = False):
        """Redraw bands and rings; unless ``light`` (while dragging) also the check panel, worm list and status."""
        for a in self._artists:
            a.remove()
        self._artists = []
        who, h = self.sel
        self._draw_band(self.ax_br, self.ref, h if who == 'ref' else None)
        self._draw_band(self.ax_bt, self.worm, h if who == 'tgt' else None)
        self._draw_ring(self.ax_sr, self.ring[self.ref], h if who == 'ref' else None)
        self._draw_ring(self.ax_st, self.ring[self.worm], h if who == 'tgt' else None)
        self._draw_ring(self.ax_ck, self.ring[self.ref], handles=False, lw=1.0, alpha=0.9)
        lock = '' if self.edit_ref.value else '   (locked)'
        uns = '   [unsaved]' if self.ref in self.dirty else ''
        fl = lambda w: '   D-V flipped' if self.flip[w] else ''              # noqa: E731
        a, b = self.band_of(self.ref)
        self.ax_br.set_title(f'1 · reference {self.ref}: band {a * PX_UM:.0f}-{b * PX_UM:.0f} µm{lock}{uns}',
                             loc='left', fontsize=10, pad=12)
        a, b = self.band_of(self.worm)
        how = 'manual' if self.mode[self.worm] == 'manual' else \
            'from A-P map' if self.apm[self.worm] is not None else 'copied from reference: NO A-P map'
        self.ax_bt.set_title(f'2 · {self.worm} ({ND.group(self.worm)}): band {a * PX_UM:.0f}-{b * PX_UM:.0f} µm '
                             f'[{how}]', loc='left', fontsize=10, pad=12)
        self.ax_sr.set_title(f'3 · {self.ref} section{fl(self.ref)}'
                             + ('\nstarting guess' if self.ref in self.guessed else '\n '), loc='left', fontsize=10)
        state = 'starting guess' if self.worm in self.guessed else 'unsaved changes' if self.worm in self.dirty \
            else 'saved' if self.rec[self.worm]['saved'] else 'not saved'
        self.ax_st.set_title(f'4 · {self.worm} section{fl(self.worm)}\n[{state}]', loc='left', fontsize=10)
        if not light:
            self._sync_widgets()
            self._check()
        self.fig.canvas.draw_idle()

    def _check(self):
        m, why = self.current_map()
        ML, DV = R.grid(R.N_ML, R.N_DV, R.ML_UM, R.DV_UM)
        rimg, rd = self._section(self.ref)
        timg, td = self._section(self.worm)
        g = self.gamma.value
        Rr = _stretch(R.sample(rimg, ML, DV, *rd, flip=self.flip[self.ref]), g)
        if m is not None:
            Gg = _stretch(np.nan_to_num(R.sample(timg, *m.to_target(ML, DV), *td, flip=self.flip[self.worm])), g)
        else:
            Gg = np.zeros_like(Rr)
        self.im_ck.set_data(np.dstack([Rr, Gg, Rr]).transpose(1, 0, 2))
        self.im_ck.set_extent((0, R.ML_MAX, R.DV_MAX, 0))
        self.ax_ck.set_title(f'5 · check: {self.ref} (magenta) +\n{self.worm} mapped onto it (green)', loc='left',
                             fontsize=10)
        self._table(m, why)

    def _table(self, m, why):
        st = self.cfg.style
        rt, rr = self.ring[self.worm], self.ring[self.ref]
        who, sel = self.sel
        cells = ''
        for e, c in (('in', st.c_inner), ('out', st.c_outer)):
            for s in SIDES:
                h = f'{e}_{s}'
                u = 'text-decoration:underline;' if (who == 'tgt' and sel == h) else ''
                cells += (f"<td style='padding:0 7px;{u}'><b style='color:{c};background:#333;padding:0 3px'>"
                          f"{'inner' if e == 'in' else 'outer'} {s}</b><br>{rt.r(h):.1f} → {rr.r(h):.1f}</td>")
        html = (f"<table><tr><td style='padding-right:8px'>radius (µm)<br>{self.worm} → {self.ref}</td>{cells}"
                f"</tr></table>")
        red, amber = "<span style='color:#b2182b'>", "<span style='color:#b35806'>"
        if m is None:
            html += f"{red}<b>no usable map:</b> {why}</span><br>"
        else:
            sc = m.scales()
            odd = [h.replace('_', ' ').replace('in ', 'inner ').replace('out ', 'outer ')
                   for h, v in sc.items() if not 0.5 <= v <= 2.0]
            if odd:
                html += f"{red}more than 2x different from {self.ref}, check: {', '.join(odd)}</span><br>"
        if self.mode[self.worm] == 'predicted' and self.apm[self.worm] is None:
            html += (f"{amber}{self.worm} has no A-P map (notebook 22): its band is a copy of {self.ref}'s px "
                     f"positions. Set it by hand.</span><br>")
        notes = self.reasons(self.worm)
        if self.worm in self.guessed and not self.rec[self.worm]['saved']:
            notes = ['ring is still the starting guess']
        if notes:
            html += f"{amber}{self.worm}: {'; '.join(notes)}. Adjust the ring or press \"accept ring\".</span><br>"
        if self.ref in self.guessed or self.reasons(self.ref):
            html += (f"{amber}reference {self.ref}: "
                     f"{'; '.join(self.reasons(self.ref) or ['ring is still the starting guess'])}</span><br>")
        unsaved = [w for w in [self.ref] + self.targets if w in self.dirty]
        html += (f"unsaved edits: {', '.join(unsaved) if unsaved else 'none'} &nbsp;|&nbsp; worms still to do: "
                 f"{len(self.todo())} of {len(self.targets)} &nbsp;|&nbsp; worm list: · new, ✓ done, ! needs a look, "
                 f"* unsaved")
        self.info.value = html

    def _sync_widgets(self):
        self._quiet = True
        try:
            opts = []
            for w in self.targets:
                tag = '✗' if w in self._problems else '·' if not self.rec[w]['saved'] else \
                    '!' if self.reasons(w) else '✓'
                opts.append((f"{tag}{'*' if w in self.dirty else ' '} {w}  ({ND.group(w)})", w))
            if list(self.worm_dd.options) != opts:
                self.worm_dd.options = opts
            self.worm_dd.value = self.worm
        finally:
            self._quiet = False

    def _say(self, text, bad: bool = False):
        self.msg.value = f"<span style='color:{'#b2182b' if bad else '#1b7837'}'>{text}</span>" if text else ''

    def _band_note(self, w):
        if w in self.ring and not ND.same_band(self.ring_band.get(w), self.band_of(w)) and w not in self.guessed:
            self._say(f'{w}: the band moved, so its section changed. Check the ring against the new image, then adjust '
                      f'it or press "accept ring".')

    # ================================================================== mouse and keys
    def _grab(self, ev):
        """(who, handle) under the mouse, or None."""
        ax = ev.inaxes
        if ax in (self.ax_br, self.ax_bt):
            who = 'ref' if ax is self.ax_br else 'tgt'
            best, dbest = None, GRAB_PX + 1e-9
            for k, x in zip(BANDS, self.band_of(self._worm_of(who))):
                d = abs(ax.transData.transform((x * PX_UM, 0))[0] - ev.x) - (0.5 if self.sel == (who, k) else 0)
                if d < dbest:
                    best, dbest = k, d
            return None if best is None else (who, best)
        if ax in (self.ax_sr, self.ax_st):
            who = 'ref' if ax is self.ax_sr else 'tgt'
            ring = self.ring[self._worm_of(who)]
            best, dbest = None, GRAB_PX + 1e-9
            for h in HANDLES:
                px = ax.transData.transform(ring.handle_xy(h))
                d = float(np.hypot(px[0] - ev.x, px[1] - ev.y)) - (0.5 if self.sel == (who, h) else 0)
                if d < dbest:
                    best, dbest = h, d
            return None if best is None else (who, best)
        return None

    def _drag_to(self, who, h, ev):
        w = self._worm_of(who)
        if h in BANDS:
            a, b = self.band_of(w)
            x, mw = float(ev.xdata) / PX_UM, self.cfg.band.min_width_px
            band = (min(max(x, 0.0), b - mw), b) if h == 'band0' else (a, max(min(x, N_NATIVE - 1.0), a + mw))
            self._set_band(w, band)
        else:
            self.ring[w] = self.ring[w].moved(h, float(ev.xdata), float(ev.ydata))
            self._touch_ring(w)

    @_safe
    def on_press(self, ev):
        if _toolbar_busy(self.fig) or ev.xdata is None or ev.button != 1:
            return
        if ev.inaxes not in (self.ax_br, self.ax_bt, self.ax_sr, self.ax_st):
            return
        hit = self._grab(ev)
        ref_panel = ev.inaxes in (self.ax_br, self.ax_sr)
        if ref_panel and not self.edit_ref.value:
            if hit:
                self.sel = hit
                self.update(light=True)
            return self._say(f'{self.ref} is locked: tick "edit reference" to change its band or ring')
        if hit is None:
            return self._say('drag one of the two yellow lines' if ev.inaxes in (self.ax_br, self.ax_bt)
                             else 'drag a handle (dot) of the ring, or the + to move the whole ring')
        self._push()
        self.sel = hit
        self._drag = (hit[0], hit[1], False)
        self.update(light=True)

    @_safe
    def on_motion(self, ev):
        if self._drag is None or ev.xdata is None:
            return
        who, h, _ = self._drag
        home = (self.ax_br if who == 'ref' else self.ax_bt) if h in BANDS else \
            (self.ax_sr if who == 'ref' else self.ax_st)
        if ev.inaxes is not home:
            return
        self._drag_to(who, h, ev)
        self._drag = (who, h, True)
        self.update(light=True)

    @_safe
    def on_release(self, ev):
        if self._drag is None:
            return
        who, h, moved = self._drag
        self._drag = None
        if not moved and self._undo:
            self._undo.pop()                               # a click without movement changed nothing
        self._say('')
        if moved and h in BANDS:
            self._images()                                 # the sections changed
            self._band_note(self._worm_of(who))
        else:
            self.update()

    @_safe
    def on_key(self, ev):
        key = (ev.key or '').lower()
        if key in ('ctrl+z', 'cmd+z'):
            return self.undo()
        if key in ('ctrl+y', 'ctrl+shift+z', 'cmd+shift+z'):
            return self.redo()
        base = key.replace('shift+', '')
        if base not in ('left', 'right', 'up', 'down'):
            return
        who, h = self.sel
        w = self._worm_of(who)
        if who == 'ref' and not self.edit_ref.value:
            return self._say(f'{self.ref} is locked: tick "edit reference"')
        n = 5.0 if key.startswith('shift') else 1.0
        dx = n * {'left': -1, 'right': 1}.get(base, 0)
        dy = n * {'up': -1, 'down': 1}.get(base, 0)
        if h in BANDS and not dx:
            return
        self._push()
        if h in BANDS:
            a, b = self.band_of(w)
            mw = self.cfg.band.min_width_px
            self._set_band(w, (min(max(a + dx, 0.0), b - mw), b) if h == 'band0' else
                           (a, max(min(b + dx, N_NATIVE - 1.0), a + mw)))
            self._images()
            return self._band_note(w)
        self.ring[w] = self.ring[w].nudged(h, dx * STEP_UM, dy * STEP_UM)
        self._touch_ring(w)
        self.update()

    # ================================================================== layout
    def widget(self):
        import ipywidgets as W
        return W.VBox([
            W.HBox([self.worm_dd, self.prev_b, self.next_b, self.todo_b, self.chan_tb, self.gamma]),
            W.HBox([self.edit_ref, self.follow_b, self.centre_b, self.accept_b, self.undo_b, self.redo_b,
                    self.reset_b, self.reload_b]),
            W.HBox([self.save_b, self.save_next_b, self.save_ref_b, self.note]),
            self.info, self.msg, self.fig.canvas])


def nr_align_tool(cfg: Config | None = None, worm: str | None = None) -> NrAlignTool:
    """Display an :class:`NrAlignTool` and return it."""
    from IPython.display import display
    tool = NrAlignTool(cfg, worm=worm)
    display(tool.widget())
    return tool
