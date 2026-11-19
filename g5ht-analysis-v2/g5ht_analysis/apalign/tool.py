"""The interactive point-matching tool of notebook 22. Needs ``%matplotlib widget`` (ipympl).

    %matplotlib widget
    from g5ht_analysis.apalign import tool as T
    tool = T.ap_align_tool(cfg)

Four stacked panels share one A-P axis (µm, anterior left):
    1  the reference worm's RFP z-max projection with its points
    2  the worm being labelled, with its points (drag them)
    3  check: the reference (magenta) and the worm after mapping (green); aligned structures look white
    4  check: the two 1-D RFP A-P profiles (reference, worm after mapping, worm before mapping)

Points. The reference worm defines the points. They are numbered 1, 2, 3, ... from anterior to posterior ALONG THE
REFERENCE and coloured along a continuous colour map; the same number is the same anatomical place in every worm.
Adding a reference point between two others renumbers the points behind it everywhere (files store a stable id per
point, so nothing saved is lost or rewritten). A worm can only hold points the reference has, and always in the
reference's order: that is what makes the map valid, and the tool enforces it.

Mouse
    panel 2   drag a line: move that point (it stops at its neighbours)
              left-click:  place the selected point, if this worm does not have it yet. A dashed line shows where
                           the current map predicts a missing point; clicking on it places that point there
              right-click a line: remove that point from this worm
    panel 1   "add point" pressed: left-click creates a new reference point there
              "edit reference" ticked: drag a line; right-click a line twice to delete the point for every worm
    Clicks are ignored while the zoom / pan tool of the toolbar is active.
Keys (click the figure first): ← → nudge the selected point of the worm by 1 px (shift: 5), delete removes it,
    ctrl+z / ctrl+y undo / redo, escape cancels "add point".

Every action can be undone (undo / redo buttons), nothing is written until "save", and saving is refused while the
map is not usable. Every action also exists as a method taking the point NUMBER, which is how the tool is tested
without a display:
    tool.select('worm004'); tool.set(3, um=82.0); tool.remove(2); tool.add_reference_point(um=170.0)
    tool.remove(4, worm='worm001'); tool.set_flip(True); tool.undo(); tool.reset(); tool.save(); tool.save_all()
"""
from __future__ import annotations

import copy
import functools
import traceback

import numpy as np

from . import data as AD
from .config import Config
from .mapping import (MIN_GAP, N_NATIVE, PX_UM, ApMap, bounds, numbers, order, renumber, review, spread,
                      warp_native)

GRAB_PX = 9          # a click within this many screen pixels of a line grabs it
UNDO_DEPTH = 200


def _toolbar_busy(fig) -> bool:
    tb = getattr(fig.canvas, 'toolbar', None)
    return bool(str(getattr(tb, 'mode', '') or ''))


def _stretch(img, gamma: float = 0.6, lo: float = 1.0, hi: float = 99.7):
    """Percentile stretch to 0-1 then gamma (as the labelme landmark PNGs)."""
    a, b = np.nanpercentile(img, [lo, hi])
    return np.clip((np.nan_to_num(img, nan=a) - a) / max(b - a, 1e-9), 0, 1) ** gamma


def _norm01(y):
    a, b = np.nanpercentile(y, [1, 99.5])
    return (y - a) / max(b - a, 1e-9)


def _hex(c):
    from matplotlib.colors import to_hex
    return to_hex(c)


def _safe(fn):
    """A widget / canvas callback that fails must say so in the tool (ipywidgets otherwise hides the error)."""
    @functools.wraps(fn)
    def run(self, *a, **k):
        try:
            return fn(self, *a, **k)
        except Exception as e:  # noqa: BLE001
            self.last_error = traceback.format_exc()
            self._drag = None
            self._say(f'error in {fn.__name__}: {type(e).__name__}: {e} &nbsp; (details: <code>tool.last_error</code>; '
                      f'nothing was saved by this action)', bad=True)
    return run


class ApAlignTool:
    """See the module docstring.

    State (all keyed by point ID internally; the user and the public methods see NUMBERS):
        lm[worm] {id: native px}    flip[worm] bool    dirty   worms with unsaved edits
        guessed  worms whose points are still the untouched starting guess
        rec[worm]                   what is on disk (``data.load_record``), refreshed on save
        sel                         id of the selected point
    """

    def __init__(self, cfg: Config | None = None, worm: str | None = None):
        import ipywidgets as W
        import matplotlib.pyplot as plt
        self.cfg = cfg = cfg or Config()
        self.ref = cfg.load.reference
        self.targets = [w for w in AD.worms(cfg) if w != self.ref]
        if not self.targets:
            raise ValueError('no worm to label besides the reference')
        self.anat, self.lm, self.flip, self.rec = {}, {}, {}, {}
        self.dirty, self.guessed = set(), set()
        self.sel, self.worm, self.last_error = None, None, ''
        self._undo, self._redo = [], []
        self._drag = self._armed = None
        self._quiet, self._artists, self._problems, self._ghost = False, [], {}, {}
        for w in [self.ref] + self.targets:              # what is on disk (small files); unreadable ones reported
            try:
                self.rec[w] = AD.load_record(w, cfg)
            except ValueError as e:
                self._problems[w] = str(e)
                self.rec[w] = {'worm': w, 'points': {}, 'saved': False, 'dv_flip': False, 'note': '',
                               'snapshot': None, 'reference': None}
        self.lm[self.ref] = dict(self.rec[self.ref]['points'])
        self.flip[self.ref] = self.rec[self.ref]['dv_flip']
        if not self.rec[self.ref]['saved'] and self.lm[self.ref]:
            self.dirty.add(self.ref)                     # seeded from the pilot landmarks: not on disk yet

        first = worm or next((w for w in self.targets if not self.rec[w]['saved']), self.targets[0])
        lay = W.Layout
        self.worm_dd = W.Dropdown(options=[(w, w) for w in self.targets], value=first, description='worm',
                                  layout=lay(width='300px'))
        self.prev_b = W.Button(description='◀', layout=lay(width='40px'), tooltip='previous worm')
        self.next_b = W.Button(description='▶', layout=lay(width='40px'), tooltip='next worm')
        self.todo_b = W.Button(description='next to do', layout=lay(width='100px'),
                               tooltip='next worm that is unlabelled or needs review')
        self.gamma = W.FloatSlider(0.6, min=0.2, max=1.5, step=0.05, description='gamma', continuous_update=False,
                                   layout=lay(width='250px'))
        self.check_tb = W.ToggleButtons(options=['after mapping', 'before mapping'], value='after mapping',
                                        description='check', style={'button_width': '110px'})
        self.place_tb = W.ToggleButtons(options=[('–', None)], description='point', style={'button_width': '42px'})
        self.add_tb = W.ToggleButton(False, description='add point', icon='plus', layout=lay(width='110px'),
                                     tooltip=f'then left-click on {self.ref} (panel 1) where the new point goes')
        self.edit_ref = W.Checkbox(False, description=f'edit reference ({self.ref})', indent=False,
                                   layout=lay(width='210px'))
        self.flip_tb = W.ToggleButton(False, description='flip D-V', icon='arrows-v', layout=lay(width='105px'),
                                      tooltip='mirror this worm about its midline to match the reference; saved')
        self.undo_b = W.Button(description='undo', icon='undo', layout=lay(width='80px'))
        self.redo_b = W.Button(description='redo', icon='repeat', layout=lay(width='80px'))
        self.reset_b = W.Button(description='reset to guess', layout=lay(width='115px'),
                                tooltip='reference points shifted to this worm\'s anterior tissue edge')
        self.reload_b = W.Button(description='reload saved', layout=lay(width='105px'),
                                 tooltip='discard this worm\'s unsaved edits')
        self.save_b = W.Button(description='save', button_style='primary', layout=lay(width='70px'),
                               tooltip='this worm (and the reference, if it changed)')
        self.save_next_b = W.Button(description='save + next to do', button_style='primary', layout=lay(width='150px'))
        self.save_ref_b = W.Button(description='save reference', layout=lay(width='120px'))
        self.save_all_b = W.Button(description='save all', layout=lay(width='80px'),
                                   tooltip='every worm with unsaved edits whose map is usable')
        self.note = W.Text('', description='note', placeholder='optional, saved with this worm',
                           layout=lay(width='420px'))
        self.info, self.msg = W.HTML(), W.HTML()

        with plt.ioff():
            self.fig, ax = plt.subplots(4, 1, figsize=(10.5, 13), sharex=True,
                                        gridspec_kw={'height_ratios': [4, 4, 4, 1], 'hspace': 0.16, 'top': 0.965,
                                                     'bottom': 0.06, 'left': 0.07, 'right': 0.985})
        self.ax_ref, self.ax_tgt, self.ax_chk, self.ax_prof = ax
        try:
            self.fig.canvas.header_visible = False
            self.fig.canvas.toolbar_position = 'bottom'
        except Exception:  # noqa: BLE001  (non-widget backend)
            pass
        self.extent = (0, N_NATIVE * PX_UM, 200 * PX_UM, 0)
        blank = np.zeros((200, N_NATIVE))
        kw = dict(extent=self.extent, aspect='auto', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        self.im_ref = self.ax_ref.imshow(blank, **kw)
        self.im_tgt = self.ax_tgt.imshow(blank, **kw)
        self.im_chk = self.ax_chk.imshow(np.zeros((200, N_NATIVE, 3)), extent=self.extent, aspect='auto',
                                         interpolation='nearest')
        self.x_um = (np.arange(N_NATIVE) + 0.5) * PX_UM
        nanx = self.x_um * np.nan
        (self.l_ref,) = self.ax_prof.plot(self.x_um, nanx, color='m', lw=1.6)
        (self.l_aft,) = self.ax_prof.plot(self.x_um, nanx, color='g', lw=1.6)
        (self.l_bef,) = self.ax_prof.plot(self.x_um, nanx, color='0.55', lw=1.0, ls='--')
        self.ax_prof.set_ylim(-0.05, 1.25)
        self.ax_prof.set_ylabel('RFP (0-1)')
        self.ax_prof.set_xlabel(f'A-P position (µm; anterior left). Panels 1, 3, 4: on the {self.ref} axis')
        for a in (self.ax_ref, self.ax_tgt, self.ax_chk):
            a.set_ylabel('D-V (µm)')
        self.ax_ref.set_xlim(0, N_NATIVE * PX_UM)
        c = self.fig.canvas
        c.mpl_connect('button_press_event', self.on_press)
        c.mpl_connect('motion_notify_event', self.on_motion)
        c.mpl_connect('button_release_event', self.on_release)
        c.mpl_connect('key_press_event', self.on_key)

        self.worm_dd.observe(lambda ch: self._show(ch['new']), 'value')
        self.place_tb.observe(lambda ch: self._on_pick(ch['new']), 'value')
        self.gamma.observe(lambda _: self._images(), 'value')
        self.check_tb.observe(lambda _: self.update(), 'value')
        self.edit_ref.observe(lambda _: self.update(light=True), 'value')
        self.add_tb.observe(lambda ch: self._on_add_toggle(ch['new']), 'value')
        self.flip_tb.observe(lambda ch: None if self._quiet else self.set_flip(ch['new']), 'value')
        for b, fn in ((self.prev_b, lambda: self.step(-1)), (self.next_b, lambda: self.step(+1)),
                      (self.todo_b, self.next_todo), (self.undo_b, self.undo), (self.redo_b, self.redo),
                      (self.reset_b, self.reset), (self.reload_b, self.reload), (self.save_b, self.save),
                      (self.save_next_b, self.save_and_next), (self.save_ref_b, self.save_reference),
                      (self.save_all_b, self.save_all)):
            b.on_click(lambda _, fn=fn: fn())
        self._show(first)
        if self._problems:
            self._say('<br>'.join(self._problems.values()), bad=True)

    # ================================================================== views of the state
    @property
    def ref_pts(self) -> dict:
        return self.lm[self.ref]

    @property
    def ids(self) -> list:
        """Point ids, anterior -> posterior on the reference."""
        return order(self.ref_pts)

    @property
    def num(self) -> dict:
        """{id: number shown to the user}."""
        return numbers(self.ref_pts)

    def pts(self, w=None) -> dict:
        """The points of ``w`` that count: those the reference has ({id: px})."""
        w = w or self.worm
        return {i: x for i, x in self.lm[w].items() if i in self.ref_pts}

    @property
    def colors(self) -> dict:
        col = AD.point_colors(list(self.num.values()), self.cfg.style.cmap_points)
        return {i: col[n] for i, n in self.num.items()}

    def _id(self, number):
        """Point id of a NUMBER (int or str) as currently shown."""
        inv = {n: i for i, n in self.num.items()}
        if str(number) not in inv:
            raise KeyError(f'there is no point {number}; points are 1 .. {len(inv)}')
        return inv[str(number)]

    def current_map(self, w=None):
        """The map of worm ``w`` (default: the shown one) from the lines as they are now: (ApMap | None, message)."""
        w = w or self.worm
        if len(self.ref_pts) < 2:
            return None, f'{self.ref} needs at least 2 points ("add point")'
        try:
            return ApMap(renumber(self.lm[w], self.ref_pts), renumber(self.ref_pts, self.ref_pts),
                         self.cfg.map.extrapolate, w, self.ref, dv_flip=self.flip.get(w, False)), ''
        except ValueError as e:
            return None, str(e)

    def reasons(self, w) -> list:
        """Why saved worm ``w`` needs review, judged against the reference as it is now in the tool."""
        r = self.rec[w]
        if not r['saved']:
            return []
        out = review(self.lm[w] if w in self.lm else r['points'], self.ref_pts, r['snapshot'])
        if r['reference'] not in (None, self.ref):
            out.insert(0, f"labelled against {r['reference']}, not {self.ref}")
        return out

    def todo(self) -> list:
        """Worms still to do: unlabelled, needing review, or with unsaved edits."""
        return [w for w in self.targets if not self.rec[w]['saved'] or self.reasons(w) or w in self.dirty]

    # ================================================================== undo
    def _snap(self):
        return copy.deepcopy((self.lm, self.flip, set(self.dirty), set(self.guessed), self.sel))

    def _push(self):
        self._undo.append(self._snap())
        del self._undo[:-UNDO_DEPTH]
        self._redo.clear()

    def _restore(self, snap):
        self.lm, self.flip, self.dirty, self.guessed, self.sel = copy.deepcopy(snap)
        self._load(self.worm)                              # a worm first shown after the snapshot was taken
        self._armed = None
        self._set_flip_button()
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

    # ================================================================== actions (numbers in, ids inside)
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

    def _move(self, w, pid, px) -> float:
        """Put point ``pid`` of ``w`` at ``px``, held between its neighbours. Returns the position used."""
        src = self.ref_pts if w == self.ref else self.lm[w]
        lo, hi = bounds({i: x for i, x in src.items() if i != pid}, self.ref_pts, pid)
        if lo > hi:                                        # no room between the neighbours: leave it
            return self.lm[w].get(pid, float('nan'))
        self.lm[w][pid] = float(min(max(px, lo), hi))
        return self.lm[w][pid]

    def _touched(self, w):
        self.dirty.add(w)
        self.guessed.discard(w)
        self._armed = None

    @_safe
    def set(self, number, px=None, um=None, worm=None):
        """Place or move point ``number`` of ``worm`` (default: the shown worm) at ``px`` (native) or ``um``.
        A point is always kept between its neighbours; placing one outside that range is refused."""
        w, pid = worm or self.worm, self._id(number)
        x = float(px if px is not None else um / PX_UM)
        self._load(w)
        if pid not in self.lm[w]:
            lo, hi = bounds(self.lm[w], self.ref_pts, pid)
            if not lo <= x <= hi:
                return self._say(self._range_msg(w, pid, lo, hi), bad=True)
        self._push()
        self._move(w, pid, x)
        self._touched(w)
        self.sel = pid
        self.update()

    @_safe
    def remove(self, number, worm=None):
        """Remove point ``number`` from ``worm`` (default: the shown worm). From the reference worm = delete the
        point for every worm (the others are renumbered)."""
        w, pid = worm or self.worm, self._id(number)
        self._load(w)
        if pid not in self.lm[w]:
            return self._say(f'{w} has no point {number}')
        self._push()
        n_used = sum(pid in self.rec[t]['points'] for t in self.targets)
        del self.lm[w][pid]
        self._touched(w)
        if w == self.ref:
            self.sel = None
        self.update()
        if w == self.ref:
            self._say(f'point {number} deleted from {self.ref}; the points behind it were renumbered. It was placed '
                      f'in {n_used} saved worm(s), where it is now ignored. "undo" brings it back.')

    @_safe
    def add_reference_point(self, px=None, um=None):
        """Create a new point on the reference worm at ``px`` / ``um``. Every point is then renumbered anterior ->
        posterior. Returns the new point's number."""
        x = float(np.clip(px if px is not None else um / PX_UM, 0, N_NATIVE - 1))
        near = [self.num[i] for i, v in self.ref_pts.items() if abs(v - x) < MIN_GAP]
        if near:
            return self._say(f'not added: point {near[0]} is already there', bad=True)
        self._push()
        pid = str(max([int(i) for w in self.lm.values() for i in w]
                      + [int(i) for r in self.rec.values() for i in r['points']] + [0]) + 1)   # never reused
        self.lm[self.ref][pid] = x
        self._touched(self.ref)
        self.sel = pid
        self._quiet = True
        self.add_tb.value = False
        self._quiet = False
        n = self.num[pid]
        behind = len(self.ref_pts) - int(n)
        self.update()
        self._say(f'added point {n} on {self.ref}' + (f' ({behind} point(s) behind it moved up one number)' if behind
                  else '') + f'. Now left-click it onto {self.worm} in panel 2 (dashed line = predicted place).')
        return n

    @_safe
    def set_flip(self, on: bool, worm=None):
        """Set the D-V flip of ``worm`` (default: the shown worm)."""
        w = worm or self.worm
        self._load(w)
        if bool(on) != self.flip.get(w, False):
            self._push()
            self.flip[w] = bool(on)
            self.dirty.add(w)
        self._set_flip_button()
        self._images()

    def guess(self, w) -> dict:
        """Starting points of an unlabelled worm: the reference's, shifted by the difference between the two worms'
        anterior tissue edges. A starting point only; every line still has to be checked."""
        shift = self._anat(w)['edge_px'] - self._anat(self.ref)['edge_px']
        return spread({i: x + shift for i, x in self.ref_pts.items()}, self.ref_pts)

    @_safe
    def reset(self):
        self._push()
        self.lm[self.worm] = self.guess(self.worm)
        self.dirty.add(self.worm)
        self.guessed.add(self.worm)
        self.update()

    @_safe
    def reload(self):
        """Discard the shown worm's unsaved edits (back to its file; an unsaved worm goes back to the guess)."""
        self._push()
        self.rec[self.worm] = AD.load_record(self.worm, self.cfg)
        self.lm.pop(self.worm, None)
        self.dirty.discard(self.worm)
        self.guessed.discard(self.worm)
        self._load(self.worm)
        self._set_flip_button()
        self._images()

    # ================================================================== saving
    def _write(self, w, note=None):
        """Write worm ``w`` from memory and refresh what the tool knows is on disk."""
        ref = w == self.ref
        p = AD.save_landmarks(w, dict(self.ref_pts) if ref else self.pts(w), self.cfg,
                              note='reference' if ref else (self.rec[w]['note'] if note is None else note),
                              reference_landmarks=None if ref else dict(self.ref_pts),
                              dv_flip=self.flip.get(w, False))
        self.rec[w] = AD.load_record(w, self.cfg)
        self.dirty.discard(w)
        self.guessed.discard(w)
        self._problems.pop(w, None)
        return p

    def _ref_ok(self):
        return None if len(self.ref_pts) >= 2 else f'{self.ref} needs at least 2 points'

    @_safe
    def save(self):
        """Save the shown worm (and the reference when it has unsaved changes). Refused while the map is unusable.
        Returns the worm's file path, None when nothing was written."""
        m, err = self.current_map()
        if m is None:
            return self._say(f'not saved: {err}', bad=True)
        out = [self._write(self.ref)] if self.ref in self.dirty else []
        out.append(self._write(self.worm, note=self.note.value))
        self.update()
        lack = [self.num[i] for i in self.ids if i not in self.lm[self.worm]]
        self._say('saved ' + ' and '.join(out)
                  + (f'<br>note: point {", ".join(lack)} not placed on {self.worm} (its map does not use '
                     f'{"it" if len(lack) == 1 else "them"})' if lack else ''))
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
        """Save only the reference worm's points."""
        err = self._ref_ok()
        if err:
            return self._say(f'not saved: {err}', bad=True)
        p = self._write(self.ref)
        self.update()
        stale = [w for w in self.targets if self.reasons(w)]
        self._say(f'saved {p}' + (f'<br>{len(stale)} saved worm(s) now need a look: {", ".join(stale)}'
                                  if stale else ''))
        return p

    @_safe
    def save_all(self):
        """Save every worm with unsaved edits whose map is usable; the others are named and left unsaved.
        Untouched starting guesses are never saved by this."""
        err = self._ref_ok()
        if err:
            return self._say(f'not saved: {err}', bad=True)
        done, skipped = [], []
        if self.ref in self.dirty:
            self._write(self.ref)
            done.append(self.ref)
        for w in [w for w in self.targets if w in self.dirty and w not in self.guessed]:
            if self.current_map(w)[0] is None:
                skipped.append(w)
                continue
            self._write(w, note=self.note.value if w == self.worm else None)
            done.append(w)
        self.update()
        self._say((f'saved {", ".join(done)}' if done else 'nothing to save')
                  + (f"<br><span style='color:#b2182b'>not saved (no usable map): {', '.join(skipped)}</span>"
                     if skipped else ''))
        return done

    # ================================================================== loading / display
    def _anat(self, w):
        if w not in self.anat:
            self.anat[w] = AD.load_anatomy(w, self.cfg)
        return self.anat[w]

    def _img(self, w):
        m = self._anat(w)['mip']
        return m[::-1] if self.flip.get(w, False) else m

    def _load(self, w):
        """Bring worm ``w`` into memory (its file, or the starting guess when it has none)."""
        if w is None or w in self.lm:
            return
        r = self.rec[w]
        self.flip[w] = r['dv_flip']
        if r['saved']:
            self.lm[w] = dict(r['points'])
        else:
            self.lm[w] = self.guess(w)
            self.guessed.add(w)

    def _show(self, w):
        if w is None or self._quiet:
            return
        self.worm = w
        self._load(w)
        self._quiet = True
        self.note.value = self.rec[w]['note']
        self._quiet = False
        self._armed = None
        self._say(self._problems.get(w, ''), bad=True)
        self._set_flip_button()
        missing = [i for i in self.ids if i not in self.lm[w]]
        self.sel = missing[0] if missing else (self.sel if self.sel in self.ref_pts else None)
        self._images()

    def _set_flip_button(self):
        self._quiet = True
        self.flip_tb.value = bool(self.flip.get(self.worm, False))
        self._quiet = False

    def _on_pick(self, pid):
        if not self._quiet and pid is not None and pid != self.sel:
            self.sel = pid
            self.update(light=True)

    def _on_add_toggle(self, on):
        if self._quiet:
            return
        self._say(f'add point: left-click on {self.ref} (panel 1) where it goes. Press the button again or Esc to '
                  f'cancel.' if on else '')
        self.update(light=True)

    def _sync_widgets(self):
        """Point buttons (number, '·' = not on this worm yet) and worm list (state tags) follow the state."""
        self._quiet = True
        try:
            tgt, num = self.lm[self.worm], self.num
            opts = [(f"{num[i]}{'' if i in tgt else ' ·'}", i) for i in self.ids] or [('–', None)]
            if self.sel not in self.ref_pts:
                self.sel = self.ids[0] if self.ids else None
            if list(self.place_tb.options) != opts:
                self.place_tb.options = opts
            self.place_tb.value = self.sel
            wopts = []
            for w in self.targets:
                tag = '✗' if w in self._problems else '·' if not self.rec[w]['saved'] else \
                    '!' if self.reasons(w) else '✓'
                wopts.append((f"{tag}{'*' if w in self.dirty and w not in self.guessed else ' '} {w}  "
                              f"({AD.group(w)})", w))
            if list(self.worm_dd.options) != wopts:
                self.worm_dd.options = wopts
            self.worm_dd.value = self.worm
        finally:
            self._quiet = False

    def _images(self):
        g = self.gamma.value
        self.im_ref.set_data(_stretch(self._img(self.ref), g))
        self.im_tgt.set_data(_stretch(self._img(self.worm), g))
        self.update()

    def _lines(self, ghosts=None):
        from matplotlib.patches import ConnectionPatch
        for a in self._artists:
            a.remove()
        self._artists = []
        ref, tgt, colors, num = self.ref_pts, self.pts(), self.colors, self.num
        tr_ref, tr_tgt = self.ax_ref.get_xaxis_transform(), self.ax_tgt.get_xaxis_transform()
        add = self._artists.append
        for k, i in enumerate(self.ids):
            c, sel = colors[i], i == self.sel
            lw = 2.8 if sel else 1.6
            yl = 0.99 - 0.11 * (k % 2)                     # alternate label heights: neighbours do not overlap
            lab = dict(color=c, fontsize=11 if sel else 9, fontweight='bold' if sel else 'normal', va='top',
                       ha='left')
            x = ref[i] * PX_UM
            add(self.ax_ref.axvline(x, color=c, lw=lw))
            add(self.ax_ref.text(x, yl, f' {num[i]}', transform=tr_ref, **lab))
            add(self.ax_chk.axvline(x, color=c, lw=0.8, alpha=0.8))
            add(self.ax_prof.axvline(x, color=c, lw=0.8, alpha=0.8))
            if i in tgt:
                xt = tgt[i] * PX_UM
                add(self.ax_tgt.axvline(xt, color=c, lw=lw))
                add(self.ax_tgt.text(xt, yl, f' {num[i]}', transform=tr_tgt, **lab))
                con = ConnectionPatch((x, 0), (xt, 1), coordsA=tr_ref, coordsB=tr_tgt, color=c, lw=1.2,
                                      clip_on=False)
                self.fig.add_artist(con)
                add(con)
            elif ghosts and i in ghosts:                   # not placed: where the current map predicts it
                xt = ghosts[i] * PX_UM
                add(self.ax_tgt.axvline(xt, color=c, lw=1.2, ls=(0, (4, 4)), alpha=0.9))
                add(self.ax_tgt.text(xt, yl, f' {num[i]}?', transform=tr_tgt, **{**lab, 'fontstyle': 'italic'}))

    def _ghosts(self, m) -> dict:
        if m is None:
            return {}
        out = {}
        for i in self.ids:
            if i not in self.lm[self.worm]:
                x = float(m.to_target(self.ref_pts[i]))
                if 0 <= x <= N_NATIVE - 1:
                    out[i] = x
        return out

    def update(self, light: bool = False):
        """Redraw the lines; unless ``light`` (while dragging) also the buttons, check panels and status."""
        m, err = self.current_map()
        self._ghost = self._ghosts(m)
        self._lines(self._ghost)
        mode = '   ADD POINT: left-click where it goes' if self.add_tb.value else \
            '   (editable: drag; right-click twice deletes a point)' if self.edit_ref.value else ''
        self.ax_ref.set_title(f'1 · reference: {self.ref}{mode}'
                              + ('   [unsaved changes]' if self.ref in self.dirty else ''), loc='left', fontsize=10,
                              color='#b2182b' if self.add_tb.value else 'k')
        state = 'starting guess, not saved' if self.worm in self.guessed else \
            'unsaved changes' if self.worm in self.dirty else 'saved' if self.rec[self.worm]['saved'] else 'not saved'
        self.ax_tgt.set_title(f'2 · {self.worm} ({AD.group(self.worm)})'
                              f"{'   D-V FLIPPED' if self.flip.get(self.worm, False) else ''}   [{state}]",
                              loc='left', fontsize=10)
        if not light:
            self._sync_widgets()
            self._check(m, err)
        self.fig.canvas.draw_idle()

    def _check(self, m, err):
        g = self.gamma.value
        ra, ta = self._anat(self.ref), self._anat(self.worm)
        after = self.check_tb.value == 'after mapping' and m is not None
        timg = warp_native(self._img(self.worm), m) if after else self._img(self.worm)
        R, G = _stretch(self._img(self.ref), g), _stretch(np.nan_to_num(timg, nan=0.0), g)
        self.im_chk.set_data(np.dstack([R, G, R]))
        self.ax_chk.set_title(f"3 · check: {self.ref} (magenta) + {self.worm} "
                              f"{'after' if after else 'BEFORE'} mapping (green); aligned = white",
                              loc='left', fontsize=10)
        self.l_ref.set_ydata(_norm01(ra['profile']))
        tp = _norm01(ta['profile'])
        self.l_bef.set_ydata(tp)
        self.l_aft.set_ydata(warp_native(tp, m) if m is not None else tp * np.nan)
        self.ax_prof.legend([self.l_ref, self.l_aft, self.l_bef],
                            [self.ref, f'{self.worm}, after mapping', f'{self.worm}, before mapping'],
                            loc='upper left', ncol=3, fontsize=8, frameon=False)
        self._table(m, err)

    def _table(self, m, err):
        ref, tgt, colors, num = self.ref_pts, self.pts(), self.colors, self.num
        cells = ''.join(
            f"<td style='padding:0 7px;color:{_hex(colors[i])};{'text-decoration:underline;' if i == self.sel else ''}'>"
            f"<b>{num[i]}</b><br>{'—' if i not in tgt else f'{tgt[i] * PX_UM:.1f}'} → {ref[i] * PX_UM:.1f}</td>"
            for i in self.ids)
        html = f"<table><tr><td style='padding-right:8px'>point<br>µm: worm → {self.ref}</td>{cells}</tr></table>"
        red, amber = "<span style='color:#b2182b'>", "<span style='color:#b35806'>"
        if m is None:
            html += f"{red}<b>no usable map yet:</b> {err}</span>"
        else:
            segs = ' &nbsp;|&nbsp; '.join(f'{s}: ×{v:.2f}' for s, v in zip(m.segments(), m.scales()))
            html += (f'stretch between neighbouring points (×1 = same length as {self.ref}; &gt;1 = this worm is '
                     f'shorter there): &nbsp; {segs}')
            odd = [s for s, v in zip(m.segments(), m.scales()) if not 0.6 <= v <= 1.67]
            if odd:
                html += f"<br>{red}large stretch, check: {', '.join(odd)}</span>"
        missing = [num[i] for i in self.ids if i not in tgt]
        if missing:
            html += (f"<br>{amber}not placed on {self.worm}: point {', '.join(missing)} (dashed = predicted; select "
                     f"it and left-click panel 2)</span>")
        why = [r for r in self.reasons(self.worm) if not r.endswith('not placed')]
        if why and self.worm not in self.dirty:
            html += f"<br>{amber}needs a look: {'; '.join(why)}. Check the lines, then save.</span>"
        unsaved = [w for w in [self.ref] + self.targets if w in self.dirty and w not in self.guessed]
        html += (f"<br>unsaved edits: {', '.join(unsaved) if unsaved else 'none'} &nbsp;|&nbsp; worms still to do: "
                 f"{len(self.todo())} of {len(self.targets)} &nbsp;|&nbsp; worm list: · new, ✓ done, ! needs a look, "
                 f"* unsaved")
        self.info.value = html

    def _say(self, text, bad: bool = False):
        self.msg.value = f"<span style='color:{'#b2182b' if bad else '#1b7837'}'>{text}</span>" if text else ''

    def _range_msg(self, w, pid, lo, hi):
        ids, num = self.ids, self.num
        k = ids.index(pid)
        prev = next((num[i] for i in reversed(ids[:k]) if i in self.lm[w]), None)
        nxt = next((num[i] for i in ids[k + 1:] if i in self.lm[w]), None)
        where = ' and '.join(x for x in (f'posterior of point {prev}' if prev else '',
                                         f'anterior of point {nxt}' if nxt else '') if x)
        return (f'not placed: on {w}, point {num[pid]} must lie {where} '
                f'({lo * PX_UM:.1f} to {hi * PX_UM:.1f} µm), as on {self.ref}')

    # ================================================================== mouse and keys
    def _nearest(self, w, ev):
        """Id of the point of ``w`` within GRAB_PX screen pixels of the event (the selected one wins ties)."""
        best, dbest = None, GRAB_PX + 1e-9
        for i, x in (self.ref_pts if w == self.ref else self.pts(w)).items():
            d = abs(ev.inaxes.transData.transform((x * PX_UM, 0))[0] - ev.x) - (0.5 if i == self.sel else 0.0)
            if d < dbest:
                best, dbest = i, d
        return best

    @_safe
    def on_press(self, ev):
        if _toolbar_busy(self.fig) or ev.xdata is None or ev.inaxes not in (self.ax_ref, self.ax_tgt):
            return
        x = float(ev.xdata) / PX_UM
        if ev.inaxes is self.ax_ref:
            if self.add_tb.value:
                if ev.button == 1:
                    self.add_reference_point(px=x)
                return
            if not self.edit_ref.value:
                near = self._nearest(self.ref, ev)
                if near is not None and ev.button == 1:   # clicking a reference line selects that point
                    self.sel = near
                    self.update()
                return self._say(f'{self.ref} is locked: tick "edit reference" to move or delete its points, or '
                                 f'press "add point" to add one')
            w = self.ref
        else:
            w = self.worm
        near = self._nearest(w, ev)
        if ev.button == 3:
            if near is None:
                return
            if w == self.ref and self._armed != near:     # deleting a reference point affects every worm: ask twice
                self._armed = near
                used = sum(near in self.rec[t]['points'] for t in self.targets)
                return self._say(f'right-click point {self.num[near]} again to delete it from {self.ref} for every '
                                 f'worm (placed in {used} saved worm(s)). Any other action cancels.', bad=True)
            return self.remove(self.num[near], w)
        if ev.button != 1:
            return
        self._armed = None
        if near is not None:                               # grab an existing line
            self._push()
            self.sel = near
            self._drag = (w, near, False)
            return self.update(light=True)
        if w == self.ref:
            return self._say('to add a point press "add point" first; to move one, drag its line')
        pid = self.sel
        for i, gx in self._ghost.items():                  # a click on a dashed (predicted) line places that point
            if abs(ev.inaxes.transData.transform((gx * PX_UM, 0))[0] - ev.x) <= GRAB_PX:
                pid = self.sel = i
                break
        if pid is None:
            return self._say(f'{self.ref} has no points yet: press "add point"')
        if pid in self.lm[w]:
            return self._say(f'point {self.num[pid]} is already on {w}: drag its line to move it (or pick a point '
                             f'marked "·" to place it)')
        lo, hi = bounds(self.lm[w], self.ref_pts, pid)
        if not lo <= x <= hi:
            return self._say(self._range_msg(w, pid, lo, hi), bad=True)
        self._push()
        self._move(w, pid, x)
        self._touched(w)
        self._drag = (w, pid, True)
        self.update(light=True)

    @_safe
    def on_motion(self, ev):
        if self._drag is None or ev.xdata is None or ev.inaxes not in (self.ax_ref, self.ax_tgt, self.ax_chk,
                                                                        self.ax_prof):
            return
        w, pid, _ = self._drag
        self._move(w, pid, float(ev.xdata) / PX_UM)
        self._drag = (w, pid, True)
        self._touched(w)
        self.update(light=True)

    @_safe
    def on_release(self, ev):
        if self._drag is None:
            return
        w, pid, moved = self._drag
        self._drag = None
        if not moved and self._undo:
            self._undo.pop()                               # a click without movement changed nothing
        elif w != self.ref:
            missing = [i for i in self.ids if i not in self.lm[w]]
            if missing:
                self.sel = missing[0]                      # the next point still to place on this worm
        self._say('')
        self.update()

    @_safe
    def on_key(self, ev):
        key = (ev.key or '').lower()
        if key == 'escape':
            self.add_tb.value = False
            self._armed = None
            return self._say('')
        if key in ('ctrl+z', 'cmd+z'):
            return self.undo()
        if key in ('ctrl+y', 'ctrl+shift+z', 'cmd+shift+z'):
            return self.redo()
        if self.sel is None or self.sel not in self.lm[self.worm]:
            return
        if key in ('left', 'right', 'shift+left', 'shift+right'):
            step = (5.0 if key.startswith('shift') else 1.0) * (-1 if key.endswith('left') else 1)
            self._push()
            self._move(self.worm, self.sel, self.lm[self.worm][self.sel] + step)
            self._touched(self.worm)
            self.update()
        elif key in ('delete', 'backspace'):
            self.remove(self.num[self.sel])

    # ================================================================== layout
    def widget(self):
        import ipywidgets as W
        return W.VBox([
            W.HBox([self.worm_dd, self.prev_b, self.next_b, self.todo_b, self.gamma, self.check_tb]),
            W.HBox([self.place_tb, self.add_tb, self.edit_ref, self.flip_tb]),
            W.HBox([self.undo_b, self.redo_b, self.reset_b, self.reload_b, self.save_b, self.save_next_b,
                    self.save_ref_b, self.save_all_b, self.note]),
            self.info, self.msg, self.fig.canvas])


def ap_align_tool(cfg: Config | None = None, worm: str | None = None) -> ApAlignTool:
    """Display an :class:`ApAlignTool` and return it."""
    from IPython.display import display
    tool = ApAlignTool(cfg, worm=worm)
    display(tool.widget())
    return tool
