"""The decision tool of notebook 25 (ipywidgets; works with ``%matplotlib inline``).

    from g5ht_analysis.recqc import tool as T
    tool = T.review_tool(cfg)

Top: the recording list, with a tag per recording:
    ·  undecided      ✓  usable      ✗  not usable      ?  unsure
    !  decided, but the data changed since (re-preprocessed, encounter moved, NIR redone): look again
    *  unsaved edits  ∅  no QC cache yet (build it: notebook 24)
Middle: one tab per view of the recording (the same figures as section 2 of the notebook), the automatic checklist,
and the review movies. Bottom: the decision.

The decision
    verdict      usable / not usable / unsure
    aspects      what the recording may be used for: signal, locomotion, posture and nose, pumping, encounter
                 alignment. "use suggestion" fills verdict and aspects from the automatic checks; change them freely
    usable range optional: only this part of the recording (s from its start) is good. Shown in the figures
    reasons      pick the standard ones that apply (a reason or a note is required for "not usable" and "unsure")
    note         free text
Nothing is written until "save". A decision is saved to <dataset>/qc/usable.json (previous file kept as .bak)
together with a fingerprint of the data it was made on.

Every action is also a method (how the tool is tested without a display):
    tool.select('worm004'); tool.use_suggestion(); tool.set_verdict('usable'); tool.set_aspect('pumping', False)
    tool.set_range(0, 420); tool.set_reasons(['tracking lost']); tool.set_note('...'); tool.save()
    tool.save_and_next(); tool.reload(); tool.todo(); tool.show('Behaviour')
"""
from __future__ import annotations

import copy
import io
import os

from ..apalign.tool import _safe
from ..common import usable as U
from . import checks as CK
from . import data as QD
from . import figures as F
from .config import Config

TAG = {None: '·', 'usable': '✓', 'not_usable': '✗', 'unsure': '?'}
EXTRA_TABS = ('Checklist', 'Movies')
MOVIES = (('all three projections', 'mip_all.mp4'), ('from above (z projection)', 'mip_z.mp4'),
          ('from the side (y projection)', 'mip_y.mp4'), ('from the front (x projection)', 'mip_x.mp4'),
          ('nerve ring, from the front', 'mip_x_nerve_ring.mp4'),
          ('NIR camera + confocal, synchronised', 'nir_confocal_synced.mp4'))
MAX_MOVIE_MB = 150
PNG_CACHE = 40


class ReviewTool:
    """See the module docstring.

    State: ``recs`` the recordings; ``saved[name]`` the Decision on disk; ``draft[name]`` the edited one (only for
    recordings touched); ``dirty`` names with unsaved edits; ``cur`` the shown recording."""

    def __init__(self, cfg: Config | None = None, recording=None):
        import ipywidgets as W
        self.cfg = cfg = cfg or Config()
        self.root = cfg.load.decision_dir or None
        self.recs = QD.recordings(cfg)
        if not self.recs:
            raise ValueError('no recordings to review')
        self.by = {r.name: r for r in self.recs}
        self.saved = {r.name: U.load(r.nd2, self.root) for r in self.recs}
        self.state = {r.name: QD.cache_state(r, cfg) for r in self.recs}
        self.draft, self.dirty = {}, set()
        self._b, self._checks, self._png = {}, {}, {}
        self.last_error, self._drag, self._quiet = '', None, False
        if recording is not None:
            first = QD.rec(recording, cfg).name
        else:
            first = next((r.name for r in self.recs
                          if not self.saved[r.name].reviewed and self.state[r.name] != 'missing'), self.recs[0].name)
        lay = W.Layout
        self.rec_dd = W.Dropdown(options=[(r.label, r.name) for r in self.recs], value=first, description='recording',
                                 layout=lay(width='430px'))
        self.prev_b = W.Button(description='◀', layout=lay(width='40px'))
        self.next_b = W.Button(description='▶', layout=lay(width='40px'))
        self.todo_b = W.Button(description='next undecided', layout=lay(width='125px'),
                               tooltip='next recording that is undecided, stale or has unsaved edits')
        self.tabs = W.ToggleButtons(options=list(F.PANELS) + list(EXTRA_TABS), value='Signal',
                                    style={'button_width': '118px'})
        self.image = W.Image(format='png', layout=lay(max_width='100%'))
        self.html = W.HTML()
        self.movie_dd = W.Dropdown(options=[('—', '')], description='movie', layout=lay(width='430px'))
        self.movie_b = W.Button(description='load movie', layout=lay(width='100px'))
        self.movie_out = W.Output()
        self.movie_box = W.VBox([W.HBox([self.movie_dd, self.movie_b]), self.movie_out])
        self.view = W.VBox([self.image])
        self.verdict = W.ToggleButtons(options=[('undecided', None), ('usable', 'usable'), ('not usable', 'not_usable'),
                                                ('unsure', 'unsure')], value=None, description='verdict',
                                       style={'button_width': '95px'})
        self.sugg_b = W.Button(description='use suggestion', layout=lay(width='125px'),
                               tooltip='fill verdict and aspects from the automatic checks')
        self.aspect = {a: W.Checkbox(False, description=U.ASPECT_LABELS[a], indent=False, layout=lay(width='auto'))
                       for a in U.ASPECTS}
        self.whole = W.Checkbox(True, description='whole recording usable', indent=False, layout=lay(width='200px'))
        self.t0 = W.BoundedFloatText(0, min=0, max=1e6, step=5, description='from (s)', layout=lay(width='170px'))
        self.t1 = W.BoundedFloatText(0, min=0, max=1e6, step=5, description='to (s)', layout=lay(width='170px'))
        self.reasons = W.SelectMultiple(options=list(U.REASONS), rows=7, description='reasons', layout=lay(width='330px'))
        self.note = W.Textarea('', description='note', placeholder='optional, saved with the decision',
                               layout=lay(width='520px', height='130px'))
        self.reload_b = W.Button(description='reload saved', layout=lay(width='105px'),
                                 tooltip='discard this recording\'s unsaved edits')
        self.save_b = W.Button(description='save', button_style='primary', layout=lay(width='70px'))
        self.save_next_b = W.Button(description='save + next undecided', button_style='primary', layout=lay(width='175px'))
        self.info, self.msg = W.HTML(), W.HTML()

        self.rec_dd.observe(lambda ch: self._show(ch['new']), 'value')
        self.tabs.observe(lambda ch: self._render(), 'value')
        self.verdict.observe(lambda ch: self._edit(verdict=ch['new']), 'value')
        for a, cb in self.aspect.items():
            cb.observe(lambda ch, a=a: self._edit_aspect(a, ch['new']), 'value')
        for w in (self.whole, self.t0, self.t1):
            w.observe(lambda ch: self._edit_range(), 'value')
        self.reasons.observe(lambda ch: self._edit(reasons=tuple(ch['new'])), 'value')
        self.note.observe(lambda ch: self._edit(note=ch['new']), 'value')
        for b, fn in ((self.prev_b, lambda: self.step(-1)), (self.next_b, lambda: self.step(+1)),
                      (self.todo_b, self.next_undecided), (self.sugg_b, self.use_suggestion),
                      (self.reload_b, self.reload), (self.save_b, self.save), (self.save_next_b, self.save_and_next),
                      (self.movie_b, self._load_movie)):
            b.on_click(lambda _, fn=fn: fn())
        self.cur = None
        self._show(first)

    # ================================================================== state
    @property
    def rec(self):
        return self.by[self.cur]

    def bundle(self, name=None):
        """The QC cache of a recording (None when it has none)."""
        name = name or self.cur
        if name not in self._b:
            try:
                self._b[name] = QD.load(self.by[name], self.cfg)
            except FileNotFoundError:
                self._b[name] = None
        return self._b[name]

    def checks(self, name=None) -> list:
        name = name or self.cur
        if name not in self._checks:
            b = self.bundle(name)
            self._checks[name] = [] if b is None else CK.run(b, self.cfg)
        return self._checks[name]

    def current(self, name=None) -> U.Decision:
        """The decision as shown: the unsaved draft if there is one, else what is on disk."""
        name = name or self.cur
        return self.draft.get(name, self.saved[name])

    def _draft(self) -> U.Decision:
        if self.cur not in self.draft:
            d = copy.deepcopy(self.saved[self.cur])
            if not d.aspects:
                d.aspects = {a: False for a in U.ASPECTS}
            self.draft[self.cur] = d
        return self.draft[self.cur]

    def todo(self) -> list:
        """Names still to do: undecided, stale, unreadable or with unsaved edits (recordings without a QC cache are
        left out: there is nothing to look at yet)."""
        out = []
        for r in self.recs:
            d = self.saved[r.name]
            if r.name in self.dirty or ((not d.reviewed or d.stale or d.error) and self.state[r.name] != 'missing'):
                out.append(r.name)
        return out

    def tag(self, name) -> str:
        d = self.saved[name]
        t = '∅' if self.state[name] == 'missing' else '!' if (d.stale or d.error) else TAG[d.verdict]
        return t + ('*' if name in self.dirty else ' ')

    # ================================================================== edits (widgets call these)
    def _edit(self, **kw):
        if self._quiet:
            return
        d = self._draft()
        for k, v in kw.items():
            setattr(d, k, v)
        self.dirty.add(self.cur)
        self._status()

    def _edit_aspect(self, a, on):
        if self._quiet:
            return
        self._draft().aspects[a] = bool(on)
        self.dirty.add(self.cur)
        self._status()

    def _edit_range(self):
        if self._quiet:
            return
        d = self._draft()
        new = None if self.whole.value else (float(self.t0.value), float(self.t1.value))
        if new != d.t_range_s:
            d.t_range_s = new
            self.dirty.add(self.cur)
            self._png = {k: v for k, v in self._png.items() if k[0] != self.cur}      # the range is drawn in figures
            self._status()
            self._render()

    # ================================================================== actions
    def select(self, x):
        self.rec_dd.value = x if x in self.by else QD.rec(x, self.cfg).name

    def step(self, d):
        names = [r.name for r in self.recs]
        self.rec_dd.value = names[(names.index(self.cur) + d) % len(names)]

    @_safe
    def next_undecided(self):
        names = [r.name for r in self.recs]
        rest = [n for n in self.todo() if n != self.cur]
        after = [n for n in rest if names.index(n) > names.index(self.cur)]
        if not rest:
            return self._say('nothing left: every recording with a QC cache has an up-to-date decision')
        self.rec_dd.value = (after or rest)[0]

    @_safe
    def set_verdict(self, v):
        if v not in U.VERDICTS + (None,):
            raise ValueError(f'verdict {v!r}: one of {U.VERDICTS}')
        self.verdict.value = v

    @_safe
    def set_aspect(self, a, on: bool):
        self.aspect[a].value = bool(on)

    @_safe
    def set_range(self, t0=None, t1=None):
        """Usable range in s from the recording start; no arguments = the whole recording."""
        if t0 is None and t1 is None:
            self.whole.value = True
            return
        self._quiet = True
        try:
            self.t0.max = self.t1.max = max(self.t0.max, float(t1))
            self.t0.value, self.t1.value, self.whole.value = float(t0), float(t1), False
        finally:
            self._quiet = False
        self._edit_range()

    @_safe
    def set_reasons(self, reasons):
        bad = [r for r in reasons if r not in U.REASONS]
        if bad:
            raise ValueError(f'not standard reasons: {bad}; put anything else in the note')
        self.reasons.value = tuple(reasons)

    @_safe
    def set_note(self, text):
        self.note.value = str(text)

    @_safe
    def use_suggestion(self):
        ch = self.checks()
        if not ch:
            return self._say('no QC cache for this recording: nothing to suggest (build it in notebook 24)', bad=True)
        s = CK.suggest(ch)
        d = self._draft()
        d.verdict, d.aspects = s['verdict'], dict(s['aspects'])
        self.dirty.add(self.cur)
        self._fill()
        self._say('filled from the automatic checks (not saved). They are a guide: look at the data, then save.')

    @_safe
    def reload(self):
        self.saved[self.cur] = U.load(self.rec.nd2, self.root)
        self.draft.pop(self.cur, None)
        self.dirty.discard(self.cur)
        self._png = {k: v for k, v in self._png.items() if k[0] != self.cur}
        self._fill()
        self._render()

    def _problem(self, d: U.Decision):
        if d.verdict is None:
            return 'choose a verdict first'
        if d.verdict == 'usable' and not any(d.aspects.values()):
            return 'a usable recording needs at least one aspect ticked (what can it be used for?)'
        if d.verdict in ('not_usable', 'unsure') and not d.reasons and not d.note.strip():
            return 'say why: pick at least one reason or write a note'
        if d.t_range_s is not None:
            t0, t1 = d.t_range_s
            b = self.bundle()
            dur = None if b is None else b.meta['duration_s']
            if not t1 > t0 or t0 < 0 or (dur is not None and t1 > dur + 1):
                return (f'usable range {t0:g} to {t1:g} s is not inside the recording'
                        + ('' if dur is None else f' (0 to {dur:.0f} s)'))
        return None

    @_safe
    def save(self):
        """Save the shown recording's decision. Returns the path, None when it was refused."""
        d = self.current()
        err = self._problem(d)
        if err:
            return self._say(f'not saved: {err}', bad=True)
        aspects = {a: False for a in U.ASPECTS} if d.verdict == 'not_usable' else dict(d.aspects)
        p = U.save(self.rec.nd2, d.verdict, aspects, d.t_range_s, d.reasons, d.note, root=self.root)
        self.saved[self.cur] = U.load(self.rec.nd2, self.root)
        self.draft.pop(self.cur, None)
        self.dirty.discard(self.cur)
        self._fill()
        self._say(f'saved {p}')
        return p

    @_safe
    def save_and_next(self):
        if self.save() is not None:
            msg = self.msg.value
            self.next_undecided()
            if not self.msg.value:
                self.msg.value = msg

    # ================================================================== display
    def _show(self, name):
        if name is None or self._quiet:
            return
        self.cur = name
        self._say('')
        self._fill()
        self._movies()
        self._render()

    def _options(self):
        return [(f'{self.tag(r.name)} {r.label}  ({r.group})', r.name) for r in self.recs]

    def _fill(self):
        """Decision widgets and recording list follow the state."""
        d = self.current()
        b = self.bundle()
        self._quiet = True
        try:
            self.verdict.value = d.verdict
            for a, cb in self.aspect.items():
                cb.value = bool(d.aspects.get(a, False))
            dur = 0.0 if b is None else float(b.meta['duration_s'])
            rng = d.t_range_s if d.t_range_s else (0.0, dur)
            self.t0.max = self.t1.max = max(dur, rng[1], 1.0)
            self.whole.value = d.t_range_s is None
            self.t0.value, self.t1.value = rng
            self.reasons.value = tuple(r for r in d.reasons if r in U.REASONS)
            self.note.value = d.note
        finally:
            self._quiet = False
        self._status()

    def _status(self):
        r, d, s = self.rec, self.saved[self.cur], self.state[self.cur]
        red, amber = "<span style='color:#b2182b'>", "<span style='color:#b35806'>"
        html = f"<b>{r.label}</b> &nbsp; {r.name}" + (f" &nbsp;|&nbsp; datasets.txt note: <i>{r.note}</i>" if r.note else '')
        if s == 'missing':
            html += (f"<br>{red}no QC cache: nothing to look at yet. Build it in notebook 24 (or g5ht-analysis slurm "
                     f"recqc --stage build).</span>")
        elif s == 'stale':
            html += f"<br>{amber}the QC cache is older than the data: rebuild it (notebook 24) before deciding.</span>"
        if d.error:
            html += f"<br>{red}{d.error}</span>"
        elif d.reviewed:
            html += f"<br>saved decision: <b>{d.state}</b> ({d.decided_at})"
            if d.stale:
                html += (f" &nbsp;{amber}the data changed since ({', '.join(d.changed)}): look again, then save to "
                         f"confirm.</span>")
        else:
            html += '<br>saved decision: none'
        ch = self.checks()
        if ch:
            sg = CK.suggest(ch)
            n = {k: sum(c.status == k for c in ch) for k in ('fail', 'warn')}
            off = [a.replace('_', ' ') for a, v in sg['aspects'].items() if not v]
            html += (f"<br>automatic checks: {n['fail']} fail, {n['warn']} warn &nbsp;→&nbsp; suggestion: "
                     f"<b>{sg['verdict'].replace('_', ' ')}</b>" + (f" (not: {', '.join(off)})" if off else ''))
        unsaved = [self.by[n].label for n in self.dirty]
        html += (f"<br>unsaved edits: {', '.join(unsaved) if unsaved else 'none'} &nbsp;|&nbsp; still to decide: "
                 f"{len(self.todo())} of {len(self.recs)} &nbsp;|&nbsp; list: · undecided, ✓ usable, ✗ not usable, "
                 f"? unsure, ! look again, * unsaved, ∅ no QC cache")
        self.info.value = html
        opts = self._options()
        if list(self.rec_dd.options) != opts:
            self._quiet = True
            try:
                self.rec_dd.options = opts
                self.rec_dd.value = self.cur
            finally:
                self._quiet = False

    def _say(self, text, bad: bool = False):
        self.msg.value = f"<span style='color:{'#b2182b' if bad else '#1b7837'}'>{text}</span>" if text else ''

    def show(self, panel: str):
        self.tabs.value = panel

    def png(self, panel: str) -> bytes:
        """The PNG of one figure panel of the shown recording (cached)."""
        import matplotlib.pyplot as plt
        d = self.current()
        key = (self.cur, panel, d.t_range_s)
        if key not in self._png:
            if len(self._png) >= PNG_CACHE:
                self._png.clear()
            fn = F.PANELS[panel]
            with plt.ioff():
                fig = fn(self.bundle(), self.cfg, decision=d) if fn in F.TAKES_DECISION else fn(self.bundle(), self.cfg)
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=85)
                plt.close(fig)
            self._png[key] = buf.getvalue()
        return self._png[key]

    @_safe
    def _render(self):
        tab = self.tabs.value
        if tab == 'Movies':
            self.view.children = (self.movie_box,)
            return
        if self.bundle() is None:
            self.html.value = ("<p style='color:#b2182b'>No QC cache for this recording. Build it in notebook 24, or "
                               f"<code>g5ht-analysis slurm recqc --stage build -- --dataset {self.cur}</code>.</p>")
            self.view.children = (self.html,)
            return
        if tab == 'Checklist':
            rows = ''.join(
                f"<tr><td>{c.aspect.replace('_', ' ')}</td><td>{c.item}{' *' if c.key else ''}</td>"
                f"<td style='color:{CK.COLOR[c.status]};font-weight:bold'>{CK.SYMBOL[c.status]} {c.status}</td>"
                f"<td>{c.value}</td><td style='color:#555'>{c.rule}</td><td style='color:#555'>{c.meaning}</td></tr>"
                for c in self.checks())
            self.html.value = ("<table style='border-spacing:10px 3px;line-height:1.3'><tr><th align=left>aspect</th>"
                               "<th align=left>check</th><th align=left>status</th><th align=left>value</th>"
                               "<th align=left>thresholds</th><th align=left>what it means</th></tr>" + rows + '</table>'
                               "<p style='color:#555'>* key check: a warning here makes the automatic suggestion "
                               "\"unsure\"; a failing signal check makes it \"not usable\".</p>")
            self.view.children = (self.html,)
            return
        self.image.value = self.png(tab)
        self.view.children = (self.image,)

    def _movies(self):
        have = [(f'{lab}  ({os.path.getsize(self.rec.file("review", f)) / 1e6:.0f} MB)', self.rec.file('review', f))
                for lab, f in MOVIES if os.path.exists(self.rec.file('review', f))]
        self.movie_dd.options = have or [('no review movies: g5ht slurm review-movies', '')]
        self.movie_out.clear_output()

    @_safe
    def _load_movie(self):
        from IPython.display import Video, display
        p = self.movie_dd.value
        self.movie_out.clear_output()
        if not p:
            return self._say(f'no review movies for this recording: g5ht slurm review-movies --nd2 {self.rec.nd2}', bad=True)
        mb = os.path.getsize(p) / 1e6
        with self.movie_out:
            print(p)
            if mb > MAX_MOVIE_MB:
                print(f'{mb:.0f} MB is too large to show here (limit {MAX_MOVIE_MB} MB): open the file directly.')
            else:
                display(Video(p, embed=True, width=1000))

    # ================================================================== layout
    def widget(self):
        import ipywidgets as W
        asp = W.VBox([W.HTML('<b>usable for</b>')] + list(self.aspect.values()), layout=W.Layout(width='430px'))
        rng = W.VBox([W.HTML('<b>usable range</b>'), self.whole, self.t0, self.t1], layout=W.Layout(width='220px'))
        return W.VBox([
            W.HBox([self.rec_dd, self.prev_b, self.next_b, self.todo_b]),
            self.info, self.tabs, self.view,
            W.HTML('<hr style="margin:6px 0"><b>Decision</b>'),
            W.HBox([self.verdict, self.sugg_b]),
            W.HBox([asp, rng, self.reasons]),
            W.HBox([self.note, W.VBox([W.HBox([self.save_b, self.save_next_b]), self.reload_b])]),
            self.msg])


def review_tool(cfg: Config | None = None, recording=None) -> ReviewTool:
    """Display a :class:`ReviewTool` and return it."""
    from IPython.display import display
    tool = ReviewTool(cfg, recording=recording)
    display(tool.widget())
    return tool
