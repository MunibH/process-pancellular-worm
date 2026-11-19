"""Notebook helpers of the preprocessing audit (``notebooks/preprocessing_audit.ipynb``).

    from g5ht_processing.audit.view import Audit
    A = Audit('date-20251028_..._worm001')
    A.status()                       # which variant records exist, and the command for the missing ones
    A.step('correction')             # what the step does, its options, the metric table, figures, movies
    A.summary()                      # best option of every step, per headline metric
    ov = A.choose({'correction': 'corr_modes4', 'filter': 'lp_015'})
    A.submit_custom(ov)              # Slurm: runs the combination as variant 'custom' and its report
    A.step('end_to_end')

Nothing here computes preprocessing: it reads the records and the report files.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np

from ..common.datasets import Dataset
from ..preproc import io
from . import metrics as M
from . import report as RP
from . import run as R
from . import variants as V

CAPTION = {
    'signal': 'Global signal of each option (blue) on the default (grey). Look for: the same shape with less jitter; '
              'a different baseline level or response size; grey bands = volumes that option dropped.',
    'kymograph': 'Signal along the A-P axis (rows, anterior at the top) over time, one colour scale for all options. '
                 'Look for: vertical stripes shared by all rows (movement artifact), grey gaps (no value), blurring.',
    'coverage': 'How much of the worm has a usable signal. Left: valid z-planes per pixel inside the worm outline. '
                'Right: voxels per z-plane (pale = inside the mask, blue = valid).',
    'bad_volumes': 'Which volumes each option drops (black). Bottom: the reasons for the default.',
    'metrics': 'The step\'s key numbers, one panel per metric, one bar per option (black = default).',
    'snr_noise': 'Voxel SNR distribution over valid voxels, and the noise / movement-artifact numbers.',
}
HEADLINE = ('footprint_valid_frac', 'bad_frame_frac', 'kymo_noise', 'posture_coupling', 'response_over_pre_std')
STEP_KEYS = [s.key for s in V.STEPS]


def _fmt_override(v):
    return 'none' if v is None else str(v)


class Audit:
    """One dataset's audit: tables, figures, movies, and the custom-run helpers."""

    def __init__(self, target, width: int = 1000):
        self.ds = target if isinstance(target, Dataset) else Dataset.from_path(io.out_dir_from(target))
        self.out_dir = self.ds.dir
        self.width = width

    # ------------------------------------------------------------------ status
    def status(self, show: bool = True):
        import pandas as pd
        rows = [{'step': s, 'variant': n, 'option': lab, 'record': 'done' if done else 'MISSING'} for s, n, lab, done in R.status(self.out_dir)]
        has_custom = os.path.exists(os.path.join(R.record_dir(self.out_dir, V.CUSTOM), 'metrics.json'))
        rows.append({'step': RP.END_TO_END, 'variant': V.CUSTOM, 'option': 'your combination', 'record': 'done' if has_custom else 'not run yet'})
        df = pd.DataFrame(rows)
        if show:
            miss = df[df['record'] == 'MISSING']
            n_rep = sum(os.path.exists(os.path.join(R.audit_dir(self.out_dir), '_report', k, 'report.json')) for k in STEP_KEYS)
            print(f"{(df['record'] == 'done').sum()} of {len(df) - 1} variant records, reports for {n_rep} of {len(STEP_KEYS)} steps "
                  f'in {R.audit_dir(self.out_dir)}')
            if len(miss):
                print(f"missing: {', '.join(miss['variant'])}\n  compute them:  g5ht slurm audit --nd2 {self.ds.nd2}")
            if len(miss) or n_rep < len(STEP_KEYS):
                print(f'  then figures:  g5ht slurm audit-report --nd2 {self.ds.nd2} --after <job id>')
        return df

    # ------------------------------------------------------------------ one step
    def describe(self, step_key: str):
        from IPython.display import Markdown, display
        if step_key == RP.END_TO_END:
            display(Markdown('**What:** the pipeline default against your chosen combination, with every metric.'))
            return
        s = V.STEP_BY_KEY[step_key]
        lines = [f'**What this step does.** {s.what}', '', f'**How to read the comparison.** {s.look_for}', '',
                 '| option | what is different | parameters changed |', '|---|---|---|']
        for v in s.variants:
            ov = ', '.join(f'`{k}={_fmt_override(x)}`' for k, x in v.overrides.items()) or '-'
            lines.append(f"| **{'default' if v.name == 'default' else v.label}** (`{v.name}`) | {v.note} | {ov} |")
        display(Markdown('\n'.join(lines)))

    def records(self, step_key: str) -> list:
        return RP.load_step(self.out_dir, step_key)

    def frame(self, step_key: str, keys=None):
        """Raw numbers: rows = options, columns = metric keys (+ ``r_default`` = correlation of the global
        trace with the default's)."""
        import pandas as pd
        recs = self.records(step_key)
        keys = list(keys or RP.step_metric_keys(step_key))
        keys = [k for k in keys if any(r.m.get(k) is not None for r in recs)]
        rows = []
        ref = next((r for r in recs if r.name == 'default'), None)
        for r in recs:
            row = {'option': r.label, 'variant': r.name, **{k: r.m.get(k) for k in keys}}
            if ref is not None and r is not ref:
                a, b = ref.a['global'].astype(float), r.a['global'].astype(float)
                f = np.isfinite(a) & np.isfinite(b)
                row['r_default'] = float(np.corrcoef(a[f], b[f])[0, 1]) if f.sum() > 20 else None
            rows.append(row)
        return pd.DataFrame(rows).set_index('option') if rows else pd.DataFrame()

    def table(self, step_key: str, keys=None):
        """Styled metric table: best value per column in bold green (by the metric's direction); units in the
        header; percentages shown as %."""
        df = self.frame(step_key, keys)
        if df.empty:
            print(f'no records for step {step_key!r} yet')
            return None
        cols = [c for c in df.columns if c in M.METRICS]
        show = df[cols + (['r_default'] if 'r_default' in df.columns else [])].astype(float)
        for c in cols:
            if c in M.PERCENT:
                show[c] = show[c] * 100
        head = {c: f"{M.METRICS[c][0]} ({'%' if c in M.PERCENT else M.METRICS[c][1]}) {'↑' if M.METRICS[c][2] > 0 else '↓' if M.METRICS[c][2] < 0 else ''}".strip()
                for c in cols}
        head['r_default'] = 'agreement with default (r)'

        def best(col):
            d = M.METRICS.get(col.name, (0, 0, 0))[2]
            if d == 0 or col.notna().sum() < 2:
                return [''] * len(col)
            target = col.max() if d > 0 else col.min()
            return ['font-weight: 700; background-color: #0ca30c33' if v == target else '' for v in col]

        sty = show.style.apply(best, axis=0).format('{:.3g}', na_rep='-').relabel_index([head[c] for c in show.columns], axis=1)
        return sty.set_table_styles([{'selector': 'th', 'props': 'font-size: 11px; max-width: 9em; white-space: normal; vertical-align: bottom'}])

    def show(self, step_key: str, figures=RP.FIGURES, movies: bool = True):
        """Display the saved figures (with a one-line reading guide each) and the snippet movies of a step."""
        from IPython.display import Image, Video, display
        d = os.path.join(R.audit_dir(self.out_dir), '_report', step_key)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, 'report.json')):
            print(f'no report for step {step_key!r} yet:  g5ht slurm audit-report --nd2 {self.ds.nd2}')
            return
        for k in figures:
            p = os.path.join(d, f'{k}.png')
            if os.path.exists(p):
                print(f'\n{CAPTION[k]}')
                display(Image(filename=p, width=self.width))
        if movies:
            wins = io.read_json(os.path.join(R.audit_dir(self.out_dir), 'windows.json'), {}) or {}
            for name, w in wins.items():
                p = os.path.join(d, f'snip_{name}.mp4')
                if os.path.exists(p):
                    print(f"\nMovie, {name.replace('_', ' ')}: {w['why']} ({w['t0_s']:.0f}-{w['t1_s']:.0f} s, volumes {w['start']}-{w['stop'] - 1}). "
                          'First tile = registered RFP (red) + GFP (green); other tiles = dR/R0 of each option '
                          '(black 0, brighter = higher, grey = excluded, dimmed = volume dropped).')
                    display(Video(p, embed=True, width=self.width, html_attributes='controls loop muted'))

    def step(self, step_key: str, movies: bool = True):
        """Everything for one step: description, options, metric table, figures, movies."""
        from IPython.display import display
        self.describe(step_key)
        t = self.table(step_key)
        if t is not None:
            display(t)
        self.show(step_key, movies=movies)

    # ------------------------------------------------------------------ across steps
    def summary(self, keys=HEADLINE):
        """Per step and headline metric: the best option and its value next to the default's."""
        import pandas as pd
        rows = []
        for sk in STEP_KEYS:
            df = self.frame(sk, keys)
            if df.empty:
                continue
            for k in keys:
                if k not in df.columns or df[k].notna().sum() < 2:
                    continue
                d = M.METRICS[k][2]
                col = df[k].astype(float)
                bi = col.idxmax() if d > 0 else col.idxmin()
                ref = col.get('default', col.iloc[0])          # projection step: its first option is the pipeline's primary
                scale = 100 if k in M.PERCENT else 1
                rows.append({'step': sk, 'metric': M.METRICS[k][0], 'better': 'higher' if d > 0 else 'lower',
                             'default': ref * scale, 'best option': bi, 'best value': col[bi] * scale,
                             'change vs default (%)': 100 * (col[bi] - ref) / abs(ref) if ref and np.isfinite(ref) else np.nan})
        return pd.DataFrame(rows)

    def metric_glossary(self):
        import pandas as pd
        return pd.DataFrame([{'metric': v[0], 'unit': v[1], 'better': {1: 'higher', -1: 'lower', 0: '-'}[v[2]], 'meaning': v[3]}
                             for v in M.METRICS.values()])

    # ------------------------------------------------------------------ custom combination
    def choose(self, choices: dict, extra: dict | None = None) -> dict:
        """{step key: variant name} -> merged parameter overrides (plus ``extra`` raw overrides).
        Projection options are not pipeline parameters and are refused, except the min-cover ones."""
        ov = {}
        for sk, name in choices.items():
            names = [v.name for v in V.STEP_BY_KEY[sk].variants]
            if name not in names:
                raise KeyError(f'{name!r} is not an option of step {sk!r}: {names}')
            v = V.get(name)
            if v.kind == 'projection' and not v.overrides:
                raise ValueError(f'{name} is a projection of the default run, not a pipeline parameter: use the matching '
                                 'array (kymo_ap_t, pooled_kymo_ap_t, zmip) downstream instead')
            for k, x in v.overrides.items():
                if k in ov and ov[k] != x:
                    raise ValueError(f'{k} is set by two of your choices ({ov[k]} and {x})')
                ov[k] = x
        ov.update(extra or {})
        from ..preproc.params import PreprocParams
        PreprocParams.from_dict({**PreprocParams().to_dict(), **ov}).validate()
        return ov

    def commands(self, overrides: dict) -> dict:
        sets = ' '.join(f'--set {k}={_fmt_override(v)}' for k, v in overrides.items())
        return {'audit (variant custom)': f'g5ht slurm audit-custom --nd2 {self.ds.nd2} -- {sets}',
                'report': f'g5ht slurm audit-report --nd2 {self.ds.nd2} --after <job id> -- --steps end_to_end',
                'apply to this dataset (production)': f'g5ht slurm preprocess --nd2 {self.ds.nd2} -- {sets} --save-params'}

    def submit_custom(self, overrides: dict, dry_run: bool = False):
        """Submit the custom combination and its end-to-end report to Slurm. Returns the two job ids."""
        import re
        import sys
        exe = [sys.executable, '-m', 'g5ht_processing.cli']
        sets = [x for k, v in overrides.items() for x in ('--set', f'{k}={_fmt_override(v)}')]
        cmd1 = exe + ['slurm', 'audit-custom', '--nd2', self.ds.nd2, '--job-name', 'g5ht_audit_custom', '--'] + sets
        if dry_run:
            print(' '.join(cmd1))
            return None
        o1 = subprocess.run(cmd1, capture_output=True, text=True)
        j1 = re.search(r'Submitted batch job (\d+)', o1.stdout)
        if not j1:
            print(o1.stdout[-800:], o1.stderr[-800:])
            raise RuntimeError('custom audit job was not submitted')
        cmd2 = exe + ['slurm', 'audit-report', '--nd2', self.ds.nd2, '--after', j1.group(1), '--job-name', 'g5ht_audit_report',
                      '--', '--steps', RP.END_TO_END]
        o2 = subprocess.run(cmd2, capture_output=True, text=True)
        j2 = re.search(r'Submitted batch job (\d+)', o2.stdout)
        print(f"submitted: custom run = job {j1.group(1)}, end-to-end report = job {j2.group(1) if j2 else '?'} "
              '(about 10 min; check with `squeue -u $USER`, then re-run the end-to-end cell)')
        return j1.group(1), (j2.group(1) if j2 else None)
