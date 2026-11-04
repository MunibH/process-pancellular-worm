"""Cross-dataset overview page of preprocessing status / QC (light: reads summary.json files only).

    uv run --no-sync python -m g5ht_processing.preproc.summary [--section PREPROCESS] [--out preprocess_summary.html]
"""
from __future__ import annotations

import argparse
import html
import os
from datetime import datetime

from . import annotations as ann
from . import context  # noqa: F401
from . import io


def collect(nd2_paths):
    rows = []
    for nd2 in nd2_paths:
        od = io.out_dir_from(nd2)
        s = io.read_json(os.path.join(io.preprocess_dir(od), 'qc', 'summary.json'), {}) or {}
        enc = ann.resolve_encounter(od, s.get('encounter_suggestion'), use_auto=False)
        sug = (s.get('encounter_suggestion') or {}).get('frame')
        rows.append({
            'dataset': os.path.basename(od), 'out_dir': od,
            'extract': os.path.exists(io.extract_path(od)), 'output': bool(s),
            'pct_valid': s.get('pct_valid_of_tissue'), 'n_valid': s.get('n_valid_voxels'),
            'bad_frames': s.get('n_bad_frames'), 'encounter': enc['frame'], 'enc_source': enc['source'],
            'suggestion': sug,
            'enc_vs_suggestion': (None if enc['frame'] is None or sug is None else int(sug) - int(enc['frame'])),
            'baseline': (s.get('baseline') or {}).get('source'),
            'correction': s.get('correction'), 'warnings': [q for q in s.get('qc', []) if q.startswith('[WARN]')],
        })
    return rows


def render(rows, title='g5ht preprocessing overview') -> str:
    def cell(v):
        if v is None or v == '':
            return '<td class="na">—</td>'
        if isinstance(v, bool):
            return f'<td>{"✓" if v else "✗"}</td>'
        if isinstance(v, float):
            return f'<td>{v:.1f}</td>'
        return f'<td>{html.escape(str(v))}</td>'

    head = ['dataset', 'extract', 'output', 'pct_valid', 'n_valid', 'bad_frames', 'encounter', 'enc_source',
            'suggestion', 'enc_vs_suggestion', 'baseline', 'correction', 'warnings']
    body = ''
    for r in rows:
        rep = os.path.join(io.preprocess_dir(r['out_dir']), 'qc', 'report.html')
        name = (f'<a href="file://{html.escape(rep)}">{html.escape(r["dataset"])}</a>'
                if os.path.exists(rep) else html.escape(r['dataset']))
        w = '<br>'.join(html.escape(x) for x in r['warnings'])
        body += '<tr><td>' + name + '</td>' + ''.join(cell(r[k]) for k in head[1:-1]) + f'<td class="w">{w}</td></tr>'
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Preprocessing overview</title><style>
:root {{ --bg:#fff; --fg:#1b1b1b; --muted:#777; --line:#e2e2e2; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --fg:#e8e8e8; --muted:#999; --line:#333; }} }}
body {{ background:var(--bg); color:var(--fg); font:13px system-ui,sans-serif; padding:16px; }}
table {{ border-collapse:collapse; width:100%; }} td,th {{ border-bottom:1px solid var(--line); padding:4px 8px;
text-align:left; vertical-align:top; }} .na {{ color:var(--muted); }} .w {{ font-size:11px; color:#b35900; }}
.wrap {{ overflow-x:auto; }} a {{ color:inherit; }}
</style></head><body><h2>{html.escape(title)}</h2>
<p style="color:var(--muted)">{datetime.now():%Y-%m-%d %H:%M} · {len(rows)} datasets · enc_vs_suggestion =
data-inferred minus labelled encounter (volumes)</p>
<div class="wrap"><table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{body}</table></div></body></html>"""


def main():
    from ..common.datasets import parse_datasets
    from ..common.paths import DATASETS_TXT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', default=str(DATASETS_TXT))
    ap.add_argument('--section', default='PREPROCESS')
    ap.add_argument('--out', default='preprocess_summary.html')
    a = ap.parse_args()
    rows = collect(parse_datasets(a.datasets, a.section))
    with open(a.out, 'w') as f:
        f.write(render(rows, f'g5ht preprocessing overview — {a.section}'))
    print(f'{len(rows)} datasets -> {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
