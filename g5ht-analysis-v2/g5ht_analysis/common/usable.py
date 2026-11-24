"""The per-recording "usable" decision: made by hand in notebook 25, read by loaders and group analyses.

    <dataset>/qc/usable.json            (or <root>/<dataset>_usable.json when a ``root`` folder is given: tests, trials)
    {"dataset", "verdict": "usable" | "not_usable" | "unsure",
     "aspects": {"signal", "locomotion", "posture_nose", "pumping", "encounter": bool},
     "t_range_s": [t0, t1] | null,      usable span, s from the start of the recording (null = all of it)
     "reasons": [...], "note", "decided_at", "fingerprint": {...}}

``aspects`` say what the recording can be used for: a recording with good imaging and bad tracking is usable with
``locomotion`` and ``posture_nose`` false. ``fingerprint`` records what was looked at (when the product was
preprocessed, its schema, number of volumes, encounter volume, NIR format). When the product changes afterwards the
decision is STALE: still returned, with ``stale=True`` and the changed items in ``changed``, and shown as "needs
re-review" in notebook 25.

Use (opt-in: nothing uses it unless asked):
    from g5ht_analysis.common import registry
    registry.usable()                           worms not decided "not usable"
    registry.usable('locomotion')               ... and whose locomotion aspect is not ticked off
    registry.usable(include_unreviewed=False)   only worms decided "usable"
    registry.by_group('g5ht', usable_only=True)
    registry.decision('worm003')                the Decision (verdict None = not reviewed)
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
from dataclasses import dataclass, field

VERDICTS = ('usable', 'not_usable', 'unsure')
ASPECTS = ('signal', 'locomotion', 'posture_nose', 'pumping', 'encounter')
ASPECT_LABELS = {'signal': 'signal (imaging)', 'locomotion': 'locomotion (velocity, speed, reversals)',
                 'posture_nose': 'posture and nose (v_posture, motion energy, nose bending)',
                 'pumping': 'pumping', 'encounter': 'encounter alignment'}
REASONS = ('too short', 'too many bad volumes', 'poor registration', 'low signal / low SNR', 'little valid tissue',
           'strong bleaching', 'motion artifact dominates', 'no / uncertain encounter', 'never reaches food',
           'tracking lost', 'no NIR behaviour', 'velocity sign bug (old NIR file)', 'sync problem',
           'worm damaged / unhealthy', 'bubble / debris in view', 'out of focus / drift', 'duplicate recording', 'other')
FP_KEYS = ('preprocessed_at', 'schema', 'n_volumes', 'encounter_volume', 'nir_format')


def dataset_dir(nd2: str) -> str:
    nd2 = str(nd2).rstrip('/')
    return nd2[:-4] if nd2.endswith('.nd2') else nd2


def dataset_name(nd2: str) -> str:
    return os.path.basename(dataset_dir(nd2))


def path(nd2: str, root: str | None = None) -> str:
    if root:
        return os.path.join(root, f'{dataset_name(nd2)}_usable.json')
    return os.path.join(dataset_dir(nd2), 'qc', 'usable.json')


_FP_MEMO: dict = {}
FP_TTL_S = 60.0          # a fingerprint read less than this long ago is reused (status tables ask for it many times)


def fingerprint(nd2: str, fresh: bool = False) -> dict:
    """What a decision was made on: read from the preprocessed product's attributes and the NIR file. Items that
    cannot be read are None. Results are reused for ``FP_TTL_S`` seconds; ``fresh=True`` reads again."""
    import time
    key = os.path.abspath(dataset_dir(nd2))
    hit = _FP_MEMO.get(key)
    if hit is not None and not fresh and time.time() - hit[0] < FP_TTL_S:
        return dict(hit[1])
    out = _read_fingerprint(nd2)
    _FP_MEMO[key] = (time.time(), dict(out))
    return out


def _read_fingerprint(nd2: str) -> dict:
    d = dataset_dir(nd2)
    out = dict.fromkeys(FP_KEYS)
    z = os.path.join(d, 'preprocess', 'preprocessed.zarr')
    if os.path.exists(z):
        try:
            import zarr
            a = dict(zarr.open_group(z, mode='r').attrs)
            shp = a.get('shape_tzhw') or [None]
            out.update(preprocessed_at=a.get('created_at'),
                       schema=f"{a.get('schema_version')}.{a.get('schema_minor', 0)}",
                       n_volumes=None if shp[0] is None else int(shp[0]),
                       encounter_volume=(a.get('encounter') or {}).get('frame'))
        except Exception:  # noqa: BLE001  (unreadable product: fingerprint stays empty)
            pass
    rez = os.path.join(d, 'nir', 'nir_rez.h5')
    if os.path.exists(rez):
        try:
            import h5py
            with h5py.File(rez, 'r') as h:
                out['nir_format'] = int(h.attrs.get('format_version', 1))
        except Exception:  # noqa: BLE001
            pass
    return out


@dataclass
class Decision:
    dataset: str
    verdict: str | None = None                  # None = not reviewed
    aspects: dict = field(default_factory=dict)
    t_range_s: tuple | None = None
    reasons: tuple = ()
    note: str = ''
    decided_at: str | None = None
    fingerprint: dict = field(default_factory=dict)
    stale: bool = False
    changed: tuple = ()                         # fingerprint items that differ from the product now
    path: str = ''
    error: str = ''                             # set when the file exists but cannot be read

    @property
    def reviewed(self) -> bool:
        return self.verdict is not None

    def ok(self, aspect: str | None = None, include_unreviewed: bool = True) -> bool:
        """May this recording be used (for ``aspect``, if given)? 'not_usable' -> no. 'usable' -> yes unless the
        aspect is ticked off. Not reviewed or 'unsure' -> ``include_unreviewed``."""
        if aspect is not None and aspect not in ASPECTS:
            raise KeyError(f'aspect {aspect!r}: one of {ASPECTS}')
        if self.verdict == 'not_usable':
            return False
        if self.verdict == 'usable':
            return True if aspect is None else bool(self.aspects.get(aspect, True))
        return bool(include_unreviewed)

    @property
    def state(self) -> str:
        """'undecided' | 'usable' | 'not usable' | 'unsure', with ' (stale)' appended when stale."""
        s = {None: 'undecided', 'usable': 'usable', 'not_usable': 'not usable', 'unsure': 'unsure'}[self.verdict]
        return s + (' (stale)' if self.stale else '')


def load(nd2: str, root: str | None = None, check_stale: bool = True) -> Decision:
    """The saved decision of a recording (verdict None when there is none). Never raises on a damaged file: the
    Decision then has ``error`` set and verdict None."""
    p = path(nd2, root)
    out = Decision(dataset=dataset_name(nd2), path=p)
    if not os.path.exists(p):
        return out
    try:
        with open(p) as f:
            d = json.load(f)
        if d['verdict'] not in VERDICTS:
            raise ValueError(f"verdict {d['verdict']!r}")
        tr = d.get('t_range_s')
        out.verdict = d['verdict']
        out.aspects = {a: bool((d.get('aspects') or {}).get(a, True)) for a in ASPECTS}
        out.t_range_s = None if not tr else (float(tr[0]), float(tr[1]))
        out.reasons = tuple(d.get('reasons') or ())
        out.note = str(d.get('note') or '')
        out.decided_at = d.get('decided_at')
        out.fingerprint = dict(d.get('fingerprint') or {})
    except (ValueError, KeyError, TypeError, IndexError) as e:
        return Decision(dataset=dataset_name(nd2), path=p,
                        error=f'{p} is not a readable decision file ({type(e).__name__}: {e}); previous version: {p}.bak')
    if check_stale and out.fingerprint:
        now = fingerprint(nd2)
        out.changed = tuple(k for k in FP_KEYS if k in out.fingerprint and now.get(k) is not None
                            and out.fingerprint[k] != now[k])
        out.stale = bool(out.changed)
    return out


def save(nd2: str, verdict: str, aspects: dict | None = None, t_range_s=None, reasons=(), note: str = '',
         root: str | None = None, fp: dict | None = None) -> str:
    """Write the decision (whole file via a temporary name; the previous file is kept as ``.bak``). Returns the path."""
    if verdict not in VERDICTS:
        raise ValueError(f'verdict {verdict!r}: one of {VERDICTS}')
    unknown = [a for a in (aspects or {}) if a not in ASPECTS]
    if unknown:
        raise KeyError(f'unknown aspect(s) {unknown}: one of {ASPECTS}')
    if t_range_s is not None:
        t0, t1 = float(t_range_s[0]), float(t_range_s[1])
        if not t1 > t0:
            raise ValueError(f't_range_s must be (start, end) with end > start, not {t_range_s!r}')
        t_range_s = [round(t0, 2), round(t1, 2)]
    p = path(nd2, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    out = {'schema': 1, 'dataset': dataset_name(nd2), 'verdict': verdict,
           'aspects': {a: bool((aspects or {}).get(a, verdict == 'usable')) for a in ASPECTS},
           't_range_s': t_range_s, 'reasons': [str(r) for r in reasons], 'note': str(note or ''),
           'decided_at': _dt.datetime.now().isoformat(timespec='seconds'),
           'fingerprint': fingerprint(nd2, fresh=True) if fp is None else dict(fp),
           'about': 'Hand-made in g5ht-analysis-v2 notebook 25. aspects = what the recording may be used for; '
                    't_range_s = usable span in s from the recording start (null = all); fingerprint = the product '
                    'that was looked at (a different product now = the decision is stale).'}
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(p):
        shutil.copy2(p, p + '.bak')
    os.replace(tmp, p)
    return p


def table(nd2s, root: str | None = None, names: dict | None = None):
    """One row per recording: decision, aspects, stale, reasons, note. ``names`` = {nd2: label} for the index."""
    import pandas as pd
    rows = []
    for nd2 in nd2s:
        d = load(nd2, root)
        rows.append({'recording': (names or {}).get(nd2, d.dataset), 'decision': 'unreadable file' if d.error else d.state,
                     **{a: (d.aspects.get(a) if d.reviewed else None) for a in ASPECTS},
                     't_range_s': d.t_range_s, 'reasons': '; '.join(d.reasons), 'note': d.note,
                     'decided_at': d.decided_at or '', 'changed_since': ', '.join(d.changed)})
    return pd.DataFrame(rows).set_index('recording')
