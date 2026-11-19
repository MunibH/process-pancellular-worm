"""Which recordings are train / val / test, kept in <label_root>/_splits.json.

Splits are per recording on purpose: frames from one recording are near-duplicates, so
a frame-level split leaks. Recordings without an entry count as `train`.
`test` recordings are never used for model selection; report them once at the end.
"""
import json
from pathlib import Path

ROLES = ("train", "val", "test", "exclude")


def load_splits(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def save_splits(path, splits):
    bad = {k: v for k, v in splits.items() if v not in ROLES}
    if bad:
        raise ValueError(f"roles must be one of {ROLES}: {bad}")
    Path(path).write_text(json.dumps(dict(sorted(splits.items())), indent=2))
    return splits


def assign(path, datasets, role):
    """Set the role of some recordings and save. Returns the full mapping."""
    s = load_splits(path)
    s.update({d: role for d in ([datasets] if isinstance(datasets, str) else datasets)})
    return save_splits(path, s)


def split_lists(splits, available):
    """(train, val, test) recording lists over `available` (unlisted -> train)."""
    out = {r: [] for r in ROLES}
    for d in sorted(available):
        out[splits.get(d, "train")].append(d)
    return out["train"], out["val"], out["test"]
