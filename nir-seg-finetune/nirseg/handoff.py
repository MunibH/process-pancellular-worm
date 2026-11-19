"""Round trip to a local machine for hand cleanup in labelme, plus label bookkeeping.

    export_for_labelme(...)  -> <label_root>/_handoff/outbox/<name>.zip   (<ds>/<frame>.png/.json)
    transfer_commands(...)   -> scp / unzip / labelme / zip commands to run locally
    import_from_labelme(zip) -> validated JSONs copied back into <label_root>/<ds>/,
                                previous versions kept in _handoff/backups/<ts>/,
                                every imported frame logged in _handoff/reviewed.csv
    label_status(...)        -> per recording: extracted / SAM / reviewed / edited / curated

"Reviewed" is what `build` uses to keep raw SAM output out of training: a frame that has
a SAM copy in _sam_raw/ but was never imported back (or `mark_reviewed`) is flagged
`not_reviewed` and excluded. Labels made before this package (no _sam_raw copy) count
as reviewed.
"""
import json
import time
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

LABELME_HOWTO = """\
Hand cleanup in labelme
=======================
1. Unzip this archive. Each folder is one recording: <frame>.png + <frame>.json.
2. Install labelme once:  pip install labelme
3. Open one recording folder:
       labelme <folder> --nodata --autosave
   - Keep exactly one polygon around the worm; delete bubbles / debris / slide edges.
   - Drag vertices to the worm outline; add points with ctrl-click on an edge.
   - Empty frame (no worm or worm unusable)? delete every polygon and save:
     `build` then excludes it (empty_mask).
   - Frames you open but don't change still count as reviewed when imported.
4. Zip the folders back up (same layout), keeping the recording folder names, and
   upload the zip to the inbox printed by the notebook, then run the import cell.
"""


def _handoff(label_root):
    return Path(label_root) / "_handoff"


def _frame_sort(fr):
    return (0, int(fr)) if str(fr).isdigit() else (1, str(fr))


def _shapes_key(data):
    """Comparable summary of the polygons in a labelme dict."""
    return sorted((s.get("label", ""), s.get("shape_type", "polygon"),
                   tuple(map(tuple, np.round(np.asarray(s.get("points", []), float), 1).tolist())))
                  for s in data.get("shapes", []))


# ---------------------------------------------------------------- review log
def reviewed_frames(label_root):
    """{dataset: set(frame str)} of frames imported back from labelme / marked reviewed."""
    log = _handoff(label_root) / "reviewed.csv"
    if not log.exists():
        return {}
    df = pd.read_csv(log, dtype={"frame": str})
    return {ds: set(g["frame"]) for ds, g in df.groupby("dataset")}


def _append_review_log(label_root, rows):
    if not rows:
        return
    log = _handoff(label_root) / "reviewed.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(log, mode="a", header=not log.exists(), index=False)


def mark_reviewed(label_root, dataset, frames=None, note="marked"):
    """Mark frames (default: every labelled frame of `dataset`) as hand-reviewed."""
    d = Path(label_root) / dataset
    frames = [str(f) for f in frames] if frames is not None else [p.stem for p in d.glob("*.json")]
    ts = time.strftime("%Y-%m-%d %H:%M")
    _append_review_log(label_root, [{"dataset": dataset, "frame": f, "imported_at": ts,
                                     "status": note, "edited_vs_sam": ""} for f in frames])
    print(f"{dataset}: {len(frames)} frames marked reviewed")


def needs_review(label_root, dataset, frame, reviewed=None):
    """True if SAM produced this label and nobody has reviewed it yet."""
    reviewed = reviewed_frames(label_root) if reviewed is None else reviewed
    sam_copy = Path(label_root) / "_sam_raw" / dataset / f"{frame}.json"
    return sam_copy.exists() and str(frame) not in reviewed.get(dataset, set())


# ------------------------------------------------------------------- status
def label_status(label_root, raw_root=None, curated_dir=None, datasets=None, splits=None):
    """One row per recording: how far each one is through extract -> SAM -> review -> build."""
    label_root = Path(label_root)
    names = set()
    for root in [label_root] + ([Path(raw_root)] if raw_root else []):
        if root.is_dir():
            names |= {d.name for d in root.iterdir() if d.is_dir()
                      and not d.name.startswith(("_", "unlabeled_", "combined"))
                      and d.name not in ("images", "masks")}
    if datasets:
        names = set(datasets)
    reviewed = reviewed_frames(label_root)
    cur = None
    if curated_dir and (Path(curated_dir) / "manifest.csv").exists():
        cur = pd.read_csv(Path(curated_dir) / "manifest.csv")
    rows = []
    for ds in sorted(names):
        raw = {p.stem for p in (Path(raw_root) / ds).glob("*.png")} if raw_root else set()
        lab = {p.stem for p in (label_root / ds).glob("*.json")}
        sam = {p.stem for p in (label_root / "_sam_raw" / ds).glob("*.json")}
        rev = reviewed.get(ds, set()) & lab
        edited = 0
        for f in sam & lab:
            a = json.loads((label_root / ds / f"{f}.json").read_text())
            b = json.loads((label_root / "_sam_raw" / ds / f"{f}.json").read_text())
            edited += _shapes_key(a) != _shapes_key(b)
        row = {"dataset": ds, "extracted": len(raw), "need_sam": len(raw - lab),
               "labelled": len(lab), "from_sam": len(sam & lab),
               "pending_review": len((sam & lab) - rev), "reviewed": len(rev),
               "edited": edited, "legacy": len(lab - sam)}
        if cur is not None:
            c = cur[cur["dataset"] == ds]
            row["curated"] = int((~c["excluded"].astype(bool)).sum())
        if splits is not None:
            row["split"] = splits.get(ds, "")
        rows.append(row)
    return pd.DataFrame(rows).set_index("dataset") if rows else pd.DataFrame()


# ------------------------------------------------------------------- export
def export_for_labelme(datasets, label_root, name=None, only_pending=True, frames=None):
    """Zip <ds>/<frame>.png + .json for labelme. Returns the zip path.

    only_pending: just frames that came from SAM and are not reviewed yet.
    frames: optional {dataset: [frames]} to export exactly those.
    """
    label_root = Path(label_root)
    datasets = [datasets] if isinstance(datasets, str) else list(datasets)
    reviewed = reviewed_frames(label_root)
    out = _handoff(label_root) / "outbox" / f"{name or 'labelme_' + time.strftime('%Y%m%d-%H%M')}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:   # PNGs don't compress
        z.writestr("HOW_TO_LABEL.txt", LABELME_HOWTO)
        for ds in datasets:
            d = label_root / ds
            js = sorted(d.glob("*.json"), key=lambda p: _frame_sort(p.stem))
            if frames and ds in frames:
                want = {str(f) for f in frames[ds]}
                js = [p for p in js if p.stem in want]
            elif only_pending:
                js = [p for p in js if needs_review(label_root, ds, p.stem, reviewed)]
            for p in js:
                png = p.with_suffix(".png")
                if png.exists():
                    z.write(png, f"{ds}/{png.name}")
                    z.write(p, f"{ds}/{p.name}")
            counts[ds] = len(js)
    print(f"exported {sum(counts.values())} frames -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    for ds, n in counts.items():
        print(f"  {n:4d}  {ds}")
    return out


def transfer_commands(zip_path, user, host, local_dir="nirseg_labelme"):
    """Commands to run on the local machine (PowerShell and macOS/Linux)."""
    zip_path = Path(zip_path)
    inbox = zip_path.parent.parent / "inbox"
    back = f"{zip_path.stem}_cleaned.zip"
    remote = f"{user}@{host}"
    return f"""\
# --- on your local machine (PowerShell; macOS/Linux equivalents on the right) ---
mkdir {local_dir}; cd {local_dir}
scp {remote}:{zip_path} .
Expand-Archive {zip_path.name} -DestinationPath {zip_path.stem}      # unzip {zip_path.name} -d {zip_path.stem}
cd {zip_path.stem}
labelme <recording-folder> --nodata --autosave                      # one recording at a time
# when done, from inside {zip_path.stem}/ :
Compress-Archive -Path date-* -DestinationPath ..\\{back}           # zip -r ../{back} date-*
scp ..\\{back} {remote}:{inbox}/
# --- then run the import cell with: {inbox / back}
"""


# ------------------------------------------------------------------- import
def _bundle_entries(src):
    """Yield (relative posix path, bytes-reader) for every file in a zip or directory."""
    src = Path(src)
    if src.is_dir():
        for p in src.rglob("*"):
            if p.is_file():
                yield PurePosixPath(p.relative_to(src).as_posix()), p.read_bytes
    else:
        z = zipfile.ZipFile(src)
        for info in z.infolist():
            if not info.is_dir():
                # Windows PowerShell 5 Compress-Archive writes backslashes
                yield PurePosixPath(info.filename.replace("\\", "/")), (lambda i=info: z.read(i))


def import_from_labelme(src, label_root, datasets=None, dry_run=False):
    """Copy cleaned labelme JSONs from a zip/dir back into <label_root>/<dataset>/.

    Each JSON's dataset is its parent folder name (extra top-level folders are fine).
    Checks: valid JSON, a matching PNG (from the label dir or the bundle), image size.
    `imageData` is dropped (the PNG sits next to the JSON). Existing JSONs that differ
    are backed up first. Returns one row per JSON with its status.
    """
    label_root = Path(label_root)
    ts = time.strftime("%Y%m%d-%H%M%S")
    backup = _handoff(label_root) / "backups" / ts
    entries = {}
    for rel, read in _bundle_entries(src):
        if len(rel.parts) >= 2 and rel.suffix.lower() in (".json", ".png"):
            entries[(rel.parts[-2], rel.stem, rel.suffix.lower())] = read
    rows, log = [], []
    for (ds, frame, ext), read in sorted(entries.items()):
        if ext != ".json" or (datasets and ds not in datasets):
            continue
        row = {"dataset": ds, "frame": frame}
        d = label_root / ds
        try:
            data = json.loads(read())
        except Exception as e:  # noqa: BLE001
            rows.append({**row, "status": f"bad_json: {e}"}); continue
        png = d / f"{frame}.png"
        if png.exists():
            img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        elif (ds, frame, ".png") in entries:
            img = cv2.imdecode(np.frombuffer(entries[(ds, frame, ".png")](), np.uint8),
                               cv2.IMREAD_GRAYSCALE)
        else:
            rows.append({**row, "status": "no_png"}); continue
        if img is None:
            rows.append({**row, "status": "unreadable_png"}); continue
        if (int(data.get("imageHeight", -1)), int(data.get("imageWidth", -1))) != img.shape[:2]:
            rows.append({**row, "status": "size_mismatch"}); continue
        data["imageData"] = None
        data["imagePath"] = f"{frame}.png"
        n_poly = sum(s.get("shape_type", "polygon") == "polygon" for s in data.get("shapes", []))
        dst = d / f"{frame}.json"
        status = "new"
        if dst.exists():
            old = json.loads(dst.read_text())
            status = "unchanged" if _shapes_key(old) == _shapes_key(data) else "updated"
        sam = label_root / "_sam_raw" / ds / f"{frame}.json"
        edited = (_shapes_key(json.loads(sam.read_text())) != _shapes_key(data)) if sam.exists() else ""
        rows.append({**row, "status": status, "n_polygons": n_poly, "edited_vs_sam": edited})
        if dry_run:
            continue
        d.mkdir(parents=True, exist_ok=True)
        if not png.exists():
            cv2.imwrite(str(png), img)
        if status == "updated":
            (backup / ds).mkdir(parents=True, exist_ok=True)
            (backup / ds / dst.name).write_bytes(dst.read_bytes())
        if status != "unchanged":
            dst.write_text(json.dumps(data, indent=2))
        log.append({"dataset": ds, "frame": frame, "imported_at": time.strftime("%Y-%m-%d %H:%M"),
                    "status": status, "edited_vs_sam": edited})
    if not dry_run:
        _append_review_log(label_root, log)
    df = pd.DataFrame(rows)
    if len(df):
        print(("DRY RUN - nothing written\n" if dry_run else "")
              + df.groupby(["dataset", "status"]).size().unstack(fill_value=0).to_string())
        bad = df[~df["status"].isin(["new", "updated", "unchanged"])]
        if len(bad):
            print(f"\n{len(bad)} JSONs NOT imported:\n{bad.to_string(index=False)}")
        if not dry_run and (backup).exists():
            print(f"previous versions of updated JSONs -> {backup}")
    else:
        print(f"no <dataset>/<frame>.json entries found in {src}")
    return df
