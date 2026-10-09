# g5ht data transfer commands

Layout on engaging: `DATA/<date>/<experiment>/<subfolder>/...`
e.g. `DATA/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004/validation/*.mp4`

## Conventions

- **Where to run**: sections 1 and 7 run on an engaging compute node. Sections 2-6 and 8-9 run in **MSYS on the local PC**.
- **Variables** (set once per shell, then copy-paste the commands below):

```bash
# --- local PC (MSYS) ---
SRC=munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA
DST=/c/Users/munib/POSTDOC/DATA/g5ht-free
SSH="/usr/bin/ssh"

DATE=20260626
EXP=date-20260626_strain-ISg5HT_condition-starvedpatch_worm004
```

- **Always dry-run first**: add `-n` (`--dry-run`) to any command, check the list, then re-run without it.
- **Flags**: `-a` archive, `-v` verbose, `-h` human-readable, `-P` progress + resume partials, `-c` checksum compare (slow but safe; drop it for speed on big files), `-m` prune empty dirs, `-I` overwrite even if size/mtime match.
- **Filter rules are first-match-wins**: order is always `--include` (dirs, then files) -> `--exclude="*"`.
- **Trailing slash matters**: `SRC/dir/` copies the *contents* of `dir` into the destination; `SRC/dir` creates `dir` inside the destination. Below, date/experiment sources use a trailing slash with the destination spelled out explicitly.
- Filter patterns without a leading `/` match against the end of the path, so `validation/**.mp4` matches `.../validation/x.mp4` and `.../validation/sub/x.mp4` in any date/experiment.

---

## 1. flvc -> engaging (raw data)

Run on an engaging compute node.

```bash
# everything except nd2/h5 (dry run)
rsync -avhP --dry-run --exclude="*.nd2" --exclude="*.h5" \
  munib@flv-c4.mit.edu:/store1/shared/g5ht/ /orcd/data/flavell/001/g5ht/data_flvc/

# single date folder, everything except nd2/h5
rsync -avhP --exclude="*.nd2" --exclude="*.h5" \
  munib@flv-c4.mit.edu:/store1/shared/g5ht/data/20260626/ /orcd/data/flavell/001/g5ht/DATA/20260626/

# single experiment, including nd2/h5
rsync -avhP \
  munib@flv-c4.mit.edu:/store1/shared/g5ht/data/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004/ \
  /orcd/data/flavell/001/g5ht/DATA/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004/

# only nd2s from one date
rsync -avhP -m --include="*/" --include="*.nd2" --exclude="*" \
  munib@flv-c4.mit.edu:/store1/shared/g5ht/data/20260626/ /orcd/data/flavell/001/g5ht/DATA/20260626/
```

### Missing nd2s/h5s (list in `nd2s_missing_in_eng.txt`)

```bash
# dry run
sed 's|^/store1/shared/g5ht/data/||' nd2s_missing_in_eng.txt | \
  rsync -avhP -n --files-from=- munib@flv-c4.mit.edu:/store1/shared/g5ht/data/ /orcd/data/flavell/001/g5ht/DATA/

# copy
sed 's|^/store1/shared/g5ht/data/||' nd2s_missing_in_eng.txt | \
  rsync -avhP --files-from=- munib@flv-c4.mit.edu:/store1/shared/g5ht/data/ /orcd/data/flavell/001/g5ht/DATA/
```

---

## 2. engaging -> local: mp4s (all subfolders)

```bash
# ALL dates, all experiments, all mp4s
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*.mp4" --exclude="*" \
  $SRC/ $DST/

# one DATE
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*.mp4" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# one EXPERIMENT
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*.mp4" --exclude="*" \
  $SRC/$DATE/$EXP/ $DST/$DATE/$EXP/

# several dates (keeps DATE/EXP structure)
rsync -avhPc -m -e "$SSH" \
  --include="20260904/" --include="20260925/" \
  --include="*/" --include="*.mp4" --exclude="*" \
  $SRC/ $DST/
# ^ NOTE: this still walks every date because "*/" matches all dirs; for strictly
#   limited dates, use explicit date includes with "<date>/**" (below) or loop:
for d in 20260904 20260925; do
  rsync -avhPc -m -e "$SSH" --include="*/" --include="*.mp4" --exclude="*" $SRC/$d/ $DST/$d/
done

# all experiments matching a name pattern (e.g. all starvedpatch worms) across dates
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*condition-starvedpatch*/**.mp4" --exclude="*" \
  $SRC/ $DST/

# top level of each experiment only (no recursion into subfolders)
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*/*/*.mp4" --exclude="*/*/*/" --exclude="*" \
  $SRC/ $DST/
```

## 3. engaging -> local: mp4s in a specific subfolder (e.g. validation)

Replace `validation` with `nir`, `fixed_png`, etc. as needed.

```bash
# ALL mp4s inside any validation/ folder, all dates
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="validation/**.mp4" --exclude="*" \
  $SRC/ $DST/

# ... in one DATE
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="validation/**.mp4" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# ... in one EXPERIMENT
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="validation/**.mp4" --exclude="*" \
  $SRC/$DATE/$EXP/ $DST/$DATE/$EXP/

# ... in one DATE, validation subfolder only at the experiment level (strict path)
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*/validation/*.mp4" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# mp4s from multiple subfolders (validation + nir) in one experiment
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="validation/**.mp4" --include="nir/**.mp4" --exclude="*" \
  $SRC/$DATE/$EXP/ $DST/$DATE/$EXP/

# a single known file
rsync -avhPc -e "$SSH" \
  $SRC/$DATE/$EXP/validation/some_video.mp4 \
  $DST/$DATE/$EXP/validation/
```

## 4. engaging -> local: specific named mp4s (nir_video / nir_video_spline)

```bash
# nir_video_spline.mp4, everywhere
rsync -avhP -m -e "$SSH" \
  --include="*/" --include="*nir_video_spline.mp4" --exclude="*" \
  $SRC/ $DST/

# nir_video.mp4 only (exact name, excludes the _spline one)
rsync -avhP -m -e "$SSH" \
  --include="*/" --include="nir_video.mp4" --exclude="*" \
  $SRC/ $DST/

# both nir videos, one DATE
rsync -avhP -m -e "$SSH" \
  --include="*/" --include="nir_video.mp4" --include="nir_video_spline.mp4" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# both nir videos, one EXPERIMENT
rsync -avhP -m -e "$SSH" \
  --include="*/" --include="nir_video.mp4" --include="nir_video_spline.mp4" --exclude="*" \
  $SRC/$DATE/$EXP/ $DST/$DATE/$EXP/

# using find over ssh (can be faster than rsync's filter walk on huge trees)
ssh munib@orcd-login.mit.edu "cd /orcd/data/flavell/001/g5ht/DATA && find . -path '*/nir/nir_video_spline.mp4'" | \
  rsync -avhP --files-from=- -e "$SSH" $SRC/ $DST/

# same, restricted to one date
ssh munib@orcd-login.mit.edu "cd /orcd/data/flavell/001/g5ht/DATA && find ./$DATE -name 'nir_video*.mp4'" | \
  rsync -avhP --files-from=- -e "$SSH" $SRC/ $DST/
```

## 5. engaging -> local: fixed_png

```bash
# all dates
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*/fixed_png/**" --exclude="*" \
  $SRC/ $DST/

# one DATE
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="fixed_png/***" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# one EXPERIMENT (directly, no filters needed)
rsync -avhPc -e "$SSH" \
  $SRC/$DATE/$EXP/fixed_png/ $DST/$DATE/$EXP/fixed_png/

# pngs only (skip jsons/other files) for one date
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="fixed_png/*.png" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/
```

## 6. engaging -> local: validation (full folder contents)

```bash
# all dates
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="*/validation/**" --exclude="*" \
  $SRC/ $DST/

# one DATE (strict: DATE/EXP/validation/**)
rsync -avhPc -m -e "$SSH" \
  --include="20260925/" --include="20260925/*/" --include="20260925/*/validation/***" \
  --exclude="*" \
  $SRC/ $DST/

# one DATE (shorter equivalent)
rsync -avhPc -m -e "$SSH" \
  --include="*/" --include="validation/***" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# one EXPERIMENT
rsync -avhPc -e "$SSH" \
  $SRC/$DATE/$EXP/validation/ $DST/$DATE/$EXP/validation/

# validation, excluding mp4s (pngs/jsons/csvs only)
rsync -avhPc -m -e "$SSH" \
  --include="*/" --exclude="*.mp4" --include="validation/***" --exclude="*" \
  $SRC/$DATE/ $DST/$DATE/

# all validation content and mip_blleach_corrected.mp4 and mp4 and pngs in nir/
SRC=munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA
DST=/c/Users/munib/POSTDOC/DATA/g5ht-free
SSH="/usr/bin/ssh"
rsync -avhPc -m -e "$SSH" \
  --include="/*/" --include="/*/*/" \
  --include="/*/*/validation/***" \
  --include="/*/*/mip_bleach_corrected.mp4" \
  --include="/*/*/nir/" --include="/*/*/nir/*.mp4" --include="/*/*/nir/*.png" \
  --exclude="*" \
  $SRC/ $DST/

# all preprocess/qc content
SRC=munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA
DST=/c/Users/munib/POSTDOC/DATA/g5ht-free
SSH="/usr/bin/ssh"
rsync -avhPc -m -e "$SSH" \
  --include="/*/" \
  --include="/*/*/" \
  --include="/*/*/*/" \
  --include="/*/*/preprocess/qc/***" \
  --exclude="*" \
  "$SRC/" "$DST/"

```

---

## 7. local -> engaging (pushing edited results back)

Use `-I` so edited files are overwritten even if size/mtime look unchanged.
**Dry-run (`-n`) first**: these overwrite files on the server.

```bash
# all fixed_png folders (pngs + jsons), all dates
rsync -avhPc -m -I -e "$SSH" \
  --include="*/" --include="*/fixed_png/**" --exclude="*" \
  $DST/ $SRC/

# one DATE
rsync -avhPc -m -I -e "$SSH" \
  --include="*/" --include="fixed_png/***" --exclude="*" \
  $DST/$DATE/ $SRC/$DATE/

# one EXPERIMENT's fixed_png
rsync -avhPc -I -e "$SSH" \
  $DST/$DATE/$EXP/fixed_png/ $SRC/$DATE/$EXP/fixed_png/

# only jsons from fixed_png, one date
rsync -avhPc -m -I -e "$SSH" \
  --include="*/" --include="fixed_png/*.json" --exclude="*" \
  $DST/$DATE/ $SRC/$DATE/

# validation folders back to server, one experiment
rsync -avhPc -I -e "$SSH" \
  $DST/$DATE/$EXP/validation/ $SRC/$DATE/$EXP/validation/
```

Local Windows path for reference (fixed_png of one experiment):
`C:\Users\munib\POSTDOC\DATA\g5ht-free_transfers\20251028\date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001\fixed_png`

---

## 8. rclone: Google Drive -> local

```bash
rclone copy gdrive_shared:"albert-recordings-2023-26" K:\albert-recordings-2023-26 \
  --drive-shared-with-me --progress --transfers 4 --checkers 8

# dry run
rclone copy gdrive_shared:"albert-recordings-2023-26" K:\albert-recordings-2023-26 \
  --drive-shared-with-me --dry-run
```

## 9. SWT: local -> engaging

```bash
# Albert's recordings, one date folder
rsync -avhP -m -I -e "$SSH" \
  /c/Users/munib/POSTDOC/DATA/swt/albert_wang/2025/081925 \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/munib/swt_micropatch/

# Lillie's recordings, one session folder (from external drive)
rsync -avhP -m -I -e "$SSH" \
  /i/lillie_SWT/20260625_PHX9753_coverslip0.8to0.3mm_starved3hrs_cam2_001 \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/munib/swt_micropatch/
```
