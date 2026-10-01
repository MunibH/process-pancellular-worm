## transfer data from flvc to engaging

__log in to engaging, allocate resources, enter compute node__
`rsync -avhP --dry-run --exclude="*.nd2" --exclude="*.h5" munib@flv-c4.mit.edu:/store1/shared/g5ht/ /orcd/data/flavell/001/g5ht/data_flvc/`

## transfer mp4s from engaging data directory to local directory

__open msys on local PC__
rsync -avhPc -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*.mp4" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

rsync -avhPc -m -e /usr/bin/ssh \
  --include="20260925/" \
  --include="20260925/**/*.mp4" \
  --include="20260925/**/" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

__a single date__
rsync -avhPc -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*.mp4" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/20260904 \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/20260904

__a single experiment's__

rsync -avhPc -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*.mp4" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/20260626/date-20260626_strain-ISg5HT_condition-starvedpatch_worm004/

## transfer nir_video.mp4 or nir_video_spline.mp4 from engaging data directory to local directory

rsync -avhP -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*nir_video_spline.mp4" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

  __using `find` might be faster:
  ssh munib@orcd-login.mit.edu "cd /orcd/data/flavell/001/g5ht/DATA && find . -path '*/* /nir/nir_video_spline.mp4'" | \
rsync -avhP --files-from=- \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

## transfer fixed_png from engaging data directory to local directory

rsync -avhPc -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*/fixed_png/**" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

__transfer pngs and jsons back to server__
rsync -avhPc -m -I -e /usr/bin/ssh \
  --include="*/" \
  --include="*/fixed_png/**" \
  --exclude="*" \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/ \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/

rsync -avhPc -m -I -e /usr/bin/ssh \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001/fixed_png/ \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/20251028/date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001/fixed_png/


C:\Users\munib\POSTDOC\DATA\g5ht-free_transfers\20251028\date-20251028_time-1500_strain-ISg5HT_condition-starvedpatch_worm001\fixed_png

## transfer g5ht validation

rsync -avhPc -m -e /usr/bin/ssh \
  --include="*/" \
  --include="*/validation/**" \
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/

  rsync -avhPc -m -e /usr/bin/ssh \
  --include="20260925/" \
  --include="20260925/*/" \
  --include="20260925/*/validation/***"\
  --exclude="*" \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/g5ht/DATA/ \
  /c/Users/munib/POSTDOC/DATA/g5ht-free_transfers/



## transfer nd2s and h5s that are missing in eng to flvc

__dry run__
sed 's|^/store1/shared/g5ht/data/||' nd2s_missing_in_eng.txt | rsync -avhP -n --files-from=- munib@flv-c4.mit.edu:/store1/shared/g5ht/data/ /orcd/data/flavell/001/g5ht/DATA/

__copy__
sed 's|^/store1/shared/g5ht/data/||' nd2s_missing_in_eng.txt | rsync -avhP --files-from=- munib@flv-c4.mit.edu:/store1/shared/g5ht/data/ /orcd/data/flavell/001/g5ht/DATA/

## rclone from gdrive to local
rclone copy gdrive_shared:"albert-recordings-2023-26" K:\albert-recordings-2023-26 --drive-shared-with-me --progress --transfers 4 --checkers 8

## transfer swt local to engaging
rsync -avhP -m -I -e /usr/bin/ssh \
  /c/Users/munib/POSTDOC/DATA/swt/albert_wang/2025/081925 \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/munib/swt_micropatch/


rsync -avhP -m -I -e /usr/bin/ssh \
  /i/lillie_SWT/20260625_PHX9753_coverslip0.8to0.3mm_starved3hrs_cam2_001 \
  munib@orcd-login.mit.edu:/orcd/data/flavell/001/munib/swt_micropatch/