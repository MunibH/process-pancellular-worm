> Part of the unified `g5ht` repo — see [`../README.md`](../README.md) for setup, the full
> pipeline → WHOLISTIC → zarr/NIR/validation → preprocessing workflow, and conventions.


## TODO
- regress head angles against serotonin dynamics to remove locomotion artifacts
- 

## INSTRUCTIONS

1. run batch_pipeline_stage1 (see parbatch/launch.py, datasets in # STAGE1)
2. manually annotate some nose positions in annotate_nose.ipynb (datasets in # ORIENT)
3. run batch_pipeline_stage2 (see parbatch/launch.py, datasets in # STAGE2)
4. make metadata (in pipeline.ipynb), roi (in pipeline.ipynb and labelme)
   1. want/need a new method since swtiching to zarr
5. launch validation
6. lauch zarr
7. launch nir



## batch process
1. __batch_pipeline_stage1.py__
    - add full path to .nd2 in `# STAGE1` section of `datasets.txt`
    - performs steps 1-7 (through spline estimation)
2. __annotate nose positions in pipeline.ipynb__
    - add full path to .nd2 in `# ORIENT` section of `datasets.txt`
    - click on nose position for the first frame (required) and subsequent frames that need help
    - outputs a `orient_nose.csv` file
3. __batch_pipeline_stage2.py__
    - add full path to .nd2 in `# STAGE2` section of `datasets.txt`
    - performs orient, warp, register (elastix)
    - elastix parameters: `parbatch/launch.py --stage 2 --reg-preset <baseline|preset|p1>p2|auto>`
      (default `auto` = the dataset's benchmark selection, or `baseline` = the original recipe at the
      physical voxel size if the dataset was never benchmarked; `baseline_unit` = the old
      unit-spacing registration). `--list-reg-presets` shows the presets and each dataset's benchmark
      selection. See [`registration/README.md`](registration/README.md) for the presets, the
      per-dataset benchmark (`registration/launch_benchmark.py`) and WHOLISTIC fine-tuning (GPU,
      `../wholistic_registration/parbatch/launch_wholistic.py`), which only ever refines the elastix output
    - fast step 11 for whole recordings: `parbatch/launch_register.py --reg-preset auto` (Slurm array over chunks
      of volumes, several volumes in parallel per task; see `registration/README.md`, "Speed")
    - writes `registered_elastix/` and `registered_elastix_masks/` (each frame's worm mask moved by the
      same elastix transform)
    - voxel size is 0.36 x 0.36 x 1.08 um (`../g5ht_common/imaging.py`); the ND2 metadata pixel size (0.7715) is wrong
4. __
