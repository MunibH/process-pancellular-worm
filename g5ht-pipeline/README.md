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
    - performs orient, warp, register
4. __
