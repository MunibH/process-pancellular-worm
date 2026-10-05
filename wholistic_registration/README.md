# Welcome to WHOLISTIC-registration
**A fast, accurate, and non-rigid image registration method for Whole-Body cellular activity Imaging.**


## Introduction
WHOLISTIC Registration is a method designed to correct non-rigid motion caused by skeletal and smooth muscle contractions. This enables precise cellular activity analysis and motion analysis for fluorescent data. The method utilizes patch-wise iterative modified optical flow with an image pyramid to achieve high flexibility and robustness.

Below are examples showcasing the results of WBI Registration:

-**Input (Left)**: Raw video

-**Output (Right)**: Motion-corrected video

<p align="center">
  <b>
    Example #1
  </b>
</p>

https://github.com/user-attachments/assets/871dfb15-49a5-47de-8b18-878880605e74

<p align="center">
  <b>
    Example #2
  </b>
</p>


https://github.com/user-attachments/assets/5fb45eca-02a1-4226-8208-2f6dbd6171a3

### Advantage
- **Accurate non-rigid registration**: Delivers precise motion correction.
- **Fast and parallelizable**: Optimized for GPU acceleration.
- **Flexible masking**: Allows users to ignore unwanted regions.
- **Robust to noise**: Performs well even with noisy fluorescent data.

### Suitable Data for WBI Registration
WBI Registration assumes that the template image and the moving image have similar intensities (or change gradually). Thus, At least one channel of your data should avoid fast-changing activities, such as Calcium activity signals, to ensure optimal results.


## Requirements
### OS Requirements
This package is supported for *Linux* and *Windows*. The package has been tested on the following systems:
+ Linux: Ubuntu 24.04


### Hardware Requirements
- A discrete GPU with sufficient memory is recommended for acceleration.


## Using WHOLISTIC in the g5ht pipeline

In g5ht, WHOLISTIC is a **fine-tuning step on top of elastix**, never a replacement for it.
Every straightened volume is first registered to the fixed frame with elastix
(`g5ht-pipeline/reg.py`, pipeline stage 2 → `registered_elastix/`). `wholistic_g5ht.py` then
refines those elastix-registered volumes (→ `registered_finetuned/`). Every WHOLISTIC result in
this repo, benchmark rows included, was measured on post-elastix volumes. The benchmark
therefore scores each WHOLISTIC variant by how much it improves *its own elastix input*.

The full documentation is in
[`g5ht-pipeline/registration/README.md`](../g5ht-pipeline/registration/README.md): elastix presets,
the per-dataset benchmark, selection, outputs and status. This section is the short version.

### Setup and GPU

```bash
cd ~/code/g5ht/wholistic_registration && uv sync --frozen   # login node, once: CuPy + CUDA libs as wheels
```

WHOLISTIC runs only on a GPU. `wholistic_g5ht.py` exits with an error if CuPy cannot reach a CUDA
device. Pass `--allow-cpu` to accept a ~10× slower CPU run (`G5HT_WHOLISTIC_ALLOW_CPU=1` does the
same for benchmark tasks). See [`docs/gpu_setup.md`](docs/gpu_setup.md).

### Run

```bash
cd ~/code/g5ht/wholistic_registration
# all '# WHOLISTIC' datasets of g5ht-pipeline/datasets.txt as a Slurm GPU array
uv run --no-sync python parbatch/launch_wholistic.py                        # --preset auto: each dataset's benchmark selection
uv run --no-sync python parbatch/launch_wholistic.py --preset recommended   # the fixed benchmarked settings everywhere
uv run --no-sync python parbatch/launch_wholistic.py -- --overwrite --limit 10   # args after -- go to wholistic_g5ht.py
# one dataset, inside a GPU job (srun -p ou_bcs_normal --gpus=1 --time=2:00:00 --pty bash)
uv run --no-sync python wholistic_g5ht.py --dataset <dataset_dir> --gpu 0 [--preset warped-mask] [--limit 10] [--verbose]
```

### Presets

`--preset` sets the tunable options. Explicit flags (`--smooth-penalty`, `--moving-mask`,
`--fold-repair`, ...) override it.

| Preset | smooth penalty | z ratio | moving mask | fold repair | Notes |
|---|---|---|---|---|---|
| `recommended` | 0.2 | 3.0 | `fixed` | 40 rounds | benchmark winner; never folds |
| `warped-mask` | 0.2 | 3.0 | `warped` | 40 rounds | moving mask carried through elastix's own transform |
| `legacy` | 0.08 | 3.0 | `own` | off | original production settings; folds on ~2% of worm voxels |
| `auto` (default) | from `selected_wholistic.json` | | | | see below |

* **z ratio** = dz/dx = 1.08 / 0.36 = **3.0**. The g5ht voxel is 0.36 × 0.36 × 1.08 µm (x, y, z),
  defined in `g5ht_common/imaging.py`. Do not use the ND2 metadata pixel size (0.7715 µm), which
  is wrong for these recordings.
* **Moving mask.**
  * `own` = `masks/<i>.tif`. This mask is in the *pre-elastix* (straightened) frame, while the
    input has already been moved into the fixed frame, so it is in the wrong place.
  * `fixed` = the fixed frame's mask.
  * `warped` = the frame's own mask carried through the same elastix transform as the image
    (`registered_elastix_masks/<i>.tif`, written by `reg.py`; nearest neighbour, 3D). If that
    file is missing, the fixed mask is used.
* **Fold repair**: after optical flow, up to N rounds of local Gaussian smoothing of the motion
  field wherever det J ≤ 0.05. It runs on the GPU.
* **`auto`** reads `<repo>/registration_evaluation_outputs/<dataset>/selected_wholistic.json`.
  * With no selection, or one made at a different voxel size, it falls back to `recommended`.
  * The selection only applies to the elastix output it was benchmarked on (`refines` in the JSON).
    The run stops with an error (exit 2) if that is not the benchmark's elastix selection
    (`selected_preset.json`: re-run `g5ht-pipeline/registration/launch_benchmark.py`), or if
    `registered_elastix/` volumes were registered with another preset (`reg.py` records the preset
    in each TIFF: re-run `launch_register.py` with `auto`). `launch_wholistic.py` skips such
    datasets with an ERROR line.
  * If the benchmark verdict is `"none"`, WHOLISTIC did not improve on elastix beyond what blur
    alone gives. Then `wholistic_g5ht.py` writes nothing and exits 0, and
    `launch_wholistic.py --preset auto` skips that dataset. Use `--reg-type registered_elastix`
    downstream (`tiff_to_zarr.py`, `run_preprocess.py`).

### Blur caveat (why the benchmark has a blur control)

WHOLISTIC resamples with **linear** interpolation, while elastix uses cubic B-splines. Linear
resampling blurs, and blur alone raises local NCC against a noisy fixed frame. In the first
benchmark, smoothing elastix outputs raised lncc by up to +0.07–0.08 with no motion at all. A
target-independent metric, the sharpness of the temporal mean, favoured elastix (0.73–0.76) over
elastix + WHOLISTIC (0.65–0.69).

So the benchmark now compares each WHOLISTIC variant both with its elastix input and with a
**blurred copy of that same input at the same sharpness** (`blur:<source>:<sigma>` rows). It
also reports a blur-fair local NCC (`lncc_s`, both images smoothed equally). A variant is
selected only if all of these hold:

* it beats its input on `lncc_s`;
* it beats the blur control (`lncc_gain_vs_blur > 0`);
* its temporal-mean template is sharper than with the same amount of blur alone;
* it does not push worm signal outside the mask;
* it never folds.

Otherwise the verdict is `"none"`: use elastix alone.

### Earlier audit findings (corrected)

* With the legacy settings (smooth penalty 0.08), the motion field **folds** (det J ≤ 0) on ~2%
  of worm voxels on average, and on up to 7% in some frames. The folds sit in the bright,
  high-texture z-slices, where the optimizer overfits. Raising the penalty never reaches zero
  folding (sp 5: lncc 0.503, folds 0.4%). Fold repair (`fix40`) removes the folds and keeps most
  of the alignment.
* The z ratio of 3.0 was always correct. An earlier note claimed a 0.77 µm pixel and therefore
  a z ratio of ≈1.4; that note was wrong, and the `zr1.4` results are void.
* The legacy moving mask (`own`) is in the wrong frame; `fixed` and `warped` fix that.


## License

This software is licensed under the **BSD 3-Clause License**.

Copyright © 2024 Howard Hughes Medical Institute

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice
2. Redistributions in binary form must reproduce the above copyright notice in the documentation
3. Neither the name of HHMI nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission

See the [LICENSE](LICENSE) file for the full license text.

## Acknowledgments

This project was developed at [Janelia Research Campus](https://www.janelia.org/), Howard Hughes Medical Institute.

## Citation

If you use this software in your research, please cite:

```
[Citation information to be added]
```
