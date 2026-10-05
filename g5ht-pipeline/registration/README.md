# g5ht registration: elastix + WHOLISTIC, presets and benchmark

Each straightened volume (`warped/<i>.tif`, shape Z=39 × C=2 × Y=200 × X=500, with C = GFP, RFP)
is registered to the dataset's fixed frame (`fixed_NNNN.tif`) in two stages:

1. **elastix** (`g5ht-pipeline/reg.py`, pipeline stage 2 step 11, CPU) → `registered_elastix/`
   (+ `registered_elastix_masks/`)
2. *(optional)* **WHOLISTIC** fine-tuning (`wholistic_registration/wholistic_g5ht.py`, **GPU**) →
   `registered_finetuned/`

**WHOLISTIC always runs on the elastix output.** It refines elastix; it never replaces it.
Every WHOLISTIC number in this package was measured on post-elastix volumes, and the benchmark
scores each WHOLISTIC variant by how much it improves its own elastix input. If no variant improves
on elastix beyond what blur alone gives, the benchmark says so, and production uses elastix alone
(`--reg-type registered_elastix` downstream).

Both stages estimate the transform on the structural RFP channel inside the worm mask, and apply
it to both channels. This package (`g5ht-pipeline/registration/`) contains:

* the elastix presets;
* the benchmark that tunes and selects them, and the WHOLISTIC options, per dataset;
* the glue that lets the pipeline use those selections.

---

## Voxel size: 0.36 × 0.36 × 1.08 µm

| | x | y | z |
|---|---|---|---|
| voxel size (µm) | 0.36 | 0.36 | 1.08 |

The voxel size is defined in **one place**, `g5ht_common/imaging.py` (`VOXEL_SIZE_XYZ_UM`,
`Z_RATIO = 3.0`). `warp.py` straightens 1 px → 1 px in-plane, so straightened and registered
volumes have the same voxel size as the raw data. All registration code uses it:

* **elastix**: every preset passes the spacing to ITK, including the default `baseline`. B-spline
  grid spacings and the bending-energy penalty are therefore in µm, and z is treated as 3× longer
  than x/y.
* **WHOLISTIC**: `--z-ratio` defaults to `Z_RATIO` = 1.08 / 0.36 = **3.0** (dz/dx).
* **fixed-frame selection** (`select_fixed.py` rerank) and the benchmark figures (z aspect 3.0).

> **Do not use the ND2 metadata pixel size.** `nd2meta.json` reports `pixel_microns = 0.7715`,
> which is wrong for these recordings. An earlier version of the benchmark used it. Those results
> were archived and must be re-run (see [Benchmark status](#benchmark-status)).

**`baseline` vs `baseline_unit`.**
* `baseline` uses the **physical** voxel size. It is the stage-2 default, so `reg.py` with no
  preset now runs at the physical voxel size.
* The original `reg.register` gave elastix unit spacing (voxels). That behaviour is kept as the
  `baseline_unit` preset, which reproduces the on-disk `registered_elastix` made before this change.
  It serves only as a benchmark reference and is never selected.
* `baseline` keeps the same recipe (Mattes MI, rigid → affine → three B-spline stages). Its grids
  are 128/64/32 × 0.36 µm: the same grids as before in-plane, and 1/3 as many slices in z.

---

## Quick start: step-by-step on Slurm

Run everything from a login node. Each command submits Slurm jobs, so nothing heavy runs on
the login node.

```bash
# 0. one-time setup (login node)
cd ~/code/g5ht/g5ht-pipeline          && uv sync --frozen
cd ~/code/g5ht/wholistic_registration && uv sync --frozen    # CuPy + CUDA libs (GPU)

# 1. benchmark the dataset (recommended for each new kind of recording): ~2-4 h of Slurm jobs
cd ~/code/g5ht/g5ht-pipeline
uv run --no-sync python registration/launch_benchmark.py --dataset /orcd/data/flavell/001/g5ht/DATA/<date>/<dataset> --dry-run   # preview
uv run --no-sync python registration/launch_benchmark.py --dataset /orcd/data/flavell/001/g5ht/DATA/<date>/<dataset>
#    -> ~/code/g5ht/registration_evaluation_outputs/<dataset>/{report.md, selected_preset.json, selected_wholistic.json}

# 2. check what 'auto' will use (preset grammar, sweep, chains, per-dataset selection + WHOLISTIC verdict)
uv run --no-sync python parbatch/launch.py --stage 2 --list-reg-presets

# 3. elastix with each dataset's selected preset ('auto' is the default). Fast path: steps 8-10
#    with launch.py, then step 11 as a Slurm array over chunks of volumes (see "Speed" below)
uv run --no-sync python parbatch/launch.py --stage 2 --steps 8 9 10 --time 6:00:00
uv run --no-sync python parbatch/launch_register.py                              # '# STAGE2' datasets, auto
#    or everything inside the per-dataset stage-2 task (volumes still run in parallel within the node):
uv run --no-sync python parbatch/launch.py --stage 2 --reg-preset auto --time 20:00:00
#    one named preset / fallback chain for every dataset (validated before submitting):
uv run --no-sync python parbatch/launch_register.py --reg-preset 'ncc_g6_be3>ncc_g6_be10' --force

# 4. WHOLISTIC on top of elastix (GPU; datasets in '# WHOLISTIC' of datasets.txt)
cd ~/code/g5ht/wholistic_registration
uv run --no-sync python parbatch/launch_wholistic.py                             # --preset auto (default)
#    datasets whose benchmark verdict is "no WHOLISTIC" are skipped (printed); so are datasets with a
#    stale benchmark (WHOLISTIC benchmarked on another elastix method than the one selected; printed as ERROR)

# 5. downstream: Zarr export / preprocessing with the right registration type
#    --reg-type registered_finetuned   if WHOLISTIC ran
#    --reg-type registered_elastix     if the verdict was "no WHOLISTIC"
```

Steps 3 and 4 with `auto` reproduce exactly what the benchmark evaluated: the benchmark runs its
WHOLISTIC sweep on the output of the elastix method it selects (a preset or fallback chain), and
can only select a WHOLISTIC variant that was run on that output. `reg.py` records the preset it used
in every `registered_elastix/<i>.tif` (ImageJ `Info` metadata), and `wholistic_g5ht.py --preset auto`
stops with an error (exit 2) if the WHOLISTIC selection was benchmarked on a different elastix method
than `selected_preset.json` (re-run the benchmark), or if the input volumes were registered with a
different preset (re-run step 3 with `auto --force`). Volumes registered before presets were recorded
only produce a warning.

When a dataset has no benchmark, `auto` falls back and prints a warning: elastix falls back
to `baseline`, WHOLISTIC to `recommended`. The same happens if a selection was benchmarked at a
different voxel size (`voxel_size_xyz_um` in the JSON) or its winner folds.

---

## Stage 1: elastix (`reg.py`)

`reg.py <dataset_dir> <index> <zoom> [preset]` registers one volume (`reg.register_index`); `reg.register_many`
registers a list of volumes in parallel. Stage 2 of the pipeline calls
it for every volume. The preset comes from the 4th argument or from `$G5HT_REG_PRESET`, which
`parbatch/launch.py --reg-preset` exports to the Slurm tasks. The default is `baseline`.

It writes:
* `registered_elastix/<i>.tif`: (Z, 2, Y, X) uint16.
* `registered_elastix_masks/<i>.tif`: the frame's worm mask (`masks/<i>.tif`) carried through the
  **same** transform (nearest neighbour), (Z, Y, X) uint8. It is used by WHOLISTIC
  `--moving-mask warped` and by mask QC.

| Preset value | Meaning |
|---|---|
| `baseline` (default) | the original recipe at the **physical** voxel size: elastix defaults (Mattes MI, 2048 samples, 256 iterations), rigid → affine → three separate B-spline stages (128/64/32 × 0.36 µm), no penalty |
| `baseline_unit` | the original `reg.register` exactly (unit spacing). Legacy reference; never auto-selected |
| `affine_only` | rigid + affine (NCC) |
| `<metric>_g<grid µm>_be<weight>` | rigid → affine → **one** multi-level B-spline stage (grid schedule 8-4-2-1 × final grid) with anisotropy-aware pyramids. `metric` ∈ `ncc` (normalized correlation), `mi` (Mattes MI), `msd` (mean squares). `be` = `TransformBendingEnergyPenalty` weight (0 = none). E.g. `ncc_g6_be3` = NCC, 6 µm final grid (17 px in x/y, 5.6 slices in z), penalty 3 |
| `..._fast` / `..._xfast` / `..._nonlin` | half the iterations / also half the samples (~0.3× B-spline cost) / B-spline stage only (used for warm starts) |
| `..._iso` | **isotropic z** (see below), e.g. `ncc_g6_be3_iso`, `baseline_iso` |
| `..._mask` | **mask-aware** (see below), e.g. `ncc_g6_be3_mask`. Combines with `_iso` |
| `p1>p2>...` | per-volume **fallback chain**: use `p1`; if its result folds (det J ≤ 0 on > 0.01% of worm voxels) or is less aligned than the input, try `p2`, and so on, then `ncc_g16_be0`, then `affine_only` |
| `auto` | the dataset's `registration_evaluation_outputs/<dataset>/selected_preset.json` |

### Speed: registering ~1200 volumes

A fine-grid preset takes ~2 min per volume on 8 threads, so registering 1200 volumes one at a time
would take ~46 h. Two things make this fast:

* **Volumes in parallel.** elastix scales poorly with threads, so many volumes with a few threads
  each give much more throughput than one volume on all cores. `reg.register_many(dataset, indices)`
  splits `$SLURM_CPUS_PER_TASK` into worker processes of `$G5HT_REG_THREADS` (default 4) threads.
  Stage 2 step 11 (`batch_pipeline_stage2.py`) uses it.
* **Many nodes.** `parbatch/launch_register.py` splits each dataset's volumes into chunks
  (`--chunk-size 50`) and submits one Slurm array task per chunk (`--cpus 16 --threads 4` = 4
  volumes in parallel per task). 1200 volumes = 24 tasks running side by side. Volumes that already
  have output are skipped (`--force` redoes them), so a failed or timed-out task can simply be
  resubmitted. `--max-concurrent N` limits cluster load; `--dry-run` previews.

**Cheaper presets.** `_fast` halves the iterations; `_xfast` also halves the samples (~0.3× the
B-spline cost). The benchmark measures them (`elastix_presets.FAST_SWEEP`), and selection already
prefers the fastest preset within 0.01 of the best score.
`python -m registration.benchmark aggregate --runtime-budget <s>` additionally caps the mean seconds per volume.

`zoom != 1` is the legacy `ndi.zoom` path: z is upsampled before registering and the output stays
upsampled. Its spacing is set to (0.36, 0.36, 1.08/zoom). Prefer `_iso`. elastix uses
`$SLURM_CPUS_PER_TASK` threads.

**`_iso`: does upsampling z to isotropic voxels help?** The z axis is upsampled 3× (cubic,
`ndi.zoom(grid_mode=True)`) to 0.36 µm isotropic, with the z origin shifted so that physical
coordinates match the original grid. elastix runs on these volumes with isotropic pyramids. The
transform is then applied to the **original-resolution** volume, so the output keeps its usual
shape and there is no downsampling step. Physical-spacing presets already handle the anisotropy
(grids and penalties are in µm, and the pyramids are anisotropy-aware), so `_iso` mainly tests
whether denser z sampling and interpolation help. The benchmark runs `baseline_iso`,
`ncc_g6_be3_iso` and `@best_iso`.

**`_mask`: making registration obey the worm mask.** The masks are 2D (`dilated.tif` warped to
`masks/<i>.tif`, broadcast through z). elastix uses them only to choose where to sample the metric,
which does not stop signal from moving outside the worm. A `_mask` preset therefore starts with a
stage 0 that registers the smoothed signed-distance maps of the fixed and moving masks (MSD;
rigid → affine → B-spline 16 µm, penalty 1). The preset's intensity stages then start from that
transform, so the worm outlines are aligned before the RFP texture is.

Use a preset from Python:

```python
from registration.data import Dataset, load_fixed, regenerate_warped, DEFAULT_SPACING_XYZ
from registration.elastix_register import register_volume

ds = Dataset.from_path("/orcd/.../<dataset>")
fixed, fmask = load_fixed(ds)
moving, mmask = regenerate_warped(ds, 551, cache_dir="~/orcd/scratch/g5ht_regcache")
res = register_volume(fixed, moving, fmask, mmask, "ncc_g6_be3", spacing_xyz=DEFAULT_SPACING_XYZ, threads=8)
res.registered, res.moving_mask_reg, res.det_jacobian, res.displacement, res.runtime_s
```

To export a preset's intensity stages as elastix `.txt` files for the elastix CLI:
`python -c "from registration.elastix_presets import write_parameter_files as w; print(w('ncc_g6_be3'))"`
→ `elx_files/registration/ncc_g6_be3/{0_EulerTransform,1_AffineTransform,2_BSplineTransform}.txt`.
The images passed to elastix must carry the 0.36 × 0.36 × 1.08 µm spacing.

---

## Stage 2: WHOLISTIC (`wholistic_g5ht.py`, GPU): fine-tuning only

WHOLISTIC reads `registered_elastix/`, refines it with patch-wise optical flow, and writes
`registered_finetuned/`. It needs CuPy + CUDA and **exits with an error if no GPU is usable**
(`--allow-cpu` accepts a ~10× slower CPU run). See `wholistic_registration/README.md` and
`wholistic_registration/docs/gpu_setup.md`.

`--preset` sets the tunable options; explicit flags override it:

| Preset | smooth penalty | z ratio | moving mask | fold repair | Notes |
|---|---|---|---|---|---|
| `recommended` | 0.2 | 3.0 | `fixed` | 40 rounds | benchmark winner `wh:<src>:mfixed,sp0.2,fix40`; never folds |
| `warped-mask` | 0.2 | 3.0 | `warped` | 40 rounds | moving mask carried through elastix's own transform (`wh:<src>:mwarp,fix40`) |
| `legacy` | 0.08 | 3.0 | `own` | off | original production settings; folds on ~2% of worm voxels |
| `auto` (default) | from `selected_wholistic.json` | | | | `"none"` → writes nothing, exit 0; no benchmark / other voxel size → `recommended`; benchmarked on another elastix output → error |

* **Moving mask.**
  * `own` = `masks/<i>.tif`, in the *pre-elastix* frame, so it is in the wrong place for
    elastix-registered input.
  * `fixed` = the fixed mask.
  * `warped` = `registered_elastix_masks/<i>.tif`: the frame's own mask moved by elastix, in the
    right frame and shaped like this frame's worm. If that file is missing, the fixed mask is used.
* **Fold repair**: after optical flow, up to N rounds of local Gaussian smoothing of the motion
  field wherever det J ≤ 0.05. It runs on the GPU.

```bash
cd ~/code/g5ht/wholistic_registration
# one dataset, inside a GPU job (srun -p ou_bcs_normal --gpus=1 --time=2:00:00 --pty bash)
uv run --no-sync python wholistic_g5ht.py --dataset <dataset_dir> --gpu 0 [--preset warped-mask] [--limit 10] [--verbose]
# all '# WHOLISTIC' datasets as a Slurm GPU array; args after -- go to wholistic_g5ht.py
uv run --no-sync python parbatch/launch_wholistic.py --preset auto -- --overwrite
```

### The blur caveat

WHOLISTIC resamples with **linear** interpolation, while elastix uses cubic B-splines. Linear
resampling blurs, and blur alone raises local NCC against a noisy fixed frame: smoothing elastix
outputs raised lncc by up to +0.07–0.08 with no motion. A target-independent metric, the
sharpness of the temporal mean, favoured elastix over elastix + WHOLISTIC. A raw lncc gain from
WHOLISTIC is therefore not evidence of better alignment. The benchmark controls for this (see
[WHOLISTIC selection](#wholistic-selection-refinement--blur-control)), and when the gain turns out
to be blur, the verdict is to **use no WHOLISTIC after elastix**.

---

## Benchmark

`registration/benchmark.py` registers a sample of frames with each method and scores them. It
then selects the best fold-free elastix method (preset or fallback chain), runs the WHOLISTIC sweep
on that method's output, and decides whether a WHOLISTIC variant really improves on it.

### Run it

```bash
cd ~/code/g5ht/g5ht-pipeline
# whole chain on Slurm (preview with --dry-run)
uv run --no-sync python registration/launch_benchmark.py --dataset <dataset_dir>
# subsets
uv run --no-sync python registration/launch_benchmark.py --dataset <dir> --presets baseline ncc_g6_be3 --wh-opts mwarp,fix40 --wh-opts-ondisk
uv run --no-sync python registration/launch_benchmark.py --dataset <dir> --skip-prepare --presets --no-strategies --wh-opts --wh-opts-ondisk mfixed,fix40
```

The launcher submits a dependent job chain:

| Job | Venv / resources | Methods |
|---|---|---|
| `regbench_prep` | pipeline, CPU | `frames` (sample frames) + `existing` (score on-disk `warped`, `registered_elastix`, `registered_finetuned`) |
| `regbench_sweep` | pipeline, CPU array | elastix presets (`--presets`, default `elastix_presets.SWEEP`, incl. `baseline_unit`, `baseline_iso`, `ncc_g6_be3_iso`, `ncc_g6_be3_mask`) + `blur:registered_elastix:<σ>` |
| `regbench_wh` | **wholistic, GPU array** | short continuity sweep `wh:registered_elastix:<opts>` (`--wh-opts-ondisk`) |
| `regbench_strat` | pipeline, CPU array | `hier:@best`, `tmpl:@best`, `@best_iso`, `@best_mask` |
| `regbench_select` | pipeline, CPU | `select`: the production elastix method (presets + simulated fallback chains) → `selected_preset.json` |
| `regbench_blur` | pipeline, CPU array | blur controls on the selection: `blur:@selected:<σ>` |
| `regbench_whsel` | **wholistic, GPU array** | the main WHOLISTIC sweep **on the selection**: `wh:@selected:<opts>` (`--wh-opts`, default `launch_benchmark.WH_OPTS`) |
| `regbench_agg` | pipeline, CPU | `aggregate`: tables, selections, figures, `report.md` |

`@best` resolves to the best selectable *single* elastix preset found by the sweep (only presets
with rows for every frame); the first resolution is frozen in `resolved_best.json`, so all strategy
tasks refine the same preset. `@selected` resolves to `selected_preset.json`, written by `select`
after the sweep and the strategies: the method `reg.py` runs with `auto`, which may be a fallback
chain. The WHOLISTIC sweep and its blur controls run on `@selected`, so they refine exactly what
production refines. `aggregate` re-checks the elastix selection; if it changed since `select`
(new elastix rows), no WHOLISTIC variant can be selected until the WHOLISTIC sweep is re-run.
An `@best...`/`@selected` method whose resolved rows are already complete is skipped (`--force`
reruns it); for example, `@best_iso` may resolve to an `_iso` preset that the sweep already ran. The launcher refuses to
submit WHOLISTIC jobs if `wholistic_registration/.venv` has no CuPy (run `uv sync` there). The
`wh:` tasks themselves fail fast without a GPU (`G5HT_WHOLISTIC_ALLOW_CPU=1` overrides).

Single steps, run as Slurm jobs or inside `srun` (from `g5ht-pipeline/`):

```bash
uv run --no-sync python -m registration.benchmark frames    --dataset <dir>
uv run --no-sync python -m registration.benchmark existing  --dataset <dir>
uv run --no-sync python -m registration.benchmark run       --dataset <dir> --method ncc_g6_be3 --threads 8 [--limit 2]
uv run --no-sync python -m registration.benchmark run       --dataset <dir> --method blur:ncc_g6_be3:0.75
uv run --no-sync --project ../wholistic_registration python -m registration.benchmark run --dataset <dir> --method wh:ncc_g6_be3:mwarp,fix40   # GPU node
uv run --no-sync python -m registration.benchmark select    --dataset <dir>
uv run --no-sync --project ../wholistic_registration python -m registration.benchmark run --dataset <dir> --method 'wh:@selected:mfixed,sp0.2,fix40'   # GPU node
uv run --no-sync python -m registration.benchmark aggregate --dataset <dir>
```

### Method names

* `<preset>`: an elastix preset (table above, including `_iso` / `_mask`).
* `fb:p1>p2>...`: a fallback chain. `select`/`aggregate` simulate it from the presets' rows
  (`--fallback-chains`, default `elastix_presets.FALLBACK_CHAINS`) exactly as `reg.py` runs it
  (`adaptive.register_with_fallback`): the presets in order, then `ncc_g16_be0` and `affine_only`;
  the first result that does not fold and raises local NCC over the `warped` input is used. On
  worm001 the simulated per-frame choice matched production on all 18 benchmark frames.
* `hier:<preset>`: posture-cluster warm start. Cluster medoids are registered first, and each
  member starts from its medoid's transform.
* `tmpl:<preset>`: register to the leave-one-out median of `<preset>`'s results instead of the
  single fixed frame.
* `wh:<source>:<opts>`: WHOLISTIC on `<source>`'s registered volumes. `<source>` is an elastix
  preset, a fallback chain (`wh:fb:p1>p2:<opts>`) or an on-disk directory such as `registered_elastix`. `opts` are comma-separated, and
  unspecified ones take `legacy` values:
  * `sp<f>` smooth penalty, `zr<f>` z ratio, `L<n>` pyramid layers, `it<n>` iterations,
    `r<n>` patch radius, `mr<f>` max motion update;
  * moving mask: `mown`, `mfixed`, or `mwarp` (the source's warped mask);
  * `fix<n>` fold-repair rounds.

  `wholistic_g5ht.options_from_bench` parses them, so the benchmark and production share one grammar.
* `blur:<source>:<σ>`: `<source>`'s volumes Gaussian-smoothed by σ px in-plane (the same µm in z).
  This is the **blur-only control** for WHOLISTIC: no motion, just blur.
* `@best`, `@best_iso`, `@best_mask`: the best single elastix preset and its flavors.
* `@selected`: the production elastix selection (`selected_preset.json`, written by `select`).

### Frames and metrics

* **Frames**: 12 spread over the recording plus the 6 hardest postures (largest anterior
  tangent-angle difference from the fixed frame). Frames within 5 volumes of the fixed frame are
  skipped.
* **Metrics** (RFP, inside the eroded fixed worm mask):
  * global NCC, NMI, 3D SSIM, edge (gradient) NCC, foreground Dice;
  * **local NCC** (3 × 9 × 9 voxel window = 3.2 µm cube): mean, worst decile (`lncc_p10`), and
    fraction < 0.5;
  * **`lncc_s`**: blur-fair local NCC. Both images are first smoothed by the same Gaussian
    (σ ≈ 0.36 µm), which removes most of the advantage resampling blur gives;
  * `sharpness`: normalized gradient energy;
  * mask obedience:
    * **`rfp_outside`**: fraction of bright RFP lying outside the dilated fixed mask;
    * **`mask_dice`**: the moving mask carried through the registration vs the fixed mask;
  * deformation: Jacobian folding fraction (det J ≤ 0), log-det-J std, displacement p99;
  * runtime.

  Population metrics: temporal-mean template sharpness, temporal CV.

### elastix selection

* score = `lncc_mean + 0.5 · lncc_p10 + 0.5 · edge_ncc`.
* A method that folds on > 0.01% of worm voxels in any frame is ineligible.
* Eligible methods within 0.01 of the top score count as tied, and the fastest wins.
* Candidates are the methods `reg.py` can run: presets (incl. `_iso`/`_mask`) and fallback chains.
  `baseline_unit` and `affine_only` are never selected, and `hier:`/`tmpl:` are reported only.

### WHOLISTIC selection: refinement + blur control

`aggregate` writes `refinement_vs_source.csv`: one row per `wh:` and `blur:` method, compared
frame by frame with its source.

* `d_<metric>` = mean change vs the source, for lncc, lncc_p10, edge_ncc, lncc_s, ncc,
  rfp_outside and mask_dice. Also `d_template_sharpness`.
* `sharp_ratio` = output sharpness / source sharpness (< 1 means blurrier).
* `blur_gain`: the lncc gain that blurring the source alone gives at the variant's own
  `sharp_ratio`, interpolated from that source's `blur:` rows.
* **`lncc_gain_vs_blur`** = `d_lncc_mean − blur_gain`, i.e. the part of the gain that is not blur.

A variant is **eligible only if all of these hold**:
* it never folds;
* `d_lncc_s > 0.01`;
* `lncc_gain_vs_blur > 0`;
* `template_vs_blur > 0`: the temporal-mean template is sharper than with the same amount of blur alone (blur by itself blurs the template, so the raw change would count the resampling blur twice);
* `d_rfp_outside ≤ 0.005`.

Only variants run on the selected elastix method (`wh:@selected:...`) can be selected; variants on
other sources (e.g. the on-disk `registered_elastix`) are ranked for the report with `why_not`
"other source". If none was run on the selection, the verdict is `"none"`. Among the
eligible variants, the highest `d_lncc_s` wins; ties within 0.01 go to the fastest. If none
qualifies, `selected_wholistic.json` gets `"best_preset": "none"` and a `reason`. The report then
prints e.g. *"WHOLISTIC verdict: do not use WHOLISTIC. WHOLISTIC raises lncc only through blur
…"*, and `--preset auto` skips WHOLISTIC.

### Outputs

`<repo>/registration_evaluation_outputs/<dataset>/`:

| File | Content |
|---|---|
| `frames.json`, `showcase_frames.json` | benchmark frames; the hardest and median frames shown in figures |
| `rows/<method>.csv` | one row per frame: metrics, runtime, `source` (wh:/blur:), backend (`gpu`/`cpu` for `wh:`) |
| `summary.csv` | per-method means + temporal metrics |
| `preset_ranking.csv`, `selected_preset.json` | elastix ranking and selection (read by `reg.py ... auto`) |
| `refinement_vs_source.csv` | WHOLISTIC and blur controls vs their source (paired deltas, blur-matched gain) |
| `wholistic_ranking.csv`, `selected_wholistic.json` | WHOLISTIC eligibility (`why_not`) and selection or `"none"` + `reason` (read by `wholistic_g5ht.py --preset auto`) |
| `mask_looseness.csv` | per frame: mask area, worm-signal area, signal outside the mask, mask without signal |
| `report.md` | tables + verdicts |
| `figures/` | metric box plots, paired local-NCC improvement, `mask_looseness.png`, and per showcase frame: multi-planar views, overlays with the fixed-mask contour, residual / local-NCC maps, deformation grids + Jacobian maps |
| `logs/` | Slurm logs and method manifests |

Registered volumes, warped masks and deformation fields go to the cache (`--cache`, default
`~/orcd/scratch/g5ht_regcache/<dataset>/{vols,masks,deform}/`), never into the dataset directory.
If `warped/` was deleted, the benchmark regenerates the needed volumes there with exactly
`warp.py`'s transform.

---

## Masks and "the registration does not obey the mask"

The worm masks are 2D: `dilated.tif` is warped into `masks/<i>.tif` and broadcast through all z.
They affect registration only weakly:

* **elastix** uses them only to restrict where the metric is sampled. Nothing penalizes moving
  signal outside the worm, and a loose mask lets background texture drive the fit.
* **WHOLISTIC** `legacy` used each frame's *pre-elastix* mask on post-elastix input, which is the
  wrong frame.

What the package provides:
* **Diagnostics**:
  * `rfp_outside` and `mask_dice` for every method;
  * the mask-looseness table and figure (how much worm signal lies outside each mask, and how much
    of the mask is empty);
  * the fixed-mask contour on the overlay figures.
* **`_mask` elastix presets**: align the mask outlines first.
* **WHOLISTIC `warped-mask` / `mwarp`**: use the frame's own mask moved by elastix.

The benchmark reports whether each of these helps.

---

## Benchmark status

**`date-20251028_..._worm001`** (18 frames: 12 spread + 6 hardest postures; voxel 0.36 × 0.36 × 1.08 µm;
completed 2026-10-02). Full tables: `registration_evaluation_outputs/<dataset>/report.md`.

### elastix

| method | lncc | p10 | lncc_s | template sharpness | folds | s / volume (8 threads) |
|---|---|---|---|---|---|---|
| old production (`registered_elastix` = `baseline_unit`, unit spacing) | 0.408 | 0.040 | 0.659 | 0.54 | 0 | 36–44 |
| `baseline` (same recipe, physical voxel size) | 0.436 | 0.071 | 0.691 | 0.60 | 0 | 54 |
| **`fb:ncc_g4_be0>ncc_g6_be0>ncc_g10_be0`** (auto-selected) | **0.507** | **0.150** | **0.782** | **0.75** | ≤0.01% | 74 |
| `fb:ncc_g4_be0_xfast>ncc_g6_be0_xfast>ncc_g10_be0_xfast` (fast) | 0.494 | 0.133 | 0.767 | 0.71 | 0 | **19.5** |
| `fb:ncc_g6_be0_xfast>ncc_g10_be0_xfast` (fastest good) | 0.482 | 0.116 | – | – | 0 | 9.6 |
| `ncc_g6_be1` (best single preset = `@best`) | 0.496 | 0.133 | 0.771 | 0.76 | 0 | 128 |

* Using the physical voxel size alone improves the old recipe (+0.03 lncc). NCC, one multi-level
  B-spline and a fine-grid fallback chain give +24% lncc and +40% template sharpness.
* The fast `_xfast` chain keeps most of that (−0.013 lncc) at ~4× less runtime. Use it with
  `launch_register.py --reg-preset 'ncc_g4_be0_xfast>ncc_g6_be0_xfast>ncc_g10_be0_xfast'` when
  throughput matters.
* **`_iso`** (z upsampled to isotropic) brings no gain (`ncc_g6_be1_iso` 0.495 vs 0.496;
  `baseline_iso` +0.002), consistent with the earlier `ndi.zoom` experience.
* **`_mask`** (mask-alignment stage first) is worse (0.480), folds, and is 2× slower.
  **`hier:`** folds; **`tmpl:`** is worse (0.483).
* Mattes MI (`mi_g6_be0`) folds on 5% of voxels in some frame; NCC is the right metric.

### WHOLISTIC on top of elastix (`ncc_g6_be1`), blur-controlled

> **Stale (2026-10-05):** this sweep ran on `ncc_g6_be1`, the best *single* preset, but production
> elastix (`auto`) runs the selected chain `fb:ncc_g4_be0>ncc_g6_be0>ncc_g10_be0`. The benchmark now
> sweeps WHOLISTIC on the selected method (`@selected`); re-run `launch_benchmark.py` for worm001
> before using `--preset auto` (it refuses the stale selection).

| variant | Δlncc | Δlncc_s | lncc gain beyond blur | template vs equal blur | folds (worst frame) |
|---|---|---|---|---|---|
| blur only, σ = 0.75 px (control) | +0.058 | +0.009 | – | – | 0 |
| legacy (`wh:…:`) | +0.118 | +0.093 | +0.048 | +0.051 | **7.9%** |
| `mfixed,fix40` (old `recommended`) | +0.104 | +0.077 | +0.041 | +0.035 | 0.0104% (at tolerance) |
| **`mfixed,sp0.2,fix40`** (selected = new `recommended`) | +0.096 | +0.073 | **+0.034** | **+0.036** | 0.004% |
| `mwarp` (elastix-warped mask) | +0.110 | +0.086 | +0.067 | +0.061 | 6.0% |
| `mwarp,fix40` | +0.097 | +0.068 | +0.054 | +0.040 | 0.0105% (at tolerance) |

* **Verdict: keep WHOLISTIC after elastix.** Blur explains about 60% of its raw lncc gain, but every
  variant still beats a blurred copy of its elastix input at the same sharpness, on local NCC, on
  blur-fair `lncc_s` and on temporal-template sharpness. That is real alignment. `--preset auto` uses
  `mfixed,sp0.2,fix40`.
* The template criterion compares against blur at matched sharpness. Blur alone lowers template
  sharpness (−0.07 at σ = 0.75), so the raw "template not blurrier" test would count the resampling
  blur twice. An earlier version of this report used the raw test and said "no WHOLISTIC".
* **`mwarp`** has the least blur (sharp_ratio 0.92 vs 0.85) and the largest gain beyond blur, but it
  needs a regularized repair. `mwarp,sp0.2,fix40` (now in `WH_OPTS`) is the next variant to test.
* WHOLISTIC runtime: ~8–15 s per volume on a GPU, ~80 s on 16 CPU cores.

### Masks

The worm masks are loose: about 66% of the mask area has no worm signal (Otsu on the z-max RFP), and
almost no signal lies outside the mask. `rfp_outside` (~0.008) and `mask_dice` (~0.93) therefore
barely separate methods, and the masks constrain elastix only weakly. Tighter (less dilated) masks
are the likely fix for "the registration does not obey the mask". The `_mask` preset does not help.

The archived 0.77 µm results (`archive_wrong_voxel_size_0.77um/`) are superseded.
Run `launch_benchmark.py` for each new kind of recording, then use `--reg-preset auto` / `--preset auto`.

---

## Module map

| Module | Purpose |
|---|---|
| `data.py` | dataset paths, voxel size, fixed/moving loading, on-the-fly `warped/` regeneration, posture difficulty, frame sampling |
| `elastix_presets.py` | preset grammar (`parse_preset`, `validate_preset`), `_iso`/`_mask` flavors, `SWEEP`, `FALLBACK_CHAINS`, `.txt` export |
| `elastix_register.py` | `register_volume` (any preset, warm start, isotropic estimation, mask stage, Jacobian + displacement, warped moving mask), `apply_transform` |
| `wholistic_bridge.py` | WHOLISTIC through `wholistic_g5ht`'s own functions, returning the motion field (and the mask carried through it); GPU check |
| `metrics.py` | the metrics above, incl. `blur_fair_lncc`, `mask_metrics`, `mask_looseness`, `blur_volume` |
| `adaptive.py` | `select_preset`, `paired_table` + `select_wholistic` (refinement vs source, blur control), `register_with_fallback` (per-volume QC chain), `simulate_fallback`, selection I/O |
| `hierarchical.py` | posture-cluster warm start, median template |
| `diagnostics.py` | figures |
| `benchmark.py`, `launch_benchmark.py`, `submit_benchmark.sh` | CLI and Slurm chain |

**Threads.** elastix uses `--threads` / `$SLURM_CPUS_PER_TASK` (default 4) for ITK's global pool and
`MaximumNumberOfThreads`. Do not pass `number_of_threads=` to `itk.elastix_registration_method`:
it segfaults with B-spline transforms in itk-elastix 5.4.5.
