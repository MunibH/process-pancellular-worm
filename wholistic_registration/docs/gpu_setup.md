# GPU acceleration (CuPy) for `pipeline_g5ht.py`

The registration pipeline (`pipeline_g5ht.py` and the `wholistic_registration`
core) is GPU-accelerated through **CuPy**. GPU support is now **enabled by
default**: `cupy-cuda12x[ctk]` is a regular dependency in `pyproject.toml`, so a
normal `uv sync` / `uv run` installs and keeps it. If CuPy cannot reach a CUDA
device the code in `src/wholistic_registration/utils/__init__.py` transparently
falls back to NumPy (CPU) — no error, just slower.

## Normal setup (GPU by default)

From the `wholistic_registration` project root (where `pyproject.toml` lives):

```bash
# 1. Confirm a GPU + driver are visible on the machine/node.
nvidia-smi

# 2. Create / update the environment. This installs CuPy + the bundled CUDA
#    toolkit libraries automatically because they are default dependencies.
uv sync
```

That's it — there is no separate `--extra gpu` step anymore.

> If you ever need a clean rebuild (e.g. the venv got into a weird state), wipe
> and re-create it:
>
> ```bash
> rm -rf .venv
> uv lock
> uv sync
> ```

## Why `uv run` used to wipe the environment

CuPy was previously declared only as an **optional** extra (`gpu = [...]`).
`uv run` always synchronizes the venv to the **default** dependency set before
executing, so it would *uninstall* anything not in the default set — including a
manually `uv pip install`-ed CuPy. Moving CuPy into the main `dependencies`
list fixes this: `uv run` now sees CuPy as part of the locked default set and
leaves it in place.

**Takeaway:** install GPU deps by editing `pyproject.toml` + `uv lock` + `uv
sync`, **not** with `uv pip install` (that gets reverted on the next `uv run`).

## Verify the GPU is actually being used

```bash
uv run python -c "
import cupy as cp
a = cp.arange(1_000_000, dtype=cp.float32)
print('GPU compute OK, sum =', float((a*2+1).sum()))
print('device cc:', cp.cuda.Device(0).compute_capability)
from wholistic_registration.utils import CUPY_AVAILABLE
print('CUPY_AVAILABLE:', CUPY_AVAILABLE)
"
```

Expected output ends with `CUPY_AVAILABLE: True`. If it prints `False`, the
pipeline is running on CPU. A plain `uv run` should produce **no** "Removed
.../Installed ..." lines — if it does, the lockfile is out of sync (`uv lock`).

You can also watch utilization while the pipeline runs:

```bash
nvidia-smi -l 1          # refresh every second; look for a python process using GPU memory
```

## Running the pipeline on the GPU

```bash
uv run python pipeline_g5ht.py --dataset <DATASET_DIR> --gpu 0
```

`--gpu 0` selects CUDA device 0. On a shared/multi-GPU node you can also pin a
device with the environment variable:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python pipeline_g5ht.py --dataset <DATASET_DIR>
```

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `uv run` prints "Removed/Installed ..." every time | env out of sync with lockfile | `uv lock && uv sync` once; never `uv pip install` GPU deps |
| `ModuleNotFoundError: No module named 'cupy'` | env not synced after pulling changes | `uv sync` |
| `RuntimeError: Failed to find CUDA headers` | CuPy installed without toolkit headers | ensure the dep is `cupy-cuda12x[ctk]` (the `[ctk]` extra), then `uv sync` |
| `CUDARuntimeError` / no device | wrong CUDA wheel for the GPU, or no GPU on the node | match `cupy-cudaXYx` to the driver's CUDA version; request a GPU node |
| `CUPY_AVAILABLE: False` but no error | silent NumPy fallback | run the verification snippet above to find the underlying cause |

## Switching CUDA major version / CPU-only hosts

- **CUDA 11 GPUs:** change the dependency in `pyproject.toml` from
  `cupy-cuda12x[ctk]>=13` to `cupy-cuda11x[ctk]>=13`, then `uv lock && uv sync`.
- **CPU-only host:** the package still imports (NumPy fallback). The CuPy wheel
  is large; if you truly need a CPU-only install you can temporarily remove the
  `cupy-cuda12x[ctk]` line and re-lock, but the default is GPU-enabled.

## Notes for this hardware

- Tested node GPU: **NVIDIA RTX PRO 6000 Blackwell** (compute capability
  `sm_120`), driver `590.48.01`, CUDA runtime `12.9`.
- Blackwell (`sm_120`) requires a recent CuPy (>= 13; this setup uses
  `cupy-cuda12x==14.1.1`) built against CUDA 12.8+. Older CuPy releases will not
  generate code for `sm_120`.
- No system CUDA toolkit / `nvcc` is required — the `[ctk]` extra provides the
  headers and libraries via pip wheels.
