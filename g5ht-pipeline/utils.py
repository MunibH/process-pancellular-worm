"""Core I/O, nd2 metadata, parallelism and dataset-registry helpers for the g5ht pipeline.

Re-exports ``parse_datasets``/``get_output_dir`` and the ``DATASETS_TXT``/``NOISE_TIF``
paths from :mod:`g5ht_common` so notebooks can keep using ``utils.parse_datasets(...)``.
"""

from nd2reader import ND2Reader
import numpy as np
import os
import os.path as osp
import psutil
import sys
import tifffile
import time
import warnings; warnings.filterwarnings('ignore', category=UserWarning, module='itk')

# Shared, stdlib-only helpers live in <repo>/g5ht_common (see the top-level README).
_REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from g5ht_common.datasets import get_output_dir, parse_datasets  # noqa: E402,F401  (re-exported)
from g5ht_common.paths import DATASETS_TXT, NOISE_TIF  # noqa: E402,F401  (re-exported)

import concurrent.futures
import multiprocessing as mp
import tqdm

# plotting utils in plot_utils.py


def _terminate_executor_workers(ex):
    """Forcibly kill all worker processes of a ProcessPoolExecutor.

    Used when a worker is wedged in an uninterruptible native call (e.g. a
    stalled NFS/Lustre I/O syscall inside ITK/tifffile) that neither raises
    nor dies on its own. `ex._processes` is a CPython-internal dict
    {pid: Process} that is stable across 3.8-3.12.
    """
    procs = list(getattr(ex, "_processes", {}).values())
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.join(2)
        except Exception:
            pass
        try:
            if p.is_alive():
                p.kill()
        except Exception:
            pass


def run_parallel_frames(indices, worker_fn, n_workers, desc='frames',
                        stall_timeout=None, poll_interval=15.0,
                        max_tasks_per_child=25, max_retries=3):
    """Run `worker_fn(index)` for every index, robust to wedged/dead workers.

    The previous multiprocessing.Pool.imap_unordered (and a naive
    as_completed) pattern deadlocks whenever a worker stops making progress:
      * Slurm-cgroup OOM SIGKILL or an ITK segfault -> worker dies silently.
      * A stalled networked-filesystem I/O syscall (very common with many
        concurrent readers/writers on /orcd/data) -> worker is alive but
        wedged forever in uninterruptible native code, so it never completes
        and never raises.

    This implementation uses a watchdog instead of trusting the pool:
      - We poll `concurrent.futures.wait(..., FIRST_COMPLETED, timeout=...)`
        and track the wall-clock time of the last completion.
      - If no frame completes for `stall_timeout` seconds, we declare the pool
        wedged, FORCIBLY terminate its workers, and rebuild a fresh pool to
        retry only the frames that haven't finished (up to `max_retries`).
      - `worker_fn` must itself skip frames whose output already exists, so
        retries (and job resubmits) only redo the missing/wedged frames and
        never duplicate work.
      - `max_tasks_per_child` recycles workers to cap ITK memory leaks
        (Python >= 3.11; silently ignored otherwise).

    `worker_fn` takes a single `index` arg (bind the rest with
    functools.partial). Stalls/failures are logged but never abort the stage;
    after `max_retries` the remaining frames are reported and left for the
    next job submission to pick up.

    `stall_timeout` defaults to env G5HT_STALL_TIMEOUT or 300 s.
    """
    if stall_timeout is None:
        env = os.environ.get("G5HT_STALL_TIMEOUT")
        stall_timeout = float(env) if env else 300.0

    total = len(indices)
    done_indices = set()
    pending = list(indices)

    pbar = tqdm.tqdm(total=total, desc=desc, file=sys.stdout,
                     mininterval=1.0, smoothing=0.1)

    attempt = 0
    while pending and attempt <= max_retries:
        attempt += 1
        if attempt > 1:
            print(f"[run_parallel_frames] {desc}: retry attempt {attempt} "
                  f"for {len(pending)} unfinished frame(s)", flush=True)

        # 'spawn' avoids fork-related deadlocks with ITK / OpenMP on Linux.
        ctx = mp.get_context('spawn')
        kwargs = dict(max_workers=n_workers, mp_context=ctx)
        if sys.version_info >= (3, 11):
            kwargs['max_tasks_per_child'] = max_tasks_per_child

        ex = concurrent.futures.ProcessPoolExecutor(**kwargs)
        futures = {ex.submit(worker_fn, i): i for i in pending}
        not_done = set(futures)
        last_progress = time.monotonic()
        stalled = False

        try:
            while not_done:
                done, not_done = concurrent.futures.wait(
                    not_done, timeout=poll_interval,
                    return_when=concurrent.futures.FIRST_COMPLETED)

                if done:
                    last_progress = time.monotonic()
                    for fut in done:
                        idx = futures[fut]
                        try:
                            fut.result()
                            done_indices.add(idx)
                        except concurrent.futures.process.BrokenProcessPool:
                            # A worker died; the whole pool is now broken.
                            # Leave idx unfinished and rebuild the pool.
                            stalled = True
                        except Exception as e:
                            # Genuine per-frame error; leave it for a retry
                            # (its output won't exist, so it will be re-run).
                            print(f"[run_parallel_frames] frame {idx} failed: "
                                  f"{type(e).__name__}: {e}", flush=True)
                    pbar.n = len(done_indices)
                    pbar.refresh()
                    if stalled:
                        print("[run_parallel_frames] worker died; rebuilding "
                              "pool for remaining frames", flush=True)
                        break
                else:
                    # No completion this interval — check the watchdog.
                    if time.monotonic() - last_progress > stall_timeout:
                        stalled = True
                        print(f"[run_parallel_frames] STALL: no progress for "
                              f">{stall_timeout:.0f}s with "
                              f"{len(not_done)} frame(s) in flight; killing "
                              f"wedged workers and retrying", flush=True)
                        break
        finally:
            if stalled:
                _terminate_executor_workers(ex)
            # cancel_futures (py>=3.9) drops queued-but-unstarted work fast.
            try:
                ex.shutdown(wait=not stalled, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=not stalled)

        pending = [i for i in pending if i not in done_indices]

    pbar.n = len(done_indices)
    pbar.refresh()
    pbar.close()

    failed = total - len(done_indices)
    print(f"[run_parallel_frames] {desc}: {len(done_indices)} ok, "
          f"{failed} unfinished after {attempt} attempt(s)", flush=True)
    if failed:
        print(f"[run_parallel_frames] {desc}: {failed} frame(s) still "
              f"unfinished; resubmit the job to resume (already-done frames "
              f"are skipped).", flush=True)

# utils for loading and preprocessing data

def get_noise_stack(noise_path, stack_length=41):
    """Load the camera noise image and tile it into a per-slice noise stack.

    Args:
        noise_path (str | os.PathLike): path to the noise tif (see ``NOISE_TIF``).
        stack_length (int): number of z-slices per volume.

    Returns:
        np.ndarray: float32 array of shape (stack_length, *noise.shape).
    """
    noise_tif = tifffile.imread(noise_path)
    noise_stack = np.stack([noise_tif] * stack_length, axis=0).astype(np.float32)
    return noise_stack

def get_range_from_nd2(input_nd2, stack_length=41):
    """Returns a range object containing valid stack indices from the ND2 file."""
    with ND2Reader(input_nd2) as f:
        num_frames = (f.metadata['num_frames'] // stack_length)
        height = f.metadata['height']
        width = f.metadata['width']
        num_channels = len(f.metadata['channels'])
    return num_frames, height, width, num_channels

def get_stack_from_nd2(input_nd2, index, noise_stack, stack_shape=(41, 2, 512, 512), trim=2, denoise=True, make_third_channel=False):
    """Extracts and preprocesses a specific stack from the ND2 file, returns float32 array with trimmed z-slices.
    
    Arguments:
    make_third_channel: bool, add a third color channel of zeros so images can be plotted using matplotlib
    """
    stack = np.zeros(stack_shape, np.float32)
    frame_indices = np.arange(stack_shape[0] * index, stack_shape[0] * (index + 1))
    with ND2Reader(input_nd2) as f:
        for i, frame in enumerate(frame_indices):
            stack[i] = f.get_frame_2D(0, frame), f.get_frame_2D(1, frame)
    if denoise:
        denoised = np.clip(stack - noise_stack, 0, 4095)
    else:
        denoised = np.clip(stack, 0, 4095)

    if make_third_channel:
        new_channel = np.full(denoised[:, :1, :, :].shape, 0)
        denoised = np.concatenate([denoised, new_channel], axis=1)

    return denoised[:-trim] if trim else denoised   # [:-0] would be empty

def get_stack_z_coordinates(input_nd2, index, stack_shape=(41, 2, 512, 512), trim=2):
    # NOT COMPLETED
    """get piezo z-coordinates. in Albert's g5-ht recordings each z step is 1.08 um and pixels are 0.36 x 0.36 um (voxel 0.36 x 0.36 x 1.08 um, see g5ht_common/imaging.py)
    The zstep value can be different in Munib's recordings"""
    stack = np.zeros(stack_shape, np.float32)
    frame_indices = np.arange(stack_shape[0] * index, stack_shape[0] * (index + 1))
    with ND2Reader(input_nd2) as f:
        zcoords = f.metadata['z_positions'][frame_indices]
        zstep = f.metadata['z_step_size']
    zcoords_um = (zcoords - np.min(zcoords)) / zstep * 0.36
    # zcoords_um = zcoords_um[:-trim]
    return zcoords, zcoords_um

def get_beads_alignment_file(input_nd2):
    """get beads alignment file"""
    out_dir = os.path.splitext(input_nd2)[0]
    # check if beads file exists
    beads_file = os.path.join(out_dir+'_chan_alignment.nd2')
    if not os.path.exists(beads_file):
        return None
    else:
        return beads_file
    
def make_mip_rgb(stack):
    """Max-project z-stack and map GFP/RFP channels to green/red."""
    gfp, rfp = np.max(stack, axis=0)
    rgb = np.zeros((*rfp.shape, 3), np.uint8)
    rgb[..., 0] = np.clip(rfp / 500, 0, 1) * 255
    rgb[..., 1] = np.clip(gfp / 200, 0, 1) * 255
    return rgb


def get_optimal_cpu_count(cap=16, buffer_ratio=0.5):
    """
    Calculates the number of CPUs to use based on current system load.
    
    Args:
        cap (int): The absolute maximum number of cores to use.
        buffer_ratio (float): The fraction of available cores to claim (0.5 = 50%).
        
    Returns:
        int: Number of CPUs to utilize.
    """
    # detect total logical cores
    total_cpus = os.cpu_count() or 1
    
    # sample system usage over 1 second
    # A higher interval is more accurate but makes the function slower.
    usage_pct = psutil.cpu_percent(interval=1)
    
    # calculate "free" core equivalents
    busy_cpus = (usage_pct / 100) * total_cpus
    available_cpus = max(0, total_cpus - busy_cpus)
    
    # apply your logic: half of available, capped at 'cap'
    # we use max(1, ...) to ensure we always return at least one thread.
    n_cpus = max(1, int(available_cpus * buffer_ratio))
    final_count = min(n_cpus, cap)
    
    print(f"System Load: {usage_pct}% | Available: {available_cpus:.2f} | Allocating: {final_count}")
    
    return final_count