"""Robust process-pool execution over volume indices (watchdog against wedged NFS/ITK workers)."""
from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import sys
import time

import tqdm


def cpu_count():
    """CPUs available to this task: ``$SLURM_CPUS_PER_TASK`` or all cores."""
    return int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)


def memory_limit_gb():
    """Memory granted to this Slurm task in GB (``--mem`` or ``--mem-per-cpu``), or None outside Slurm."""
    per_node = os.environ.get("SLURM_MEM_PER_NODE")
    if per_node:
        return int(per_node) / 1024
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    if per_cpu:
        return int(per_cpu) * cpu_count() / 1024
    return None


def memory_limited_workers(n_workers, per_worker_gb, reserve_gb=3.0, label="workers"):
    """Cap ``n_workers`` so ``n_workers * per_worker_gb`` fits the job's memory (minus ``reserve_gb``
    for the parent process and page cache). Without a known limit ``n_workers`` is returned as is.

    Asking for more workers than the memory allows does not just slow a step down: the cgroup
    OOM-killer SIGKILLs workers, the pool breaks and no frame ever finishes.
    """
    limit = memory_limit_gb()
    if limit is None or per_worker_gb <= 0:
        return n_workers
    fit = max(1, int((limit - reserve_gb) // per_worker_gb))
    if fit < n_workers:
        print(f"[memory] {label}: {n_workers} -> {fit} workers (~{per_worker_gb:.1f} GB each, "
              f"{limit:.0f} GB job limit); raise --mem to use every CPU", flush=True)
        return fit
    return n_workers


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
        worker_died = False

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
                            stalled = worker_died = True
                        except Exception as e:
                            # Genuine per-frame error; leave it for a retry
                            # (its output won't exist, so it will be re-run).
                            print(f"[run_parallel_frames] frame {idx} failed: "
                                  f"{type(e).__name__}: {e}", flush=True)
                    pbar.n = len(done_indices)
                    pbar.refresh()
                    if worker_died:
                        # A worker killed from outside is almost always the Slurm
                        # cgroup OOM-killer. Retrying at the same width just gets
                        # killed again, so halve the pool each time.
                        fewer = max(1, n_workers // 2)
                        print(f"[run_parallel_frames] worker died (killed, most "
                              f"likely out of memory: check `sacct -j $SLURM_JOB_ID` "
                              f"for OUT_OF_MEMORY); rebuilding pool with {fewer} "
                              f"instead of {n_workers} workers", flush=True)
                        n_workers = fewer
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
