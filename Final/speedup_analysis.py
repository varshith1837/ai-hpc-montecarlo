"""
Speedup Analysis — Final Review
==================================
Benchmarks multiprocessing × OpenMP scaling.
Computes Amdahl's Law theoretical vs actual speedup.
"""

import os
import time
import numpy as np
from multiprocessing import Pool
from monte_carlo_hpc import monte_carlo_integrate
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, OMP_NUM_THREADS,
    SPEEDUP_WORKER_COUNTS, SPEEDUP_THREAD_COUNTS,
    SPEEDUP_SIMULATIONS, SAVE_DIR, SPEEDUP_FILE, DEFAULT_DIM,
)


def _timed_simulation(args):
    """Single simulation for benchmarking."""
    sim_id, seed, total_samples, batch_size, num_threads, dim, use_omp = args
    start = time.time()
    monte_carlo_integrate(
        total_samples=total_samples, batch_size=batch_size,
        seed=seed, num_threads=num_threads, dimensions=dim,
        use_openmp=use_omp,
    )
    return time.time() - start


def run_speedup_analysis(
    save_dir: str = SAVE_DIR,
    n_simulations: int = SPEEDUP_SIMULATIONS,
    worker_counts: list = None,
    thread_counts: list = None,
    verbose: bool = True,
) -> dict:
    """
    Benchmark multiprocessing + OpenMP scaling.
    Tests different combinations of workers × threads.
    Computes actual speedup and Amdahl's Law estimates.
    """
    if worker_counts is None:
        worker_counts = SPEEDUP_WORKER_COUNTS
    if thread_counts is None:
        thread_counts = SPEEDUP_THREAD_COUNTS

    os.makedirs(save_dir, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("  SPEEDUP ANALYSIS (Multiprocessing × OpenMP)")
        print("=" * 60)
        print(f"  Simulations:  {n_simulations}")
        print(f"  Workers:      {worker_counts}")
        print(f"  Threads:      {thread_counts}")
        print()

    results = {
        'worker_counts': worker_counts,
        'thread_counts': thread_counts,
        'timings': {},
    }

    # Baseline: 1 worker, 1 thread (sequential)
    if verbose:
        print("  Running baseline (1 worker, 1 thread)...")
    args_list = [
        (i, i * 7 + 13, TOTAL_SAMPLES, BATCH_SIZE, 1, DEFAULT_DIM, True)
        for i in range(n_simulations)
    ]

    start = time.time()
    for args in args_list:
        _timed_simulation(args)
    baseline_time = time.time() - start
    results['baseline_time'] = baseline_time
    if verbose:
        print(f"  Baseline: {baseline_time:.2f}s\n")

    # Test different combinations
    speedup_matrix = np.zeros((len(worker_counts), len(thread_counts)))
    time_matrix = np.zeros((len(worker_counts), len(thread_counts)))

    for wi, n_workers in enumerate(worker_counts):
        for ti, n_threads in enumerate(thread_counts):
            if verbose:
                print(f"  Testing {n_workers} workers × {n_threads} threads...")

            args_list = [
                (i, i * 7 + 13, TOTAL_SAMPLES, BATCH_SIZE, n_threads, DEFAULT_DIM, True)
                for i in range(n_simulations)
            ]

            start = time.time()
            if n_workers > 1:
                with Pool(processes=n_workers) as pool:
                    pool.map(_timed_simulation, args_list)
            else:
                for args in args_list:
                    _timed_simulation(args)
            elapsed = time.time() - start

            speedup = baseline_time / elapsed
            time_matrix[wi, ti] = elapsed
            speedup_matrix[wi, ti] = speedup

            if verbose:
                print(f"    Time: {elapsed:.2f}s, Speedup: {speedup:.2f}x\n")

    results['time_matrix'] = time_matrix
    results['speedup_matrix'] = speedup_matrix

    # Amdahl's Law estimation
    # Find best single-thread multi-worker speedup to estimate P
    if len(worker_counts) > 1:
        # Use speedup with max workers, 1 thread to estimate parallel fraction
        max_w_idx = len(worker_counts) - 1
        S_measured = speedup_matrix[max_w_idx, 0]  # max workers, 1 thread
        N_proc = worker_counts[max_w_idx]
        # S = 1 / ((1-P) + P/N) → P = (1 - 1/S) / (1 - 1/N)
        if S_measured > 1 and N_proc > 1:
            P = (1 - 1 / S_measured) / (1 - 1 / N_proc)
            P = min(P, 0.99)  # Cap at 99%
        else:
            P = 0.8  # Default estimate
    else:
        P = 0.8

    results['parallel_fraction'] = P

    # Compute theoretical speedup for each config
    theoretical_speedup = np.zeros_like(speedup_matrix)
    for wi, n_w in enumerate(worker_counts):
        for ti, n_t in enumerate(thread_counts):
            total_parallelism = n_w * n_t
            theoretical_speedup[wi, ti] = 1.0 / ((1 - P) + P / total_parallelism)

    results['theoretical_speedup'] = theoretical_speedup

    # Save results
    save_data = {
        'baseline_time': baseline_time,
        'time_matrix': time_matrix,
        'speedup_matrix': speedup_matrix,
        'theoretical_speedup': theoretical_speedup,
        'worker_counts': np.array(worker_counts),
        'thread_counts': np.array(thread_counts),
        'parallel_fraction': P,
    }
    np.savez(os.path.join(save_dir, SPEEDUP_FILE), **save_data)

    if verbose:
        print("=" * 60)
        print("  SPEEDUP SUMMARY")
        print("=" * 60)
        print(f"\n  Estimated parallel fraction (P): {P:.4f}")
        print(f"\n  {'Workers×Threads':>16s} | {'Actual':>8s} | {'Amdahl':>8s} | {'Efficiency':>10s}")
        print("  " + "-" * 50)
        for wi, n_w in enumerate(worker_counts):
            for ti, n_t in enumerate(thread_counts):
                total = n_w * n_t
                eff = speedup_matrix[wi, ti] / total * 100
                print(f"  {n_w:>2d} × {n_t:<2d} = {total:>2d}     | "
                      f"{speedup_matrix[wi, ti]:>7.2f}x | "
                      f"{theoretical_speedup[wi, ti]:>7.2f}x | "
                      f"{eff:>8.1f}%")
        print()

    return results


if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    run_speedup_analysis()
