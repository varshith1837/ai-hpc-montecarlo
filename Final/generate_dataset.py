"""
Dataset Generation — Final Review
===================================
Generates training data using multiprocessing + OpenMP hybrid parallelism.
Supports N-dimensional Monte Carlo integration.
"""

import os
import time
import numpy as np
from multiprocessing import Pool, cpu_count
from monte_carlo_hpc import monte_carlo_integrate
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_CHECKPOINTS, N_SIMULATIONS,
    N_INPUT_CHECKPOINTS, OMP_NUM_THREADS, MP_NUM_WORKERS,
    SAVE_DIR, DATASET_FILE, DEFAULT_DIM,
)


def _run_single_simulation(args):
    """Worker function for multiprocessing pool."""
    sim_id, seed, total_samples, batch_size, num_threads, dimensions, use_openmp = args

    checkpoints, _ = monte_carlo_integrate(
        total_samples=total_samples,
        batch_size=batch_size,
        seed=seed,
        num_threads=num_threads,
        dimensions=dimensions,
        use_openmp=use_openmp,
    )

    estimates = [cp['estimate'] for cp in checkpoints]
    variances = [cp['variance'] for cp in checkpoints]
    return sim_id, estimates, variances


def generate_dataset(
    n_simulations: int = N_SIMULATIONS,
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    save_dir: str = SAVE_DIR,
    dimensions: int = DEFAULT_DIM,
    use_openmp: bool = True,
    use_multiprocessing: bool = True,
    n_workers: int = MP_NUM_WORKERS,
    verbose: bool = True,
) -> dict:
    """
    Generate dataset of MC convergence sequences for AI training.
    Uses multiprocessing to run simulations in parallel.

    Returns dictionary with features, targets, all_checkpoints, variances.
    """
    n_checkpoints = total_samples // batch_size

    all_estimates = np.zeros((n_simulations, n_checkpoints))
    all_variances = np.zeros((n_simulations, n_checkpoints))

    if verbose:
        print(f"Generating dataset: {n_simulations} simulations")
        print(f"  Dimensions:       {dimensions}D")
        print(f"  Total samples:    {total_samples:,}")
        print(f"  Batch size:       {batch_size:,}")
        print(f"  Checkpoints:      {n_checkpoints}")
        print(f"  OpenMP threads:   {OMP_NUM_THREADS}")
        print(f"  MP workers:       {n_workers if use_multiprocessing else 1}")
        print()

    # Prepare arguments for each simulation
    args_list = [
        (i, i * 7 + 13, total_samples, batch_size, OMP_NUM_THREADS, dimensions, use_openmp)
        for i in range(n_simulations)
    ]

    start_time = time.time()

    if use_multiprocessing and n_workers > 1:
        # Hybrid: multiprocessing (process-level) + OpenMP (thread-level)
        # Split into chunks to show progress
        chunk_size = max(1, n_simulations // 10)
        completed = 0

        with Pool(processes=n_workers) as pool:
            for result in pool.imap_unordered(_run_single_simulation, args_list, chunksize=max(1, n_simulations // (n_workers * 4))):
                sim_id, estimates, variances = result
                all_estimates[sim_id] = estimates
                all_variances[sim_id] = variances
                completed += 1
                if verbose and completed % 50 == 0:
                    elapsed = time.time() - start_time
                    print(f"  Completed {completed}/{n_simulations} simulations ({elapsed:.1f}s)")
    else:
        # Sequential fallback
        for i, args in enumerate(args_list):
            sim_id, estimates, variances = _run_single_simulation(args)
            all_estimates[sim_id] = estimates
            all_variances[sim_id] = variances
            if verbose and (i + 1) % 50 == 0:
                elapsed = time.time() - start_time
                print(f"  Completed {i+1}/{n_simulations} simulations ({elapsed:.1f}s)")

    elapsed = time.time() - start_time

    # Features and targets
    features = all_estimates[:, :N_INPUT_CHECKPOINTS]
    targets = all_estimates[:, -1]

    dataset = {
        'features': features,
        'targets': targets,
        'all_checkpoints': all_estimates,
        'variances': all_variances,
    }

    # Save to disk
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, DATASET_FILE)
    np.savez(save_path, **dataset)

    if verbose:
        print(f"\nDataset generated in {elapsed:.1f}s")
        print(f"  Features shape: {features.shape}")
        print(f"  Targets shape:  {targets.shape}")
        print(f"  Target mean:    {targets.mean():.10f}")
        print(f"  Target std:     {targets.std():.10f}")
        print(f"  Saved to: {save_path}")

    return dataset


if __name__ == "__main__":
    generate_dataset()
