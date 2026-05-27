"""
Dataset Generation
==================
Generates training data by running many Monte Carlo simulations
(via OpenMP or Python fallback) and collecting checkpoint sequences.

Config: 500 simulations × 10M samples each → 10 checkpoints per run
Features: first 5 checkpoint estimates
Target: final checkpoint estimate (10M samples)
"""

import os
import numpy as np
from monte_carlo_hpc import monte_carlo_integrate
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_CHECKPOINTS, N_SIMULATIONS,
    N_INPUT_CHECKPOINTS, OMP_NUM_THREADS, SAVE_DIR, DATASET_FILE,
)


def generate_dataset(
    n_simulations: int = N_SIMULATIONS,
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    save_dir: str = SAVE_DIR,
    use_openmp: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Generate dataset of MC convergence sequences for AI training.

    For each simulation:
      - Features: MC estimates at checkpoints 1..N_INPUT_CHECKPOINTS
      - Target: Final MC estimate at last checkpoint

    Returns
    -------
    dataset : dict with 'features', 'targets', 'all_checkpoints', 'variances'
    """
    n_checkpoints = total_samples // batch_size

    all_estimates = np.zeros((n_simulations, n_checkpoints))
    all_variances = np.zeros((n_simulations, n_checkpoints))

    if verbose:
        print(f"Generating dataset: {n_simulations} simulations")
        print(f"  Total samples per run: {total_samples:,}")
        print(f"  Batch size: {batch_size:,}")
        print(f"  Checkpoints per run: {n_checkpoints}")
        print(f"  Using OpenMP: {use_openmp}")
        print()

    for i in range(n_simulations):
        seed = i * 7 + 13  # Deterministic but varied seeds

        checkpoints, _ = monte_carlo_integrate(
            total_samples=total_samples,
            batch_size=batch_size,
            seed=seed,
            num_threads=OMP_NUM_THREADS,
            use_openmp=use_openmp,
        )

        for j, cp in enumerate(checkpoints):
            all_estimates[i, j] = cp['estimate']
            all_variances[i, j] = cp['variance']

        if verbose and (i + 1) % 50 == 0:
            print(f"  Completed {i + 1}/{n_simulations} simulations")

    # Features: first N_INPUT_CHECKPOINTS checkpoints
    # Target: last checkpoint (final estimate)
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
    np.savez(
        save_path,
        features=features,
        targets=targets,
        all_checkpoints=all_estimates,
        variances=all_variances,
    )

    if verbose:
        print(f"\nDataset saved to {save_path}")
        print(f"  Features shape: {features.shape}")
        print(f"  Targets shape:  {targets.shape}")
        print(f"  Target mean:    {targets.mean():.10f}")
        print(f"  Target std:     {targets.std():.10f}")

    return dataset


if __name__ == "__main__":
    generate_dataset()
