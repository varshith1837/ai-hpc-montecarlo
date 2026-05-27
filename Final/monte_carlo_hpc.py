"""
Monte Carlo HPC Wrapper — Final Review
========================================
Wraps the OpenMP C executable for N-dimensional Monte Carlo integration.
Supports multiprocessing for parallel simulation execution.
Provides Python fallback for systems without C compiler.
"""

import os
import sys
import subprocess
import tempfile
import numpy as np
from math import erf, sqrt, pi, exp
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, OMP_NUM_THREADS,
    OMP_EXECUTABLE, OMP_C_SOURCE, DEFAULT_DIM,
)


def get_analytical_value(dimensions: int = DEFAULT_DIM) -> float:
    """
    Compute the exact analytical value of ∫₀¹...∫₀¹ e^{-(x₁²+...+x_d²)} dx.
    Result = (erf(1) * √π / 2)^d
    """
    single_dim = erf(1) * sqrt(pi) / 2.0
    return single_dim ** dimensions


def monte_carlo_integrate(
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
    num_threads: int = OMP_NUM_THREADS,
    dimensions: int = DEFAULT_DIM,
    use_openmp: bool = True,
) -> tuple:
    """
    Run Monte Carlo integration with checkpoint recording.

    Returns
    -------
    (checkpoints, final_estimate) where checkpoints is a list of dicts.
    """
    if use_openmp and os.path.exists(OMP_EXECUTABLE):
        return _run_openmp(total_samples, batch_size, seed, num_threads, dimensions)
    else:
        return _run_python(total_samples, batch_size, seed, dimensions)


def _run_openmp(total_samples, batch_size, seed, num_threads, dimensions):
    """Run the OpenMP C executable."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        output_file = f.name

    try:
        cmd = [
            os.path.abspath(OMP_EXECUTABLE),
            str(total_samples), str(batch_size), str(seed),
            str(num_threads), str(dimensions), output_file,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            print(f"  OpenMP execution failed: {result.stderr}")
            return _run_python(total_samples, batch_size, seed, dimensions)

        checkpoints = []
        with open(output_file, 'r') as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 5:
                    checkpoints.append({
                        'checkpoint': int(parts[0]),
                        'n_samples': int(parts[1]),
                        'estimate': float(parts[2]),
                        'variance': float(parts[3]),
                        'time_ms': float(parts[4]),
                    })

        final_estimate = checkpoints[-1]['estimate'] if checkpoints else 0.0
        return checkpoints, final_estimate

    finally:
        if os.path.exists(output_file):
            os.unlink(output_file)


def _run_python(total_samples, batch_size, seed, dimensions):
    """Pure Python fallback for N-dimensional Monte Carlo."""
    rng = np.random.RandomState(seed)
    n_batches = total_samples // batch_size

    running_sum = 0.0
    running_sum_sq = 0.0
    n_processed = 0
    checkpoints = []

    for batch in range(n_batches):
        # Generate random points in [0,1]^d
        points = rng.random((batch_size, dimensions))
        # f(x) = e^{-(x1^2 + x2^2 + ... + xd^2)}
        sum_sq = np.sum(points ** 2, axis=1)
        values = np.exp(-sum_sq)

        batch_sum = values.sum()
        batch_sum_sq = (values ** 2).sum()

        running_sum += batch_sum
        running_sum_sq += batch_sum_sq
        n_processed += batch_size

        estimate = running_sum / n_processed
        mean_f_sq = running_sum_sq / n_processed
        var_f = mean_f_sq - estimate * estimate
        var_estimate = var_f / n_processed

        checkpoints.append({
            'checkpoint': batch + 1,
            'n_samples': n_processed,
            'estimate': estimate,
            'variance': var_estimate,
            'time_ms': 0.0,
        })

    final_estimate = checkpoints[-1]['estimate'] if checkpoints else 0.0
    return checkpoints, final_estimate


if __name__ == "__main__":
    for dim in [2, 3, 5, 10]:
        analytical = get_analytical_value(dim)
        checkpoints, final = monte_carlo_integrate(
            total_samples=1_000_000, batch_size=100_000,
            seed=42, dimensions=dim, use_openmp=False,
        )
        error = abs(final - analytical)
        print(f"  {dim}D: estimate={final:.8f}, analytical={analytical:.8f}, error={error:.2e}")
