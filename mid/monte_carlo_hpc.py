"""
Monte Carlo HPC Engine
======================
Python wrapper around the OpenMP C program for Monte Carlo integration.
Also provides a pure-Python fallback if the C executable is not compiled.

Integral: ∫₀¹∫₀¹ e^{-(x² + y²)} dx dy
"""

import os
import subprocess
import csv
import numpy as np
from typing import List, Tuple, Optional
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, OMP_EXECUTABLE, OMP_C_SOURCE,
    OMP_NUM_THREADS, SAVE_DIR,
)


def integrand(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate f(x,y) = e^{-(x² + y²)}."""
    return np.exp(-(x ** 2 + y ** 2))


def get_analytical_value() -> float:
    """
    Return the analytical value of ∫₀¹∫₀¹ e^{-(x²+y²)} dx dy.
    Equals [√π/2 · erf(1)]² ≈ 0.55774629...
    """
    from scipy.special import erf
    return (np.sqrt(np.pi) / 2.0 * erf(1.0)) ** 2


def monte_carlo_openmp(
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
    num_threads: int = OMP_NUM_THREADS,
    output_file: str = None,
) -> Tuple[List[dict], float]:
    """
    Run Monte Carlo integration using the OpenMP C executable.

    Returns
    -------
    checkpoints : list of dict
    final_estimate : float
    """
    if output_file is None:
        os.makedirs(SAVE_DIR, exist_ok=True)
        output_file = os.path.join(SAVE_DIR, "checkpoints_temp.csv")

    exe_path = OMP_EXECUTABLE
    if not os.path.exists(exe_path):
        raise FileNotFoundError(
            f"OpenMP executable '{exe_path}' not found.\n"
            f"Compile it first: gcc -O2 -fopenmp -o {exe_path} {OMP_C_SOURCE} -lm\n"
            f"Or run: compile.bat"
        )

    # Run the C executable
    cmd = [
        exe_path,
        str(total_samples),
        str(batch_size),
        str(seed),
        str(num_threads),
        output_file,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"STDOUT: {result.stdout}")
        print(f"STDERR: {result.stderr}")
        raise RuntimeError(f"OpenMP executable failed with return code {result.returncode}")

    # Print the C program output
    if result.stdout:
        print(result.stdout)

    # Parse the CSV output
    checkpoints = []
    with open(output_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            checkpoints.append({
                'checkpoint': int(row['checkpoint']),
                'n_samples': int(row['n_samples']),
                'estimate': float(row['estimate']),
                'variance': float(row['variance']),
                'batch_time_ms': float(row['batch_time_ms']),
            })

    final_estimate = checkpoints[-1]['estimate']
    return checkpoints, final_estimate


def monte_carlo_python(
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    seed: Optional[int] = None,
) -> Tuple[List[dict], float]:
    """
    Pure-Python fallback (NumPy vectorized) Monte Carlo integration.
    Used if the OpenMP executable is not available.
    """
    rng = np.random.RandomState(seed)
    checkpoints = []
    running_sum = 0.0
    running_sum_sq = 0.0
    n_processed = 0
    n_batches = total_samples // batch_size

    for batch_idx in range(n_batches):
        x = rng.uniform(0.0, 1.0, size=batch_size)
        y = rng.uniform(0.0, 1.0, size=batch_size)
        f_vals = integrand(x, y)

        running_sum += np.sum(f_vals)
        running_sum_sq += np.sum(f_vals ** 2)
        n_processed += batch_size

        estimate = running_sum / n_processed
        mean_f_sq = running_sum_sq / n_processed
        var_f = mean_f_sq - estimate ** 2
        var_estimate = var_f / n_processed

        checkpoints.append({
            'checkpoint': batch_idx + 1,
            'n_samples': n_processed,
            'estimate': estimate,
            'variance': var_estimate,
            'batch_time_ms': 0.0,
        })

    return checkpoints, checkpoints[-1]['estimate']


def monte_carlo_integrate(
    total_samples: int = TOTAL_SAMPLES,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
    num_threads: int = OMP_NUM_THREADS,
    use_openmp: bool = True,
) -> Tuple[List[dict], float]:
    """
    Run Monte Carlo integration. Uses OpenMP if available, else Python fallback.
    """
    if use_openmp and os.path.exists(OMP_EXECUTABLE):
        return monte_carlo_openmp(total_samples, batch_size, seed, num_threads)
    else:
        if use_openmp:
            print("  [WARNING] OpenMP executable not found, using Python fallback.")
        return monte_carlo_python(total_samples, batch_size, seed)


if __name__ == "__main__":
    print("Running Monte Carlo Integration Demo")
    print("=" * 50)
    print(f"Integral: ∫₀¹∫₀¹ e^{{-(x²+y²)}} dx dy")
    print(f"Total samples: {TOTAL_SAMPLES:,}")
    print(f"Batch size:    {BATCH_SIZE:,}")
    print()

    checkpoints, final = monte_carlo_integrate(seed=42)

    print(f"\nFinal MC Estimate:  {final:.10f}")
    try:
        analytical = get_analytical_value()
        print(f"Analytical Value:   {analytical:.10f}")
        print(f"Absolute Error:     {abs(final - analytical):.2e}")
    except ImportError:
        print("(scipy not available for analytical comparison)")
