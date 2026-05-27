"""
Main Runner
============
Orchestrates the full AI-HPC Hybrid Monte Carlo pipeline:
1. Compile OpenMP C program (if needed)
2. Generate dataset from HPC Monte Carlo simulations
3. Train LSTM and MLP models
4. Run hybrid AI-HPC inference demo
5. Generate validation plots
6. Generate accuracy report vs analytical value
"""

import os
import sys
import time
import subprocess

# Fix Intel OpenMP duplicate library error (NumPy/SciPy + PyTorch)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_SIMULATIONS, N_INPUT_CHECKPOINTS,
    N_EPOCHS, BATCH_SIZE_TRAIN, LEARNING_RATE, OMP_NUM_THREADS,
    SAVE_DIR, OMP_EXECUTABLE, OMP_C_SOURCE, COMPUTE_SAVED_PCT,
)


def compile_openmp():
    """Compile the OpenMP C program if not already compiled."""
    if os.path.exists(OMP_EXECUTABLE):
        print("  OpenMP executable already exists, skipping compilation.")
        return True

    print("  Compiling OpenMP C program...")
    # Try GCC first
    try:
        result = subprocess.run(
            ["gcc", "-O2", "-fopenmp", "-o", OMP_EXECUTABLE, OMP_C_SOURCE, "-lm"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print("  Compiled with GCC successfully!")
            return True
    except FileNotFoundError:
        pass

    # Try MSVC
    try:
        result = subprocess.run(
            ["cl", "/O2", "/openmp", OMP_C_SOURCE, f"/Fe:{OMP_EXECUTABLE}"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print("  Compiled with MSVC successfully!")
            return True
    except FileNotFoundError:
        pass

    print("  WARNING: No C compiler found. Will use Python fallback for Monte Carlo.")
    print("  Install MinGW-w64 (gcc) or Visual Studio Build Tools for OpenMP support.")
    return False


def main():
    print("=" * 70)
    print("  AI-HPC HYBRID PROJECT")
    print("  Monte Carlo Integration with AI-Based Convergence Acceleration")
    print("=" * 70)
    print()
    print(f"  Configuration:")
    print(f"    Total samples:       {TOTAL_SAMPLES:>14,}")
    print(f"    Batch size:          {BATCH_SIZE:>14,}")
    print(f"    Checkpoints:         {TOTAL_SAMPLES // BATCH_SIZE:>14}")
    print(f"    AI input checkpoints:{N_INPUT_CHECKPOINTS:>14}")
    print(f"    Simulations:         {N_SIMULATIONS:>14}")
    print(f"    Training epochs:     {N_EPOCHS:>14}")
    print(f"    OpenMP threads:      {OMP_NUM_THREADS:>14}")
    print(f"    Compute saved:       {COMPUTE_SAVED_PCT:>13.0f}%")
    print()

    os.makedirs(SAVE_DIR, exist_ok=True)
    overall_start = time.time()

    # ── Phase 0: Compile OpenMP ─────────────────────────────────────────
    print("PHASE 0: OpenMP Compilation")
    print("-" * 40)
    has_openmp = compile_openmp()
    print()

    # ── Phase 1: Dataset Generation ─────────────────────────────────────
    print("PHASE 1: Dataset Generation")
    print("-" * 40)
    t0 = time.time()

    from generate_dataset import generate_dataset
    dataset = generate_dataset(
        n_simulations=N_SIMULATIONS,
        total_samples=TOTAL_SAMPLES,
        batch_size=BATCH_SIZE,
        save_dir=SAVE_DIR,
        use_openmp=has_openmp,
    )

    t1 = time.time()
    print(f"Phase 1 completed in {t1 - t0:.1f}s")
    print()

    # ── Phase 2: Model Training ─────────────────────────────────────────
    print("PHASE 2: Model Training")
    print("-" * 40)
    t0 = time.time()

    from train import train_models
    history = train_models(
        n_input_checkpoints=N_INPUT_CHECKPOINTS,
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE_TRAIN,
        learning_rate=LEARNING_RATE,
        save_dir=SAVE_DIR,
    )

    t1 = time.time()
    print(f"Phase 2 completed in {t1 - t0:.1f}s")
    print()

    # ── Phase 3: Hybrid Inference ───────────────────────────────────────
    print("PHASE 3: Hybrid AI-HPC Inference")
    print("-" * 40)
    t0 = time.time()

    from hybrid_inference import run_hybrid_inference
    results = run_hybrid_inference(
        n_input_checkpoints=N_INPUT_CHECKPOINTS,
        save_dir=SAVE_DIR,
        seed=9999,
    )

    t1 = time.time()
    print(f"\nPhase 3 completed in {t1 - t0:.1f}s")
    print()

    # ── Phase 4: Visualization ──────────────────────────────────────────
    print("PHASE 4: Validation & Visualization")
    print("-" * 40)
    t0 = time.time()

    from visualize import generate_all_plots
    generate_all_plots(results=results, save_dir=SAVE_DIR)

    t1 = time.time()
    print(f"Phase 4 completed in {t1 - t0:.1f}s")
    print()

    # ── Phase 5: Accuracy Report ────────────────────────────────────────
    print("PHASE 5: Accuracy Report (vs Analytical Value)")
    print("-" * 40)
    t0 = time.time()

    from accuracy_report import generate_accuracy_report
    generate_accuracy_report(save_dir=SAVE_DIR)

    t1 = time.time()
    print(f"Phase 5 completed in {t1 - t0:.1f}s")
    print()

    # ── Summary ─────────────────────────────────────────────────────────
    total_time = time.time() - overall_start
    print("=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print()
    print(f"  Total execution time: {total_time:.1f}s")
    print(f"  OpenMP used: {'Yes' if has_openmp else 'No (Python fallback)'}")
    print()
    print(f"  Full MC estimate ({TOTAL_SAMPLES:,} samples): {results['full_mc']:.10f}")
    print(f"  LSTM prediction (from {results['partial_samples']:,}): {results['lstm_prediction']:.10f}")
    print(f"  MLP prediction:                    {results['mlp_prediction']:.10f}")
    if results.get('analytical'):
        print(f"  Analytical value:                  {results['analytical']:.10f}")
    print()
    print(f"  Computation saved: {COMPUTE_SAVED_PCT:.0f}%")
    print()
    print("  Output files:")
    for f in sorted(os.listdir(SAVE_DIR)):
        fpath = os.path.join(SAVE_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    {f:<35s} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
