"""
Main Pipeline — Final Review
==============================
Orchestrates the complete AI-HPC Hybrid pipeline:
0. Compile OpenMP C program
1. Generate dataset (multiprocessing + OpenMP hybrid)
2. Train models with K-Fold CV (LSTM, GRU, MLP)
3. Run hybrid inference (+ Ensemble)
4. Dynamic confidence-based halting
5. Speedup analysis (Amdahl's Law)
6. Visualization (all plots)
7. Accuracy report
8. Benchmarking dashboard (HTML)
"""

import os
import sys
import time
import subprocess

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_SIMULATIONS, N_INPUT_CHECKPOINTS,
    N_EPOCHS, BATCH_SIZE_TRAIN, LEARNING_RATE, OMP_NUM_THREADS,
    SAVE_DIR, OMP_EXECUTABLE, OMP_C_SOURCE, COMPUTE_SAVED_PCT,
    DIMENSIONS, DEFAULT_DIM, K_FOLDS, MP_NUM_WORKERS,
    HALTING_CONFIDENCE_THRESHOLD, HALTING_MIN_CHECKPOINTS,
    SPEEDUP_WORKER_COUNTS, SPEEDUP_THREAD_COUNTS,
)


def compile_openmp():
    """Compile the OpenMP C program."""
    if os.path.exists(OMP_EXECUTABLE):
        print("  OpenMP executable already exists, skipping.")
        return True

    print("  Compiling OpenMP C program...")
    try:
        result = subprocess.run(
            ["gcc", "-O2", "-fopenmp", "-o", OMP_EXECUTABLE, OMP_C_SOURCE, "-lm"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print("  Compiled with GCC successfully!")
            return True
    except FileNotFoundError:
        pass

    try:
        result = subprocess.run(
            ["cl", "/O2", "/openmp", OMP_C_SOURCE, f"/Fe:{OMP_EXECUTABLE}"],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            print("  Compiled with MSVC successfully!")
            return True
    except FileNotFoundError:
        pass

    print("  WARNING: No C compiler found. Using Python fallback.")
    return False


def main():
    print("=" * 70)
    print("  AI-HPC HYBRID PROJECT — FINAL REVIEW")
    print("  Monte Carlo Integration with AI Convergence Acceleration")
    print("=" * 70)
    print()
    print(f"  Configuration:")
    print(f"    Total samples:       {TOTAL_SAMPLES:>14,}")
    print(f"    Batch size:          {BATCH_SIZE:>14,}")
    print(f"    Checkpoints:         {TOTAL_SAMPLES // BATCH_SIZE:>14}")
    print(f"    AI input checkpoints:{N_INPUT_CHECKPOINTS:>14}")
    print(f"    Simulations:         {N_SIMULATIONS:>14}")
    print(f"    Training epochs:     {N_EPOCHS:>14}")
    print(f"    K-Folds (CV):        {K_FOLDS:>14}")
    print(f"    OpenMP threads:      {OMP_NUM_THREADS:>14}")
    print(f"    MP workers:          {MP_NUM_WORKERS:>14}")
    print(f"    Dimensions:          {str(DIMENSIONS):>14}")
    print(f"    Compute saved:       {COMPUTE_SAVED_PCT:>13.0f}%")
    print()

    os.makedirs(SAVE_DIR, exist_ok=True)
    overall_start = time.time()

    # ── Phase 0: Compile ────────────────────────────────────────────
    print("PHASE 0: OpenMP Compilation")
    print("-" * 40)
    has_openmp = compile_openmp()
    print()

    # ── Phase 1: Dataset Generation (Multiprocessing + OpenMP) ──────
    print("PHASE 1: Dataset Generation (Hybrid Parallel)")
    print("-" * 40)
    t0 = time.time()

    from generate_dataset import generate_dataset
    dataset = generate_dataset(
        n_simulations=N_SIMULATIONS,
        total_samples=TOTAL_SAMPLES,
        batch_size=BATCH_SIZE,
        save_dir=SAVE_DIR,
        dimensions=DEFAULT_DIM,
        use_openmp=has_openmp,
        use_multiprocessing=True,
        n_workers=MP_NUM_WORKERS,
    )

    print(f"\nPhase 1 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 2: K-Fold CV Training (LSTM, GRU, MLP) ───────────────
    print("PHASE 2: Model Training with K-Fold Cross-Validation")
    print("-" * 40)
    t0 = time.time()

    from train import train_with_cv
    cv_results, losses = train_with_cv(
        n_input_checkpoints=N_INPUT_CHECKPOINTS,
        n_epochs=N_EPOCHS,
        batch_size=BATCH_SIZE_TRAIN,
        lr=LEARNING_RATE,
        k_folds=K_FOLDS,
        save_dir=SAVE_DIR,
    )

    print(f"\nPhase 2 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 3: Hybrid Inference (+ GRU + Ensemble) ────────────────
    print("PHASE 3: Hybrid AI-HPC Inference")
    print("-" * 40)
    t0 = time.time()

    from hybrid_inference import run_hybrid_inference
    results = run_hybrid_inference(
        n_input_checkpoints=N_INPUT_CHECKPOINTS,
        save_dir=SAVE_DIR,
        seed=9999,
        dimensions=DEFAULT_DIM,
    )

    print(f"\nPhase 3 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 4: Dynamic Halting ────────────────────────────────────
    print("PHASE 4: Dynamic Confidence-Based Halting")
    print("-" * 40)
    t0 = time.time()

    from dynamic_halting import run_dynamic_halting
    halting_results = run_dynamic_halting(
        save_dir=SAVE_DIR,
        seed=9999,
        confidence_threshold=HALTING_CONFIDENCE_THRESHOLD,
        min_checkpoints=HALTING_MIN_CHECKPOINTS,
        dimensions=DEFAULT_DIM,
    )

    print(f"\nPhase 4 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 5: Speedup Analysis (Amdahl's Law) ───────────────────
    print("PHASE 5: Speedup Analysis (Amdahl's Law)")
    print("-" * 40)
    t0 = time.time()

    from speedup_analysis import run_speedup_analysis
    speedup_results = run_speedup_analysis(
        save_dir=SAVE_DIR,
        n_simulations=20,
        worker_counts=SPEEDUP_WORKER_COUNTS,
        thread_counts=SPEEDUP_THREAD_COUNTS,
    )

    print(f"\nPhase 5 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 6: Visualization ─────────────────────────────────────
    print("PHASE 6: Visualization")
    print("-" * 40)
    t0 = time.time()

    from visualize import generate_all_plots
    generate_all_plots(
        results=results,
        halting_results=halting_results,
        save_dir=SAVE_DIR,
    )

    print(f"\nPhase 6 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 7: Accuracy Report ───────────────────────────────────
    print("PHASE 7: Accuracy Report")
    print("-" * 40)
    t0 = time.time()

    from accuracy_report import generate_accuracy_report
    generate_accuracy_report(save_dir=SAVE_DIR)

    print(f"\nPhase 7 completed in {time.time() - t0:.1f}s\n")

    # ── Phase 8: Dashboard ─────────────────────────────────────────
    print("PHASE 8: Benchmarking Dashboard")
    print("-" * 40)
    t0 = time.time()

    from dashboard import generate_dashboard
    generate_dashboard(
        save_dir=SAVE_DIR,
        inference_results=results,
        halting_results=halting_results,
    )

    print(f"\nPhase 8 completed in {time.time() - t0:.1f}s\n")

    # ── Summary ────────────────────────────────────────────────────
    total_time = time.time() - overall_start
    print("=" * 70)
    print("  PIPELINE COMPLETE — FINAL REVIEW")
    print("=" * 70)
    print()
    print(f"  Total execution time: {total_time:.1f}s")
    print(f"  OpenMP used: {'Yes' if has_openmp else 'No (Python fallback)'}")
    print()
    print(f"  Full MC estimate:     {results['full_mc']:.10f}")
    print(f"  LSTM prediction:      {results['lstm_prediction']:.10f}")
    print(f"  GRU prediction:       {results['gru_prediction']:.10f}")
    print(f"  MLP prediction:       {results['mlp_prediction']:.10f}")
    print(f"  Ensemble prediction:  {results['ensemble_prediction']:.10f}")
    print(f"  Analytical value:     {results['analytical']:.10f}")
    print()
    print(f"  Fixed halting:        50% compute saved")
    print(f"  Dynamic halting:      {halting_results['compute_saved_pct']:.1f}% compute saved")
    print()
    print(f"  Output files:")
    for f in sorted(os.listdir(SAVE_DIR)):
        fpath = os.path.join(SAVE_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    {f:<40s} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
