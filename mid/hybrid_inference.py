"""
Hybrid AI-HPC Inference Pipeline
=================================
Demonstrates the complete hybrid workflow:
1. Run Monte Carlo integration up to 5 checkpoints (5M of 10M samples)
2. Feed checkpoint data to trained AI models
3. AI predicts the final integral
4. Compare with full MC result
"""

import os
import numpy as np
import torch
from monte_carlo_hpc import monte_carlo_integrate, get_analytical_value
from models import LSTMPredictor, MLPPredictor
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_INPUT_CHECKPOINTS, OMP_NUM_THREADS,
    SAVE_DIR, NORM_FILE, LSTM_MODEL_FILE, MLP_MODEL_FILE,
)


def run_hybrid_inference(
    n_input_checkpoints: int = N_INPUT_CHECKPOINTS,
    save_dir: str = SAVE_DIR,
    seed: int = 9999,
    verbose: bool = True,
) -> dict:
    """
    Run the hybrid AI-HPC inference pipeline.

    Returns
    -------
    results : dict with all estimates, errors, and comparison data.
    """
    if verbose:
        print("=" * 60)
        print(" AI-HPC HYBRID INFERENCE PIPELINE")
        print("=" * 60)
        print()

    # ── Step 1: Run full MC (ground truth) ──────────────────────────────
    if verbose:
        print("Step 1: Running full Monte Carlo integration (ground truth)...")

    checkpoints, full_mc_result = monte_carlo_integrate(
        seed=seed, use_openmp=True,
    )

    if verbose:
        print(f"  Full MC result ({TOTAL_SAMPLES:,} samples): {full_mc_result:.10f}")
        print()

    # ── Step 2: Extract partial checkpoint data ─────────────────────────
    partial_estimates = [cp['estimate'] for cp in checkpoints[:n_input_checkpoints]]
    partial_mc_result = partial_estimates[-1]
    partial_samples = checkpoints[n_input_checkpoints - 1]['n_samples']

    if verbose:
        print(f"Step 2: Extracting partial data ({n_input_checkpoints} checkpoints, "
              f"{partial_samples:,} samples)...")
        for i, est in enumerate(partial_estimates):
            print(f"  Checkpoint {i+1}: {est:.10f}")
        print()

    # ── Step 3: Load normalization parameters ───────────────────────────
    norm_params = np.load(os.path.join(save_dir, NORM_FILE))
    feat_mean = norm_params['feat_mean']
    feat_std = norm_params['feat_std']
    tgt_mean = float(norm_params['tgt_mean'])
    tgt_std = float(norm_params['tgt_std'])

    input_array = np.array(partial_estimates).reshape(1, -1)
    input_norm = (input_array - feat_mean) / feat_std

    # ── Step 4: LSTM Prediction ─────────────────────────────────────────
    if verbose:
        print("Step 3: Running LSTM prediction...")

    lstm_model = LSTMPredictor(input_size=1)
    lstm_model.load_state_dict(torch.load(
        os.path.join(save_dir, LSTM_MODEL_FILE), weights_only=True
    ))
    lstm_model.eval()

    lstm_input = torch.FloatTensor(input_norm).unsqueeze(-1)
    with torch.no_grad():
        lstm_prediction = lstm_model(lstm_input).item() * tgt_std + tgt_mean

    if verbose:
        print(f"  LSTM prediction: {lstm_prediction:.10f}")
        print()

    # ── Step 5: MLP Prediction ──────────────────────────────────────────
    if verbose:
        print("Step 4: Running MLP prediction...")

    mlp_model = MLPPredictor(input_size=n_input_checkpoints)
    mlp_model.load_state_dict(torch.load(
        os.path.join(save_dir, MLP_MODEL_FILE), weights_only=True
    ))
    mlp_model.eval()

    mlp_input = torch.FloatTensor(input_norm)
    with torch.no_grad():
        mlp_prediction = mlp_model(mlp_input).item() * tgt_std + tgt_mean

    if verbose:
        print(f"  MLP prediction:  {mlp_prediction:.10f}")
        print()

    # ── Step 6: Comparison ──────────────────────────────────────────────
    try:
        analytical = get_analytical_value()
    except ImportError:
        analytical = None

    partial_error = abs(partial_mc_result - full_mc_result)
    lstm_error = abs(lstm_prediction - full_mc_result)
    mlp_error = abs(mlp_prediction - full_mc_result)

    results = {
        'full_mc': full_mc_result,
        'partial_mc': partial_mc_result,
        'partial_samples': partial_samples,
        'lstm_prediction': lstm_prediction,
        'mlp_prediction': mlp_prediction,
        'checkpoints': checkpoints,
        'analytical': analytical,
        'partial_error': partial_error,
        'lstm_error': lstm_error,
        'mlp_error': mlp_error,
    }

    if verbose:
        print("=" * 60)
        print(" COMPARISON RESULTS")
        print("=" * 60)
        print()
        print(f"{'Method':<30s} | {'Estimate':>14s} | {'Error vs Full MC':>16s}")
        print("-" * 65)
        print(f"{'Full MC (10M samples)':<30s} | {full_mc_result:>14.10f} | {'(reference)':>16s}")
        print(f"{'Partial MC ('+str(partial_samples//1_000_000)+'M samples)':<30s} | "
              f"{partial_mc_result:>14.10f} | {partial_error:>16.2e}")
        print(f"{'LSTM Prediction':<30s} | {lstm_prediction:>14.10f} | {lstm_error:>16.2e}")
        print(f"{'MLP Prediction':<30s} | {mlp_prediction:>14.10f} | {mlp_error:>16.2e}")

        if analytical is not None:
            print(f"{'Analytical (exact)':<30s} | {analytical:>14.10f} | "
                  f"{abs(analytical - full_mc_result):>16.2e}")

        print()
        samples_saved = TOTAL_SAMPLES - partial_samples
        pct_saved = (samples_saved / TOTAL_SAMPLES) * 100
        print(f"Computation saved: {samples_saved:,} samples ({pct_saved:.0f}%)")

    return results


if __name__ == "__main__":
    run_hybrid_inference()
