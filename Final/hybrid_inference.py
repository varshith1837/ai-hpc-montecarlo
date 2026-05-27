"""
Hybrid AI-HPC Inference — Final Review
========================================
Complete hybrid workflow with LSTM, GRU, MLP, and Ensemble predictions.
"""

import os
import numpy as np
import torch
from monte_carlo_hpc import monte_carlo_integrate, get_analytical_value
from models import LSTMPredictor, GRUPredictor, MLPPredictor, EnsemblePredictor
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_INPUT_CHECKPOINTS, OMP_NUM_THREADS,
    SAVE_DIR, NORM_FILE, LSTM_MODEL_FILE, GRU_MODEL_FILE, MLP_MODEL_FILE,
    DEFAULT_DIM,
)


def run_hybrid_inference(
    n_input_checkpoints: int = N_INPUT_CHECKPOINTS,
    save_dir: str = SAVE_DIR,
    seed: int = 9999,
    dimensions: int = DEFAULT_DIM,
    verbose: bool = True,
) -> dict:
    """
    Run the complete hybrid AI-HPC inference pipeline.
    Now includes GRU and Ensemble predictions.
    """
    if verbose:
        print("=" * 60)
        print("  AI-HPC HYBRID INFERENCE PIPELINE")
        print("=" * 60)
        print()

    # Step 1: Run full MC
    if verbose:
        print(f"Step 1: Running full MC integration ({dimensions}D)...")
    checkpoints, full_mc = monte_carlo_integrate(
        seed=seed, dimensions=dimensions, use_openmp=True,
    )
    if verbose:
        print(f"  Full MC result ({TOTAL_SAMPLES:,} samples): {full_mc:.10f}")
        print()

    # Step 2: Extract partial data
    partial_estimates = [cp['estimate'] for cp in checkpoints[:n_input_checkpoints]]
    partial_mc = partial_estimates[-1]
    partial_samples = checkpoints[n_input_checkpoints - 1]['n_samples']

    if verbose:
        print(f"Step 2: Extracting {n_input_checkpoints} checkpoints ({partial_samples:,} samples)...")
        for i, est in enumerate(partial_estimates):
            print(f"  CP {i+1}: {est:.10f}")
        print()

    # Step 3: Load normalization
    norm = np.load(os.path.join(save_dir, NORM_FILE))
    feat_mean, feat_std = norm['feat_mean'], norm['feat_std']
    tgt_mean, tgt_std = float(norm['tgt_mean']), float(norm['tgt_std'])

    input_arr = np.array(partial_estimates).reshape(1, -1)
    input_norm = (input_arr - feat_mean) / feat_std

    # Step 4: Load models and predict
    lstm = LSTMPredictor(input_size=1)
    lstm.load_state_dict(torch.load(os.path.join(save_dir, LSTM_MODEL_FILE), weights_only=True))

    gru = GRUPredictor(input_size=1)
    gru.load_state_dict(torch.load(os.path.join(save_dir, GRU_MODEL_FILE), weights_only=True))

    mlp = MLPPredictor(input_size=n_input_checkpoints)
    mlp.load_state_dict(torch.load(os.path.join(save_dir, MLP_MODEL_FILE), weights_only=True))

    # Get individual + ensemble predictions
    x_seq = torch.FloatTensor(input_norm).unsqueeze(-1)
    x_flat = torch.FloatTensor(input_norm)
    ensemble = EnsemblePredictor(lstm, gru, mlp)
    preds = ensemble.predict(x_seq, x_flat, tgt_mean, tgt_std)

    lstm_pred = float(preds['lstm'][0])
    gru_pred = float(preds['gru'][0])
    mlp_pred = float(preds['mlp'][0])
    ensemble_pred = float(preds['ensemble'][0])

    # Step 5: Compare
    analytical = get_analytical_value(dimensions)

    results = {
        'full_mc': full_mc,
        'partial_mc': partial_mc,
        'partial_samples': partial_samples,
        'lstm_prediction': lstm_pred,
        'gru_prediction': gru_pred,
        'mlp_prediction': mlp_pred,
        'ensemble_prediction': ensemble_pred,
        'checkpoints': checkpoints,
        'analytical': analytical,
        'dimensions': dimensions,
        'partial_error': abs(partial_mc - full_mc),
        'lstm_error': abs(lstm_pred - full_mc),
        'gru_error': abs(gru_pred - full_mc),
        'mlp_error': abs(mlp_pred - full_mc),
        'ensemble_error': abs(ensemble_pred - full_mc),
    }

    if verbose:
        print("=" * 60)
        print("  COMPARISON RESULTS")
        print("=" * 60)
        print()
        print(f"{'Method':<30s} | {'Estimate':>14s} | {'Error vs Analytical':>18s}")
        print("-" * 68)
        print(f"{'Analytical (exact)':<30s} | {analytical:>14.10f} | {'(reference)':>18s}")
        print(f"{'Full MC (10M samples)':<30s} | {full_mc:>14.10f} | {abs(full_mc-analytical):>18.2e}")
        ps = partial_samples // 1_000_000
        print(f"{'Partial MC ('+str(ps)+'M samples)':<30s} | {partial_mc:>14.10f} | {abs(partial_mc-analytical):>18.2e}")
        print(f"{'LSTM Prediction':<30s} | {lstm_pred:>14.10f} | {abs(lstm_pred-analytical):>18.2e}")
        print(f"{'GRU Prediction':<30s} | {gru_pred:>14.10f} | {abs(gru_pred-analytical):>18.2e}")
        print(f"{'MLP Prediction':<30s} | {mlp_pred:>14.10f} | {abs(mlp_pred-analytical):>18.2e}")
        print(f"{'Ensemble (LSTM+GRU+MLP)':<30s} | {ensemble_pred:>14.10f} | {abs(ensemble_pred-analytical):>18.2e}")
        print()
        print(f"  Computation saved: {TOTAL_SAMPLES - partial_samples:,} samples "
              f"({(TOTAL_SAMPLES - partial_samples)/TOTAL_SAMPLES*100:.0f}%)")

    return results


if __name__ == "__main__":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    run_hybrid_inference()
