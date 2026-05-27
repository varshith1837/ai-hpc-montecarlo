"""
Dynamic Confidence-Based Halting — Final Review
=================================================
Instead of always stopping at a fixed checkpoint (50%),
this module lets the AI model decide when to stop based
on prediction confidence (variance of recent predictions).

If the model's predictions stabilize early → halt sooner → save more compute.
"""

import numpy as np
import torch
from models import LSTMPredictor
from monte_carlo_hpc import monte_carlo_integrate, get_analytical_value
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, N_CHECKPOINTS, N_INPUT_CHECKPOINTS,
    OMP_NUM_THREADS, SAVE_DIR, NORM_FILE, LSTM_MODEL_FILE,
    HALTING_CONFIDENCE_THRESHOLD, HALTING_MIN_CHECKPOINTS, DEFAULT_DIM,
)


def run_dynamic_halting(
    save_dir: str = SAVE_DIR,
    seed: int = 9999,
    confidence_threshold: float = HALTING_CONFIDENCE_THRESHOLD,
    min_checkpoints: int = HALTING_MIN_CHECKPOINTS,
    dimensions: int = DEFAULT_DIM,
    verbose: bool = True,
) -> dict:
    """
    Run Monte Carlo integration with dynamic AI-based halting.

    After each checkpoint (starting from min_checkpoints), feed the current
    partial sequence to the LSTM model. Track prediction variance across
    the last few checkpoints. If variance drops below threshold → halt.

    Returns
    -------
    dict with halting checkpoint, compute saved, predictions, etc.
    """
    if verbose:
        print("=" * 60)
        print("  DYNAMIC CONFIDENCE-BASED HALTING")
        print("=" * 60)
        print(f"  Confidence threshold: {confidence_threshold:.2e}")
        print(f"  Min checkpoints:      {min_checkpoints}")
        print()

    # Load model and normalization
    norm = np.load(f"{save_dir}/{NORM_FILE}")
    feat_mean = norm['feat_mean']
    feat_std = norm['feat_std']
    tgt_mean = float(norm['tgt_mean'])
    tgt_std = float(norm['tgt_std'])
    n_input = int(norm['n_input_checkpoints'])

    lstm = LSTMPredictor(input_size=1)
    lstm.load_state_dict(torch.load(f"{save_dir}/{LSTM_MODEL_FILE}", weights_only=True))
    lstm.eval()

    # Run full MC to get ground truth
    checkpoints, full_mc = monte_carlo_integrate(
        seed=seed, dimensions=dimensions, use_openmp=True,
    )
    analytical = get_analytical_value(dimensions)

    # Progressive prediction
    predictions = []
    halt_checkpoint = N_CHECKPOINTS  # Default: no early halt
    halted_early = False

    for cp_idx in range(min_checkpoints, N_CHECKPOINTS):
        # Current partial sequence (pad/truncate to n_input)
        current_estimates = [c['estimate'] for c in checkpoints[:cp_idx + 1]]

        # Use last n_input checkpoints (or pad if fewer)
        if len(current_estimates) >= n_input:
            input_seq = current_estimates[-n_input:]
        else:
            # Pad with the first value
            pad_len = n_input - len(current_estimates)
            input_seq = [current_estimates[0]] * pad_len + current_estimates

        input_arr = np.array(input_seq).reshape(1, -1)
        input_norm = (input_arr - feat_mean) / feat_std
        input_tensor = torch.FloatTensor(input_norm).unsqueeze(-1)

        with torch.no_grad():
            pred = lstm(input_tensor).item() * tgt_std + tgt_mean

        predictions.append({
            'checkpoint': cp_idx + 1,
            'n_samples': checkpoints[cp_idx]['n_samples'],
            'mc_estimate': checkpoints[cp_idx]['estimate'],
            'ai_prediction': pred,
            'ai_error_vs_analytical': abs(pred - analytical),
        })

        if verbose:
            print(f"  CP {cp_idx+1:2d}: MC={checkpoints[cp_idx]['estimate']:.8f}, "
                  f"AI={pred:.8f}, err={abs(pred - analytical):.2e}")

        # Check confidence: variance of last 3 predictions
        if len(predictions) >= 3:
            recent_preds = [p['ai_prediction'] for p in predictions[-3:]]
            pred_variance = np.var(recent_preds)

            if pred_variance < confidence_threshold:
                halt_checkpoint = cp_idx + 1
                halted_early = True
                if verbose:
                    print(f"\n  [HALT] Stopping at checkpoint {halt_checkpoint}! "
                          f"Prediction variance = {pred_variance:.2e} < {confidence_threshold:.2e}")
                break

    # Compute savings
    samples_used = checkpoints[halt_checkpoint - 1]['n_samples']
    compute_saved_pct = (1 - samples_used / TOTAL_SAMPLES) * 100
    final_prediction = predictions[-1]['ai_prediction']

    results = {
        'halt_checkpoint': halt_checkpoint,
        'halted_early': halted_early,
        'samples_used': samples_used,
        'compute_saved_pct': compute_saved_pct,
        'final_ai_prediction': final_prediction,
        'full_mc': full_mc,
        'analytical': analytical,
        'ai_error': abs(final_prediction - analytical),
        'mc_error': abs(full_mc - analytical),
        'predictions': predictions,
        'fixed_50pct_prediction': predictions[N_INPUT_CHECKPOINTS - min_checkpoints]['ai_prediction']
            if len(predictions) > N_INPUT_CHECKPOINTS - min_checkpoints else final_prediction,
    }

    if verbose:
        print()
        print(f"  Dynamic halt:   CP {halt_checkpoint}/{N_CHECKPOINTS} "
              f"({samples_used:,} samples)")
        print(f"  Compute saved:  {compute_saved_pct:.1f}% "
              f"(vs fixed 50%)")
        print(f"  AI prediction:  {final_prediction:.10f}")
        print(f"  Full MC:        {full_mc:.10f}")
        print(f"  Analytical:     {analytical:.10f}")
        print(f"  AI error:       {abs(final_prediction - analytical):.2e}")
        print(f"  MC error:       {abs(full_mc - analytical):.2e}")

    return results


if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    run_dynamic_halting()
