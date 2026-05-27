"""
Accuracy Report
===============
Computes accuracy metrics comparing LSTM, MLP, Full MC, and Partial MC
against the TRUE ANALYTICAL VALUE of the integral.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import LSTMPredictor, MLPPredictor
from monte_carlo_hpc import get_analytical_value
from config import (
    SAVE_DIR, DATASET_FILE, NORM_FILE, LSTM_MODEL_FILE, MLP_MODEL_FILE,
    N_INPUT_CHECKPOINTS, BATCH_SIZE, TOTAL_SAMPLES,
)


def generate_accuracy_report(save_dir: str = SAVE_DIR):
    """Generate comprehensive accuracy report against analytical value."""

    analytical_value = get_analytical_value()

    data = np.load(os.path.join(save_dir, DATASET_FILE))
    norm = np.load(os.path.join(save_dir, NORM_FILE))
    n_cp = int(norm['n_input_checkpoints'])

    all_cp = data['all_checkpoints']
    features = all_cp[:, :n_cp]
    targets = data['targets']

    feat_mean, feat_std = norm['feat_mean'], norm['feat_std']
    tgt_mean, tgt_std = float(norm['tgt_mean']), float(norm['tgt_std'])
    features_norm = (features - feat_mean) / feat_std

    # Same split as training
    n_total = len(features)
    n_train = int(0.8 * n_total)
    indices = np.random.RandomState(42).permutation(n_total)
    test_idx = indices[n_train:]

    X_test = features_norm[test_idx]
    y_mc_full = targets[test_idx]
    y_mc_partial = all_cp[test_idx, n_cp - 1]

    # ── LSTM Predictions ────────────────────────────────────────────────
    lstm_model = LSTMPredictor(input_size=1)
    lstm_model.load_state_dict(torch.load(
        os.path.join(save_dir, LSTM_MODEL_FILE), weights_only=True))
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred = lstm_model(torch.FloatTensor(X_test).unsqueeze(-1)).numpy().flatten() * tgt_std + tgt_mean

    # ── MLP Predictions ─────────────────────────────────────────────────
    mlp_model = MLPPredictor(input_size=n_cp)
    mlp_model.load_state_dict(torch.load(
        os.path.join(save_dir, MLP_MODEL_FILE), weights_only=True))
    mlp_model.eval()
    with torch.no_grad():
        mlp_pred = mlp_model(torch.FloatTensor(X_test)).numpy().flatten() * tgt_std + tgt_mean

    # ── Metrics ─────────────────────────────────────────────────────────
    def compute_metrics(predicted, true_value):
        errors = predicted - true_value
        mae = np.mean(np.abs(errors))
        mse = np.mean(errors ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs(errors) / abs(true_value)) * 100
        return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'Accuracy%': 100.0 - mape}

    lstm_m = compute_metrics(lstm_pred, analytical_value)
    mlp_m = compute_metrics(mlp_pred, analytical_value)
    mc_full_m = compute_metrics(y_mc_full, analytical_value)
    mc_partial_m = compute_metrics(y_mc_partial, analytical_value)

    # ── Print Report ────────────────────────────────────────────────────
    partial_M = (n_cp * BATCH_SIZE) // 1_000_000
    full_M = TOTAL_SAMPLES // 1_000_000

    print("=" * 70)
    print("   ACCURACY REPORT - vs TRUE Analytical Value")
    print("=" * 70)
    print()
    print(f"  Analytical Value:  {analytical_value:.10f}")
    print(f"  Test set size:     {len(y_mc_full)} samples")
    print(f"  Input checkpoints: {n_cp} ({partial_M}M of {full_M}M samples)")
    print()
    print(f"{'Metric':<22s} | {'Full MC':>12s} | {'Partial MC':>12s} | {'LSTM':>12s} | {'MLP':>12s}")
    print("-" * 70)
    print(f"{'MAE':<22s} | {mc_full_m['MAE']:>12.8f} | {mc_partial_m['MAE']:>12.8f} | {lstm_m['MAE']:>12.8f} | {mlp_m['MAE']:>12.8f}")
    print(f"{'MSE':<22s} | {mc_full_m['MSE']:>12.2e} | {mc_partial_m['MSE']:>12.2e} | {lstm_m['MSE']:>12.2e} | {mlp_m['MSE']:>12.2e}")
    print(f"{'RMSE':<22s} | {mc_full_m['RMSE']:>12.8f} | {mc_partial_m['RMSE']:>12.8f} | {lstm_m['RMSE']:>12.8f} | {mlp_m['RMSE']:>12.8f}")
    print(f"{'Accuracy (%)':<22s} | {mc_full_m['Accuracy%']:>12.6f} | {mc_partial_m['Accuracy%']:>12.6f} | {lstm_m['Accuracy%']:>12.6f} | {mlp_m['Accuracy%']:>12.6f}")
    print("-" * 70)
    print()

    # Sample predictions
    print("Sample Predictions vs Analytical (first 10):")
    print(f"{'#':<4s} | {'Analytical':>12s} | {'LSTM':>12s} | {'LSTM Err':>12s} | {'MLP':>12s} | {'MLP Err':>12s}")
    print("-" * 72)
    for i in range(min(10, len(y_mc_full))):
        print(f"{i+1:<4d} | {analytical_value:>12.8f} | {lstm_pred[i]:>12.8f} | "
              f"{lstm_pred[i]-analytical_value:>+12.8f} | {mlp_pred[i]:>12.8f} | "
              f"{mlp_pred[i]-analytical_value:>+12.8f}")
    print()

    print("SUMMARY:")
    print(f"  Full MC ({full_M}M):   Accuracy = {mc_full_m['Accuracy%']:.6f}%")
    print(f"  Partial MC ({partial_M}M):  Accuracy = {mc_partial_m['Accuracy%']:.6f}%")
    print(f"  LSTM (from {partial_M}M):   Accuracy = {lstm_m['Accuracy%']:.6f}%")
    print(f"  MLP  (from {partial_M}M):   Accuracy = {mlp_m['Accuracy%']:.6f}%")
    print()

    # ── Plots ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    methods = [f'Full MC\n({full_M}M)', f'Partial MC\n({partial_M}M)', 'LSTM', 'MLP']
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

    # MAE comparison
    maes = [mc_full_m['MAE'], mc_partial_m['MAE'], lstm_m['MAE'], mlp_m['MAE']]
    bars = axes[0].bar(methods, maes, color=colors, width=0.6, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, maes):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f'{val:.8f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[0].set_ylabel('MAE vs Analytical', fontsize=12)
    axes[0].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Accuracy comparison
    accs = [mc_full_m['Accuracy%'], mc_partial_m['Accuracy%'], lstm_m['Accuracy%'], mlp_m['Accuracy%']]
    bars = axes[1].bar(methods, accs, color=colors, width=0.6, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                     f'{val:.4f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Accuracy vs Analytical Value', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim(min(accs) - 0.005, 100.001)

    plt.tight_layout()
    path = os.path.join(save_dir, "accuracy_vs_analytical.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

    # Actual vs Predicted scatter
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, pred, name, color in [(axes[0], lstm_pred, 'LSTM', '#4CAF50'),
                                   (axes[1], mlp_pred, 'MLP', '#9C27B0')]:
        errors_pred = pred - analytical_value
        errors_mc = y_mc_full - analytical_value
        ax.scatter(errors_mc, errors_pred, alpha=0.5, s=20, color=color, edgecolors='none')
        lim = max(abs(errors_mc).max(), abs(errors_pred).max()) * 1.1
        ax.plot([-lim, lim], [-lim, lim], 'r--', linewidth=2, label='y=x')
        ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(0, color='gray', linestyle=':', alpha=0.5)
        m = compute_metrics(pred, analytical_value)
        ax.set_xlabel('Full MC Error (vs Analytical)', fontsize=12)
        ax.set_ylabel(f'{name} Error (vs Analytical)', fontsize=12)
        ax.set_title(f'{name}: Accuracy = {m["Accuracy%"]:.4f}%', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "error_vs_analytical.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    generate_accuracy_report()
