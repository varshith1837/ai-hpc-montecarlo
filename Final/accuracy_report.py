"""
Accuracy Report — Final Review
================================
Computes accuracy metrics for LSTM, GRU, MLP, and Ensemble
against the TRUE ANALYTICAL VALUE. Includes confidence intervals.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import LSTMPredictor, GRUPredictor, MLPPredictor
from monte_carlo_hpc import get_analytical_value
from config import (
    SAVE_DIR, DATASET_FILE, NORM_FILE,
    LSTM_MODEL_FILE, GRU_MODEL_FILE, MLP_MODEL_FILE,
    N_INPUT_CHECKPOINTS, BATCH_SIZE, TOTAL_SAMPLES, DEFAULT_DIM,
)


def generate_accuracy_report(save_dir=SAVE_DIR, dimensions=DEFAULT_DIM):
    """Generate comprehensive accuracy report with all models."""

    analytical = get_analytical_value(dimensions)

    data = np.load(os.path.join(save_dir, DATASET_FILE))
    norm = np.load(os.path.join(save_dir, NORM_FILE))
    n_cp = int(norm['n_input_checkpoints'])

    features = data['all_checkpoints'][:, :n_cp]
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
    y_mc_partial = data['all_checkpoints'][test_idx, n_cp - 1]

    # Load models and predict
    predictions = {}

    for name, Model, load_file, use_seq in [
        ('LSTM', LSTMPredictor, LSTM_MODEL_FILE, True),
        ('GRU', GRUPredictor, GRU_MODEL_FILE, True),
    ]:
        model = Model(input_size=1)
        model.load_state_dict(torch.load(os.path.join(save_dir, load_file), weights_only=True))
        model.eval()
        with torch.no_grad():
            pred = model(torch.FloatTensor(X_test).unsqueeze(-1)).numpy().flatten() * tgt_std + tgt_mean
        predictions[name] = pred

    mlp = MLPPredictor(input_size=n_cp)
    mlp.load_state_dict(torch.load(os.path.join(save_dir, MLP_MODEL_FILE), weights_only=True))
    mlp.eval()
    with torch.no_grad():
        predictions['MLP'] = mlp(torch.FloatTensor(X_test)).numpy().flatten() * tgt_std + tgt_mean

    predictions['Ensemble'] = (predictions['LSTM'] + predictions['GRU'] + predictions['MLP']) / 3.0

    # Compute metrics
    def compute_metrics(predicted, true_value):
        errors = predicted - true_value
        mae = np.mean(np.abs(errors))
        mse = np.mean(errors ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs(errors) / abs(true_value)) * 100
        return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'Accuracy%': 100.0 - mape}

    all_metrics = {
        'Full MC': compute_metrics(y_mc_full, analytical),
        'Partial MC': compute_metrics(y_mc_partial, analytical),
    }
    for name, pred in predictions.items():
        all_metrics[name] = compute_metrics(pred, analytical)

    # Print report
    partial_M = (n_cp * BATCH_SIZE) // 1_000_000
    full_M = TOTAL_SAMPLES // 1_000_000

    print("=" * 80)
    print("   ACCURACY REPORT — vs TRUE Analytical Value")
    print("=" * 80)
    print(f"  Analytical Value:  {analytical:.10f}")
    print(f"  Dimensions:        {dimensions}D")
    print(f"  Test set size:     {len(y_mc_full)} samples")
    print()

    header = f"{'Metric':<15s}"
    for name in ['Full MC', 'Partial MC', 'LSTM', 'GRU', 'MLP', 'Ensemble']:
        header += f" | {name:>10s}"
    print(header)
    print("-" * 90)

    for metric in ['MAE', 'RMSE', 'Accuracy%']:
        row = f"{metric:<15s}"
        for name in ['Full MC', 'Partial MC', 'LSTM', 'GRU', 'MLP', 'Ensemble']:
            val = all_metrics[name][metric]
            if metric == 'Accuracy%':
                row += f" | {val:>10.6f}"
            else:
                row += f" | {val:>10.8f}"
        print(row)

    print("-" * 90)
    print()

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    methods = ['Full MC', 'Partial MC', 'LSTM', 'GRU', 'MLP', 'Ensemble']
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#00BCD4', '#9C27B0', '#F44336']

    # MAE comparison
    maes = [all_metrics[m]['MAE'] for m in methods]
    bars = axes[0].bar(methods, maes, color=colors, width=0.55, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, maes):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f'{val:.6f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    axes[0].set_ylabel('MAE vs Analytical', fontsize=12)
    axes[0].set_title('Mean Absolute Error Comparison', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=15)

    # Accuracy comparison
    accs = [all_metrics[m]['Accuracy%'] for m in methods]
    bars = axes[1].bar(methods, accs, color=colors, width=0.55, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, accs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0001,
                     f'{val:.4f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Accuracy vs Analytical Value', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim(min(accs) - 0.005, 100.001)
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "accuracy_vs_analytical.png"), dpi=150)
    plt.close()
    print(f"Saved: accuracy_vs_analytical.png")

    # Error scatter
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, name, color in zip(axes, ['LSTM', 'GRU', 'MLP'],
                                ['#4CAF50', '#00BCD4', '#9C27B0']):
        err_mc = y_mc_full - analytical
        err_pred = predictions[name] - analytical
        ax.scatter(err_mc, err_pred, alpha=0.5, s=15, color=color, edgecolors='none')
        lim = max(abs(err_mc).max(), abs(err_pred).max()) * 1.1
        ax.plot([-lim, lim], [-lim, lim], 'r--', linewidth=2)
        ax.axhline(0, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(0, color='gray', linestyle=':', alpha=0.5)
        m = all_metrics[name]
        ax.set_xlabel('Full MC Error', fontsize=11)
        ax.set_ylabel(f'{name} Error', fontsize=11)
        ax.set_title(f'{name}: {m["Accuracy%"]:.4f}%', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "error_vs_analytical.png"), dpi=150)
    plt.close()
    print(f"Saved: error_vs_analytical.png")

    return all_metrics


if __name__ == "__main__":
    generate_accuracy_report()
