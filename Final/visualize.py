"""
Visualization — Final Review
==============================
Generates all plots: convergence, training loss (LSTM/GRU/MLP),
error distributions, prediction comparison, k-fold CV box plots,
speedup curves, dynamic halting, and multi-dimensional scaling.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from monte_carlo_hpc import monte_carlo_integrate, get_analytical_value
from config import (
    TOTAL_SAMPLES, BATCH_SIZE, SAVE_DIR, HISTORY_FILE,
    N_INPUT_CHECKPOINTS, CV_RESULTS_FILE, SPEEDUP_FILE,
    DIMENSIONS, DEFAULT_DIM,
)


def plot_convergence_curve(save_dir=SAVE_DIR):
    """Plot MC convergence with AI takeover line."""
    checkpoints, final = monte_carlo_integrate(seed=42, dimensions=DEFAULT_DIM, use_openmp=True)
    samples = [cp['n_samples'] for cp in checkpoints]
    estimates = [cp['estimate'] for cp in checkpoints]
    analytical = get_analytical_value(DEFAULT_DIM)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(samples, estimates, 'bo-', linewidth=2, markersize=8, label='MC Estimate')
    ax.axhline(y=analytical, color='r', linestyle='--', linewidth=1.5,
               label=f'Analytical ({analytical:.8f})')
    cutoff = samples[N_INPUT_CHECKPOINTS - 1]
    ax.axvline(x=cutoff, color='green', linestyle=':', linewidth=2, alpha=0.7,
               label=f'AI Takeover ({cutoff:,} samples)')
    ax.set_xlabel('Number of Samples', fontsize=13)
    ax.set_ylabel('Integral Estimate', fontsize=13)
    ax.set_title(f'Monte Carlo Convergence ({DEFAULT_DIM}D, {TOTAL_SAMPLES:,} samples)',
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "convergence_curve.png"), dpi=150)
    plt.close()
    print(f"  Saved: convergence_curve.png")


def plot_training_loss(save_dir=SAVE_DIR):
    """Plot training loss for LSTM, GRU, MLP."""
    path = os.path.join(save_dir, HISTORY_FILE)
    if not os.path.exists(path):
        print("  Warning: Training history not found, skipping.")
        return

    h = np.load(path)
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(h['lstm_losses']) + 1)
    ax.plot(epochs, h['lstm_losses'], 'b-', linewidth=2, label='LSTM', alpha=0.8)
    ax.plot(epochs, h['gru_losses'], 'g-', linewidth=2, label='GRU', alpha=0.8)
    ax.plot(epochs, h['mlp_losses'], 'r-', linewidth=2, label='MLP', alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Training Loss (MSE)', fontsize=13)
    ax.set_title('Training Loss: LSTM vs GRU vs MLP', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_loss.png"), dpi=150)
    plt.close()
    print(f"  Saved: training_loss.png")


def plot_cv_boxplots(save_dir=SAVE_DIR):
    """Box plots showing k-fold CV MAE distribution per model."""
    path = os.path.join(save_dir, CV_RESULTS_FILE)
    if not os.path.exists(path):
        print("  Warning: CV results not found, skipping.")
        return

    cv = np.load(path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # MAE box plot
    mae_data = [cv['lstm_mae_folds'], cv['gru_mae_folds'], cv['mlp_mae_folds']]
    bp = axes[0].boxplot(mae_data, labels=['LSTM', 'GRU', 'MLP'], patch_artist=True,
                          widths=0.5)
    colors = ['#2196F3', '#4CAF50', '#9C27B0']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[0].set_ylabel('MAE', fontsize=12)
    axes[0].set_title('K-Fold CV: MAE Distribution', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # RMSE box plot
    rmse_data = [cv['lstm_rmse_folds'], cv['gru_rmse_folds'], cv['mlp_rmse_folds']]
    bp = axes[1].boxplot(rmse_data, labels=['LSTM', 'GRU', 'MLP'], patch_artist=True,
                          widths=0.5)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[1].set_ylabel('RMSE', fontsize=12)
    axes[1].set_title('K-Fold CV: RMSE Distribution', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "cv_boxplots.png"), dpi=150)
    plt.close()
    print(f"  Saved: cv_boxplots.png")


def plot_speedup_curves(save_dir=SAVE_DIR):
    """Plot actual vs Amdahl's Law theoretical speedup."""
    path = os.path.join(save_dir, SPEEDUP_FILE)
    if not os.path.exists(path):
        print("  Warning: Speedup results not found, skipping.")
        return

    data = np.load(path)
    workers = data['worker_counts']
    threads = data['thread_counts']
    actual = data['speedup_matrix']
    theoretical = data['theoretical_speedup']
    P = float(data['parallel_fraction'])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Speedup vs total parallelism
    parallelism = []
    actual_speeds = []
    theo_speeds = []
    labels = []
    for wi, w in enumerate(workers):
        for ti, t in enumerate(threads):
            total = int(w) * int(t)
            parallelism.append(total)
            actual_speeds.append(actual[wi, ti])
            theo_speeds.append(theoretical[wi, ti])
            labels.append(f"{int(w)}W×{int(t)}T")

    sort_idx = np.argsort(parallelism)
    parallelism = [parallelism[i] for i in sort_idx]
    actual_speeds = [actual_speeds[i] for i in sort_idx]
    theo_speeds = [theo_speeds[i] for i in sort_idx]
    labels = [labels[i] for i in sort_idx]

    axes[0].plot(parallelism, actual_speeds, 'bo-', linewidth=2, markersize=8, label='Actual')
    axes[0].plot(parallelism, theo_speeds, 'r--', linewidth=2, markersize=6, label=f"Amdahl's (P={P:.2f})")
    axes[0].plot(parallelism, parallelism, 'k:', linewidth=1, alpha=0.4, label='Ideal (linear)')
    axes[0].set_xlabel('Total Parallelism (Workers × Threads)', fontsize=12)
    axes[0].set_ylabel('Speedup', fontsize=12)
    axes[0].set_title('Speedup vs Parallelism Level', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Efficiency
    efficiency = [a / p * 100 for a, p in zip(actual_speeds, parallelism)]
    bars = axes[1].bar(labels, efficiency, color='#4CAF50', alpha=0.7, edgecolor='black', linewidth=0.5)
    for bar, eff in zip(bars, efficiency):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f'{eff:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    axes[1].set_xlabel('Configuration', fontsize=12)
    axes[1].set_ylabel('Parallel Efficiency (%)', fontsize=12)
    axes[1].set_title('Parallel Efficiency per Configuration', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim(0, 110)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "speedup_curves.png"), dpi=150)
    plt.close()
    print(f"  Saved: speedup_curves.png")


def plot_prediction_comparison(results, save_dir=SAVE_DIR):
    """Bar chart comparing all methods including GRU and Ensemble."""
    methods = ['Full MC\n(10M)', f'Partial MC\n({results["partial_samples"]//1_000_000}M)',
               'LSTM', 'GRU', 'MLP', 'Ensemble']
    values = [results['full_mc'], results['partial_mc'],
              results['lstm_prediction'], results['gru_prediction'],
              results['mlp_prediction'], results['ensemble_prediction']]
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#00BCD4', '#9C27B0', '#F44336']

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(methods, values, color=colors, width=0.55, edgecolor='black', linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.00001,
                f'{val:.8f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    analytical = results.get('analytical')
    if analytical:
        ax.axhline(y=analytical, color='red', linestyle='--', linewidth=1.5,
                   label=f'Analytical ({analytical:.8f})')
        ax.legend(fontsize=11)

    ax.set_ylabel('Integral Estimate', fontsize=13)
    ax.set_title('Prediction Comparison: All Methods', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    all_vals = values + ([analytical] if analytical else [])
    ax.set_ylim(min(all_vals) - 0.001, max(all_vals) + 0.001)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "prediction_comparison.png"), dpi=150)
    plt.close()
    print(f"  Saved: prediction_comparison.png")


def plot_error_distribution(save_dir=SAVE_DIR):
    """Error distribution histogram for all 3 models."""
    import torch
    from models import LSTMPredictor, GRUPredictor, MLPPredictor
    from config import NORM_FILE, LSTM_MODEL_FILE, GRU_MODEL_FILE, MLP_MODEL_FILE

    data = np.load(os.path.join(save_dir, "mc_dataset.npz"))
    norm = np.load(os.path.join(save_dir, NORM_FILE))
    n_cp = int(norm['n_input_checkpoints'])
    feat_mean, feat_std = norm['feat_mean'], norm['feat_std']
    tgt_mean, tgt_std = float(norm['tgt_mean']), float(norm['tgt_std'])

    features = data['all_checkpoints'][:, :n_cp]
    targets = data['targets']
    features_norm = (features - feat_mean) / feat_std

    n_total = len(features)
    test_idx = np.random.RandomState(42).permutation(n_total)[int(0.8 * n_total):]
    X_test = features_norm[test_idx]
    y_test = targets[test_idx]

    predictions = {}
    for name, Model, load_file in [
        ('LSTM', LSTMPredictor, LSTM_MODEL_FILE),
        ('GRU', GRUPredictor, GRU_MODEL_FILE),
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

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'LSTM': '#2196F3', 'GRU': '#4CAF50', 'MLP': '#9C27B0'}
    for name, pred in predictions.items():
        ax.hist(pred - y_test, bins=40, alpha=0.5, color=colors[name],
                label=name, edgecolor='black', linewidth=0.3)
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Prediction Error (Predicted - True)', fontsize=13)
    ax.set_ylabel('Frequency', fontsize=13)
    ax.set_title('Prediction Error Distribution', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "error_distribution.png"), dpi=150)
    plt.close()
    print(f"  Saved: error_distribution.png")


def plot_dimension_scaling(save_dir=SAVE_DIR):
    """Plot accuracy across different dimensions (2D, 3D, 5D, 10D)."""
    dim_results = []
    for dim in DIMENSIONS:
        analytical = get_analytical_value(dim)
        errors = []
        for seed in range(10):  # Quick 10-run test per dimension
            _, final = monte_carlo_integrate(
                total_samples=1_000_000, batch_size=100_000,
                seed=seed * 100, dimensions=dim, use_openmp=True,
            )
            errors.append(abs(final - analytical))
        dim_results.append({
            'dim': dim, 'analytical': analytical,
            'mean_error': np.mean(errors), 'std_error': np.std(errors),
        })

    fig, ax = plt.subplots(figsize=(10, 6))
    dims = [r['dim'] for r in dim_results]
    means = [r['mean_error'] for r in dim_results]
    stds = [r['std_error'] for r in dim_results]

    ax.bar(range(len(dims)), means, yerr=stds, capsize=8,
           color=['#2196F3', '#4CAF50', '#FF9800', '#F44336'], alpha=0.7,
           edgecolor='black', linewidth=0.5, width=0.5)
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([f'{d}D' for d in dims], fontsize=12)
    ax.set_ylabel('Mean Absolute Error (1M samples)', fontsize=12)
    ax.set_title('MC Error Scaling Across Dimensions', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.0001, f'{m:.6f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dimension_scaling.png"), dpi=150)
    plt.close()
    print(f"  Saved: dimension_scaling.png")


def plot_dynamic_halting(halting_results, save_dir=SAVE_DIR):
    """Plot dynamic halting predictions vs checkpoints."""
    preds = halting_results['predictions']
    cps = [p['checkpoint'] for p in preds]
    mc_ests = [p['mc_estimate'] for p in preds]
    ai_preds = [p['ai_prediction'] for p in preds]
    analytical = halting_results['analytical']

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(cps, mc_ests, 'bo-', linewidth=2, markersize=8, label='MC Estimate')
    ax.plot(cps, ai_preds, 'gs-', linewidth=2, markersize=8, label='AI Prediction')
    ax.axhline(y=analytical, color='r', linestyle='--', linewidth=1.5,
               label=f'Analytical ({analytical:.8f})')

    if halting_results['halted_early']:
        halt_cp = halting_results['halt_checkpoint']
        ax.axvline(x=halt_cp, color='orange', linestyle=':', linewidth=3,
                   label=f'Dynamic Halt (CP {halt_cp})')

    ax.set_xlabel('Checkpoint', fontsize=13)
    ax.set_ylabel('Estimate', fontsize=13)
    ax.set_title(f'Dynamic Halting: {halting_results["compute_saved_pct"]:.0f}% Compute Saved',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "dynamic_halting.png"), dpi=150)
    plt.close()
    print(f"  Saved: dynamic_halting.png")


def generate_all_plots(results=None, halting_results=None, save_dir=SAVE_DIR):
    """Generate all visualization plots."""
    os.makedirs(save_dir, exist_ok=True)
    print("\nGenerating Visualizations")
    print("=" * 40)

    plot_convergence_curve(save_dir)
    plot_training_loss(save_dir)
    plot_cv_boxplots(save_dir)
    plot_error_distribution(save_dir)
    plot_dimension_scaling(save_dir)

    if results is not None:
        plot_prediction_comparison(results, save_dir)

    if halting_results is not None:
        plot_dynamic_halting(halting_results, save_dir)

    # Speedup curves (if data exists)
    plot_speedup_curves(save_dir)

    print("\nAll visualizations saved to:", save_dir)


if __name__ == "__main__":
    generate_all_plots()
