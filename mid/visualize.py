"""
Validation and Visualization
=============================
Generates all required plots and convergence analysis.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from monte_carlo_hpc import monte_carlo_integrate, get_analytical_value
from config import TOTAL_SAMPLES, BATCH_SIZE, SAVE_DIR, HISTORY_FILE, N_INPUT_CHECKPOINTS


def plot_convergence_curve(save_dir: str = SAVE_DIR):
    """Plot Monte Carlo estimate vs. number of samples."""
    checkpoints, final = monte_carlo_integrate(seed=42, use_openmp=True)

    samples = [cp['n_samples'] for cp in checkpoints]
    estimates = [cp['estimate'] for cp in checkpoints]

    try:
        analytical = get_analytical_value()
    except ImportError:
        analytical = None

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(samples, estimates, 'bo-', linewidth=2, markersize=8, label='MC Estimate')

    if analytical is not None:
        ax.axhline(y=analytical, color='r', linestyle='--', linewidth=1.5,
                   label=f'Analytical Value ({analytical:.8f})')

    # Mark the AI cutoff point
    cutoff_idx = N_INPUT_CHECKPOINTS - 1
    ax.axvline(x=samples[cutoff_idx], color='green', linestyle=':', linewidth=2,
               alpha=0.7, label=f'AI takes over ({samples[cutoff_idx]:,} samples)')

    ax.set_xlabel('Number of Samples', fontsize=13)
    ax.set_ylabel('Integral Estimate', fontsize=13)
    ax.set_title(f'Monte Carlo Convergence Curve ({TOTAL_SAMPLES:,} samples)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))

    plt.tight_layout()
    path = os.path.join(save_dir, "convergence_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_error_vs_samples(save_dir: str = SAVE_DIR):
    """Plot absolute error at each checkpoint."""
    checkpoints, final = monte_carlo_integrate(seed=42, use_openmp=True)

    try:
        reference = get_analytical_value()
        ref_label = "Analytical"
    except ImportError:
        reference = final
        ref_label = "Full MC"

    samples = [cp['n_samples'] for cp in checkpoints]
    errors = [abs(cp['estimate'] - reference) for cp in checkpoints]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(samples, errors, 'rs-', linewidth=2, markersize=8,
                label=f'|Estimate - {ref_label}|')

    n_arr = np.array(samples, dtype=float)
    scale = errors[0] * np.sqrt(n_arr[0])
    theoretical = scale / np.sqrt(n_arr)
    ax.semilogy(samples, theoretical, 'k--', linewidth=1, alpha=0.6,
                label=r'$O(1/\sqrt{N})$ theoretical')

    ax.set_xlabel('Number of Samples', fontsize=13)
    ax.set_ylabel('Absolute Error', fontsize=13)
    ax.set_title('Error vs. Number of Samples', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))

    plt.tight_layout()
    path = os.path.join(save_dir, "error_vs_samples.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_prediction_comparison(results: dict, save_dir: str = SAVE_DIR):
    """Bar chart comparing all methods."""
    methods = ['Full MC\n(10M)', f'Partial MC\n({results["partial_samples"]//1_000_000}M)',
               'LSTM\nPrediction', 'MLP\nPrediction']
    values = [results['full_mc'], results['partial_mc'],
              results['lstm_prediction'], results['mlp_prediction']]
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(methods, values, color=colors, width=0.6, edgecolor='black', linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.00001,
                f'{val:.8f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    if results.get('analytical') is not None:
        ax.axhline(y=results['analytical'], color='red', linestyle='--', linewidth=1.5,
                   label=f'Analytical ({results["analytical"]:.8f})')
        ax.legend(fontsize=11)

    ax.set_ylabel('Integral Estimate', fontsize=13)
    ax.set_title('Prediction Comparison: Full MC vs. Partial MC vs. AI Models',
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    all_vals = values + ([results['analytical']] if results.get('analytical') else [])
    y_min = min(all_vals) - 0.001
    y_max = max(all_vals) + 0.001
    ax.set_ylim(y_min, y_max)

    plt.tight_layout()
    path = os.path.join(save_dir, "prediction_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_training_loss(save_dir: str = SAVE_DIR):
    """Plot training loss curves for LSTM vs. MLP."""
    history_path = os.path.join(save_dir, HISTORY_FILE)
    if not os.path.exists(history_path):
        print("  Warning: Training history not found, skipping.")
        return

    history = np.load(history_path)
    lstm_losses = history['lstm_losses']
    mlp_losses = history['mlp_losses']

    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(lstm_losses) + 1)
    ax.plot(epochs, lstm_losses, 'b-', linewidth=2, label='LSTM', alpha=0.8)
    ax.plot(epochs, mlp_losses, 'r-', linewidth=2, label='MLP', alpha=0.8)

    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Training Loss (MSE)', fontsize=13)
    ax.set_title('Training Loss: LSTM vs. MLP', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    path = os.path.join(save_dir, "training_loss.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_error_distribution(save_dir: str = SAVE_DIR):
    """Plot error distribution of AI predictions on test set."""
    import torch
    from models import LSTMPredictor, MLPPredictor
    from config import NORM_FILE, LSTM_MODEL_FILE, MLP_MODEL_FILE

    data = np.load(os.path.join(save_dir, "mc_dataset.npz"))
    norm = np.load(os.path.join(save_dir, NORM_FILE))
    n_cp = int(norm['n_input_checkpoints'])

    features = data['all_checkpoints'][:, :n_cp]
    targets = data['targets']

    feat_mean, feat_std = norm['feat_mean'], norm['feat_std']
    tgt_mean, tgt_std = float(norm['tgt_mean']), float(norm['tgt_std'])
    features_norm = (features - feat_mean) / feat_std

    n_total = len(features)
    n_train = int(0.8 * n_total)
    test_idx = np.random.RandomState(42).permutation(n_total)[n_train:]

    X_test = features_norm[test_idx]
    y_test = targets[test_idx]

    lstm_model = LSTMPredictor(input_size=1)
    lstm_model.load_state_dict(torch.load(
        os.path.join(save_dir, LSTM_MODEL_FILE), weights_only=True))
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred = lstm_model(torch.FloatTensor(X_test).unsqueeze(-1)).numpy().flatten() * tgt_std + tgt_mean

    mlp_model = MLPPredictor(input_size=n_cp)
    mlp_model.load_state_dict(torch.load(
        os.path.join(save_dir, MLP_MODEL_FILE), weights_only=True))
    mlp_model.eval()
    with torch.no_grad():
        mlp_pred = mlp_model(torch.FloatTensor(X_test)).numpy().flatten() * tgt_std + tgt_mean

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(lstm_pred - y_test, bins=40, alpha=0.6, color='#2196F3', label='LSTM', edgecolor='black')
    ax.hist(mlp_pred - y_test, bins=40, alpha=0.6, color='#FF9800', label='MLP', edgecolor='black')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5)

    ax.set_xlabel('Prediction Error (Predicted - True)', fontsize=13)
    ax.set_ylabel('Frequency', fontsize=13)
    ax.set_title('Prediction Error Distribution', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "error_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def generate_all_plots(results: dict = None, save_dir: str = SAVE_DIR):
    """Generate all visualization plots."""
    os.makedirs(save_dir, exist_ok=True)
    print("\nGenerating Visualizations")
    print("=" * 40)

    plot_convergence_curve(save_dir)
    plot_error_vs_samples(save_dir)
    plot_training_loss(save_dir)
    plot_error_distribution(save_dir)

    if results is not None:
        plot_prediction_comparison(results, save_dir)

    print("\nAll visualizations saved to:", save_dir)


if __name__ == "__main__":
    generate_all_plots()
