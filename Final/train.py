"""
Training Pipeline — Final Review
==================================
Trains LSTM, GRU, and MLP models with K-Fold Cross-Validation.
Reports mean ± std metrics for statistical rigor.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from models import LSTMPredictor, GRUPredictor, MLPPredictor
from config import (
    N_INPUT_CHECKPOINTS, N_EPOCHS, BATCH_SIZE_TRAIN, LEARNING_RATE,
    TRAIN_SPLIT, K_FOLDS, SAVE_DIR, DATASET_FILE, NORM_FILE,
    LSTM_MODEL_FILE, GRU_MODEL_FILE, MLP_MODEL_FILE, HISTORY_FILE,
    CV_RESULTS_FILE,
)


def load_dataset(data_path, n_input_checkpoints=N_INPUT_CHECKPOINTS):
    """Load and prepare the MC dataset."""
    data = np.load(data_path)
    features = data['all_checkpoints'][:, :n_input_checkpoints]
    targets = data['targets']
    return features, targets


def _train_single_model(model, X_train, y_train, n_epochs, batch_size, lr, verbose_tag=""):
    """Train a single model and return loss history."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    losses = []
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, y_b)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        losses.append(epoch_loss / n_batches)

    return losses


def _evaluate_model(model, X_test, y_test_np, tgt_mean, tgt_std):
    """Evaluate model and return denormalized predictions and metrics."""
    model.eval()
    with torch.no_grad():
        pred = model(X_test).numpy().flatten() * tgt_std + tgt_mean
    mae = np.mean(np.abs(pred - y_test_np))
    rmse = np.sqrt(np.mean((pred - y_test_np) ** 2))
    return pred, mae, rmse


def train_with_cv(
    data_path=None,
    n_input_checkpoints=N_INPUT_CHECKPOINTS,
    n_epochs=N_EPOCHS,
    batch_size=BATCH_SIZE_TRAIN,
    lr=LEARNING_RATE,
    k_folds=K_FOLDS,
    save_dir=SAVE_DIR,
    verbose=True,
):
    """
    Train all models with K-Fold Cross-Validation.
    Returns CV results with mean ± std metrics.
    """
    if data_path is None:
        data_path = os.path.join(save_dir, DATASET_FILE)

    features, targets = load_dataset(data_path, n_input_checkpoints)
    os.makedirs(save_dir, exist_ok=True)

    # Normalize using full dataset stats
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    tgt_mean = targets.mean()
    tgt_std = targets.std() + 1e-8
    features_norm = (features - feat_mean) / feat_std
    targets_norm = (targets - tgt_mean) / tgt_std

    # Save normalization params
    np.savez(
        os.path.join(save_dir, NORM_FILE),
        feat_mean=feat_mean, feat_std=feat_std,
        tgt_mean=tgt_mean, tgt_std=tgt_std,
        n_input_checkpoints=n_input_checkpoints,
    )

    n_total = len(features)
    indices = np.random.RandomState(42).permutation(n_total)
    fold_size = n_total // k_folds

    # Storage for CV results
    cv_results = {name: {'mae': [], 'rmse': []} for name in ['lstm', 'gru', 'mlp']}
    all_losses = {'lstm': [], 'gru': [], 'mlp': []}

    if verbose:
        print(f"K-Fold Cross-Validation (K={k_folds})")
        print(f"  Dataset size: {n_total}")
        print(f"  Fold size:    {fold_size}")
        print(f"  Epochs:       {n_epochs}")
        print()

    for fold in range(k_folds):
        if verbose:
            print(f"--- Fold {fold+1}/{k_folds} " + "-" * 34)

        # Split
        val_start = fold * fold_size
        val_end = val_start + fold_size
        val_idx = indices[val_start:val_end]
        train_idx = np.concatenate([indices[:val_start], indices[val_end:]])

        X_train_np = features_norm[train_idx]
        y_train_np = targets_norm[train_idx]
        X_val_np = features_norm[val_idx]
        y_val_raw = targets[val_idx]  # Denormalized for eval

        y_train_t = torch.FloatTensor(y_train_np).unsqueeze(-1)
        y_val_t_norm = torch.FloatTensor((targets[val_idx] - tgt_mean) / tgt_std).unsqueeze(-1)

        # Prepare inputs
        X_train_seq = torch.FloatTensor(X_train_np).unsqueeze(-1)
        X_val_seq = torch.FloatTensor(X_val_np).unsqueeze(-1)
        X_train_flat = torch.FloatTensor(X_train_np)
        X_val_flat = torch.FloatTensor(X_val_np)

        # Train LSTM
        lstm = LSTMPredictor(input_size=1)
        losses = _train_single_model(lstm, X_train_seq, y_train_t, n_epochs, batch_size, lr)
        _, mae, rmse = _evaluate_model(lstm, X_val_seq, y_val_raw, tgt_mean, tgt_std)
        cv_results['lstm']['mae'].append(mae)
        cv_results['lstm']['rmse'].append(rmse)
        if fold == k_folds - 1:
            all_losses['lstm'] = losses
        if verbose:
            print(f"  LSTM  -> MAE: {mae:.8f}, RMSE: {rmse:.8f}")

        # Train GRU
        gru = GRUPredictor(input_size=1)
        losses = _train_single_model(gru, X_train_seq, y_train_t, n_epochs, batch_size, lr)
        _, mae, rmse = _evaluate_model(gru, X_val_seq, y_val_raw, tgt_mean, tgt_std)
        cv_results['gru']['mae'].append(mae)
        cv_results['gru']['rmse'].append(rmse)
        if fold == k_folds - 1:
            all_losses['gru'] = losses
        if verbose:
            print(f"  GRU   -> MAE: {mae:.8f}, RMSE: {rmse:.8f}")

        # Train MLP
        mlp = MLPPredictor(input_size=n_input_checkpoints)
        losses = _train_single_model(mlp, X_train_flat, y_train_t, n_epochs, batch_size, lr)
        _, mae, rmse = _evaluate_model(mlp, X_val_flat, y_val_raw, tgt_mean, tgt_std)
        cv_results['mlp']['mae'].append(mae)
        cv_results['mlp']['rmse'].append(rmse)
        if fold == k_folds - 1:
            all_losses['mlp'] = losses
        if verbose:
            print(f"  MLP   -> MAE: {mae:.8f}, RMSE: {rmse:.8f}")
            print()

    # ── Final training on full 80/20 split (save best models) ───────
    if verbose:
        print("--- Final Training (80/20 split, saving models) " + "-" * 6)

    n_train = int(TRAIN_SPLIT * n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    X_train_np = features_norm[train_idx]
    y_train_np = targets_norm[train_idx]
    y_train_t = torch.FloatTensor(y_train_np).unsqueeze(-1)

    X_test_np = features_norm[test_idx]
    y_test_raw = targets[test_idx]

    # LSTM final
    lstm_final = LSTMPredictor(input_size=1)
    _train_single_model(lstm_final, torch.FloatTensor(X_train_np).unsqueeze(-1),
                        y_train_t, n_epochs, batch_size, lr)
    torch.save(lstm_final.state_dict(), os.path.join(save_dir, LSTM_MODEL_FILE))

    # GRU final
    gru_final = GRUPredictor(input_size=1)
    _train_single_model(gru_final, torch.FloatTensor(X_train_np).unsqueeze(-1),
                        y_train_t, n_epochs, batch_size, lr)
    torch.save(gru_final.state_dict(), os.path.join(save_dir, GRU_MODEL_FILE))

    # MLP final
    mlp_final = MLPPredictor(input_size=n_input_checkpoints)
    _train_single_model(mlp_final, torch.FloatTensor(X_train_np),
                        y_train_t, n_epochs, batch_size, lr)
    torch.save(mlp_final.state_dict(), os.path.join(save_dir, MLP_MODEL_FILE))

    # Save training history
    np.savez(
        os.path.join(save_dir, HISTORY_FILE),
        lstm_losses=np.array(all_losses['lstm']),
        gru_losses=np.array(all_losses['gru']),
        mlp_losses=np.array(all_losses['mlp']),
    )

    # Save CV results
    cv_summary = {}
    for name in ['lstm', 'gru', 'mlp']:
        cv_summary[f'{name}_mae_mean'] = np.mean(cv_results[name]['mae'])
        cv_summary[f'{name}_mae_std'] = np.std(cv_results[name]['mae'])
        cv_summary[f'{name}_rmse_mean'] = np.mean(cv_results[name]['rmse'])
        cv_summary[f'{name}_rmse_std'] = np.std(cv_results[name]['rmse'])
        cv_summary[f'{name}_mae_folds'] = np.array(cv_results[name]['mae'])
        cv_summary[f'{name}_rmse_folds'] = np.array(cv_results[name]['rmse'])

    np.savez(os.path.join(save_dir, CV_RESULTS_FILE), **cv_summary)

    # Print summary
    if verbose:
        print()
        print("=" * 60)
        print("  CROSS-VALIDATION RESULTS (mean ± std)")
        print("=" * 60)
        print(f"{'Model':<8s} | {'MAE':>20s} | {'RMSE':>20s}")
        print("-" * 55)
        for name in ['lstm', 'gru', 'mlp']:
            mae_m = np.mean(cv_results[name]['mae'])
            mae_s = np.std(cv_results[name]['mae'])
            rmse_m = np.mean(cv_results[name]['rmse'])
            rmse_s = np.std(cv_results[name]['rmse'])
            print(f"{name.upper():<8s} | {mae_m:.8f} ± {mae_s:.8f} | {rmse_m:.8f} ± {rmse_s:.8f}")
        print()

    return cv_results, all_losses


if __name__ == "__main__":
    train_with_cv()
