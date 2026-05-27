"""
Training Pipeline
=================
Trains LSTM and MLP models on HPC-generated Monte Carlo dataset.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from models import LSTMPredictor, MLPPredictor
from config import (
    N_INPUT_CHECKPOINTS, N_EPOCHS, BATCH_SIZE_TRAIN, LEARNING_RATE,
    TRAIN_SPLIT, SAVE_DIR, DATASET_FILE, NORM_FILE,
    LSTM_MODEL_FILE, MLP_MODEL_FILE, HISTORY_FILE,
)


def load_dataset(data_path: str, n_input_checkpoints: int = N_INPUT_CHECKPOINTS):
    """Load and prepare the MC dataset."""
    data = np.load(data_path)
    all_cp = data['all_checkpoints']
    features = all_cp[:, :n_input_checkpoints]
    targets = data['targets']
    return features, targets


def train_models(
    data_path: str = None,
    n_input_checkpoints: int = N_INPUT_CHECKPOINTS,
    n_epochs: int = N_EPOCHS,
    batch_size: int = BATCH_SIZE_TRAIN,
    learning_rate: float = LEARNING_RATE,
    save_dir: str = SAVE_DIR,
    verbose: bool = True,
) -> dict:
    """
    Train both LSTM and MLP models.

    Returns
    -------
    history : dict with training losses and test metrics.
    """
    if data_path is None:
        data_path = os.path.join(save_dir, DATASET_FILE)

    features, targets = load_dataset(data_path, n_input_checkpoints)

    # Normalize
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    tgt_mean = targets.mean()
    tgt_std = targets.std() + 1e-8

    features_norm = (features - feat_mean) / feat_std
    targets_norm = (targets - tgt_mean) / tgt_std

    # Train/test split
    n_total = len(features)
    n_train = int(TRAIN_SPLIT * n_total)
    indices = np.random.RandomState(42).permutation(n_total)

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    X_train, y_train = features_norm[train_idx], targets_norm[train_idx]
    X_test, y_test = features_norm[test_idx], targets_norm[test_idx]

    if verbose:
        print(f"Training data: {X_train.shape[0]} samples")
        print(f"Test data:     {X_test.shape[0]} samples")
        print(f"Input checkpoints: {n_input_checkpoints}")
        print()

    # Save normalization parameters
    os.makedirs(save_dir, exist_ok=True)
    np.savez(
        os.path.join(save_dir, NORM_FILE),
        feat_mean=feat_mean, feat_std=feat_std,
        tgt_mean=tgt_mean, tgt_std=tgt_std,
        n_input_checkpoints=n_input_checkpoints,
    )

    criterion = nn.MSELoss()
    y_train_t = torch.FloatTensor(y_train).unsqueeze(-1)
    y_test_t = torch.FloatTensor(y_test).unsqueeze(-1)

    history = {}

    # ── Train LSTM ──────────────────────────────────────────────────────
    if verbose:
        print("Training LSTM model...")

    lstm_model = LSTMPredictor(input_size=1)
    lstm_optimizer = torch.optim.Adam(lstm_model.parameters(), lr=learning_rate)

    X_train_lstm = torch.FloatTensor(X_train).unsqueeze(-1)
    X_test_lstm = torch.FloatTensor(X_test).unsqueeze(-1)

    train_ds = TensorDataset(X_train_lstm, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    lstm_losses = []
    for epoch in range(n_epochs):
        lstm_model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_b, y_b in train_loader:
            lstm_optimizer.zero_grad()
            pred = lstm_model(X_b)
            loss = criterion(pred, y_b)
            loss.backward()
            lstm_optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches
        lstm_losses.append(avg_loss)
        if verbose and (epoch + 1) % 30 == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs} - Loss: {avg_loss:.6f}")

    # Evaluate LSTM
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred = lstm_model(X_test_lstm)

    lstm_pred_np = lstm_pred.numpy().flatten() * tgt_std + tgt_mean
    y_test_np = y_test * tgt_std + tgt_mean

    lstm_mae = np.mean(np.abs(lstm_pred_np - y_test_np))
    lstm_mse = np.mean((lstm_pred_np - y_test_np) ** 2)
    lstm_rmse = np.sqrt(lstm_mse)

    if verbose:
        print(f"  LSTM Test MAE:  {lstm_mae:.10f}")
        print(f"  LSTM Test RMSE: {lstm_rmse:.10f}")
        print()

    torch.save(lstm_model.state_dict(), os.path.join(save_dir, LSTM_MODEL_FILE))
    history.update(lstm_losses=lstm_losses, lstm_test_mae=lstm_mae,
                   lstm_test_mse=lstm_mse, lstm_test_rmse=lstm_rmse)

    # ── Train MLP ───────────────────────────────────────────────────────
    if verbose:
        print("Training MLP model...")

    mlp_model = MLPPredictor(input_size=n_input_checkpoints)
    mlp_optimizer = torch.optim.Adam(mlp_model.parameters(), lr=learning_rate)

    X_train_mlp = torch.FloatTensor(X_train)
    X_test_mlp = torch.FloatTensor(X_test)

    mlp_ds = TensorDataset(X_train_mlp, y_train_t)
    mlp_loader = DataLoader(mlp_ds, batch_size=batch_size, shuffle=True)

    mlp_losses = []
    for epoch in range(n_epochs):
        mlp_model.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_b, y_b in mlp_loader:
            mlp_optimizer.zero_grad()
            pred = mlp_model(X_b)
            loss = criterion(pred, y_b)
            loss.backward()
            mlp_optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches
        mlp_losses.append(avg_loss)
        if verbose and (epoch + 1) % 30 == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs} - Loss: {avg_loss:.6f}")

    # Evaluate MLP
    mlp_model.eval()
    with torch.no_grad():
        mlp_pred = mlp_model(X_test_mlp)

    mlp_pred_np = mlp_pred.numpy().flatten() * tgt_std + tgt_mean
    mlp_mae = np.mean(np.abs(mlp_pred_np - y_test_np))
    mlp_mse = np.mean((mlp_pred_np - y_test_np) ** 2)
    mlp_rmse = np.sqrt(mlp_mse)

    if verbose:
        print(f"  MLP Test MAE:  {mlp_mae:.10f}")
        print(f"  MLP Test RMSE: {mlp_rmse:.10f}")
        print()

    torch.save(mlp_model.state_dict(), os.path.join(save_dir, MLP_MODEL_FILE))
    history.update(mlp_losses=mlp_losses, mlp_test_mae=mlp_mae,
                   mlp_test_mse=mlp_mse, mlp_test_rmse=mlp_rmse)

    # Save training history
    np.savez(
        os.path.join(save_dir, HISTORY_FILE),
        lstm_losses=np.array(lstm_losses),
        mlp_losses=np.array(mlp_losses),
    )

    if verbose:
        print("=" * 50)
        print("Training Complete!")
        print(f"  LSTM - MAE: {lstm_mae:.10f}, RMSE: {lstm_rmse:.10f}")
        print(f"  MLP  - MAE: {mlp_mae:.10f}, RMSE: {mlp_rmse:.10f}")

    return history


if __name__ == "__main__":
    train_models()
