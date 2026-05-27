"""
AI Models — Final Review
=========================
LSTM, GRU, MLP, and Ensemble models for predicting MC convergence.
"""

import torch
import torch.nn as nn
from config import (
    LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS,
    GRU_HIDDEN_SIZE, GRU_NUM_LAYERS,
    MLP_HIDDEN_SIZES, N_INPUT_CHECKPOINTS,
)


class LSTMPredictor(nn.Module):
    """
    LSTM model for predicting final MC estimate from checkpoint sequence.
    Architecture: Input(seq_len, 1) → LSTM(128, 2 layers) → FC(128→64→1)
    """
    def __init__(self, input_size=1, hidden_size=LSTM_HIDDEN_SIZE, num_layers=LSTM_NUM_LAYERS):
        super(LSTMPredictor, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        return self.fc(h_n[-1])


class GRUPredictor(nn.Module):
    """
    GRU model — lighter alternative to LSTM with fewer parameters.
    Architecture: Input(seq_len, 1) → GRU(128, 2 layers) → FC(128→64→1)
    """
    def __init__(self, input_size=1, hidden_size=GRU_HIDDEN_SIZE, num_layers=GRU_NUM_LAYERS):
        super(GRUPredictor, self).__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        gru_out, h_n = self.gru(x)
        return self.fc(h_n[-1])


class MLPPredictor(nn.Module):
    """
    MLP baseline — takes flattened checkpoint vector as input.
    Architecture: Input(n_checkpoints) → FC(128) → FC(64) → FC(1)
    """
    def __init__(self, input_size=N_INPUT_CHECKPOINTS, hidden_sizes=None):
        super(MLPPredictor, self).__init__()
        if hidden_sizes is None:
            hidden_sizes = MLP_HIDDEN_SIZES

        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev_size, h), nn.ReLU(), nn.Dropout(0.1)])
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class EnsemblePredictor:
    """
    Ensemble that averages predictions from LSTM, GRU, and MLP.
    Not a nn.Module — used at inference time only.
    """
    def __init__(self, lstm_model, gru_model, mlp_model):
        self.lstm = lstm_model
        self.gru = gru_model
        self.mlp = mlp_model

    def predict(self, x_seq, x_flat, tgt_mean, tgt_std):
        """
        x_seq: (batch, seq_len, 1) for LSTM/GRU
        x_flat: (batch, n_checkpoints) for MLP
        Returns denormalized predictions.
        """
        self.lstm.eval()
        self.gru.eval()
        self.mlp.eval()

        with torch.no_grad():
            lstm_pred = self.lstm(x_seq).numpy().flatten() * tgt_std + tgt_mean
            gru_pred = self.gru(x_seq).numpy().flatten() * tgt_std + tgt_mean
            mlp_pred = self.mlp(x_flat).numpy().flatten() * tgt_std + tgt_mean

        ensemble_pred = (lstm_pred + gru_pred + mlp_pred) / 3.0
        return {
            'lstm': lstm_pred,
            'gru': gru_pred,
            'mlp': mlp_pred,
            'ensemble': ensemble_pred,
        }


if __name__ == "__main__":
    print("Testing all models...")
    dummy_seq = torch.randn(4, N_INPUT_CHECKPOINTS, 1)
    dummy_flat = torch.randn(4, N_INPUT_CHECKPOINTS)

    for name, Model in [("LSTM", LSTMPredictor), ("GRU", GRUPredictor)]:
        model = Model(input_size=1)
        out = model(dummy_seq)
        params = sum(p.numel() for p in model.parameters())
        print(f"  {name}: input={dummy_seq.shape} -> output={out.shape}, params={params:,}")

    mlp = MLPPredictor()
    out = mlp(dummy_flat)
    params = sum(p.numel() for p in mlp.parameters())
    print(f"  MLP:  input={dummy_flat.shape} -> output={out.shape}, params={params:,}")

    # Test ensemble
    lstm = LSTMPredictor(input_size=1)
    gru = GRUPredictor(input_size=1)
    ens = EnsemblePredictor(lstm, gru, mlp)
    preds = ens.predict(dummy_seq, dummy_flat, 0.557, 0.001)
    print(f"  Ensemble: {preds['ensemble'].shape}")
    print("\nAll model tests passed!")
