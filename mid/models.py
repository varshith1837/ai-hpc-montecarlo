"""
AI Models
=========
LSTM and MLP models for predicting Monte Carlo integral convergence.
Scaled up for 10M-sample, 5-checkpoint configuration.
"""

import torch
import torch.nn as nn
from config import LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, MLP_HIDDEN_SIZES, N_INPUT_CHECKPOINTS


class LSTMPredictor(nn.Module):
    """
    LSTM-based model for predicting the final MC integral estimate
    from a sequence of checkpoint estimates.

    Architecture:
        Input (seq_len, 1) → LSTM(128, 2 layers) → FC(128→64) → FC(64→1)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = LSTM_HIDDEN_SIZE,
        num_layers: int = LSTM_NUM_LAYERS,
    ):
        super(LSTMPredictor, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch_size, seq_len, 1)

        Returns
        -------
        torch.Tensor, shape (batch_size, 1)
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch_size, hidden_size)
        return self.fc(last_hidden)


class MLPPredictor(nn.Module):
    """
    MLP baseline model for predicting the final MC integral estimate.

    Architecture:
        Input (n_checkpoints) → FC(128) → ReLU → FC(64) → ReLU → FC(1)
    """

    def __init__(
        self,
        input_size: int = N_INPUT_CHECKPOINTS,
        hidden_sizes: list = None,
    ):
        super(MLPPredictor, self).__init__()
        if hidden_sizes is None:
            hidden_sizes = MLP_HIDDEN_SIZES

        layers = []
        prev_size = input_size
        for h_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, h_size),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_size = h_size
        layers.append(nn.Linear(prev_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch_size, n_checkpoints)

        Returns
        -------
        torch.Tensor, shape (batch_size, 1)
        """
        return self.network(x)


if __name__ == "__main__":
    print("Testing LSTM model...")
    lstm = LSTMPredictor()
    dummy_seq = torch.randn(4, N_INPUT_CHECKPOINTS, 1)
    out = lstm(dummy_seq)
    print(f"  Input:  {dummy_seq.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Params: {sum(p.numel() for p in lstm.parameters()):,}")

    print("\nTesting MLP model...")
    mlp = MLPPredictor()
    dummy_flat = torch.randn(4, N_INPUT_CHECKPOINTS)
    out = mlp(dummy_flat)
    print(f"  Input:  {dummy_flat.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Params: {sum(p.numel() for p in mlp.parameters()):,}")

    print("\nAll model tests passed!")
