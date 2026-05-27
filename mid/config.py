"""
Project Configuration
=====================
Central configuration for the AI-HPC Hybrid Monte Carlo project.
All parameters in one place for easy tuning.
"""

# ── Monte Carlo Parameters ──────────────────────────────────────────────
TOTAL_SAMPLES = 10_000_000       # 1 crore (10 million) samples per simulation
BATCH_SIZE = 1_000_000           # 10 lakh per batch → gives 10 checkpoints
N_CHECKPOINTS = TOTAL_SAMPLES // BATCH_SIZE  # = 10

# ── AI Model Parameters ────────────────────────────────────────────────
N_INPUT_CHECKPOINTS = 5          # Use first 5 checkpoints as AI input (50% compute)
LSTM_HIDDEN_SIZE = 128           # LSTM hidden units
LSTM_NUM_LAYERS = 2              # LSTM layers
MLP_HIDDEN_SIZES = [128, 64]     # MLP hidden layer sizes

# ── Training Parameters ────────────────────────────────────────────────
N_SIMULATIONS = 500              # Number of MC simulations for dataset
N_EPOCHS = 150                   # Training epochs
BATCH_SIZE_TRAIN = 64            # Training batch size
LEARNING_RATE = 0.001            # Adam learning rate
TRAIN_SPLIT = 0.8                # Train/test split ratio

# ── Paths ───────────────────────────────────────────────────────────────
SAVE_DIR = "results"
DATASET_FILE = "mc_dataset.npz"
NORM_FILE = "norm_params.npz"
LSTM_MODEL_FILE = "lstm_model.pth"
MLP_MODEL_FILE = "mlp_model.pth"
HISTORY_FILE = "training_history.npz"

# ── OpenMP ──────────────────────────────────────────────────────────────
OMP_C_SOURCE = "monte_carlo_omp.c"
OMP_EXECUTABLE = "monte_carlo_omp.exe"
OMP_NUM_THREADS = 4              # Number of OpenMP threads

# ── Derived ─────────────────────────────────────────────────────────────
SAMPLES_USED_BY_AI = N_INPUT_CHECKPOINTS * BATCH_SIZE  # 5M
COMPUTE_SAVED_PCT = (1 - N_INPUT_CHECKPOINTS / N_CHECKPOINTS) * 100  # 50%
