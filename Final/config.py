"""
Project Configuration — Final Review
=====================================
Central configuration for the AI-HPC Hybrid Monte Carlo project.
Extended with: multi-dimensional support, GRU, k-fold CV, dynamic halting,
multiprocessing pool, and Amdahl's Law analysis.
"""

# ── Monte Carlo Parameters ──────────────────────────────────────────────
TOTAL_SAMPLES = 10_000_000       # 10 million samples per simulation
BATCH_SIZE = 1_000_000           # 1M per batch → 10 checkpoints
N_CHECKPOINTS = TOTAL_SAMPLES // BATCH_SIZE  # = 10
DIMENSIONS = [2, 3, 5, 10]      # Multi-dimensional evaluation
DEFAULT_DIM = 2                  # Default dimension for training

# ── AI Model Parameters ────────────────────────────────────────────────
N_INPUT_CHECKPOINTS = 5          # Use first 5 checkpoints (50% compute)
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
GRU_HIDDEN_SIZE = 128            # GRU hidden units
GRU_NUM_LAYERS = 2               # GRU layers
MLP_HIDDEN_SIZES = [128, 64]

# ── Training Parameters ────────────────────────────────────────────────
N_SIMULATIONS = 500              # Number of MC simulations for dataset
N_EPOCHS = 150                   # Training epochs
BATCH_SIZE_TRAIN = 64
LEARNING_RATE = 0.001
TRAIN_SPLIT = 0.8
K_FOLDS = 5                     # K-fold cross-validation

# ── Dynamic Halting Parameters ──────────────────────────────────────────
HALTING_CONFIDENCE_THRESHOLD = 1e-5  # Variance threshold for early stop
HALTING_MIN_CHECKPOINTS = 3          # Minimum checkpoints before halting

# ── Multiprocessing ─────────────────────────────────────────────────────
MP_NUM_WORKERS = 4               # Number of parallel worker processes

# ── OpenMP ──────────────────────────────────────────────────────────────
OMP_C_SOURCE = "monte_carlo_omp.c"
OMP_EXECUTABLE = "monte_carlo_omp.exe"
OMP_NUM_THREADS = 4

# ── Speedup Analysis ───────────────────────────────────────────────────
SPEEDUP_WORKER_COUNTS = [1, 2, 4]
SPEEDUP_THREAD_COUNTS = [1, 2, 4]
SPEEDUP_SIMULATIONS = 20         # Smaller count for quick benchmarking

# ── Paths ───────────────────────────────────────────────────────────────
SAVE_DIR = "results"
DATASET_FILE = "mc_dataset.npz"
NORM_FILE = "norm_params.npz"
LSTM_MODEL_FILE = "lstm_model.pth"
GRU_MODEL_FILE = "gru_model.pth"
MLP_MODEL_FILE = "mlp_model.pth"
HISTORY_FILE = "training_history.npz"
CV_RESULTS_FILE = "cv_results.npz"
SPEEDUP_FILE = "speedup_results.npz"
DASHBOARD_FILE = "dashboard.html"

# ── Derived ─────────────────────────────────────────────────────────────
SAMPLES_USED_BY_AI = N_INPUT_CHECKPOINTS * BATCH_SIZE  # 5M
COMPUTE_SAVED_PCT = (1 - N_INPUT_CHECKPOINTS / N_CHECKPOINTS) * 100  # 50%
