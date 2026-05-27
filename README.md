# AI–HPC Hybrid Monte Carlo Integration with AI-Based Convergence Acceleration

> **Accelerating stochastic high-accuracy numerical estimation by coupling parallel OpenMP computing with time-series deep learning (LSTM, GRU, MLP, and Ensembles).**

---

## 🌟 Executive Summary

This repository implements a state-of-the-art **AI–HPC Hybrid framework** for Definite Numerical Integration via Monte Carlo simulations. 

Monte Carlo (MC) integration is a vital stochastic numerical method particularly suited for high-dimensional domains where standard grid-based approximations fall victim to the "curse of dimensionality." However, it is fundamentally constrained by a slow convergence rate of $O(1/\sqrt{N})$. To achieve high accuracy, millions of samples must be evaluated, making it computationally expensive.

**Our Hybrid Solution:** We combine a high-performance **parallelized C code (compiled with OpenMP)** and **Python multiprocessing** with **Deep Learning sequence models (LSTM, GRU, MLP)**. 
- By running the HPC simulation only up to a partial checkpoint (e.g., **50% of total samples**), we feed the intermediate convergence trajectory into our time-series models. 
- The AI models learn to predict the final fully-converged integral value, filtering out statistical noise and **saving over 50% in computational costs** while actually **improving accuracy** over the full Monte Carlo run.

---

## ⚙️ Key Technical Features

1. **High-Performance Computation (HPC):**
   - **Parallel OpenMP C Kernels**: Multi-threaded random sampling written in optimized C to achieve high-performance raw calculations.
   - **Process-Level Multiprocessing**: Simultaneous multi-dimensional simulations managed in Python using a parallelized worker pool.
2. **Advanced Deep Learning Predictors:**
   - **Sequential Modelling (LSTM & GRU)**: Recurrent neural architectures designed to analyze temporal convergence paths and predict final values.
   - **Baseline Multi-Layer Perceptron (MLP)**: Used as a non-temporal dense baseline comparison.
   - **Robust Ensemble Model**: A weighted voter combining LSTM, GRU, and MLP to ensure stability and variance reduction in predictions.
3. **Modern Systems Integration:**
   - **K-Fold Cross Validation ($K=5$)**: Rigorous validation structure to prevent model overfitting.
   - **Dynamic Confidence-Based Halting**: Monitored running variances and halts HPC simulations early the moment model certainty crosses the tolerance threshold ($10^{-5}$).
   - **Amdahl's Law Speedup Analysis**: Detailed speedup scaling measurements across CPU processes and OpenMP threads.
   - **Interactive Diagnostics HTML Dashboard**: High-fidelity visualization dashboard containing compiled speedup curves, error distributions, and training history.

---

## 🏗️ Architecture & Pipeline Flow

The workflow operates in a fully integrated feedback loop between the HPC parallel generation layer and the deep learning prediction/halting layers:

```mermaid
graph TD
    A[Start: Define Integrand Function] --> B[Phase 0: Compile OpenMP C Program]
    B --> C[Phase 1: Hybrid Parallel Dataset Generation]
    C -->|Run Multiple Seeds via Process Pool + OpenMP Threads| D[Generate Intermediate Checkpoint Sequences]
    D --> E[Save Dataset to results/mc_dataset.npz]
    E --> F[Phase 2: 5-Fold Cross-Validation Model Training]
    F -->|Train LSTM, GRU, MLP| G[Save Trained Model Weights *.pth]
    G --> H[Phase 3 & 4: Hybrid Inference & Dynamic Halting]
    H -->|HPC Runs Checkpoints 1-5| I[AI Evaluates Sequence & Predicts Final Value]
    I -->|Halting Threshold Met?| J[HPC Halts Early & Saves 50%+ Compute]
    J --> K[Phase 5: Speedup & Amdahl's Law Analysis]
    K --> L[Phase 6 & 7: Visualizations & Accuracy Reports]
    L --> M[Phase 8: High-Fidelity HTML Benchmarking Dashboard]
    M --> N[End: Deployment & Verification]
```

---

## 📊 Performance & Accuracy Results

Our framework was evaluated on the 2D definite integral:
$$I = \int_0^1 \int_0^1 e^{-(x^2 + y^2)} \, dx \, dy$$
The exact **analytical value** of this integral is **`0.5577462854`**.

### 1. Accuracy Breakdown (vs. True Analytical Value)
Using only **5 checkpoints (5,000,000 samples)** out of a total **10,000,000 samples** (saving **50% of the raw compute**), the trained AI models predicted the final value with exceptional precision, actually **outperforming** the Full Monte Carlo run:

| Method | Samples Processed | Compute Saved | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | Accuracy vs. Analytical |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Partial MC** (Checkpoint 5) | 5,000,000 | 50.0% | 0.00007843 | 0.00009843 | 99.985938% |
| **Full MC** (Fully Run) | 10,000,000 | 0.0% | 0.00005539 | 0.00006843 | 99.990069% |
| **GRU Model** | 5,000,000 (AI Pred) | **50.0%** | 0.00005039 | 0.00006008 | 99.990965% |
| **Ensemble Model** | 5,000,000 (AI Pred) | **50.0%** | 0.00004098 | 0.00005160 | 99.992652% |
| **LSTM Model** | 5,000,000 (AI Pred) | **50.0%** | **0.00003927** | 0.00005204 | **99.992959%** |
| **MLP Model** | 5,000,000 (AI Pred) | **50.0%** | **0.00003887** | **0.00005014** | **99.993032%** |

> [!NOTE]  
> The AI models successfully filters out high-frequency stochastic oscillations (statistical noise) from the Monte Carlo convergence path. As a result, the AI prediction achieves **lower error** than the Full MC simulation, showing that the model does not just predict the final MC value—it generalizes closer to the true mathematical integral!

### 2. HPC Parallel Speedup & Scaling
We measured computational times under varying Multiprocessing Worker counts (processes running independent simulations) and OpenMP Thread counts (threads parallelizing the internal sampling loop):

- **Baseline Time** (1 Worker, 1 Thread): **`2.11 seconds`**
- **Optimized Time** (4 Workers, 4 Threads): **`0.62 seconds`**
- **Achieved Parallel Speedup**: **`3.43x`**
- **Derived Parallel Fraction** ($P$ via Amdahl's Law): **`71.0%`**

---

## 📁 Repository Structure

The project is structured into two main packages, representing the **Mid Review** stage and the fully-optimized **Final Review** pipeline:

```bash
AI-HPC/
├── .gitignore                      # Git exclusion rules for large datasets/compiled binaries
├── AI_HPC_Final.pdf                # Final Review Presentation / Report PDF
├── AI_HPC_Mid.pdf                  # Mid Review Presentation / Report PDF
├── Final/                          # Optimized Final Release Directory
│   ├── main.py                     # Main orchestrator pipeline (Runs Phases 0-8)
│   ├── config.py                   # Central configurations (hyperparameters, paths, threading)
│   ├── monte_carlo_omp.c           # High-Performance OpenMP C sampling source code
│   ├── compile.bat                 # Windows build script for GCC / MSVC
│   ├── monte_carlo_hpc.py          # Python wrapping for C executables + backup implementation
│   ├── generate_dataset.py         # Parallelized generator using Process Pool + OpenMP
│   ├── models.py                   # PyTorch Architectures (LSTM, GRU, MLP)
│   ├── train.py                    # 5-Fold Cross-Validation training loop
│   ├── hybrid_inference.py         # AI-HPC Hybrid prediction script & Ensemble generator
│   ├── dynamic_halting.py          # Halts Monte Carlo once predicted variance is below tolerance
│   ├── speedup_analysis.py         # Scaling experiments for Amdahl's Law curves
│   ├── visualize.py                # Graph generation engine (matplotlib-based)
│   ├── accuracy_report.py          # Error diagnostics vs. true analytical value
│   ├── dashboard.py                # Interactive dashboard HTML file generator
│   └── results/                    # Compiled weights, data, and charts
│       ├── cv_results.npz          # Stored Cross-Validation metrics
│       ├── mc_dataset.npz          # Generated Monte Carlo trajectories
│       ├── lstm_model.pth          # Saved LSTM weights
│       ├── gru_model.pth           # Saved GRU weights
│       ├── mlp_model.pth           # Saved MLP weights
│       ├── *.png                   # Result plots (e.g. speedups, training curves)
│       └── dashboard.html          # Interactive local dashboard
└── mid/                            # Mid Review Legacy Codebase
    ├── AI_HPC_Hybrid_Project_Mid_Review.md
    └── [Legacy modular files...]
```

---

## 🚀 Setup & Reproducibility Guide

### 📋 Prerequisites
Ensure you have the following installed on your system:
- **Python 3.8+**
- **C Compiler with OpenMP support** (e.g., `gcc` via MinGW-w64 on Windows, or MSVC `cl` compiler)
- Required Python Packages (install via pip):
  ```bash
  pip install numpy torch matplotlib
  ```

### 🔨 Compilation
The system will automatically attempt to compile `monte_carlo_omp.c` when you run the main script. If you want to compile it manually, execute:

- **Using GCC (Recommended)**:
  ```bash
  gcc -O2 -fopenmp -o Final/monte_carlo_omp.exe Final/monte_carlo_omp.c -lm
  ```
- **Using MSVC**:
  ```cmd
  cl /O2 /openmp Final/monte_carlo_omp.c /Fe:Final/monte_carlo_omp.exe
  ```

### ⚡ Running the Pipeline
To execute the complete end-to-end pipeline (compilation, data generation, training, inference, halting, speedup calculations, plotting, and dashboard construction), run:
```bash
cd Final
python main.py
```

### 📊 Viewing the Dashboard
Once the run finishes, open the generated **`results/dashboard.html`** in any web browser to view the interactive diagnostics panel!

---

## 🔮 Future Enhancements
- **Multi-Dimensional Scaling**: Extending the AI trajectory matching to integrals of dimension $D > 10$.
- **Transformer-based Predictors**: Utilizing Attention-based sequence architectures to improve temporal modeling on highly noisy paths.
- **GPU-Accelerated Simulation**: Porting the parallel random sampling code from OpenMP C to CUDA/HIP for massive GPU scaling.
