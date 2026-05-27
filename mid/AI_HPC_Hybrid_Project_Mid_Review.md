# AI–HPC Hybrid Project (Mid Review)
## Monte Carlo Integration with AI-Based Convergence Acceleration

---

## 1. Problem Selection

### Chosen HPC Problem  
**Monte Carlo Integration for High-Accuracy Numerical Estimation**

### Problem Description  
Monte Carlo integration is a stochastic numerical method used to approximate definite integrals by randomly sampling points from the integration domain. The method is particularly useful for high-dimensional integrals where traditional grid-based numerical integration becomes infeasible due to the curse of dimensionality. However, Monte Carlo integration suffers from slow convergence, with the estimation error decreasing at a rate proportional to \( O(1/\sqrt{N}) \), where \( N \) is the number of samples. Achieving high accuracy therefore requires a very large number of samples, making the computation expensive and suitable for high-performance computing (HPC) environments.

### Suitability for AI–HPC Hybrid Workflow  
Monte Carlo integration is well suited for an AI–HPC hybrid approach due to the following reasons:
- The computation is iterative and produces meaningful intermediate results.
- Intermediate Monte Carlo estimates represent partial convergence states.
- Later stages of computation primarily reduce statistical noise rather than discovering new structural information.
- HPC can be used to generate accurate intermediate convergence data.
- AI models can learn convergence trends from these intermediate states and predict the final integral value early.

This aligns directly with the AI–HPC hybrid principle, where HPC provides reliable intermediate data and AI accelerates the remaining computation.

---

## 2. HPC Computation

### HPC Workflow Description  
A Monte Carlo integration algorithm is implemented to estimate a definite integral of the form:

\[
I = \int_{\Omega} f(x) \, dx
\]

where \( \Omega \) is the integration domain and \( f(x) \) is a given integrand.

The computation is executed in fixed-size batches of random samples. After each batch, the cumulative estimate of the integral is updated using all samples processed so far.

### Example Integral Used  
\[
I = \int_0^1 \int_0^1 e^{-(x^2 + y^2)} \, dx \, dy
\]

This function is smooth, bounded, and computationally suitable for Monte Carlo estimation.

### Checkpoint Strategy  
- Total number of samples: **1,000,000**
- Batch size: **100,000**
- Checkpoints are recorded after each batch.

Each checkpoint stores:
- Number of samples used
- Current Monte Carlo estimate
- (Optional) Variance of the estimate

### Definition of a Checkpoint  
A checkpoint represents an intermediate Monte Carlo state where the computation has not yet converged but exhibits a stabilizing convergence trend. These checkpoints serve as inputs to the AI model.

---

## 3. AI Model Implementation

### Objective of the AI Model  
The goal of the AI model is to predict the final Monte Carlo integral estimate using only partial convergence data obtained from HPC checkpoints, thereby reducing the total number of samples required.

---

### Dataset Description

#### Dataset Source  
**The dataset is generated entirely using HPC Monte Carlo simulations. No external or online datasets are used.**

#### Justification  
- Monte Carlo convergence behavior is problem-specific.
- HPC-generated data ensures correctness, reproducibility, and scientific validity.
- The AI–HPC hybrid paradigm requires that AI models learn directly from HPC-generated intermediate states.

#### Dataset Generation Process  
Multiple Monte Carlo simulations are performed using different random seeds. For each simulation run:

- **Input (features):**  
  A sequence of intermediate Monte Carlo estimates at selected checkpoints, e.g.  
  \[
  [\hat{I}_{100k}, \hat{I}_{200k}, \hat{I}_{300k}]
  \]

- **Target (label):**  
  The final Monte Carlo estimate obtained after full computation:  
  \[
  \hat{I}_{1M}
  \]

Repeating this process over many runs (e.g., 500–2000 simulations) produces a large, diverse dataset suitable for training the AI model.

---

### Chosen AI Models

#### Primary Model: LSTM (Long Short-Term Memory)
- Designed for sequential and time-series data.
- Capable of learning convergence trends from noisy Monte Carlo estimates.
- Well suited for modeling stochastic iterative processes.

#### Baseline Model: Multi-Layer Perceptron (MLP)
- Used as a comparison baseline.
- Demonstrates the advantage of temporal modeling using LSTM.

---

### Training Methodology
- Input: Sequence of Monte Carlo estimates from checkpoints.
- Output: Predicted final integral value.
- Loss function: Mean Squared Error (MSE).
- Training performed on HPC-generated datasets using multiple random seeds.

---

### Inference and Hybrid Execution Procedure
1. Run Monte Carlo integration up to a predefined checkpoint (e.g., 300,000 samples).
2. Extract checkpoint estimates.
3. Feed the checkpoint sequence into the trained AI model.
4. AI predicts the final integral value.
5. HPC computation is terminated early.

This constitutes the AI–HPC hybrid execution pipeline.

---

## 4. Validation and Accuracy Report

### Validation Strategy  
The AI-predicted results are validated against the full Monte Carlo computation, which serves as the ground truth.

Comparisons are made between:
- Full Monte Carlo computation
- Partial Monte Carlo at checkpoint
- AI-accelerated Monte Carlo prediction

### Evaluation Metrics  
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

### Visualizations  
- Monte Carlo convergence curve (estimate vs. number of samples)
- Error vs. number of samples
- Comparison of AI prediction and full Monte Carlo result

These visualizations demonstrate the effectiveness of AI-based acceleration.

---

## 5. Reproducibility Documentation

### Reproducibility Measures  
- Fixed random seeds for Monte Carlo simulations.
- Deterministic batch sizes and checkpoint locations.
- Identical integrand and integration bounds across runs.

### Steps to Reproduce Results  
1. Run the Monte Carlo integration script to generate checkpoint data.
2. Use the generated dataset to train the AI model.
3. Execute the hybrid AI–HPC inference pipeline.
4. Compare AI predictions with full Monte Carlo results.

### Dependencies  
- Python 3.x  
- NumPy  
- PyTorch or TensorFlow  
- Matplotlib  

---

## Project Summary

This project presents an AI–HPC hybrid framework for accelerating Monte Carlo integration. HPC is used to generate accurate intermediate convergence states, which are then leveraged by an LSTM-based AI model to predict the final integral value. The hybrid approach significantly reduces computational cost while maintaining accuracy and reproducibility, demonstrating the effectiveness of combining classical HPC techniques with AI-driven acceleration.

---
