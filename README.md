# Hybrid GRU–Heston Model for Financial Return Forecasting

This project presents a **hybrid financial forecasting framework** that combines **deep learning (GRU)** and **stochastic volatility modeling (Heston model)**, followed by an **optimization-based ensemble using Particle Swarm Optimization (PSO)**.  
The model is applied to **Apple Inc. (AAPL)** daily market data downloaded from Yahoo Finance.

---

## 📌 Project Overview

Financial time series are noisy, nonlinear, and stochastic.  
This project aims to improve return forecasting accuracy by:

1. Modeling **short-term temporal dependencies** using a **GRU neural network**
2. Capturing **stochastic volatility dynamics** using the **Heston model**
3. Optimally combining both forecasts **day-by-day** using **Particle Swarm Optimization (PSO)**

---

## 📊 Data Description

- **Asset**: Apple Inc. (AAPL)
- **Source**: Yahoo Finance
- **Period**: December 2020 – December 2024
- **Price Proxy**:  
  \[
  C_t = \frac{Open_t + High_t + Low_t + Close_t}{4}
  \]
- **Target Variable**: Log returns  
  \[
  r_t = \log(C_{t-1}) - \log(C_t)
  \]

---

## 🧠 Model Architecture

### 1️⃣ GRU Model
- Input: Lagged log returns
- Architecture:
  - GRU layer (64 units, ReLU)
  - Dense output layer (SELU)
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Purpose: Capture nonlinear temporal patterns

### 2️⃣ Heston Stochastic Volatility Model
- Parameters estimated via **Maximum Likelihood Optimization**
- Simulates multiple future volatility paths
- Outputs expected log returns
- Purpose: Capture volatility clustering and randomness

### 3️⃣ PSO-Based Hybrid Ensemble
- Combines GRU and Heston predictions:
  \[
  \hat{r}_t = w_{1,t} \cdot r^{GRU}_t + w_{2,t} \cdot r^{Heston}_t
  \]
- Optimization:
  - Algorithm: Particle Swarm Optimization (PSO)
  - Objective: Minimize MSE
  - Weights optimized **independently for each time step**

---

## 📈 Evaluation Metrics

All models are evaluated using:

- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)

Performance is compared across:
- GRU model
- Heston model
- Hybrid GRU–Heston (PSO-optimized)

---

## 📉 Visualizations

The project includes:
- Log return time series (in-sample / out-of-sample)
- GRU predictions vs actual returns
- Heston predictions vs actual returns
- Optimal combined path vs real data
- Error comparison plots

All plots are generated using `matplotlib`.

---

## 🛠️ Technologies & Libraries

- **Python**
- `numpy`, `pandas`
- `matplotlib`
- `yfinance`
- `scipy`
- `scikit-learn`
- `keras / tensorflow`
- `pyswarm` (PSO)

---

