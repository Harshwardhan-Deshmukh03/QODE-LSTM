# QODE-LSTM: Quantum ODE-Enhanced Long Short-Term Memory

[![Language: Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework: PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Quantum: PennyLane](https://img.shields.io/badge/PennyLane-0.x-6C3483.svg)](https://pennylane.ai/)
[![ODE: TorchDyn](https://img.shields.io/badge/TorchDyn-1.0.6-green.svg)](https://github.com/DiffEqML/torchdyn)

A hybrid quantum-classical deep learning architecture that fuses **Variational Quantum Circuits (VQCs)**, **Neural Ordinary Differential Equations (Neural ODEs)**, and **Peephole LSTM cells** into a single unified recurrent model for time-series forecasting.

The core idea: instead of using a standard LSTM gate structure, each cell's internal state is processed through a **parameterised quantum circuit** (via PennyLane) and its hidden state evolution is governed by a **learned ODE** (via TorchDyn), enabling the model to capture complex non-linear temporal dynamics that classical LSTMs miss.

---

## Table of Contents

- [Overview](#overview)
- [Core Architecture](#core-architecture)
- [Algorithm & Mathematical Details](#algorithm--mathematical-details)
- [Model Variants](#model-variants)
- [Data Structures](#data-structures)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Evaluation Metrics](#evaluation-metrics)

---

## Overview

Classical LSTMs struggle with irregularly-sampled time series and highly non-linear financial/weather data. This project addresses both limitations simultaneously:

1. **Quantum Enhancement** — A VQC with trainable `RX`, `RY`, `RZ` rotation gates and `CNOT` entanglement layers processes the LSTM cell state, introducing quantum-level expressivity into a classical parameter space.
2. **ODE-Governed Dynamics** — A Neural ODE (Dormand-Prince `dopri5` solver with adjoint sensitivity) models the continuous-time evolution of the hidden state between timesteps, enabling the network to naturally handle irregular time intervals.
3. **Peephole Connections** — The baseline classical model uses peephole LSTM connections, where gate decisions have direct access to the cell state (not just the hidden state), providing a strong classical baseline for comparison.

The framework includes training pipelines for both **stock price prediction** (Apple Inc.) and **synthetic/wind speed forecasting**, with built-in qubit-scaling experiments (14 to 20 qubits).

---

## Core Architecture

```
Input Sequence [batch, seq_len, features]
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│              QuantumODELSTMCell (per timestep)           │
│                                                          │
│   x_t ──┬──────────────────────────────────┐             │
│         │                                  │             │
│         ▼                                  ▼             │
│   ┌───────────┐  ┌───────────┐  ┌───────────────────┐    │
│   │ Input Gate│  │Forget Gate│  │    Cell Gate      │    │
│   │ σ(Wx+Wh) │  │ σ(Wx+Wh) │  │   tanh(Wx+Wh)       │    │
│   └─────┬─────┘  └─────┬─────┘  └────────┬──────────┘    │
│         │               │                  │             │
│         ▼               ▼                  ▼             │
│         ┌───────────────────────────────────┐            │
│         │   c_next = f * c + i * g          │            │
│         └──────────────┬────────────────────┘            │
│                        │                                 │
│                        ▼                                 │
│         ┌──────────────────────────────┐                 │
│         │   QUANTUM CIRCUIT (VQC)      │                 │
│         │                              │                 │
│         │  c_next ──► Linear(H→Q)      │                 │
│         │              │               │                 │
│         │              ▼               │                 │
│         │  ┌───────────────────────┐   │                 │
│         │  │ RY encoding (input)   │   │                 │
│         │  │ RX·RY·RZ rotations ×L │   │                 │
│         │  │ CNOT entanglement ×L  │   │                 │
│         │  │ ⟨Z⟩ measurements      │   │                 │
│         │  └───────────────────────┘   │                 │
│         │              │               │                 │
│         │              ▼               │                 │
│         │  Linear(Q→H) ──► quantum_out │                 │
│         └──────────────┬───────────────┘                 │
│                        │                                 │
│                        ▼                                 │
│         ┌──────────────────────────────┐                 │
│         │  Output Gate                 │                 │
│         │  o = σ(Wx + Wh + q_contrib)  │  ◄── quantum    │
│         └──────────────┬───────────────┘      influence  │
│                        │                                 │
│                        ▼                                 │
│              h_next = o * tanh(c_next)                   │
│                        │                                 │
│                        ▼                                 │
│         ┌──────────────────────────────┐                 │
│         │  NEURAL ODE (TorchDyn)       │                 │
│         │  dh/dt = f_θ(h)              │                 │
│         │  Solver: dopri5 (adjoint)    │                 │
│         └──────────────┬───────────────┘                 │
│                        │                                 │
│                        ▼                                 │
│                 h_next (refined)                         │
└──────────────────────────────────────────────────────────┘
       │
       ▼
  Linear(H → 1) ──► Prediction
```

---

## Algorithm & Mathematical Details

### Quantum Circuit (VQC)

The variational quantum circuit in `QuantumCircuit` operates on `n_qubits` wires with `n_layers` parameterised layers:

```
1. ENCODING:    For each qubit i:  RY(tanh(x_i) × π)
2. LAYER l:     For each qubit i:  RX(θ_rx[l,i]) → RY(θ_ry[l,i]) → RZ(θ_rz[l,i])
                For each pair (i, i+1): CNOT(i, i+1) → RZ(θ_ent[l,i])
3. MEASUREMENT: For each qubit i:  ⟨Z_i⟩  (Pauli-Z expectation value)
```

The cell state is projected down to `n_qubits` dimensions via a learned linear layer, processed through the circuit, then projected back to `hidden_size` dimensions. This quantum contribution directly modulates the **output gate**.

### Neural ODE Component

The `ODEFunc` defines a continuous-time dynamics function:

```
dh/dt = tanh(W₂ · tanh(W₁ · h + b₁) + b₂)
```

where `W₁ ∈ ℝ^(2H×H)` and `W₂ ∈ ℝ^(H×2H)`. This is solved via the Dormand-Prince 5th-order adaptive solver using adjoint-method backpropagation (memory-efficient gradient computation).

### Peephole LSTM (Classical Baseline)

The peephole variant differs from standard LSTM by giving gates **direct access to the cell state**:

```
i_t = σ(W_xi·x_t + W_hi·h_{t-1} + W_ci ⊙ c_{t-1})       ← peephole: + W_ci ⊙ c
f_t = σ(W_xf·x_t + W_hf·h_{t-1} + W_cf ⊙ c_{t-1})       ← peephole: + W_cf ⊙ c
c_t = f_t ⊙ c_{t-1} + i_t ⊙ tanh(W_xg·x_t + W_hg·h_{t-1})
o_t = σ(W_xo·x_t + W_ho·h_{t-1} + W_co ⊙ c_t)            ← peephole: + W_co ⊙ c_t (new)
h_t = o_t ⊙ tanh(c_t)
```

---

## Model Variants

The project implements three model architectures for comparison:

| Model | Class Name | Key Components | File |
| :--- | :--- | :--- | :--- |
| **Peephole LSTM** | `ShallowRegressionPeepholeLSTM` | Classical LSTM with peephole connections | `QODE.py` |
| **Quantum ODE LSTM** | `ShallowRegressionQuantumODELSTM` | VQC + Neural ODE + LSTM | `QODE.py` |
| **Quantum LSTM (QLSTM)** | `QShallowRegressionLSTM` | VQC-enhanced LSTM (no ODE) | `main.py` (imported) |

---

## Data Structures

### `SequenceDataset`

A PyTorch `Dataset` that creates sliding-window sequences from a pandas DataFrame:

```python
SequenceDataset(dataframe, target="Close", features=["Open","High","Low","Close"], sequence_length=5)
```

- Automatically pads shorter sequences at the beginning by repeating the first observation.
- Returns `(X, y)` where `X` is `[sequence_length, num_features]` and `y` is the scalar target value.

### Data Utility (`data/util.py`)

A CLI tool for pre-processing hourly time-series data into daily observations:

```bash
python data/util.py input.csv output.csv --hour 12:00:00
```

Filters rows matching a specific hour-of-day from a timestamped CSV — useful for converting high-frequency wind speed data into daily snapshots.

---

## Prerequisites

- **Python 3.8+**
- **pip** (package manager)
- A machine with sufficient RAM for PyTorch operations (GPU optional but recommended)

---

## Installation & Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/example/QODE-LSTM.git
cd QODE_LSTM
```

### Step 2: (Recommended) Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate.bat       # Windows
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

Key dependencies installed:
| Package | Purpose |
| :--- | :--- |
| `torch` | Core deep learning framework |
| `pennylane` | Quantum circuit simulation and differentiation |
| `torchdyn` | Neural ODE solver (adjoint method) |
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `scienceplots` | Visualisation |
| `yfinance`, `pandas_datareader` | Live financial data fetching |
| `scikit-learn` | Evaluation metrics (RMSE, MAE) |

---

## Usage

### Train the Quantum ODE LSTM (Synthetic Data)

Run the test script with synthetic multivariate sine wave data:

```bash
python test.py
```

This will:
1. Generate 1000 synthetic samples with 3 features
2. Train the `ShallowRegressionQuantumODELSTM` (4 qubits, 32 hidden units) for 15 epochs
3. Save training/validation loss plots to `qode_lstm_training.png`
4. Save prediction plots to `qode_lstm_results.png`
5. Save the model weights to `quantum_ode_lstm_model.pth`

### Train the QLSTM on Stock Price Data

Runs a qubit-scaling experiment (14 → 20 qubits) on Apple stock data:

```bash
python main.py
```

This will:
1. Load `WIND_DATA.csv` (70/30 train/test split)
2. Train a QLSTM for 50 epochs at each qubit count
3. Save per-qubit loss CSVs and model checkpoints to `results/`

### Train the Peephole LSTM Baseline

```bash
python peephole.py
```

Trains the classical Peephole LSTM on irregularly-sampled stock data for direct comparison against the quantum variant.

### Jupyter Notebooks

Interactive experiments are available as notebooks:

| Notebook | Description |
| :--- | :--- |
| `odebook.ipynb` | QODE-LSTM on stock/book price data |
| `odewind.ipynb` | QODE-LSTM on wind speed forecasting data |
| `peephole.ipynb` | Classical peephole LSTM baseline experiments |
| `peepwind.ipynb` | Peephole LSTM on wind speed data |

---

## Project Structure

```
QODE_LSTM/
├── QODE.py                  # Core module: QuantumCircuit, ODEFunc, QuantumODELSTMCell,
│                            #   QuantumODELSTM, PeepholeLSTM, and all wrapper models
├── main.py                  # QLSTM stock price training (qubit-scaling experiment)
├── test.py                  # QODE-LSTM training on synthetic sine wave data
├── peephole.py              # Classical peephole LSTM baseline training script
├── requirements.txt         # Python dependencies
├── wind_speed_model.pt      # Pre-trained model weights for wind speed prediction
├── data/
│   ├── util.py              # CLI tool: extract daily data from hourly CSV
│   ├── feature.csv          # Wind speed feature data (processed)
│   ├── target.csv           # Wind speed target data (processed)
│   ├── feature_data.csv     # Full wind speed feature dataset
│   └── target_data.csv      # Full wind speed target dataset
├── odebook.ipynb            # Notebook: QODE-LSTM stock experiments
├── odewind.ipynb            # Notebook: QODE-LSTM wind speed experiments
├── peephole.ipynb           # Notebook: Peephole LSTM stock experiments
├── peepwind.ipynb           # Notebook: Peephole LSTM wind speed experiments
└── README.md                # This file
```

---

## Evaluation Metrics

The project measures model performance using:

| Metric | Formula | Purpose |
| :--- | :--- | :--- |
| **RMSE** | `√(Σ(y - ŷ)² / n)` | Primary error measure |
| **MAE** | `Σ|y - ŷ| / n` | Mean absolute deviation |
| **MAPE** | `Σ|((y - ŷ) / y)| × 100 / n` | Percentage error |
| **Accuracy** | `mean(|y - ŷ| < 0.1)` | Fraction of predictions within 0.1 of actual |

---

## Troubleshooting

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **`ModuleNotFoundError: QLSTM`** | `main.py` imports from a `QLSTM` module not included | Ensure the `QLSTM.py` file is present or adjust import to use `QODE` |
| **PennyLane circuit errors** | Input dimensions mismatch with `n_qubits` | The `QuantumCircuit.forward()` auto-pads/truncates — check `n_qubits` config |
| **TorchDyn solver divergence** | Neural ODE solver fails on stiff dynamics | The ODE component has a try/except fallback; reduce learning rate if unstable |
| **`scienceplots` install fails** | Package name in requirements includes version suffix | Install manually: `pip install SciencePlots` |
| **Out of memory on large qubit counts** | VQC simulation scales exponentially | Reduce `n_qubits` (4–8 is typical) or use a smaller `hidden_size` |

