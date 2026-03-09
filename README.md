# SWAPP Anomaly Detection

Multivariate time series anomaly detection system for power plant sensor data.

**Python 3.10+** | **PyTorch** | **scikit-learn** | **Streamlit** | **Plotly**

---

## Features

- **4 anomaly detection models** — TranAD, TadGAN, LSTM Autoencoder, Isolation Forest
- **Automatic timestamp detection** — parses diverse datetime formats including sub-second precision
- **Multivariate support** — handles any number of numeric sensor signals
- **Sliding window pipeline** — configurable window size and stride for temporal pattern extraction
- **Ensemble scoring** — combine model outputs via weighted average, max, or majority voting
- **Interactive Streamlit UI** — upload CSV, configure models, train, and visualize results in the browser
- **Production-ready structure** — modular packages, dataclass configs, type hints, structured logging

---

## Project Structure

```
swapp-anomaly/
├── pyproject.toml                  # uv project config with dependencies
├── app.py                          # Streamlit entry point
├── config/
│   └── settings.py                 # ModelConfig, TrainingConfig, AppConfig dataclasses
├── data/
│   ├── loader.py                   # CSV loading + auto timestamp detection
│   ├── preprocessor.py             # StandardScaler pipeline with fit/transform
│   └── windowing.py                # Sliding window PyTorch Dataset + DataLoader factory
├── models/
│   ├── base.py                     # BaseModel abstract class
│   ├── tranad.py                   # TranAD (Transformer + dual adversarial decoders)
│   ├── tadgan.py                   # TadGAN (LSTM encoder/generator + CNN critics)
│   ├── lstm_ae.py                  # LSTM Autoencoder
│   └── isolation_forest.py         # Isolation Forest (sklearn wrapper)
├── training/
│   └── trainer.py                  # Unified training pipeline with early stopping
├── scoring/
│   ├── anomaly_scorer.py           # Per-model scoring, thresholding, timestamp mapping
│   └── ensemble.py                 # Ensemble scoring (weighted_average, max, voting)
├── visualization/
│   └── plots.py                    # Plotly charts (time series, anomaly overlay, loss curves)
└── utils/
    └── logger.py                   # Structured logging configuration
```

---

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10+.

```bash
git clone <repo-url> && cd swapp-anomaly
uv sync
```

---

## Quick Start

```bash
uv run streamlit run app.py
```

1. Upload a CSV file via the sidebar
2. Select one or more models (LSTM Autoencoder, TranAD, TadGAN, Isolation Forest)
3. Adjust hyperparameters (window size, epochs, batch size, learning rate)
4. Click **Train Models**
5. View results across the four tabs

---

## Models

### TranAD

Transformer-based anomaly detector with **two-phase self-conditioning** and **adversarial dual decoders** ([Tuli et al., VLDB 2022](https://arxiv.org/abs/2201.07284)).

- Transformer encoder captures temporal dependencies via multi-head self-attention
- Phase 1: standard reconstruction through decoder 1
- Phase 2: focus scores (reconstruction error from phase 1) condition the encoder output, feeding decoder 2 to amplify subtle anomalies
- Loss ramps from `MSE(out1, x)` to `MSE(out2, x)` over training via a lambda schedule
- Anomaly score: average of reconstruction errors from both decoders

### TadGAN

GAN-based anomaly detector with **Wasserstein training** and **cycle consistency** ([Geiger et al., 2020](https://arxiv.org/abs/2009.07769)).

| Component | Architecture |
|-----------|-------------|
| Encoder | 1-layer bidirectional LSTM (100 hidden units) → Linear → latent space |
| Generator | 2-layer bidirectional LSTM (64 hidden units, dropout=0.3) → Linear → signal space |
| Critic X | Conv1d → LeakyReLU → Conv1d → Linear (scores signal realism) |
| Critic Z | Conv1d → LeakyReLU → Linear (scores latent realism) |

- Training alternates 5 critic steps per 1 generator step with gradient penalty
- Anomaly score combines reconstruction error with critic score difference

### LSTM Autoencoder

Reconstruction-based detector using **stacked LSTM layers**.

- Encoder: 2-layer LSTM compresses input window to a hidden state
- Decoder: 2-layer LSTM reconstructs the window from the repeated hidden state
- Trained with MSE loss; anomaly score = per-window mean reconstruction error
- Early stopping on validation loss (patience=5)

### Isolation Forest

Tree-based outlier detector from scikit-learn.

- Each sliding window is flattened to a feature vector of size `window_size * n_features`
- Uses 200 estimators with automatic contamination
- Anomaly score: negated `decision_function` (higher = more anomalous)

---

## Pipeline

```
CSV Upload
    │
    ▼
data/loader.py ──── Auto-detect timestamp column, parse, sort by time
    │
    ▼
data/preprocessor.py ──── Forward-fill NaN, StandardScaler normalization
    │
    ▼
data/windowing.py ──── Sliding windows → PyTorch DataLoaders
    │
    ▼
training/trainer.py ──── Train selected models (early stopping for PyTorch models)
    │
    ▼
scoring/anomaly_scorer.py ──── Per-window scores → timestamp-level mapping
    │
    ▼
scoring/ensemble.py ──── Normalize [0,1] → combine via weighted avg / max / voting
    │
    ▼
visualization/plots.py ──── Plotly charts in Streamlit
```

---

## Configuration

All configuration is managed via dataclasses in `config/settings.py`. Defaults can be overridden from the Streamlit sidebar.

### ModelConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` | 30 | Sliding window length (timesteps) |
| `hidden_dim` | 64 | Hidden dimension for LSTM/Transformer layers |
| `latent_dim` | 20 | Latent space dimension (TadGAN) |
| `num_layers` | 2 | Number of stacked LSTM layers |
| `dropout` | 0.1 | Dropout rate |
| `n_heads` | 4 | Transformer attention heads (TranAD) |
| `n_estimators` | 200 | Number of trees (Isolation Forest) |

### TrainingConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epochs` | 50 | Maximum training epochs |
| `batch_size` | 32 | Mini-batch size |
| `learning_rate` | 0.001 | Adam optimizer learning rate |
| `train_split` | 0.8 | Fraction of data used for training |
| `patience` | 5 | Early stopping patience (epochs without improvement) |
| `device` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"` |

---

## CSV Format

The system auto-detects the timestamp column by attempting to parse each column as datetime. All remaining numeric columns are treated as sensor signals.

**Supported timestamp formats** include:
- `6/13/2023 15:50:33.26` (M/D/YYYY HH:MM:SS.ff)
- `2023-06-13 15:50:33.260` (ISO 8601)
- And other formats parseable by `pd.to_datetime(format="mixed")`

**Example CSV:**

```csv
Timestamp,Turbine_Vibration_X,Turbine_Vibration_Y,Casing_Velocity,Power_MW,RPM
6/13/2023 15:50:33.26,14.01,12.28,0.26,0.00,0.00
6/13/2023 15:50:33.87,14.01,13.84,0.26,0.00,0.00
6/13/2023 15:50:34.48,14.01,13.84,0.26,0.00,0.00
```

Trailing commas and whitespace in headers are handled automatically.

---

## Streamlit UI Tabs

| Tab | Description |
|-----|-------------|
| **Data Explorer** | Raw data preview, descriptive statistics, interactive signal plots |
| **Training** | Per-model training progress, loss curves (train/validation) |
| **Results** | Anomaly score time series with threshold line, signal overlay with detected anomalies highlighted, anomaly count metrics |
| **Details** | Per-model score distributions (histograms), individual model thresholds and anomaly counts |

---

## Ensemble Methods

When multiple models are selected, their scores are combined:

| Method | Description |
|--------|-------------|
| `weighted_average` | Equal-weight mean of min-max normalized scores (default) |
| `max` | Maximum normalized score across models at each timestamp |
| `voting` | Majority vote: each model flags anomalies at 95th percentile, then averaged |

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Deep learning | PyTorch >= 2.0 |
| Classical ML | scikit-learn >= 1.3 |
| Data processing | pandas >= 2.0, NumPy >= 1.24 |
| Visualization | Plotly >= 5.18 |
| Web UI | Streamlit >= 1.28 |
| Project management | uv |

---

## License

MIT
