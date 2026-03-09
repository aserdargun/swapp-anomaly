# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multivariate time series anomaly detection system for power plant sensor data. Provides four detection models (LSTM Autoencoder, TranAD, TadGAN, Isolation Forest) with ensemble scoring, exposed through a Streamlit web UI.

## Commands

```bash
uv sync                          # Install dependencies
uv run streamlit run app.py      # Start the Streamlit app
```

No test suite exists yet. If adding tests, use pytest and add it to `[project.optional-dependencies]` in pyproject.toml.

## Architecture

**Pipeline flow:** CSV upload → timestamp auto-detection & loading (`data/loader.py`) → StandardScaler normalization (`data/preprocessor.py`) → sliding window PyTorch DataLoaders (`data/windowing.py`) → model training with early stopping (`training/trainer.py`) → per-window anomaly scoring mapped to timestamps (`scoring/anomaly_scorer.py`) → ensemble combination (`scoring/ensemble.py`) → Plotly visualization in Streamlit (`app.py`).

**Model layer:** All deep learning models extend `BaseModel` (in `models/base.py`) which defines the interface: `train_model()`, `get_anomaly_scores()`, `save()`, `load()`. Isolation Forest wraps scikit-learn but follows the same interface.

**Configuration:** Three dataclasses in `config/settings.py` — `ModelConfig` (model hyperparameters), `TrainingConfig` (training hyperparameters, device auto-detection for CPU/CUDA/MPS), `AppConfig` (ensemble method, threshold percentile).

**State management:** `app.py` uses `st.session_state` to persist trained models, scores, preprocessor state, and dataframe references across Streamlit reruns.

## Key Design Decisions

- **Score-to-timestamp mapping:** Each sliding window's anomaly score is propagated to all timestamps it covers using max aggregation (in `scoring/anomaly_scorer.py`).
- **TranAD two-phase training:** Uses a lambda schedule that ramps from 0→1 over epochs, gradually shifting from Phase 1 (standard reconstruction) to Phase 2 (self-conditioned reconstruction).
- **TadGAN critic training:** 5 critic update steps per generator step with Wasserstein loss and gradient penalty.
- **Ensemble normalization:** Min-max normalizes each model's scores to [0,1] before combining via weighted_average, max, or voting strategies.

## Tech Stack

Python >=3.10, managed with `uv`. Core dependencies: PyTorch, pandas, scikit-learn, Streamlit, Plotly.
