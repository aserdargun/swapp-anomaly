from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import torch

from config.settings import AppConfig, ModelConfig, TrainingConfig
from data.loader import load_csv
from data.preprocessor import Preprocessor
from data.windowing import TimeSeriesDataset, create_dataloaders
from models.lstm_ae import LSTMAutoencoder
from models.tranad import TranAD
from models.tadgan import TadGAN
from models.isolation_forest import IsolationForestModel
from training.trainer import Trainer
from scoring.anomaly_scorer import compute_anomaly_scores, threshold_scores, map_scores_to_timestamps
from scoring.ensemble import ensemble_scores
from visualization.plots import (
    plot_time_series,
    plot_anomaly_scores,
    plot_anomaly_overlay,
    plot_training_loss,
    plot_score_distribution,
)
from torch.utils.data import DataLoader

st.set_page_config(page_title="SWAPP Anomaly Detection", layout="wide")
st.title("Power Plant Time Series Anomaly Detection")

# ── Sidebar ──────────────────────────────────────────────────────────
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

MODEL_OPTIONS = {
    "LSTM Autoencoder": "lstm_ae",
    "TranAD": "tranad",
    "TadGAN": "tadgan",
    "Isolation Forest": "iforest",
}
selected_models = st.sidebar.multiselect(
    "Models", list(MODEL_OPTIONS.keys()), default=["LSTM Autoencoder"]
)

st.sidebar.subheader("Hyperparameters")
window_size = st.sidebar.slider("Window size", 10, 100, 30)
epochs = st.sidebar.slider("Epochs", 5, 200, 50)
batch_size = st.sidebar.select_slider("Batch size", [16, 32, 64, 128], value=32)
learning_rate = st.sidebar.select_slider(
    "Learning rate", [1e-4, 5e-4, 1e-3, 5e-3, 1e-2], value=1e-3
)
threshold_pct = st.sidebar.slider("Anomaly threshold percentile", 80.0, 99.9, 95.0)
ensemble_method = st.sidebar.selectbox(
    "Ensemble method", ["weighted_average", "max", "voting"]
)

# Device selection
available_devices = ["auto", "cpu"]
if torch.cuda.is_available():
    available_devices.append("cuda")
if torch.backends.mps.is_available():
    available_devices.append("mps")
device_choice = st.sidebar.selectbox("Device", available_devices)

train_btn = st.sidebar.button("Train Models", type="primary")

# ── Main Area ────────────────────────────────────────────────────────
if uploaded_file is None:
    st.info("Upload a CSV file to get started.")
    st.stop()

# Load and preprocess
df, ts_col = load_csv(uploaded_file)
st.session_state.setdefault("df", df)
st.session_state.setdefault("ts_col", ts_col)

tab_explore, tab_train, tab_results, tab_details = st.tabs(
    ["Data Explorer", "Training", "Results", "Details"]
)

# ── Data Explorer ────────────────────────────────────────────────────
with tab_explore:
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(100), use_container_width=True)

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != ts_col]
    st.subheader("Basic Statistics")
    st.dataframe(df[numeric_cols].describe(), use_container_width=True)

    st.subheader("Signal Visualization")
    vis_cols = st.multiselect("Select signals to plot", numeric_cols, default=numeric_cols[:3])
    if vis_cols:
        fig = plot_time_series(df, ts_col, vis_cols)
        st.plotly_chart(fig, use_container_width=True)

# ── Training ─────────────────────────────────────────────────────────
if train_btn:
    model_cfg = ModelConfig(window_size=window_size)
    train_cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device_choice,
    )
    st.sidebar.info(f"Using device: **{train_cfg.get_device()}**")

    preprocessor = Preprocessor()
    preprocessor.fit(df, ts_col)
    scaled_data = preprocessor.transform(df)
    n_features = scaled_data.shape[1]

    train_loader, val_loader = create_dataloaders(
        scaled_data, window_size, batch_size, train_cfg.train_split
    )
    full_ds = TimeSeriesDataset(scaled_data, window_size)
    full_loader = DataLoader(full_ds, batch_size=batch_size, shuffle=False)

    trained_models = {}
    all_histories = {}
    all_scores = {}

    with tab_train:
        for model_name in selected_models:
            st.subheader(f"Training {model_name}...")
            progress = st.progress(0)
            status = st.empty()

            key = MODEL_OPTIONS[model_name]
            if key == "lstm_ae":
                model = LSTMAutoencoder(n_features, model_cfg)
            elif key == "tranad":
                model = TranAD(n_features, model_cfg)
            elif key == "tadgan":
                model = TadGAN(n_features, model_cfg)
            elif key == "iforest":
                model = IsolationForestModel(model_cfg)
            else:
                continue

            trainer = Trainer(model, train_cfg)
            history = trainer.train(train_loader, val_loader)
            all_histories[model_name] = history
            progress.progress(100)
            status.success(f"{model_name} training complete!")

            scores = compute_anomaly_scores(model, full_loader)
            all_scores[model_name] = scores
            trained_models[model_name] = model

        if all_histories:
            st.subheader("Loss Curves")
            fig = plot_training_loss(all_histories)
            st.plotly_chart(fig, use_container_width=True)

    # Save to session state
    st.session_state["trained_models"] = trained_models
    st.session_state["all_scores"] = all_scores
    st.session_state["all_histories"] = all_histories
    st.session_state["preprocessor"] = preprocessor

# ── Results ──────────────────────────────────────────────────────────
with tab_results:
    if "all_scores" not in st.session_state or not st.session_state["all_scores"]:
        st.info("Train models first to see results.")
    else:
        all_scores = st.session_state["all_scores"]
        timestamps = df[ts_col]

        # Map scores to timestamps
        ts_scores = {}
        for name, scores in all_scores.items():
            mapped = map_scores_to_timestamps(scores, timestamps, window_size)
            ts_scores[name] = mapped["anomaly_score"].values

        # Ensemble
        if len(ts_scores) > 1:
            ens = ensemble_scores(ts_scores, method=ensemble_method)
            ts_scores["Ensemble"] = ens

        # Threshold on ensemble (or single model)
        final_key = "Ensemble" if "Ensemble" in ts_scores else list(ts_scores.keys())[0]
        labels, threshold = threshold_scores(ts_scores[final_key], threshold_pct)

        st.subheader("Anomaly Scores")
        fig = plot_anomaly_scores(timestamps, ts_scores, threshold)
        st.plotly_chart(fig, use_container_width=True)

        n_anomalies = int(labels.sum())
        st.metric("Detected Anomalies", n_anomalies)
        st.metric("Threshold", f"{threshold:.6f}")

        st.subheader("Signals with Anomalies Highlighted")
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != ts_col]
        overlay_cols = st.multiselect(
            "Select signals", numeric_cols, default=numeric_cols[:3], key="overlay"
        )
        if overlay_cols:
            fig = plot_anomaly_overlay(df, ts_col, overlay_cols, labels, timestamps)
            st.plotly_chart(fig, use_container_width=True)

# ── Details ──────────────────────────────────────────────────────────
with tab_details:
    if "all_scores" not in st.session_state or not st.session_state["all_scores"]:
        st.info("Train models first to see details.")
    else:
        all_scores = st.session_state["all_scores"]

        st.subheader("Score Distributions")
        fig = plot_score_distribution(all_scores)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Per-Model Thresholds")
        for name, scores in all_scores.items():
            _, thresh = threshold_scores(scores, threshold_pct)
            n_anom = int((scores > thresh).sum())
            st.write(f"**{name}**: threshold={thresh:.6f}, anomalies={n_anom}/{len(scores)}")
