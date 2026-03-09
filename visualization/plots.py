from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_time_series(
    df: pd.DataFrame,
    timestamp_col: str,
    selected_cols: List[str],
) -> go.Figure:
    fig = make_subplots(
        rows=len(selected_cols),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
    )
    for i, col in enumerate(selected_cols, 1):
        fig.add_trace(
            go.Scatter(
                x=df[timestamp_col],
                y=df[col],
                name=col,
                mode="lines",
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(title_text=col, row=i, col=1)

    fig.update_layout(
        height=200 * len(selected_cols),
        title="Time Series Signals",
        showlegend=True,
    )
    return fig


def plot_anomaly_scores(
    timestamps: pd.Series,
    scores_dict: Dict[str, np.ndarray],
    threshold: Optional[float] = None,
) -> go.Figure:
    fig = go.Figure()
    for name, scores in scores_dict.items():
        # Align length
        n = min(len(timestamps), len(scores))
        fig.add_trace(
            go.Scatter(
                x=timestamps[:n],
                y=scores[:n],
                name=name,
                mode="lines",
            )
        )
    if threshold is not None:
        fig.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text="Threshold",
        )
    fig.update_layout(
        title="Anomaly Scores",
        xaxis_title="Time",
        yaxis_title="Score",
        height=400,
    )
    return fig


def plot_anomaly_overlay(
    df: pd.DataFrame,
    timestamp_col: str,
    selected_cols: List[str],
    anomaly_labels: np.ndarray,
    timestamps: pd.Series,
) -> go.Figure:
    fig = make_subplots(
        rows=len(selected_cols),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
    )
    n = min(len(timestamps), len(anomaly_labels))
    anomaly_mask = anomaly_labels[:n] == 1
    anom_ts = timestamps[:n][anomaly_mask]

    for i, col in enumerate(selected_cols, 1):
        fig.add_trace(
            go.Scatter(
                x=df[timestamp_col],
                y=df[col],
                name=col,
                mode="lines",
                line=dict(color="steelblue"),
            ),
            row=i,
            col=1,
        )
        # Highlight anomalies
        if len(anom_ts) > 0:
            col_data = df[col].values[:n]
            fig.add_trace(
                go.Scatter(
                    x=anom_ts,
                    y=col_data[anomaly_mask],
                    name="Anomaly",
                    mode="markers",
                    marker=dict(color="red", size=4),
                    showlegend=(i == 1),
                ),
                row=i,
                col=1,
            )
        fig.update_yaxes(title_text=col, row=i, col=1)

    fig.update_layout(
        height=200 * len(selected_cols),
        title="Signals with Detected Anomalies",
        showlegend=True,
    )
    return fig


def plot_training_loss(loss_history: Dict[str, Dict[str, list]]) -> go.Figure:
    fig = go.Figure()
    for model_name, history in loss_history.items():
        epochs = list(range(1, len(history["train_loss"]) + 1))
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history["train_loss"],
                name=f"{model_name} train",
                mode="lines",
            )
        )
        if any(v > 0 for v in history["val_loss"]):
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=history["val_loss"],
                    name=f"{model_name} val",
                    mode="lines",
                    line=dict(dash="dash"),
                )
            )
    fig.update_layout(
        title="Training Loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=400,
    )
    return fig


def plot_score_distribution(
    scores_dict: Dict[str, np.ndarray],
) -> go.Figure:
    fig = go.Figure()
    for name, scores in scores_dict.items():
        fig.add_trace(go.Histogram(x=scores, name=name, opacity=0.6))
    fig.update_layout(
        title="Anomaly Score Distribution",
        xaxis_title="Score",
        yaxis_title="Count",
        barmode="overlay",
        height=400,
    )
    return fig
