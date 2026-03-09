from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from models.base import BaseModel


def compute_anomaly_scores(model: BaseModel, data_loader: DataLoader) -> np.ndarray:
    return model.get_anomaly_scores(data_loader)


def threshold_scores(
    scores: np.ndarray,
    percentile: float = 95.0,
) -> Tuple[np.ndarray, float]:
    threshold = float(np.percentile(scores, percentile))
    labels = (scores > threshold).astype(int)
    return labels, threshold


def map_scores_to_timestamps(
    scores: np.ndarray,
    timestamps: pd.Series,
    window_size: int,
) -> pd.DataFrame:
    """Map per-window scores back to individual timestamps.

    Each timestamp gets the maximum score of any window that covers it.
    """
    n = len(timestamps)
    ts_scores = np.zeros(n)
    ts_counts = np.zeros(n)

    for i, score in enumerate(scores):
        start = i
        end = min(i + window_size, n)
        ts_scores[start:end] = np.maximum(ts_scores[start:end], score)
        ts_counts[start:end] += 1

    return pd.DataFrame(
        {"timestamp": timestamps.values[:n], "anomaly_score": ts_scores[:n]}
    )
