from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _normalize(scores: np.ndarray) -> np.ndarray:
    smin, smax = scores.min(), scores.max()
    if smax - smin < 1e-10:
        return np.zeros_like(scores)
    return (scores - smin) / (smax - smin)


def ensemble_scores(
    score_dict: Dict[str, np.ndarray],
    method: str = "weighted_average",
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    if not score_dict:
        raise ValueError("score_dict is empty")

    # Normalize all scores to [0, 1]
    normalized = {name: _normalize(s) for name, s in score_dict.items()}
    names = list(normalized.keys())
    stacked = np.stack([normalized[n] for n in names])  # (n_models, n_windows)

    if method == "weighted_average":
        if weights is None:
            w = np.ones(len(names)) / len(names)
        else:
            w = np.array([weights.get(n, 1.0) for n in names])
            w = w / w.sum()
        return (stacked * w[:, None]).sum(axis=0)

    elif method == "max":
        return stacked.max(axis=0)

    elif method == "voting":
        # Use per-model median as threshold for binary votes
        votes = np.zeros_like(stacked)
        for i in range(len(names)):
            threshold = np.percentile(stacked[i], 95)
            votes[i] = (stacked[i] > threshold).astype(float)
        return votes.mean(axis=0)

    else:
        raise ValueError(f"Unknown ensemble method: {method}")
