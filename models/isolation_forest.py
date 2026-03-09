from __future__ import annotations

import pickle
from typing import Dict

import numpy as np
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader

from config.settings import ModelConfig, TrainingConfig
from models.base import BaseModel
from utils.logger import setup_logger

logger = setup_logger(__name__)


class IsolationForestModel(BaseModel):
    def __init__(self, config: ModelConfig) -> None:
        self.model = IsolationForest(
            n_estimators=config.n_estimators,
            contamination="auto",
            random_state=42,
        )

    @staticmethod
    def _loader_to_flat(data_loader: DataLoader) -> np.ndarray:
        windows = []
        for x, _ in data_loader:
            # x: (batch, window_size, n_features)
            flat = x.numpy().reshape(x.shape[0], -1)
            windows.append(flat)
        return np.concatenate(windows)

    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> Dict[str, list]:
        flat = self._loader_to_flat(train_loader)
        logger.info(f"Fitting IsolationForest on {flat.shape[0]} windows")
        self.model.fit(flat)
        return {"train_loss": [0.0], "val_loss": [0.0]}

    def get_anomaly_scores(self, data_loader: DataLoader) -> np.ndarray:
        flat = self._loader_to_flat(data_loader)
        # Negate so higher = more anomalous
        return -self.model.decision_function(flat)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.model = pickle.load(f)  # noqa: S301
