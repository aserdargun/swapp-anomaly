from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
from torch.utils.data import DataLoader

from config.settings import ModelConfig, TrainingConfig


class BaseModel(ABC):
    @abstractmethod
    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> Dict[str, list]:
        """Train and return {'train_loss': [...], 'val_loss': [...]}."""

    @abstractmethod
    def get_anomaly_scores(self, data_loader: DataLoader) -> np.ndarray:
        """Return per-window anomaly scores, shape (n_windows,)."""

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        ...
