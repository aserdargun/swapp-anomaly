from __future__ import annotations

from typing import Dict

import numpy as np
from torch.utils.data import DataLoader

from config.settings import TrainingConfig
from models.base import BaseModel
from utils.logger import setup_logger

logger = setup_logger(__name__)


class Trainer:
    def __init__(self, model: BaseModel, config: TrainingConfig) -> None:
        self.model = model
        self.config = config

    def train(
        self, train_loader: DataLoader, val_loader: DataLoader
    ) -> Dict[str, list]:
        logger.info(f"Training {type(self.model).__name__}...")
        history = self.model.train_model(train_loader, val_loader, self.config)
        logger.info(
            f"Training complete. "
            f"Final train_loss={history['train_loss'][-1]:.6f}"
        )
        return history

    def evaluate(self, data_loader: DataLoader) -> np.ndarray:
        return self.model.get_anomaly_scores(data_loader)
