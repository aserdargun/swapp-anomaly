from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.settings import ModelConfig, TrainingConfig
from models.base import BaseModel
from utils.logger import setup_logger

logger = setup_logger(__name__)


class LSTMAutoencoder(nn.Module, BaseModel):
    def __init__(self, n_features: int, config: ModelConfig) -> None:
        nn.Module.__init__(self)
        self.n_features = n_features
        self.hidden_dim = config.hidden_dim
        self.window_size = config.window_size

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
        )
        self.decoder = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0,
        )
        self.output_proj = nn.Linear(config.hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window_size, n_features)
        _, (h, c) = self.encoder(x)
        # Repeat last hidden state for each timestep
        dec_input = h[-1].unsqueeze(1).repeat(1, self.window_size, 1)
        dec_out, _ = self.decoder(dec_input, (h, c))
        recon = self.output_proj(dec_out)
        return recon

    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> Dict[str, list]:
        device = config.get_device()
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=config.learning_rate)
        criterion = nn.MSELoss()
        history: Dict[str, list] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        patience_counter = 0

        for epoch in range(config.epochs):
            self.train()
            train_losses = []
            for x, _ in train_loader:
                x = x.to(device)
                recon = self(x)
                loss = criterion(recon, x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            self.eval()
            val_losses = []
            with torch.no_grad():
                for x, _ in val_loader:
                    x = x.to(device)
                    recon = self(x)
                    val_losses.append(criterion(recon, x).item())

            t_loss = np.mean(train_losses)
            v_loss = np.mean(val_losses) if val_losses else 0.0
            history["train_loss"].append(t_loss)
            history["val_loss"].append(v_loss)

            if v_loss < best_val:
                best_val = v_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{config.epochs} "
                    f"train_loss={t_loss:.6f} val_loss={v_loss:.6f}"
                )

        return history

    def get_anomaly_scores(self, data_loader: DataLoader) -> np.ndarray:
        device = next(self.parameters()).device
        self.eval()
        scores = []
        with torch.no_grad():
            for x, _ in data_loader:
                x = x.to(device)
                recon = self(x)
                mse = ((x - recon) ** 2).mean(dim=(1, 2))
                scores.append(mse.cpu().numpy())
        return np.concatenate(scores)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str) -> None:
        self.load_state_dict(torch.load(path, weights_only=True))
