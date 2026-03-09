from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.settings import ModelConfig, TrainingConfig
from models.base import BaseModel
from utils.logger import setup_logger

logger = setup_logger(__name__)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TranAD(nn.Module, BaseModel):
    def __init__(self, n_features: int, config: ModelConfig) -> None:
        nn.Module.__init__(self)
        self.n_features = n_features
        self.hidden_dim = config.hidden_dim
        self.window_size = config.window_size

        self.input_proj = nn.Linear(n_features, config.hidden_dim)
        self.pos_enc = PositionalEncoding(config.hidden_dim, max_len=config.window_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.n_heads,
            dim_feedforward=config.hidden_dim * 2,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        decoder_layer1 = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.n_heads,
            dim_feedforward=config.hidden_dim * 2,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder1 = nn.TransformerDecoder(decoder_layer1, num_layers=1)

        decoder_layer2 = nn.TransformerDecoderLayer(
            d_model=config.hidden_dim,
            nhead=config.n_heads,
            dim_feedforward=config.hidden_dim * 2,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder2 = nn.TransformerDecoder(decoder_layer2, num_layers=1)

        self.output_proj = nn.Linear(config.hidden_dim, n_features)

        # Conditioning projection for focus score
        self.focus_proj = nn.Linear(n_features, config.hidden_dim)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, window_size, n_features)
        h = self.input_proj(x)
        h = self.pos_enc(h)

        # Encode
        memory = self.encoder(h)

        # Phase 1: standard reconstruction
        out1 = self.decoder1(h, memory)
        out1 = self.output_proj(out1)

        # Focus score
        focus = torch.abs(x - out1)
        focus_emb = self.focus_proj(focus)

        # Phase 2: conditioned reconstruction
        conditioned = memory + focus_emb
        out2 = self.decoder2(h, conditioned)
        out2 = self.output_proj(out2)

        return out1, out2

    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> Dict[str, list]:
        device = config.get_device()
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=config.learning_rate)
        history: Dict[str, list] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        patience_counter = 0

        for epoch in range(config.epochs):
            self.train()
            train_losses = []
            # Lambda ramps from 0 to 1 over training
            lam = min(1.0, epoch / max(config.epochs - 1, 1))

            for x, _ in train_loader:
                x = x.to(device)
                out1, out2 = self(x)
                loss1 = nn.functional.mse_loss(out1, x)
                loss2 = nn.functional.mse_loss(out2, x)
                loss = (1 - lam) * loss1 + lam * loss2
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            self.eval()
            val_losses = []
            with torch.no_grad():
                for x, _ in val_loader:
                    x = x.to(device)
                    out1, out2 = self(x)
                    loss1 = nn.functional.mse_loss(out1, x)
                    loss2 = nn.functional.mse_loss(out2, x)
                    val_losses.append(((1 - lam) * loss1 + lam * loss2).item())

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
                out1, out2 = self(x)
                err1 = ((x - out1) ** 2).mean(dim=(1, 2))
                err2 = ((x - out2) ** 2).mean(dim=(1, 2))
                score = 0.5 * err1 + 0.5 * err2
                scores.append(score.cpu().numpy())
        return np.concatenate(scores)

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str) -> None:
        self.load_state_dict(torch.load(path, weights_only=True))
