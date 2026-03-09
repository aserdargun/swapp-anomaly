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


class Encoder(nn.Module):
    def __init__(self, n_features: int, latent_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=100,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(200, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)  # (batch, seq_len, 200)
        z = self.fc(out)  # (batch, seq_len, latent_dim)
        return z


class Generator(nn.Module):
    def __init__(self, latent_dim: int, n_features: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=64,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )
        self.fc = nn.Linear(128, n_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, seq_len, latent_dim)
        out, _ = self.lstm(z)  # (batch, seq_len, 128)
        return self.fc(out)  # (batch, seq_len, n_features)


class CriticX(nn.Module):
    def __init__(self, n_features: int, window_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 1, kernel_size=5, padding=2),
        )
        self.fc = nn.Linear(window_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        h = x.permute(0, 2, 1)  # (batch, n_features, seq_len)
        h = self.conv(h)  # (batch, 1, seq_len)
        h = h.squeeze(1)  # (batch, seq_len)
        return self.fc(h)  # (batch, 1)


class CriticZ(nn.Module):
    def __init__(self, latent_dim: int, window_size: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(latent_dim, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 1, kernel_size=5, padding=2),
        )
        self.fc = nn.Linear(window_size, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, seq_len, latent_dim)
        h = z.permute(0, 2, 1)
        h = self.conv(h)
        h = h.squeeze(1)
        return self.fc(h)


def _gradient_penalty(
    critic: nn.Module, real: torch.Tensor, fake: torch.Tensor
) -> torch.Tensor:
    alpha = torch.rand(real.size(0), 1, 1, device=real.device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interpolated = critic(interpolated)
    grads = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
    )[0]
    grads = grads.reshape(grads.size(0), -1)
    return ((grads.norm(2, dim=1) - 1) ** 2).mean()


class TadGAN(BaseModel):
    def __init__(self, n_features: int, config: ModelConfig) -> None:
        self.n_features = n_features
        self.config = config
        self.encoder = Encoder(n_features, config.latent_dim)
        self.generator = Generator(config.latent_dim, n_features)
        self.critic_x = CriticX(n_features, config.window_size)
        self.critic_z = CriticZ(config.latent_dim, config.window_size)

    def _all_modules(self) -> list[nn.Module]:
        return [self.encoder, self.generator, self.critic_x, self.critic_z]

    def _to(self, device: torch.device) -> None:
        for m in self._all_modules():
            m.to(device)

    def _train_mode(self) -> None:
        for m in self._all_modules():
            m.train()

    def _eval_mode(self) -> None:
        for m in self._all_modules():
            m.eval()

    def train_model(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> Dict[str, list]:
        device = config.get_device()
        self._to(device)
        n_critic = 5
        gp_weight = 10.0

        opt_gen = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.generator.parameters()),
            lr=config.learning_rate,
            betas=(0.5, 0.999),
        )
        opt_cx = torch.optim.Adam(
            self.critic_x.parameters(), lr=config.learning_rate, betas=(0.5, 0.999)
        )
        opt_cz = torch.optim.Adam(
            self.critic_z.parameters(), lr=config.learning_rate, betas=(0.5, 0.999)
        )

        history: Dict[str, list] = {"train_loss": [], "val_loss": []}

        for epoch in range(config.epochs):
            self._train_mode()
            epoch_g_losses = []

            for batch_idx, (x, _) in enumerate(train_loader):
                x = x.to(device)
                bs = x.size(0)

                # Encode and reconstruct
                z_enc = self.encoder(x)
                x_recon = self.generator(z_enc)
                z_random = torch.randn_like(z_enc)

                # --- Train Critics ---
                # Critic X
                opt_cx.zero_grad()
                cx_real = self.critic_x(x).mean()
                cx_fake = self.critic_x(x_recon.detach()).mean()
                gp_x = _gradient_penalty(self.critic_x, x, x_recon.detach())
                loss_cx = cx_fake - cx_real + gp_weight * gp_x
                loss_cx.backward()
                opt_cx.step()

                # Critic Z
                opt_cz.zero_grad()
                cz_real = self.critic_z(z_random).mean()
                cz_fake = self.critic_z(z_enc.detach()).mean()
                gp_z = _gradient_penalty(self.critic_z, z_random, z_enc.detach())
                loss_cz = cz_fake - cz_real + gp_weight * gp_z
                loss_cz.backward()
                opt_cz.step()

                # --- Train Generator (every n_critic steps) ---
                if batch_idx % n_critic == 0:
                    opt_gen.zero_grad()
                    z_enc = self.encoder(x)
                    x_recon = self.generator(z_enc)

                    # Adversarial losses
                    g_cx = -self.critic_x(x_recon).mean()
                    g_cz = -self.critic_z(z_enc).mean()

                    # Cycle consistency
                    cycle_loss = nn.functional.mse_loss(x_recon, x)

                    loss_g = g_cx + g_cz + 10.0 * cycle_loss
                    loss_g.backward()
                    opt_gen.step()
                    epoch_g_losses.append(loss_g.item())

            t_loss = np.mean(epoch_g_losses) if epoch_g_losses else 0.0
            history["train_loss"].append(t_loss)
            history["val_loss"].append(0.0)

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{config.epochs} g_loss={t_loss:.6f}"
                )

        return history

    def get_anomaly_scores(self, data_loader: DataLoader) -> np.ndarray:
        device = next(self.encoder.parameters()).device
        self._eval_mode()
        scores = []
        with torch.no_grad():
            for x, _ in data_loader:
                x = x.to(device)
                z = self.encoder(x)
                recon = self.generator(z)
                recon_err = ((x - recon) ** 2).mean(dim=(1, 2))
                cx_score = self.critic_x(x).squeeze()
                cx_recon = self.critic_x(recon).squeeze()
                # Combine: high recon error + low critic score on recon = anomaly
                critic_diff = (cx_score - cx_recon).abs()
                score = recon_err + critic_diff
                scores.append(score.cpu().numpy())
        return np.concatenate(scores)

    def save(self, path: str) -> None:
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "generator": self.generator.state_dict(),
                "critic_x": self.critic_x.state_dict(),
                "critic_z": self.critic_z.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        state = torch.load(path, weights_only=True)
        self.encoder.load_state_dict(state["encoder"])
        self.generator.load_state_dict(state["generator"])
        self.critic_x.load_state_dict(state["critic_x"])
        self.critic_z.load_state_dict(state["critic_z"])
