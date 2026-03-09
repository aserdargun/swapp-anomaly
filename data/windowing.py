from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TimeSeriesDataset(Dataset):
    def __init__(self, data: np.ndarray, window_size: int, stride: int = 1) -> None:
        self.window_size = window_size
        self.stride = stride
        self.data = torch.from_numpy(data).float()
        self.n_windows = max(0, (len(data) - window_size) // stride + 1)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        window = self.data[start : start + self.window_size]
        return window, window


def create_dataloaders(
    data: np.ndarray,
    window_size: int,
    batch_size: int,
    train_split: float = 0.8,
) -> Tuple[DataLoader, DataLoader]:
    n_train = int(len(data) * train_split)
    train_data = data[:n_train]
    val_data = data[n_train:]

    train_ds = TimeSeriesDataset(train_data, window_size)
    val_ds = TimeSeriesDataset(val_data, window_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader
