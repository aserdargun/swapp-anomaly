from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.logger import setup_logger

logger = setup_logger(__name__)


class Preprocessor:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.feature_columns: List[str] = []

    def fit(self, df: pd.DataFrame, timestamp_col: str) -> "Preprocessor":
        numeric_df = df.select_dtypes(include=[np.number])
        self.feature_columns = [
            c for c in numeric_df.columns if c != timestamp_col
        ]
        filled = numeric_df[self.feature_columns].ffill().fillna(0)
        self.scaler.fit(filled.values)
        logger.info(f"Preprocessor fit on {len(self.feature_columns)} features")
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        filled = df[self.feature_columns].ffill().fillna(0)
        scaled = self.scaler.transform(filled.values)
        return scaled.astype(np.float32)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(data)
